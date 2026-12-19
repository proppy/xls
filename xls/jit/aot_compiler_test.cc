// Copyright 2026 The XLS Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xls/jit/aot_compiler.h"

#include <array>
#include <cstdint>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "llvm/include/llvm/IR/DataLayout.h"
#include "llvm/include/llvm/IR/Module.h"
#include "llvm/include/llvm/Support/raw_ostream.h"
#include "xls/common/status/matchers.h"
#include "xls/interpreter/evaluator_options.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/block_elaboration.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/op.h"
#include "xls/ir/proc.h"
#include "xls/ir/register.h"
#include "xls/ir/value.h"
#include "xls/jit/block_jit.h"
#include "xls/jit/function_base_jit.h"
#include "xls/jit/function_jit.h"
#include "xls/jit/jit_evaluator_options.h"
#include "xls/jit/jit_proc_runtime.h"
#include "xls/jit/observer.h"

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

constexpr std::array<uint8_t, 8> kWasmMagicAndVersion = {
    0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00,
};

class UnoptLlvmIrObserver final : public JitObserver {
 public:
  JitObserverRequests GetNotificationOptions() const override {
    return {.unoptimized_module = true};
  }
  void UnoptimizedModule(const llvm::Module* module) override {
    llvm::raw_string_ostream os(ir_);
    module->print(os, nullptr);
  }
  const std::string& ir() const { return ir_; }

 private:
  std::string ir_;
};

class AotCompilerTest : public IrTestBase {};

TEST_F(AotCompilerTest, EmitsValidWasm32ObjectCode) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "wasm32");

  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Add(x, fb.Literal(UBits(1, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      JitObjectCode object_code,
      FunctionJit::CreateObjectCode(f, EvaluatorOptions(),
                                    JitEvaluatorOptions()));
  ASSERT_GE(object_code.object_code.size(), kWasmMagicAndVersion.size());
  EXPECT_THAT(
      absl::MakeConstSpan(object_code.object_code)
          .first(kWasmMagicAndVersion.size()),
      ElementsAre(0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00));
  EXPECT_EQ(object_code.data_layout.getPointerSize(), 4);
  EXPECT_TRUE(object_code.target_layout.is_little_endian);
  EXPECT_EQ(object_code.entrypoints.size(), 1);
}

TEST_F(AotCompilerTest, EmitsValidWasm64ObjectCode) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "wasm64");

  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Add(x, fb.Literal(UBits(1, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      JitObjectCode object_code,
      FunctionJit::CreateObjectCode(f, EvaluatorOptions(),
                                    JitEvaluatorOptions()));
  ASSERT_GE(object_code.object_code.size(), kWasmMagicAndVersion.size());
  EXPECT_THAT(
      absl::MakeConstSpan(object_code.object_code)
          .first(kWasmMagicAndVersion.size()),
      ElementsAre(0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00));
  EXPECT_EQ(object_code.data_layout.getPointerSize(), 8);
  EXPECT_TRUE(object_code.target_layout.is_little_endian);
  EXPECT_EQ(object_code.entrypoints.size(), 1);
}

TEST_F(AotCompilerTest, EmitsWasm32ProcWithTargetScaledVtableGep) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "wasm32");

  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p->CreateStreamingChannel("in_ch", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p->CreateStreamingChannel("out_ch", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));

  ProcBuilder pb("accum", p.get());
  BStateElement acc = pb.StateElement("acc", Value(UBits(0, 32)));
  BValue tok = pb.Literal(Value::Token());
  BValue recv = pb.Receive(in_ch, tok);
  BValue recv_tok = pb.TupleIndex(recv, 0);
  BValue x = pb.TupleIndex(recv, 1);
  BValue sum = pb.Add(pb.StateRead(acc), x);
  pb.Send(out_ch, recv_tok, sum);
  pb.Next(acc, sum);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  UnoptLlvmIrObserver observer;
  JitEvaluatorOptions jit_opts;
  jit_opts.set_jit_observer(&observer);
  XLS_ASSERT_OK_AND_ASSIGN(JitObjectCode object_code,
                           CreateProcAotObjectCode(p.get(), jit_opts));
  ASSERT_GE(object_code.object_code.size(), kWasmMagicAndVersion.size());
  EXPECT_THAT(
      absl::MakeConstSpan(object_code.object_code)
          .first(kWasmMagicAndVersion.size()),
      ElementsAre(0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00));
  EXPECT_EQ(object_code.data_layout.getPointerSize(), 4);
  // On wasm32 (4-byte pointers), vtable slots 5 (receive), 6 (send), and 7
  // (record_active_next_value) must scale to byte offsets 20, 24, and 28
  // rather than 64-bit host offsets 40, 48, and 56.
  EXPECT_THAT(
      observer.ir(),
      HasSubstr("getelementptr inbounds i8, ptr %instance_context, i32 20"));
  EXPECT_THAT(
      observer.ir(),
      HasSubstr("getelementptr inbounds i8, ptr %instance_context, i32 24"));
  EXPECT_THAT(
      observer.ir(),
      HasSubstr("getelementptr inbounds i8, ptr %instance_context, i32 28"));
}

TEST_F(AotCompilerTest, EmitsWasm32FunctionObserverCallbacksWithNodeId) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "wasm32");

  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue sum = fb.Add(x, fb.Literal(UBits(1, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  UnoptLlvmIrObserver observer;
  JitEvaluatorOptions jit_opts;
  jit_opts.set_include_observer_callbacks(true).set_jit_observer(&observer);
  XLS_ASSERT_OK_AND_ASSIGN(
      JitObjectCode object_code,
      FunctionJit::CreateObjectCode(f, EvaluatorOptions(), jit_opts));
  ASSERT_GE(object_code.object_code.size(), kWasmMagicAndVersion.size());
  EXPECT_THAT(
      absl::MakeConstSpan(object_code.object_code)
          .first(kWasmMagicAndVersion.size()),
      ElementsAre(0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00));
  EXPECT_EQ(object_code.data_layout.getPointerSize(), 4);
  // On wasm32 (4-byte pointers), vtable slot 8 (record_node_result) scales to
  // byte offset 32 and passes the stable IR node()->id() as i64.
  EXPECT_THAT(
      observer.ir(),
      HasSubstr("getelementptr inbounds i8, ptr %instance_context, i32 32"));
  EXPECT_THAT(observer.ir(),
              HasSubstr(absl::StrFormat("ptr %%instance_context, i64 %d, ptr ",
                                        sum.node()->id())));
}

TEST_F(AotCompilerTest, EmitsWasm32BlockObserverCallbacksPreservingNodeIds) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "wasm32");

  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg,
                           bb.block()->AddRegister("acc", p->GetBitsType(32)));
  BValue inc = bb.InputPort("inc", p->GetBitsType(32));
  BValue cur = bb.RegisterRead(reg);
  BValue sum = bb.Add(cur, inc);
  bb.RegisterWrite(reg, sum);
  bb.OutputPort("out", cur);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(BlockElaboration elab,
                           BlockElaboration::Elaborate(block));

  UnoptLlvmIrObserver observer;
  JitEvaluatorOptions jit_opts;
  jit_opts.set_include_observer_callbacks(true).set_jit_observer(&observer);
  XLS_ASSERT_OK_AND_ASSIGN(JitObjectCode object_code,
                           BlockJit::CreateObjectCode(elab, jit_opts));
  ASSERT_GE(object_code.object_code.size(), kWasmMagicAndVersion.size());
  EXPECT_THAT(
      absl::MakeConstSpan(object_code.object_code)
          .first(kWasmMagicAndVersion.size()),
      ElementsAre(0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00));
  EXPECT_EQ(object_code.data_layout.getPointerSize(), 4);
  // Blocks without instantiations must not clone/renumber into a fresh Package.
  EXPECT_EQ(object_code.package, nullptr);
  EXPECT_THAT(
      observer.ir(),
      HasSubstr("getelementptr inbounds i8, ptr %instance_context, i32 32"));
  EXPECT_THAT(observer.ir(),
              HasSubstr(absl::StrFormat("ptr %%instance_context, i64 %d, ptr ",
                                        sum.node()->id())));
}

TEST_F(AotCompilerTest,
       EmitsWasm32MultiBlockObserverCallbacksMatchingInlinedPackage) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "wasm32");

  auto p = CreatePackage();
  BlockBuilder child_bb("child_adder", p.get());
  BValue ca = child_bb.InputPort("a", p->GetBitsType(32));
  BValue cb = child_bb.InputPort("b", p->GetBitsType(32));
  child_bb.OutputPort("sum", child_bb.Add(ca, cb));
  XLS_ASSERT_OK_AND_ASSIGN(Block * child, child_bb.Build());

  BlockBuilder top_bb("top_blk", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      BlockInstantiation * inst,
      top_bb.block()->AddBlockInstantiation("adder_inst", child));
  top_bb.InstantiationInput(inst, "a", top_bb.InputPort("x", p->GetBitsType(32)));
  top_bb.InstantiationInput(inst, "b", top_bb.InputPort("y", p->GetBitsType(32)));
  top_bb.OutputPort("out", top_bb.InstantiationOutput(inst, "sum"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * top, top_bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(BlockElaboration elab,
                           BlockElaboration::Elaborate(top));

  UnoptLlvmIrObserver observer;
  JitEvaluatorOptions jit_opts;
  jit_opts.set_include_observer_callbacks(true).set_jit_observer(&observer);
  XLS_ASSERT_OK_AND_ASSIGN(JitObjectCode object_code,
                           BlockJit::CreateObjectCode(elab, jit_opts));
  ASSERT_NE(object_code.package, nullptr);
  ASSERT_EQ(object_code.entrypoints.size(), 1);

  const Node* inlined_add = nullptr;
  for (const Node* node : object_code.entrypoints.front().function->nodes()) {
    if (node->op() == Op::kAdd) {
      inlined_add = node;
      break;
    }
  }
  ASSERT_NE(inlined_add, nullptr);
  EXPECT_THAT(
      observer.ir(),
      HasSubstr("getelementptr inbounds i8, ptr %instance_context, i32 32"));
  EXPECT_THAT(observer.ir(),
              HasSubstr(absl::StrFormat("ptr %%instance_context, i64 %d, ptr ",
                                        inlined_add->id())));
}

TEST_F(AotCompilerTest, EmitsWasm32ProcObserverCallbacksWithNodeId) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "wasm32");

  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p->CreateStreamingChannel("in_ch", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p->CreateStreamingChannel("out_ch", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));

  ProcBuilder pb("accum_obs", p.get());
  BStateElement acc = pb.StateElement("acc", Value(UBits(0, 32)));
  BValue tok = pb.Literal(Value::Token());
  BValue recv = pb.Receive(in_ch, tok);
  BValue recv_tok = pb.TupleIndex(recv, 0);
  BValue x = pb.TupleIndex(recv, 1);
  BValue sum = pb.Add(pb.StateRead(acc), x);
  pb.Send(out_ch, recv_tok, sum);
  pb.Next(acc, sum);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  UnoptLlvmIrObserver observer;
  JitEvaluatorOptions jit_opts;
  jit_opts.set_include_observer_callbacks(true).set_jit_observer(&observer);
  XLS_ASSERT_OK_AND_ASSIGN(JitObjectCode object_code,
                           CreateProcAotObjectCode(p.get(), jit_opts));
  ASSERT_GE(object_code.object_code.size(), kWasmMagicAndVersion.size());
  EXPECT_THAT(
      absl::MakeConstSpan(object_code.object_code)
          .first(kWasmMagicAndVersion.size()),
      ElementsAre(0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00));
  EXPECT_EQ(object_code.data_layout.getPointerSize(), 4);
  EXPECT_THAT(
      observer.ir(),
      HasSubstr("getelementptr inbounds i8, ptr %instance_context, i32 32"));
  EXPECT_THAT(observer.ir(),
              HasSubstr(absl::StrFormat("ptr %%instance_context, i64 %d, ptr ",
                                        sum.node()->id())));
}

TEST_F(AotCompilerTest, RejectsUnsupportedAotTarget) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "sparc64");

  EXPECT_THAT(AotCompiler::Create(JitEvaluatorOptions()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Unsupported value for aot_target")));
}

}  // namespace
}  // namespace xls
