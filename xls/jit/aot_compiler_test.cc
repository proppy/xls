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

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "llvm/include/llvm/IR/DataLayout.h"
#include "xls/common/status/matchers.h"
#include "xls/interpreter/evaluator_options.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/jit/function_base_jit.h"
#include "xls/jit/function_jit.h"
#include "xls/jit/jit_evaluator_options.h"

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

constexpr std::array<uint8_t, 8> kWasmMagicAndVersion = {
    0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00,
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

TEST_F(AotCompilerTest, RejectsUnsupportedAotTarget) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "sparc64");

  EXPECT_THAT(AotCompiler::Create(JitEvaluatorOptions()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Unsupported value for aot_target")));
}

}  // namespace
}  // namespace xls
