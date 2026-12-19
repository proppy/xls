#!/usr/bin/env node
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

// Exercises the wasm32 Block IR AOT interface of a counter proc directly from
// Node.js WebAssembly without any C/C++ wrapper or XLS runtime library.
//
// Usage:
//   node dist/test_wasm_block_counter.js <counter.block.wasm> <counter.block.wasm.textproto>

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');

function alignUp(offset, align) {
  return (offset + (align - 1)) & ~(align - 1);
}

function parseEntrypointTextproto(text) {
  const matchSingle = (field) => {
    const m = text.match(new RegExp(`^\\s*${field}:\\s*"([^"]*)"`, 'm'));
    return m ? m[1] : null;
  };
  const matchSingleInt = (field) => {
    const m = text.match(new RegExp(`^\\s*${field}:\\s*(\\d+)`, 'm'));
    return m ? Number(m[1]) : 0;
  };
  const matchAllStrings = (field) =>
    Array.from(
      text.matchAll(new RegExp(`^\\s*${field}:\\s*"([^"]*)"`, 'gm')),
      (m) => m[1]
    );
  const matchAllInts = (field) =>
    Array.from(
      text.matchAll(new RegExp(`^\\s*${field}:\\s*(\\d+)`, 'gm')),
      (m) => Number(m[1])
    );

  const functionSymbol = matchSingle('function_symbol');
  assert.ok(functionSymbol, 'Missing function_symbol in textproto');
  return {
    functionSymbol,
    inputsNames: matchAllStrings('inputs_names'),
    outputsNames: matchAllStrings('outputs_names'),
    inputBufferSizes: matchAllInts('input_buffer_sizes'),
    outputBufferSizes: matchAllInts('output_buffer_sizes'),
    tempBufferSize: matchSingleInt('temp_buffer_size'),
  };
}

class WasmBlockSim {
  constructor(instance, abi) {
    this.abi = abi;
    this.fn = instance.exports[abi.functionSymbol];
    assert.equal(
      typeof this.fn,
      'function',
      `Exported Wasm symbol ${abi.functionSymbol} not found`
    );
    this.memory = instance.exports.memory;
    assert.ok(this.memory, 'Exported Wasm memory not found');

    this.numInputPorts = abi.inputsNames.length;
    this.numOutputPorts = abi.outputsNames.length;
    this.numRegs = abi.inputBufferSizes.length - this.numInputPorts;
    assert.ok(this.numRegs >= 1, `Expected >=1 register, got ${this.numRegs}`);
    assert.ok(
      abi.outputBufferSizes.length >= this.numOutputPorts + this.numRegs,
      'output_buffer_sizes shorter than output ports + registers'
    );

    // Allocate all I/O, register, pointer-table, and temp buffers in fresh
    // zero-initialized linear memory pages so we never collide with Wasm stack.
    let cursor = this.memory.grow(2) * 65536;
    const alloc = (size, align = 16) => {
      cursor = alignUp(cursor, align);
      const ptr = cursor;
      cursor += Math.max(size, 1);
      return ptr;
    };

    this.inputBufPtrs = abi.inputBufferSizes.map((sz) => alloc(sz));
    this.outputBufPtrs = abi.outputBufferSizes.map((sz) => alloc(sz));
    this.inputsPtrTable = alloc(abi.inputBufferSizes.length * 4, 4);
    this.outputsPtrTable = alloc(abi.outputBufferSizes.length * 4, 4);
    this.tempBufPtr = alloc(Math.max(abi.tempBufferSize, 16));

    const view = new DataView(this.memory.buffer);
    this.inputBufPtrs.forEach((ptr, i) => {
      view.setUint32(this.inputsPtrTable + i * 4, ptr, true);
    });
    this.outputBufPtrs.forEach((ptr, i) => {
      view.setUint32(this.outputsPtrTable + i * 4, ptr, true);
    });

    this.inputPortIndex = new Map(
      abi.inputsNames.map((name, idx) => [name, idx])
    );
    this.outputPortIndex = new Map(
      abi.outputsNames.map((name, idx) => [name, idx])
    );
  }

  writeScalar(ptr, size, value) {
    const view = new DataView(this.memory.buffer);
    if (size === 1) {
      view.setUint8(ptr, value);
    } else if (size === 2) {
      view.setUint16(ptr, value, true);
    } else if (size === 4) {
      view.setUint32(ptr, value, true);
    } else if (size === 8) {
      view.setBigUint64(ptr, BigInt(value), true);
    } else {
      throw new Error(`Unsupported scalar buffer size: ${size}`);
    }
  }

  readScalar(ptr, size) {
    const view = new DataView(this.memory.buffer);
    if (size === 1) return view.getUint8(ptr);
    if (size === 2) return view.getUint16(ptr, true);
    if (size === 4) return view.getUint32(ptr, true);
    if (size === 8) return view.getBigUint64(ptr, true);
    throw new Error(`Unsupported scalar buffer size: ${size}`);
  }

  tick(portValues) {
    for (const [name, value] of Object.entries(portValues)) {
      const idx = this.inputPortIndex.get(name);
      assert.notEqual(
        idx,
        undefined,
        `Unknown input port '${name}' (available: ${this.abi.inputsNames.join(', ')})`
      );
      this.writeScalar(
        this.inputBufPtrs[idx],
        this.abi.inputBufferSizes[idx],
        value
      );
    }

    // Pure cycle step: no instance_context vtable or continuation needed.
    const cont = this.fn(
      this.inputsPtrTable,
      this.outputsPtrTable,
      this.tempBufPtr,
      0,
      0,
      0,
      0n
    );
    assert.equal(cont, 0n, `Unexpected continuation_point: ${cont}`);

    const outputs = {};
    for (const [name, idx] of this.outputPortIndex.entries()) {
      outputs[name] = this.readScalar(
        this.outputBufPtrs[idx],
        this.abi.outputBufferSizes[idx]
      );
    }

    // Commit next register values into register read buffers for the next cycle.
    const mem = new Uint8Array(this.memory.buffer);
    for (let r = 0; r < this.numRegs; ++r) {
      const srcIdx = this.numOutputPorts + r;
      const dstIdx = this.numInputPorts + r;
      const size = this.abi.inputBufferSizes[dstIdx];
      assert.equal(size, this.abi.outputBufferSizes[srcIdx]);
      const srcPtr = this.outputBufPtrs[srcIdx];
      const dstPtr = this.inputBufPtrs[dstIdx];
      mem.copyWithin(dstPtr, srcPtr, srcPtr + size);
    }

    return outputs;
  }
}

async function main() {
  const [, , wasmPath, textprotoPath] = process.argv;
  if (!wasmPath || !textprotoPath) {
    console.error(
      'Usage: node dist/test_wasm_block_counter.js <block.wasm> <block.textproto>'
    );
    process.exit(2);
  }

  const abi = parseEntrypointTextproto(fs.readFileSync(textprotoPath, 'utf8'));
  const wasmBytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const sim = new WasmBlockSim(instance, abi);

  const rstPort = abi.inputsNames.find((n) => n === 'rst');
  const rdyPort = abi.inputsNames.find((n) => n.endsWith('out_ch_rdy'));
  const dataPort = abi.outputsNames.find((n) => n.endsWith('out_ch'));
  const vldPort = abi.outputsNames.find((n) => n.endsWith('out_ch_vld'));
  assert.ok(rstPort && rdyPort && dataPort && vldPort, JSON.stringify(abi));

  console.log(
    `Block ${abi.functionSymbol}: inputs=[${abi.inputsNames}] outputs=[${abi.outputsNames}] regs=${sim.numRegs}`
  );

  // Reset counter to 0.
  sim.tick({ [rstPort]: 1, [rdyPort]: 0 });

  // Count 0, 1 with ready asserted.
  let out = sim.tick({ [rstPort]: 0, [rdyPort]: 1 });
  assert.equal(out[vldPort], 1);
  assert.equal(out[dataPort], 0);

  out = sim.tick({ [rstPort]: 0, [rdyPort]: 1 });
  assert.equal(out[vldPort], 1);
  assert.equal(out[dataPort], 1);

  // Deassert ready (backpressure): output must hold at 2 across stalled cycles.
  out = sim.tick({ [rstPort]: 0, [rdyPort]: 0 });
  assert.equal(out[vldPort], 1);
  assert.equal(out[dataPort], 2);

  out = sim.tick({ [rstPort]: 0, [rdyPort]: 0 });
  assert.equal(out[vldPort], 1);
  assert.equal(out[dataPort], 2);

  // Reassert ready: consumes 2, then advances to 3.
  out = sim.tick({ [rstPort]: 0, [rdyPort]: 1 });
  assert.equal(out[vldPort], 1);
  assert.equal(out[dataPort], 2);

  out = sim.tick({ [rstPort]: 0, [rdyPort]: 1 });
  assert.equal(out[vldPort], 1);
  assert.equal(out[dataPort], 3);

  // Assert reset again and verify counter returns to 0.
  sim.tick({ [rstPort]: 1, [rdyPort]: 0 });
  out = sim.tick({ [rstPort]: 0, [rdyPort]: 1 });
  assert.equal(out[vldPort], 1);
  assert.equal(out[dataPort], 0);

  console.log('wasm32 Block IR counter proc test PASSED');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
