import assert from "node:assert/strict";
import { f16 } from "../workers/lfm-a/half.mjs";

const cases = [
  [0x0000, 0],
  [0x8000, -0],
  [0x0001, 2 ** -24],
  [0x3c00, 1],
  [0xc000, -2],
  [0x7bff, 65504],
  [0x7c00, Infinity],
  [0xfc00, -Infinity]
];
for (const [bits, expected] of cases) assert.equal(f16(bits), expected, `half 0x${bits.toString(16)}`);
assert.ok(Number.isNaN(f16(0x7e00)), "half NaN must decode to NaN");
console.log("Float16 decoder tests passed:", cases.length + 1);
