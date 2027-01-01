import test from "node:test";
import assert from "node:assert/strict";
import {decodeQ6KBlock} from "../runtime/distributed/qwen3-executor.mjs";
test("Q6_K block decodes the GGML four-lane layout",()=>{const b=new Uint8Array(210);const v=new DataView(b.buffer);v.setUint16(208,0x3c00,true);b.fill(1,192,208);for(let i=0;i<128;i++)b[i]=0x11;const out=decodeQ6KBlock(b);assert.equal(out.length,256);assert.equal(out[0],-31);assert.equal(out[32],-31);assert.equal(out[64],-31);assert.equal(out[96],-31);});
