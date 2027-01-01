import test from "node:test";
import assert from "node:assert/strict";
import {Qwen3Tokenizer,toByteAlphabet} from "../runtime/tokenization/qwen3-tokenizer.mjs";
test("GPT-2 byte alphabet preserves arbitrary UTF-8 text",()=>{
  const vocab=[...new Set([...toByteAlphabet("hello, world! 123"),...toByteAlphabet("مرحبا"),...toByteAlphabet("🙂")])];
  const tokenizer=new Qwen3Tokenizer({tokens:vocab});
  for(const text of ["hello, world! 123","مرحبا","🙂"])assert.equal(tokenizer.decode(tokenizer.encode(text)),text);
});
test("BPE applies the lowest-ranked available pair first",()=>{
  const pieces=[...new Set([...toByteAlphabet("abc")])];
  const tokens=[...pieces,"ab","abc"];
  const tokenizer=new Qwen3Tokenizer({tokens,merges:["a b","ab c"]});
  assert.deepEqual(tokenizer.encode("abc"),[tokens.indexOf("abc")]);
});
test("special tokens are preserved and can be skipped on decode",()=>{
  const chars=[...toByteAlphabet("hi")],tokens=[...new Set(chars),"<|im_end|>"];
  const tokenizer=new Qwen3Tokenizer({tokens,specialTokens:{"<|im_end|>":tokens.length-1}});
  const ids=tokenizer.encode("hi<|im_end|>");
  assert.equal(tokenizer.decode(ids),"hi<|im_end|>");
  assert.equal(tokenizer.decode(ids,{skipSpecialTokens:true}),"hi");
});
