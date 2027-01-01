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

test("user-defined added tokens are encoded atomically and decoded literally",()=>{
  const chars=[...toByteAlphabet("hello")],tokens=[...new Set(chars),"<tool_call>"];
  const id=tokens.length-1,tokenizer=new Qwen3Tokenizer({tokens,addedTokens:{"<tool_call>":id}});
  const ids=tokenizer.encode("hello<tool_call>");
  assert.equal(ids.at(-1),id);
  assert.equal(tokenizer.decode(ids),"hello<tool_call>");
});
test("GGUF token types distinguish control tokens from user-defined tokens",()=>{
  const tokens=[...new Set(toByteAlphabet("x")),"<|im_end|>","<tool_call>"];
  const metadata={"tokenizer.ggml.tokens":tokens,"tokenizer.ggml.merges":[],"tokenizer.ggml.token_type":[...new Array(tokens.length-2).fill(1),3,4]};
  const tokenizer=Qwen3Tokenizer.fromGGUFMetadata(metadata);
  assert.equal(tokenizer.decode(tokenizer.encode("x<tool_call><|im_end|>")),"x<tool_call><|im_end|>");
  assert.equal(tokenizer.decode(tokenizer.encode("x<|im_end|>"),{skipSpecialTokens:true}),"x");
});

test("incremental decoder preserves UTF-8 across token boundaries",()=>{
  const chars=[...toByteAlphabet("🙂")],tokens=chars;
  const tokenizer=new Qwen3Tokenizer({tokens});
  const ids=tokenizer.encode("🙂"),decoder=tokenizer.createDecoder();
  let streamed="";for(const id of ids)streamed+=decoder.push(id);streamed+=decoder.finish();
  assert.equal(streamed,"🙂");
  assert.equal(tokenizer.decode(ids),"🙂");
});
test("incremental decoder flushes bytes before control tokens",()=>{
  const chars=[...toByteAlphabet("ok")],tokens=[...chars,"<|im_end|>"];
  const tokenizer=new Qwen3Tokenizer({tokens,specialTokens:{"<|im_end|>":tokens.length-1}});
  const ids=tokenizer.encode("ok<|im_end|>"),decoder=tokenizer.createDecoder();
  let streamed="";for(const id of ids)streamed+=decoder.push(id);streamed+=decoder.finish();
  assert.equal(streamed,"ok<|im_end|>");
});
