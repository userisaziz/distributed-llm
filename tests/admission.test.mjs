import test from "node:test";
import assert from "node:assert/strict";
import { tryAcquireLease, releaseLease, pruneLeases } from "../runtime/admission-state.mjs";
test("global admission lease enforces active generation ceiling",()=>{
  let state={};let a=tryAcquireLease(state,{leaseId:"a",now:1000,ttlMs:5000,maxActive:1});state=a.active;assert.equal(a.ok,true);
  const b=tryAcquireLease(state,{leaseId:"b",now:1001,ttlMs:5000,maxActive:1});assert.equal(b.ok,false);assert.equal(Object.keys(b.active).length,1);
  state=releaseLease(state,"a",1002);const c=tryAcquireLease(state,{leaseId:"c",now:1003,ttlMs:5000,maxActive:1});assert.equal(c.ok,true);
});
test("expired leases are pruned and cannot block admission",()=>{
  const next=tryAcquireLease({old:1000},{leaseId:"new",now:2000,ttlMs:5000,maxActive:1});assert.equal(next.ok,true);assert.deepEqual(Object.keys(pruneLeases(next.active,2001)),["new"]);
});
