import test from "node:test";
import assert from "node:assert/strict";
import { allocateQuantizationBudget, estimateGGUFTensorBytes, planGenericLayerShards } from "../runtime/quantization/allocator.mjs";

test("allocator minimizes measured KL within an exact byte budget", () => {
  const plan = allocateQuantizationBudget({
    budgetBytes: 180,
    items: [
      { name: "attention.q", sensitivity: 2, options: [
        { dtype: "Q4_K", bytes: 60, klDivergence: 0.08 },
        { dtype: "Q6_K", bytes: 100, klDivergence: 0.01 }
      ]},
      { name: "mlp.up", options: [
        { dtype: "Q4_K", bytes: 60, klDivergence: 0.09 },
        { dtype: "Q6_K", bytes: 100, klDivergence: 0.02 }
      ]}
    ]
  });
  assert.equal(plan.totalBytes, 160);
  assert.deepEqual(plan.selections.map(x => x.dtype), ["Q6_K", "Q4_K"]);
  assert.ok(plan.totalBytes <= plan.budgetBytes);
});

test("allocator rejects fabricated/missing calibration values and infeasible budgets", () => {
  assert.throws(() => allocateQuantizationBudget({ budgetBytes: 10, items: [
    { name: "x", options: [{ dtype: "Q4_K", bytes: 12, klDivergence: 0 }] }
  ]}), /no option/);
  assert.throws(() => allocateQuantizationBudget({ budgetBytes: 100, items: [
    { name: "x", options: [{ dtype: "Q4_K", bytes: 10, klDivergence: NaN }] }
  ]}), /KL divergence/);
});

test("GGUF byte accounting uses block-accurate layouts", () => {
  assert.equal(estimateGGUFTensorBytes([256, 2], "Q4_K"), 288);
  assert.equal(estimateGGUFTensorBytes([256, 2], "Q6_K"), 420);
  assert.equal(estimateGGUFTensorBytes([128, 2], "F16"), 512);
  assert.throws(() => estimateGGUFTensorBytes([255], "Q4_K"), /not divisible/);
});

test("generic shard packing respects memory reserve and contiguous coverage", () => {
  const plan = planGenericLayerShards({
    layers: [{weightBytes: 40}, {weightBytes: 40}, {weightBytes: 30}, {weightBytes: 40}],
    maxWeightBytes: 100, memoryLimitBytes: 160, runtimeReserveBytes: 60, maxLayersPerShard: 3
  });
  assert.equal(plan.budgetBytes, 100);
  assert.deepEqual(plan.shards.map(s => [s.firstLayer, s.lastLayerExclusive, s.weightBytes]), [[0,2,80],[2,4,70]]);
  assert.throws(() => planGenericLayerShards({
    layers: [{weightBytes: 101}], maxWeightBytes: 100, memoryLimitBytes: 200, runtimeReserveBytes: 50
  }), /exceeds shard budget/);
});
