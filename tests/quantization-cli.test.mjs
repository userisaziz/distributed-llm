import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { spawnSync } from "node:child_process";

test("quantization CLI writes measured report and allocation plan", async () => {
  const dir = await mkdtemp(join(tmpdir(), "quant-plan-"));
  try {
    const inventoryPath = join(dir, "inventory.json");
    const samplesPath = join(dir, "samples.jsonl");
    const outputPath = join(dir, "plan.json");
    await writeFile(inventoryPath, JSON.stringify({tensors:[{name:"a",shape:[256],typeName:"Q4_K",byteLength:144}]}));
    const rows = [
      {tensorName:"a",dtype:"Q4_K",referenceLogits:[1,2,3],candidateLogits:[1,2.1,2.9]},
      {tensorName:"a",dtype:"Q6_K",referenceLogits:[1,2,3],candidateLogits:[1,2,3]}
    ];
    await writeFile(samplesPath, rows.map(x=>JSON.stringify(x)).join("\n")+"\n");
    const script = resolve("scripts/build-quantization-plan.mjs");
    const run = spawnSync(process.execPath,[script,inventoryPath,samplesPath,"144",outputPath],{encoding:"utf8"});
    assert.equal(run.status,0,run.stderr);
    const result = JSON.parse(await readFile(outputPath,"utf8"));
    assert.equal(result.calibrationReport.records.length,2);
    assert.equal(result.plan.selections[0].dtype,"Q4_K");
    assert.equal(result.plan.totalBytes,144);
  } finally {
    await rm(dir,{recursive:true,force:true});
  }
});
