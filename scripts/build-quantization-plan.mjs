#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import { calibrateQuantizationCandidates, validateCalibrationReport } from "../runtime/quantization/calibration.mjs";
import { buildCheckpointQuantizationPlan } from "../runtime/quantization/checkpoint-plan.mjs";

function usage() {
  console.error("Usage: node scripts/build-quantization-plan.mjs <tensor-inventory.json> <paired-logits.jsonl> <budget-bytes> <output.json>");
  console.error("Inventory JSON: {\"tensors\":[{\"name\":\"...\",\"shape\":[...],\"typeName\":\"Q4_K\",\"byteLength\":...}]}");
  console.error("Each JSONL row: {\"tensorName\":\"...\",\"dtype\":\"Q4_K\",\"referenceLogits\":[...],\"candidateLogits\":[...]}");
  process.exitCode = 2;
}
const [, , inventoryPath, samplesPath, budgetArg, outputPath] = process.argv;
if (!inventoryPath || !samplesPath || !budgetArg || !outputPath) usage();
else {
  const budgetBytes = Number(budgetArg);
  if (!Number.isSafeInteger(budgetBytes) || budgetBytes <= 0) throw new RangeError("budget-bytes must be a positive integer");
  const inventory = JSON.parse(await readFile(inventoryPath, "utf8"));
  if (!Array.isArray(inventory.tensors)) throw new TypeError("inventory JSON must contain a tensors array");
  const lines = (await readFile(samplesPath, "utf8")).split(/\\r?\\n/).filter(line => line.trim());
  const samples = lines.map((line, index) => {
    try { return JSON.parse(line); }
    catch { throw new SyntaxError("invalid JSONL at line " + (index + 1)); }
  });
  const calibrationReport = calibrateQuantizationCandidates(samples);
  validateCalibrationReport(calibrationReport, { minTokens: 1 });
  const plan = buildCheckpointQuantizationPlan({
    tensors: inventory.tensors,
    calibrationReport,
    budgetBytes,
    minCalibrationTokens: 1
  });
  const output = { calibrationReport, plan };
  await writeFile(outputPath, JSON.stringify(output, null, 2) + "\\n");
  console.log(JSON.stringify({
    output: outputPath,
    calibratedTensorDtypes: calibrationReport.records.length,
    tokensMeasured: calibrationReport.records.reduce((n, r) => n + r.tokenCount, 0),
    selectedTensors: plan.selections.length,
    totalBytes: plan.totalBytes,
    budgetBytes: plan.budgetBytes,
    conversionStatus: plan.conversionStatus
  }, null, 2));
}
