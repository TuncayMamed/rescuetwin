// node tests/gbm_parity.test.js — JS tree walker vs Python golden outputs.
import assert from "node:assert/strict";
// golden.json: input rows (raw ints, null=NaN), raw margins, calibrated probs.
import { readFileSync } from "node:fs";
import { GbmMulticlass } from "../src/ml/gbm.js";
import { applyCalibration } from "../src/ml/calib.js";
import { remaining, waitRange } from "../src/ml/waitmath.js";

const M = new URL("../models/", import.meta.url);
const gbm = JSON.parse(readFileSync(new URL("gbm.json", M)));
const calib = JSON.parse(readFileSync(new URL("calib.json", M)));
const golden = JSON.parse(readFileSync(new URL("golden.json", M)));

const model = new GbmMulticlass(gbm);
let maxErr = 0, maxCalErr = 0;
golden.input.forEach((row, i) => {
  const raw = {};
  for (const [k, v] of Object.entries(row)) raw[k] = v === null ? NaN : v;
  const got = model.raw(raw);
  got.forEach((g, k) => (maxErr = Math.max(maxErr, Math.abs(g - golden.raw[i][k]))));
  const pc = applyCalibration(got, calib);
  pc.forEach((g, k) => (maxCalErr = Math.max(maxCalErr, Math.abs(g - golden.calibrated[i][k]))));
});
console.log(`gbm parity: raw maxErr=${maxErr.toExponential(3)} calib maxErr=${maxCalErr.toExponential(3)} n=${golden.input.length}`);
if (maxErr > 1e-6 || maxCalErr > 1e-4) process.exit(1);

const p = [0, 0, 1, 0, 0];
assert(Math.abs(remaining(p, 0) - 19.5) < 0.1, "remaining single-bucket");
const r = waitRange([0.1, 0.3, 0.3, 0.2, 0.1], 0);
assert(r.p10 <= r.p50 && r.p50 <= r.p90, "quantile order");
console.log("waitmath OK");
