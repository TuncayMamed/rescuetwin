// Calibration: temperature scaling then per-class isotonic (piecewise-linear tables).
import { softmax } from "./gbm.js";

export function applyCalibration(rawScores, calib) {
  const scaled = rawScores.map((z) => z / calib.T);
  const probs = softmax(scaled);
  if (!calib.iso) return probs;
  const out = probs.map((p, k) => isotonicInterp(p, calib.iso[k]));
  const sum = out.reduce((a, b) => a + b, 0);
  return out.map((x) => x / (sum || 1));
}

function isotonicInterp(x, table) {
  const { x: xs, y: ys } = table;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid; else hi = mid;
  }
  const t = (x - xs[lo]) / (xs[hi] - xs[lo] || 1);
  return ys[lo] + t * (ys[hi] - ys[lo]);
}
