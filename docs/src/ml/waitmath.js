// Wait-days math — AdoptionSpeed bucket distribution -> remaining care days.
// Buckets: 0=same day, 1=1-7d, 2=8-30d, 3=31-90d(extended to 100), 4=not adopted after 100d.
// E[T100] treats class 4 as a point mass at the 100-day cap (no invented tail).
export const KNOTS = [0, 1, 8, 31, 100];
const MIDPOINTS = [0.5, 4.5, 19.5, 65.5];

export function sKnots(p) {
  return [1, 1 - p[0], 1 - p[0] - p[1], 1 - p[0] - p[1] - p[2], p[4]];
}

export function S(t, s) {
  if (t >= 100) return s[4];
  for (let i = 0; i < 4; i++) {
    if (t <= KNOTS[i + 1])
      return s[i] + ((s[i + 1] - s[i]) * (t - KNOTS[i])) / (KNOTS[i + 1] - KNOTS[i]);
  }
  return s[4];
}

// Expected remaining billed days within the 100-day horizon, given d days listed.
export function remaining(p, d) {
  const s = sKnots(p);
  const sd = S(d, s);
  if (d >= 100 || sd < 1e-3) return 30; // rolling 30-day block past the cap
  const ts = [d, ...KNOTS.filter((t) => t > d)];
  let area = 0;
  for (let i = 0; i < ts.length - 1; i++)
    area += ((S(ts[i], s) + S(ts[i + 1], s)) / 2) * (ts[i + 1] - ts[i]);
  return area / sd;
}

// Quantile of remaining listed time: smallest q>=0 with S(d+q)/S(d) <= 1-u.
// Returns 100-d (rendered "100+ days") when the tail mass exceeds the quantile.
export function quantileRemaining(p, d, u) {
  const s = sKnots(p);
  const sd = S(d, s);
  if (d >= 100 || sd < 1e-3) return 30 * u; // past model horizon: rolling 30-day block convention
  const target = sd * (1 - u);
  if (target <= s[4]) return 100 - d;
  let t = d;
  while (t < 100) {
    const i = KNOTS.findIndex((k) => t <= k);
    const j = Math.max(i, 0);
    const tNext = Math.min(KNOTS[j] === t ? KNOTS[j + 1] : KNOTS[j], 100);
    const sNext = S(tNext, s);
    if (sNext <= target) {
      const sT = S(t, s);
      return Math.max(0, t + ((sT - target) / (sT - sNext + 1e-12)) * (tNext - t) - d);
    }
    t = tNext;
  }
  return 100 - d;
}

// P10/P50/P90 of remaining days for display ("likely 1-9 weeks").
export function waitRange(p, d = 0) {
  return { p10: quantileRemaining(p, d, 0.1), p50: quantileRemaining(p, d, 0.5), p90: quantileRemaining(p, d, 0.9) };
}

// RM campaign target = dailyRate * remaining days, rounded up to donation unit.
export function campaignTarget(p, d, dailyRateRM, unit = 5) {
  return Math.ceil((dailyRateRM * remaining(p, d)) / unit) * unit;
}

export function expectedDaysAt0(p) {
  return MIDPOINTS.reduce((a, m, k) => a + p[k] * m, 0) + 100 * p[4];
}
