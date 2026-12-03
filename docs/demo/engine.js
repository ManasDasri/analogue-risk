// A line-by-line port of the per-bar forecast in src/analog.rs (kNN and Gaussian-kernel modes),
// so the demo can re-run the engine in the browser at any settings. build.py checks it against the
// Rust engine on sampled bars for several settings; keep the two in step.

/** Cumulative regime-transition counts: pre[4u + 2*prev + cur] over transitions ending at 1..=u. */
export function transitionPrefix(state) {
  const n = state.length, pre = new Uint32Array(n * 4), acc = [0, 0, 0, 0];
  for (let u = 1; u < n; u++) {
    acc[2 * state[u - 1] + state[u]]++;
    for (let i = 0; i < 4; i++) pre[4 * u + i] = acc[i];
  }
  return pre;
}

/** Average over the next h steps of P(high-volatility regime), from a 2-state Markov chain. */
export function markovPiHigh(state, pre, t, lookback, h) {
  const lo = Math.max(t - lookback, 1) - 1;
  const c = [0, 1, 2, 3].map((i) => pre[4 * t + i] - pre[4 * lo + i]);
  const a = c[0] + c[1] > 0 ? c[1] / (c[0] + c[1]) : 0;
  const b = c[2] + c[3] > 0 ? c[2] / (c[2] + c[3]) : 0;
  const s0 = state[t];
  if (a + b === 0) return s0;
  const q = a / (a + b), lam = 1 - a - b;
  let sum = 0;
  for (let k = 1; k <= h; k++) sum += q + (s0 - q) * lam ** k;
  return sum / h;
}

/** Past anchors usable at bar t, as [squared distance, index], in time order; null if none. */
export function candidates(t, d, p) {
  const { emb, m, y } = d;
  if (t < p.warmup || t < p.delay) return null;
  for (let q = 0; q < m; q++) if (!Number.isFinite(emb[t * m + q])) return null;
  const hi = t - p.delay; // newest anchor whose outcome is fully observed at t
  const lo = Math.max(t - p.lookback, 0, p.w);
  if (hi < lo) return null;
  const out = [];
  outer: for (let j = lo; j <= hi; j++) {
    if (!Number.isFinite(y[j])) continue;
    let dist = 0;
    for (let q = 0; q < m; q++) {
      const e = emb[j * m + q];
      if (!Number.isFinite(e)) continue outer;
      const diff = emb[t * m + q] - e;
      dist += diff * diff;
    }
    out.push([dist, j]);
  }
  return out;
}

function mixWeights(t, d, p, enough) {
  const pi = p.regime ? markovPiHigh(d.state, d.pre, t, p.lookback, p.h) : 0;
  const w = p.regime ? [1 - pi, pi] : [1, 0];
  for (let s = 0; s < 2; s++) if (!enough(s)) w[s] = 0;
  const sum = w[0] + w[1];
  return sum > 0 ? { w: [w[0] / sum, w[1] / sum], pi } : null;
}

/**
 * Forecast of the target at bar t.
 * d: { emb (Float64Array n*m), m, y (Float64Array n), state (Uint8Array), pre (transitionPrefix) }
 * p: { w, delay, h, lookback, k, kMin, excl, regime, warmup, bandwidth, kernelBlock }
 * Returns null where the engine gives NaN, else { mean, se, n, piHigh, groups?, weights? }.
 */
export function forecastAt(t, d, p) {
  const cand = candidates(t, d, p);
  if (!cand) return null;
  return p.bandwidth > 0 ? kernel(t, cand, d, p) : knn(t, cand, d, p);
}

function knn(t, cand, d, p) {
  cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const groups = [[], []], taken = [], nGroups = p.regime ? 2 : 1;
  for (const [, j] of cand) {
    const s = p.regime ? d.state[j] : 0;
    if (groups[s].length >= p.k || taken.some((a) => Math.abs(a - j) < p.excl)) continue;
    taken.push(j);
    groups[s].push(j);
    if (groups.slice(0, nGroups).every((g) => g.length >= p.k)) break;
  }
  const mix = mixWeights(t, d, p, (s) => groups[s].length >= Math.max(p.kMin, 2));
  if (!mix) return null;
  let mean = 0, v = 0;
  for (let s = 0; s < 2; s++) {
    const w = mix.w[s];
    if (w === 0) continue;
    const g = groups[s], k = g.length;
    let sum = 0;
    for (const j of g) sum += d.y[j];
    const mu = sum / k;
    let ss = 0;
    for (const j of g) ss += (d.y[j] - mu) ** 2;
    mean += w * mu;
    v += (w * w * ss) / (k - 1) / k;
  }
  return { mean, se: Math.sqrt(v), n: groups[0].length + groups[1].length, piHigh: mix.pi, groups, weights: mix.w };
}

function kernel(t, cand, d, p) {
  const inv = 1 / (2 * p.bandwidth * p.bandwidth);
  let dmin = Infinity;
  for (const [dist] of cand) dmin = Math.min(dmin, dist);
  const sw = [0, 0], sw2 = [0, 0], sy = [0, 0], syy = [0, 0], block = [-1, -1], bsum = [0, 0];
  for (const [dist, j] of cand) {
    const z = (dist - dmin) * inv;
    if (z > 30) continue;
    const s = p.regime ? d.state[j] : 0, w = Math.exp(-z), v = d.y[j];
    sw[s] += w;
    if (p.kernelBlock > 0) {
      const b = Math.floor(j / p.kernelBlock);
      if (b !== block[s]) {
        sw2[s] += bsum[s] * bsum[s];
        bsum[s] = 0;
        block[s] = b;
      }
      bsum[s] += w;
    } else sw2[s] += w * w;
    sy[s] += w * v;
    syy[s] += w * v * v;
  }
  for (let s = 0; s < 2; s++) sw2[s] += bsum[s] * bsum[s];
  const neff = [0, 1].map((s) => (sw[s] * sw[s]) / Math.max(sw2[s], 1e-300));
  const mix = mixWeights(t, d, p, (s) => neff[s] >= Math.max(p.kMin, 2));
  if (!mix) return null;
  let mean = 0, v = 0;
  for (let s = 0; s < 2; s++) {
    const w = mix.w[s];
    if (w === 0) continue;
    const mu = sy[s] / sw[s];
    mean += w * mu;
    v += (w * w * Math.max(syy[s] / sw[s] - mu * mu, 0)) / neff[s];
  }
  return { mean, se: Math.sqrt(v), n: neff[0] + neff[1], piHigh: mix.pi };
}
