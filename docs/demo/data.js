// Read sp500.bin into typed arrays using the column layout in sp500.json (written by build.py).
const TYPES = { int32: Int32Array, uint8: Uint8Array, float64: Float64Array, float32: Float32Array };

export function load(meta, buffer) {
  const col = {};
  for (const c of meta.columns) col[c.name] = new TYPES[c.type](buffer, c.offset, c.length);
  return { ...col, meta, n: meta.n, m: meta.m };
}
