// node parity.mjs <cases.json>: the JavaScript engine must match the Rust engine (written by build.py).
import { readFileSync } from 'node:fs';
import { forecastAt, transitionPrefix } from './engine.js';
import { load } from './data.js';

const here = new URL('.', import.meta.url);
const bin = readFileSync(new URL('sp500.bin', here));
const d = load(JSON.parse(readFileSync(new URL('sp500.json', here))), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
d.pre = transitionPrefix(d.state);
const close = (rust, js) => Math.abs(rust - js) <= 1e-9 * (1 + Math.abs(rust));

let checked = 0;
for (const { params, rows, neighbours = [] } of JSON.parse(readFileSync(process.argv[2]))) {
  for (const [t, mean, se, n, pi] of rows) {
    const f = forecastAt(t, d, params);
    const ok = f === null ? mean === null : mean !== null && close(mean, f.mean) && close(se, f.se) && close(n, f.n) && close(pi, f.piHigh);
    if (!ok) throw new Error(`bar ${t} ${JSON.stringify(params)}: rust ${[mean, se, n, pi]} js ${f && [f.mean, f.se, f.n, f.piHigh]}`);
    checked++;
  }
  for (const [t, idx] of neighbours) {
    const f = forecastAt(t, d, params);
    const js = f ? [...f.groups[0], ...f.groups[1]] : [];
    if (js.join() !== idx.join()) throw new Error(`bar ${t}: analogues differ: rust ${idx} js ${js}`);
  }
}
console.log(`engine.js matches the Rust engine on ${checked} bar forecasts and their analogue sets`);
