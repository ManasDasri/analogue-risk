import { candidates, forecastAt, transitionPrefix } from './engine.js';
import { load } from './data.js';
import { icon } from '../icons.js';

const app = document.getElementById('app');
const [meta, buf] = await Promise.all([
  fetch('demo/sp500.json').then((r) => r.json()),
  fetch('demo/sp500.bin').then((r) => r.arrayBuffer()),
]);
const d = load(meta, buf);
d.pre = transitionPrefix(d.state);
const PAPER = { ...meta.params };
const KERNEL = { bandwidth: 0.6, kernelBlock: meta.h }; // vol.RECOMMENDED
let p = { ...PAPER };
const n = d.n, tMin = PAPER.warmup;

// ---------- helpers
const vol = (logvar) => 100 * Math.sqrt(252 * Math.exp(logvar)); // annualised %, 252 trading days
const fmtVol = (v) => (Number.isFinite(v) ? `${v.toFixed(v < 10 ? 1 : 0)}%` : '–');
const day = (t) => new Date(d.date[t] * 864e5);
const iso = (t) => day(t).toISOString().slice(0, 10);
const nice = (t) => day(t).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const indexOf = (isoDate) => {
  const target = Date.parse(isoDate) / 864e5;
  let lo = 0, hi = n - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (d.date[mid] < target) lo = mid + 1; else hi = mid; }
  return Math.min(Math.max(lo, tMin), n - 1);
};
const paper = (name, t) => d[`f_${name}`][t]; // the paper's out-of-sample log-variance forecasts
const dist = (t, j) => { let s = 0; for (let q = 0; q < d.m; q++) { const x = d.emb[t * d.m + q] - d.emb[j * d.m + q]; s += x * x; } return s; };
const shape = (t) => Array.from({ length: d.m }, (_, q) => d.emb[t * d.m + q]);

document.getElementById('span').textContent = `${meta.first.slice(0, 4)}–${meta.last.slice(0, 4)}`;

// ---------- presets
const PRESETS = [
  ['1987-10-19', 'Black Monday, 1987'],
  ['2008-10-10', 'October 2008'],
  ['2020-03-16', 'March 2020'],
  ['2001-09-17', 'Reopening after 9/11'],
  ['1962-05-28', 'The 1962 crash'],
  ['2017-11-15', 'A very calm 2017'],
  [meta.last, 'Latest day in the data'],
];
document.getElementById('presets').innerHTML = PRESETS.map(([date, label]) => `<button type="button" data-d="${date}">${label}</button>`).join('');
document.getElementById('presets').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (b) { select(indexOf(b.dataset.d)); document.getElementById('pick').scrollIntoView({ behavior: 'smooth' }); }
});

// ---------- layout
app.innerHTML = `
  <svg class="chart timeline" id="timeline" viewBox="0 0 620 230" tabindex="0" role="slider" aria-label="Selected day"></svg>
  <div class="pickbar">
    <button class="step" id="prev" aria-label="Previous day">${icon('left')}</button>
    <input type="date" id="date" min="${iso(tMin)}" max="${meta.last}" aria-label="Day">
    <button class="step" id="next" aria-label="Next day">${icon('right')}</button>
    <span id="dayname"></span>
  </div>
  <div class="stats" id="stats"></div>
  <h2 id="analogues">Its analogues</h2>
  <p id="shapeNote"></p>
  <svg class="chart" id="shape" viewBox="0 0 620 300"></svg>
  <div class="legend" id="shapeLegend"></div>
  <div style="max-height:380px;overflow:auto;margin-top:24px"><table id="table"></table></div>
  <h2 id="settings">Change the settings</h2>
  <p>The forecast above and the analogues are recomputed in your browser as you change these.
  The paper's settings are 20 nearest neighbours per regime, spaced at least 5 days apart. The kernel
  (bandwidth 0.6) is what the study found works better (H4).</p>
  <div class="controls" id="controls">
    <span class="mode" role="group" aria-label="Mode">
      <button type="button" id="mKnn">Nearest neighbours</button><button type="button" id="mKer">Gaussian kernel</button>
    </span>
    <label class="knn">k <input id="k" type="range" min="2" max="60"><output id="kV"></output></label>
    <label class="knn">exclusion <input id="ex" type="range" min="1" max="30"><output id="exV"></output></label>
    <label class="ker">bandwidth <input id="bw" type="range" min="0.2" max="1.5" step="0.1"><output id="bwV"></output></label>
    <label><input type="checkbox" id="rg"> calm/stormy regimes</label>
    <button class="step" id="reset" type="button">${icon('reset', 16)}&nbsp;Paper's settings</button>
  </div>
  <p id="guard" style="color:#8a3a17;margin-top:14px"></p>`;
const $ = (id) => document.getElementById(id);

// ---------- timeline (drawn once; the cursor moves)
const X0 = 34, X1 = 616, Y0 = 200, Y1 = 8, LO = Math.log(3), HI = Math.log(120);
const x = (t) => X0 + ((X1 - X0) * t) / (n - 1);
const y = (v) => Y0 - ((Y0 - Y1) * (Math.log(Math.min(Math.max(v, 3), 120)) - LO)) / (HI - LO);
function drawTimeline() {
  const B = 290, line = (get) => {
    let path = '', pen = false;
    for (let b = 0; b < B; b++) {
      let s = 0, c = 0;
      for (let t = Math.floor((b * n) / B); t < Math.floor(((b + 1) * n) / B); t++) { const v = get(t); if (Number.isFinite(v)) { s += v; c++; } }
      if (!c) { pen = false; continue; }
      const xx = X0 + ((X1 - X0) * (b + 0.5)) / B;
      path += `${pen ? 'L' : 'M'}${xx.toFixed(1)} ${y(s / c).toFixed(1)}`;
      pen = true;
    }
    return path;
  };
  let svg = `<rect x="${X0}" y="${Y1}" width="${x(meta.cal) - X0}" height="${Y0 - Y1}" fill="#e6e9ee"/>`;
  svg += `<text x="${X0 + 6}" y="${Y1 + 14}">calibration</text>`;
  for (const v of [5, 10, 20, 40, 80]) svg += `<line x1="${X0}" x2="${X1}" y1="${y(v)}" y2="${y(v)}" stroke="#d5d9e0"/><text x="${X0 - 6}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`;
  for (let yr = 1930; yr <= 2020; yr += 10) svg += `<text x="${x(indexOf(`${yr}-01-01`))}" y="${Y0 + 18}" text-anchor="middle">${yr}</text>`;
  svg += `<path d="${line((t) => vol(Math.log(d.realised[t])))}" fill="none" stroke="#9aa2b3" stroke-width="1.2"/>`;
  svg += `<path d="${line((t) => vol(paper('Analogue+HAR', t)))}" fill="none" stroke="var(--blue)" stroke-width="1.6"/>`;
  svg += `<g id="cursor"><line y1="${Y1}" y2="${Y0}" stroke="var(--ink)" stroke-width="1.2"/><circle r="3.5" cy="${Y0}" fill="var(--ink)"/></g>`;
  $('timeline').innerHTML = svg;
}

// ---------- selection and rendering
let t = indexOf(new URLSearchParams(location.search).get('d') || '1987-10-19');
let frame = 0;
function select(next) {
  t = Math.min(Math.max(next, tMin), n - 1);
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(render);
}

function render() {
  history.replaceState(null, '', `?d=${iso(t)}${location.hash}`);
  $('cursor').setAttribute('transform', `translate(${x(t)},0)`);
  $('timeline').setAttribute('aria-valuetext', nice(t));
  $('date').value = iso(t);
  $('dayname').textContent = day(t).toLocaleDateString('en-GB', { weekday: 'long', timeZone: 'UTC' });

  const f = forecastAt(t, d, p);
  const known = Number.isFinite(d.y[t]);
  const oos = Number.isFinite(paper('Analogue+HAR', t));
  const cell = (cls, value, label) => `<div class="${cls}"><b>${value}</b><span>${label}</span></div>`;
  $('stats').innerHTML =
    cell('you', f ? fmtVol(vol(f.mean + d.loglong[t])) : '–', 'Analogue forecast, next 5 days (your settings)') +
    cell('', known ? fmtVol(vol(d.y[t] + d.loglong[t])) : 'not yet', 'What actually happened') +
    cell('', fmtVol(vol(d.loglong[t])), 'Long-run level at the time') +
    cell('', oos ? fmtVol(vol(paper('Analogue+HAR', t))) : '–', oos ? 'Paper: Analogue+HAR' : 'Paper: Analogue+HAR (calibration period, no forecast)') +
    cell('', oos ? fmtVol(vol(paper('HAR', t))) : '–', 'Paper: HAR benchmark') +
    cell('', f && p.regime ? `${Math.round(100 * f.piHigh)}%` : '–', p.regime ? 'Chance the next 5 days are stormy' : 'Regimes are off');

  drawShape(f, known);
  drawTable(f);
}

function picksFor(f) {
  if (f && f.groups) return f.groups.flatMap((g, s) => g.map((j) => ({ j, s })));
  const c = candidates(t, d, p) || []; // kernel mode: every past day is weighted; list the closest
  return c.sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, 10).map(([, j]) => ({ j, s: d.state[j] }));
}

function drawShape(f, known) {
  const picks = picksFor(f);
  const W = [40, 160, 280, 400, 560], top = 16, bot = 262;
  const sy = (v) => { const r = Math.exp(v / 2), c = Math.min(Math.max(Math.log2(r), -2.5), 3.5); return bot - ((bot - top) * (c + 2.5)) / 6; };
  const path = (vals) => vals.map((v, i) => `${i ? 'L' : 'M'}${W[i]} ${sy(v).toFixed(1)}`).join('');
  let svg = '';
  for (const r of [0.25, 0.5, 1, 2, 4, 8]) svg += `<line x1="30" x2="590" y1="${sy(2 * Math.log(r))}" y2="${sy(2 * Math.log(r))}" stroke="${r === 1 ? '#b8bfcc' : '#dde1e7'}"/><text x="596" y="${sy(2 * Math.log(r)) + 4}">${r}×</text>`;
  ['days −19…−15', '−14…−10', '−9…−5', '−4…today', 'next 5 days'].forEach((s, i) => (svg += `<text x="${W[i]}" y="${bot + 26}" text-anchor="middle">${s}</text>`));
  svg += `<line x1="480" x2="480" y1="${top}" y2="${bot}" stroke="#c4cad4" stroke-dasharray="3 4"/>`;
  for (const { j } of picks) svg += `<path d="${path([...shape(j), d.y[j]])}" fill="none" stroke="#8b93a7" stroke-opacity=".45" stroke-width="1.2"/>`;
  const now = shape(t);
  svg += `<path d="${path(now)}" fill="none" stroke="var(--blue)" stroke-width="2.6"/>`;
  if (f) svg += `<path d="M${W[3]} ${sy(now[3])}L${W[4]} ${sy(f.mean)}" stroke="var(--blue)" stroke-width="2.6" stroke-dasharray="6 5"/><circle cx="${W[4]}" cy="${sy(f.mean)}" r="4.5" fill="var(--paper)" stroke="var(--blue)" stroke-width="2"/>`;
  now.forEach((v, i) => (svg += `<circle cx="${W[i]}" cy="${sy(v)}" r="3.5" fill="var(--blue)"/>`));
  if (known) svg += `<circle cx="${W[4]}" cy="${sy(d.y[t])}" r="5" fill="var(--orange)"/>`;
  $('shape').innerHTML = svg;
  $('shapeLegend').innerHTML = `<span><b class="pick"></b>${nice(t)}</span><span><b style="border-color:#8b93a7;background:#8b93a7;opacity:.5"></b>${picks.length} ${f && f.groups ? 'analogues' : 'closest past days'}</span><span><b style="border-radius:50%;border-color:var(--orange);background:var(--orange)"></b>what happened</span>`;
  $('shapeNote').textContent = f
    ? `Volatility in each 5-day block, as a multiple of the long-run level at the time. Grey lines are the past days the engine matched to ${nice(t)}, with what followed each of them. The dashed blue line is the forecast they give.`
    : 'No forecast on this day at these settings: a regime group has too few analogues. Try fewer analogues per regime, or turn regimes off.';
}

function drawTable(f) {
  const rows = picksFor(f).map(({ j, s }) => ({ j, s, dd: dist(t, j) })).sort((a, b) => a.dd - b.dd);
  $('table').innerHTML = `<thead><tr><th>Past day</th><th>Regime</th><th>Distance</th><th>Next 5 days</th></tr></thead><tbody>` +
    rows.map(({ j, s, dd }) => `<tr><td class="go"><button type="button" data-t="${j}">${nice(j)}</button></td><td><span class="tag ${s ? 'storm' : ''}">${s ? 'stormy' : 'calm'}</span></td><td>${Math.sqrt(dd).toFixed(2)}</td><td>${fmtVol(vol(d.y[j] + d.loglong[j]))}</td></tr>`).join('') +
    '</tbody>';
}

// ---------- controls
function syncControls() {
  const ker = p.bandwidth > 0;
  $('mKnn').setAttribute('aria-pressed', !ker);
  $('mKer').setAttribute('aria-pressed', ker);
  document.querySelectorAll('.knn').forEach((e) => (e.hidden = ker));
  document.querySelectorAll('.ker').forEach((e) => (e.hidden = !ker));
  $('k').value = $('kV').textContent = p.k;
  $('ex').value = $('exV').textContent = p.excl;
  $('bw').value = p.bandwidth || KERNEL.bandwidth;
  $('bwV').textContent = Number($('bw').value).toFixed(1);
  $('rg').checked = p.regime;
  // the same guard as model.check_exclusion: the package rejects these settings
  const need = (p.regime ? 2 : 1) * p.k * Math.max(p.excl, 1), hist = Math.min(p.lookback, meta.min_hist);
  $('guard').textContent = !ker && need > hist / 4 ? `The package would reject these settings: ${need} days of spacing for ${p.k} analogues per group is more than a quarter of the ${hist}-day history, so the "neighbours" would be little better than a random sample of the past.` : '';
}
const set = (over) => { p = { ...p, ...over }; syncControls(); select(t); };
$('mKnn').onclick = () => set({ bandwidth: 0, kernelBlock: 0 });
$('mKer').onclick = () => set({ ...KERNEL, bandwidth: Number($('bw').value) || KERNEL.bandwidth });
$('k').oninput = (e) => set({ k: +e.target.value });
$('ex').oninput = (e) => set({ excl: +e.target.value });
$('bw').oninput = (e) => set({ bandwidth: +e.target.value });
$('rg').onchange = (e) => set({ regime: e.target.checked });
$('reset').onclick = () => { p = { ...PAPER }; syncControls(); select(t); };

$('prev').onclick = () => select(t - 1);
$('next').onclick = () => select(t + 1);
$('date').onchange = (e) => e.target.value && select(indexOf(e.target.value));
$('table').onclick = (e) => { const b = e.target.closest('button[data-t]'); if (b) select(+b.dataset.t); };
const tl = $('timeline');
const fromPointer = (e) => { const r = tl.getBoundingClientRect(); select(Math.round((((e.clientX - r.left) / r.width) * 620 - X0) / (X1 - X0) * (n - 1))); };
tl.onpointerdown = (e) => { tl.setPointerCapture(e.pointerId); fromPointer(e); };
tl.onpointermove = (e) => { if (tl.hasPointerCapture(e.pointerId)) fromPointer(e); };
tl.onkeydown = (e) => {
  const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (step) { e.preventDefault(); select(t + step * (e.shiftKey ? 21 : 1)); }
};

drawTimeline();
syncControls();
select(t);
