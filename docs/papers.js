// In-page viewer for the two manuscripts: PDF.js renders each page to a canvas when it scrolls near.
import { icon } from './icons.js';

const PDFJS = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build';
const RAW = 'https://raw.githubusercontent.com/ManasDasri/analogue-risk/main/paper';
const PAPERS = {
  research: { url: `${RAW}/research/main.pdf`, file: 'analogue-risk-research-paper.pdf' },
  softwarex: { url: `${RAW}/softwarex/main.pdf`, file: 'analogue-risk-software-paper.pdf' },
};

const root = document.getElementById('viewer');
const pagesEl = root.querySelector('.vpages');
const $ = (sel) => root.querySelector(sel);
$('#zout').innerHTML = icon('zoomOut');
$('#zin').innerHTML = icon('zoomIn');
$('#vdl').insertAdjacentHTML('afterbegin', icon('download'));
$('#vopen').insertAdjacentHTML('afterbegin', icon('external'));

let pdfjs, doc, blobUrl, zoom = 1, token = 0;
const cache = {};

async function open(key) {
  const my = ++token;
  for (const b of root.querySelectorAll('[role=tab]')) b.setAttribute('aria-selected', b.dataset.paper === key);
  pagesEl.innerHTML = '<p class="vmsg">Loading the PDF…</p>';
  try {
    pdfjs ??= await import(`${PDFJS}/pdf.min.mjs`).then((m) => {
      m.GlobalWorkerOptions.workerSrc = `${PDFJS}/pdf.worker.min.mjs`;
      return m;
    });
    cache[key] ??= await fetch(PAPERS[key].url).then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.arrayBuffer();
    });
    if (my !== token) return;
    doc?.destroy();
    doc = await pdfjs.getDocument({ data: cache[key].slice(0) }).promise; // PDF.js takes ownership of the buffer
    if (my !== token) return;
    if (blobUrl) URL.revokeObjectURL(blobUrl);
    blobUrl = URL.createObjectURL(new Blob([cache[key]], { type: 'application/pdf' }));
    Object.assign($('#vdl'), { href: blobUrl, download: PAPERS[key].file });
    $('#vopen').href = PAPERS[key].url;
    layout();
  } catch (e) {
    pagesEl.innerHTML = `<p class="vmsg"><span></span> <a href="${PAPERS[key].url}">Open it directly</a>.</p>`;
    pagesEl.querySelector('span').textContent = `Couldn't load the PDF (${e.message}).`;
  }
}

// One placeholder per page, sized from the page's aspect ratio; a page is drawn when it comes near.
const near = new IntersectionObserver((entries) => entries.forEach((e) => e.isIntersecting && draw(e.target)), { root: pagesEl, rootMargin: '800px 0px' });
const seen = new IntersectionObserver(() => {
  const box = pagesEl.getBoundingClientRect();
  const visible = [...pagesEl.children].find((p) => p.getBoundingClientRect().bottom > box.top + box.height / 3);
  if (visible) $('#vpage').textContent = `Page ${visible.dataset.n} of ${doc.numPages}`;
}, { root: pagesEl, threshold: [0, 0.25, 0.5, 0.75, 1] });

async function layout() {
  near.disconnect();
  seen.disconnect();
  const first = await doc.getPage(1);
  const { width, height } = first.getViewport({ scale: 1 });
  pagesEl.innerHTML = '';
  for (let n = 1; n <= doc.numPages; n++) {
    const page = document.createElement('div');
    page.className = 'vsheet';
    page.dataset.n = n;
    page.style.width = `${zoom * 100}%`;
    page.style.aspectRatio = `${width} / ${height}`;
    page.setAttribute('role', 'img');
    page.setAttribute('aria-label', `Page ${n}`);
    pagesEl.append(page);
    near.observe(page);
    seen.observe(page);
  }
  $('#zoom').textContent = `${Math.round(zoom * 100)}%`;
  $('#vpage').textContent = `Page 1 of ${doc.numPages}`;
}

async function draw(el) {
  if (el.dataset.drawn) return;
  el.dataset.drawn = '1';
  const page = await doc.getPage(+el.dataset.n);
  const scale = (el.clientWidth / page.getViewport({ scale: 1 }).width) * devicePixelRatio;
  const viewport = page.getViewport({ scale });
  const canvas = Object.assign(document.createElement('canvas'), { width: viewport.width, height: viewport.height });
  await page.render({ canvasContext: canvas.getContext('2d'), viewport }).promise;
  el.append(canvas);
}

function setZoom(z) {
  const pos = pagesEl.scrollTop / (pagesEl.scrollHeight || 1);
  zoom = Math.min(Math.max(z, 0.5), 2);
  if (doc) layout().then(() => (pagesEl.scrollTop = pos * pagesEl.scrollHeight));
}
$('#zout').onclick = () => setZoom(zoom - 0.25);
$('#zin').onclick = () => setZoom(zoom + 0.25);
root.querySelector('[role=tablist]').onclick = (e) => {
  const b = e.target.closest('[role=tab]');
  if (b) open(b.dataset.paper);
};

// load nothing until the viewer is about to be seen
const start = new IntersectionObserver(([e]) => {
  if (!e.isIntersecting) return;
  start.disconnect();
  open('research');
}, { rootMargin: '600px 0px' });
start.observe(root);
