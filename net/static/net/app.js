/* Synapse — draw-a-digit canvas client. Preprocesses like MNIST (crop to the
   ink's bounding box, scale to 20px, centre by centre-of-mass) then POSTs 784
   floats to /api/predict/. */
'use strict';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
function getCookie(name) {
  const m = document.cookie.match('(^|;)\\s*' + name + '\\s*=\\s*([^;]+)');
  return m ? m.pop() : '';
}
const toastEl = $('#toast'); let toastTimer;
function toast(msg, kind = '') {
  if (!toastEl) return; toastEl.textContent = msg; toastEl.className = 'toast show ' + kind;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (toastEl.className = 'toast'), 2600);
}

const pad = $('#pad');
if (pad) {
  const ctx = pad.getContext('2d', { willReadFrequently: true });
  const SIZE = 280;
  function reset() {
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 20; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  }
  reset();

  let drawing = false, last = null, dirty = false;
  function pos(e) {
    const r = pad.getBoundingClientRect();
    const t = e.touches ? e.touches[0] : e;
    return { x: (t.clientX - r.left) * (SIZE / r.width), y: (t.clientY - r.top) * (SIZE / r.height) };
  }
  function start(e) { e.preventDefault(); drawing = true; last = pos(e); dot(last); }
  function move(e) { if (!drawing) return; e.preventDefault(); const p = pos(e);
    ctx.beginPath(); ctx.moveTo(last.x, last.y); ctx.lineTo(p.x, p.y); ctx.stroke(); last = p; dirty = true; }
  function dot(p) { ctx.beginPath(); ctx.arc(p.x, p.y, 10, 0, 7); ctx.fillStyle = '#fff'; ctx.fill(); dirty = true; }
  function end() { if (drawing && dirty) predict(); drawing = false; }

  pad.addEventListener('mousedown', start); pad.addEventListener('mousemove', move);
  window.addEventListener('mouseup', end);
  pad.addEventListener('touchstart', start); pad.addEventListener('touchmove', move);
  window.addEventListener('touchend', end);

  $('#clearBtn').addEventListener('click', () => { reset(); dirty = false; clearOutput(); });
  $('#predictBtn').addEventListener('click', () => dirty && predict());

  // ── MNIST-style preprocessing → 784 floats ──
  function preprocess() {
    const img = ctx.getImageData(0, 0, SIZE, SIZE).data;
    // Grayscale intensity grid + bounding box of ink.
    let minX = SIZE, minY = SIZE, maxX = 0, maxY = 0;
    const g = new Float32Array(SIZE * SIZE);
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      const v = img[(y * SIZE + x) * 4] / 255;   // red channel (white on black)
      g[y * SIZE + x] = v;
      if (v > 0.1) { if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; }
    }
    if (maxX < minX) return null;  // empty canvas
    const bw = maxX - minX + 1, bh = maxY - minY + 1;
    // Scale the longest side to 20px, keep aspect.
    const scale = 20 / Math.max(bw, bh);
    const sw = Math.max(1, Math.round(bw * scale)), sh = Math.max(1, Math.round(bh * scale));
    // Draw the cropped bbox into a temp canvas scaled to sw×sh.
    const tmp = document.createElement('canvas'); tmp.width = sw; tmp.height = sh;
    const tctx = tmp.getContext('2d');
    tctx.drawImage(pad, minX, minY, bw, bh, 0, 0, sw, sh);
    const sd = tctx.getImageData(0, 0, sw, sh).data;
    // Place into a 28×28 grid, then shift so the centre of mass sits at (14,14).
    const grid = new Float32Array(28 * 28);
    const offX = Math.floor((28 - sw) / 2), offY = Math.floor((28 - sh) / 2);
    let mx = 0, my = 0, mass = 0;
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      const v = sd[(y * sw + x) * 4] / 255;
      const gx = offX + x, gy = offY + y;
      grid[gy * 28 + gx] = v; mx += v * gx; my += v * gy; mass += v;
    }
    if (mass > 0) {
      const shiftX = Math.round(14 - mx / mass), shiftY = Math.round(14 - my / mass);
      if (shiftX || shiftY) {
        const shifted = new Float32Array(28 * 28);
        for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
          const nx = x + shiftX, ny = y + shiftY;
          if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28) shifted[ny * 28 + nx] = grid[y * 28 + x];
        }
        return Array.from(shifted);
      }
    }
    return Array.from(grid);
  }

  const rows = $$('.prow');
  function clearOutput() {
    $('#vDigit').textContent = '?'; $('#vDigit').className = 'verdict-digit idle';
    $('#vConf').textContent = 'draw something';
    rows.forEach((r) => { r.classList.remove('top'); $$('.seg span', r).forEach((s) => s.classList.remove('on')); $('.pval', r).textContent = '0%'; });
  }
  function paint(probs) {
    const top = probs.indexOf(Math.max(...probs));
    rows.forEach((r, d) => {
      const p = probs[d]; const segs = $$('.seg span', r); const n = Math.round(p * segs.length);
      segs.forEach((s, i) => s.classList.toggle('on', i < n));
      $('.pval', r).textContent = (p * 100).toFixed(0) + '%';
      r.classList.toggle('top', d === top);
    });
    $('#vDigit').textContent = top; $('#vDigit').className = 'verdict-digit';
    $('#vConf').textContent = (probs[top] * 100).toFixed(1) + '% confident';
  }

  async function predict() {
    const pixels = preprocess();
    if (!pixels) return;
    try {
      const res = await fetch('/api/predict/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
        body: JSON.stringify({ pixels }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Prediction failed');
      paint(data.probabilities);
    } catch (err) { toast(err.message, 'err'); }
  }
}
