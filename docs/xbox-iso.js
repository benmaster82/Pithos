'use strict';
// xbox-iso.js - the isometric figures of the USB drive chapter (xbox.html): the console reading
// experts from an SSD into its memory, the speed before and after as the conversation grows, and
// how to prepare the drive. Drawn as SVG at load; with reduced motion they are drawn still.
// In a function of its own: xbox.js shares the page's global scope.
(() => {

const NS = 'http://www.w3.org/2000/svg', COS = Math.cos(Math.PI / 6);
const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// a point of the isometric world (x to the lower right, y to the lower left, z up) on the page
const P = (x, y, z) => [(x - y) * COS, (x + y) * 0.5 - z];
const pts = list => list.map(p => P(...p).map(v => v.toFixed(1)).join(',')).join(' ');

function el(name, attrs, parent) {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

// a box from (x, y, z) of size w × d × h: its three visible faces, in a group with class cls
function box(parent, x, y, z, w, d, h, cls) {
  const g = el('g', { class: 'iso-box ' + (cls || '') }, parent);
  el('polygon', { class: 'f-right', points: pts([[x + w, y, z], [x + w, y + d, z], [x + w, y + d, z + h], [x + w, y, z + h]]) }, g);
  el('polygon', { class: 'f-left', points: pts([[x, y + d, z], [x + w, y + d, z], [x + w, y + d, z + h], [x, y + d, z + h]]) }, g);
  el('polygon', { class: 'f-top', points: pts([[x, y, z + h], [x + w, y, z + h], [x + w, y + d, z + h], [x, y + d, z + h]]) }, g);
  return g;
}

function text(parent, x, y, z, str, cls, anchor) {
  const [px, py] = P(x, y, z);
  const t = el('text', { x: px.toFixed(1), y: py.toFixed(1), class: cls || 'iso-label', 'text-anchor': anchor || 'start' }, parent);
  t.textContent = str;
  return t;
}

// fit the viewBox around what was drawn
function fit(svg, pad) {
  const b = svg.getBBox();
  svg.setAttribute('viewBox', [b.x - pad, b.y - pad, b.width + 2 * pad, b.height + 2 * pad].map(v => v.toFixed(0)).join(' '));
}

// runs fn(true) while the figure is on screen and fn(false) when it leaves
function whileVisible(node, fn) {
  if (!('IntersectionObserver' in window)) { fn(true); return; }
  new IntersectionObserver(es => es.forEach(e => fn(e.isIntersecting)), { threshold: .25 }).observe(node);
}

/* 1. The console, the SSD and the two shelves of memory ----------------------------------------- */
function flowScene(svg) {
  const world = el('g', {}, svg);
  // the GPU shelf (465 experts) and the RAM shelf (about 100): a grid of cubes each, drawn from the back
  const cube = 14, gap = 6, step = cube + gap;
  // lower first: a higher shelf covers a lower one
  const shelves = [
    { z: 96, cols: 6, rows: 3, label: 'RAM', sub: 'about 100 more · the CPU computes them', cls: 'is-ram' },
    { z: 270, cols: 10, rows: 6, label: 'GPU memory', sub: '465 experts · 3 GB', cls: 'is-gpu' },
  ];
  const cells = [];
  box(world, -10, -10, 0, 250, 170, 34, 'is-console');                // the console
  el('ellipse', { class: 'iso-logo', cx: P(115, 75, 34)[0].toFixed(1), cy: P(115, 75, 34)[1].toFixed(1), rx: 20, ry: 11.5 }, world);
  text(world, 238, 168, -4, 'Xbox One S', 'iso-label is-strong', 'start');
  // dashed lines from the console up to the shelves
  for (const [x, y] of [[40, 30], [200, 30], [40, 120], [200, 120]])
    el('polyline', { class: 'iso-guide', points: pts([[x, y, 34], [x, y, 270]]) }, world);
  for (const s of shelves) {
    const w = s.cols * step + gap, d = s.rows * step + gap, x0 = 120 - w / 2, y0 = 75 - d / 2;
    box(world, x0, y0, s.z, w, d, 3, 'is-shelf ' + s.cls);
    for (let r = 0; r < s.rows; r++)
      for (let c = 0; c < s.cols; c++) {
        const g = box(world, x0 + gap + c * step, y0 + gap + r * step, s.z + 3, cube, cube, cube, 'is-expert ' + s.cls);
        cells.push({ g, gpu: s.cls === 'is-gpu' });
      }
    text(world, x0 + w + 14, y0 - 4, s.z + 10, s.label, 'iso-label is-strong');
    text(world, x0 + w + 14, y0 - 4, s.z - 6, s.sub, 'iso-label');
  }
  // the SSD on its cable, at the back port
  box(world, 330, 50, 0, 70, 44, 11, 'is-ssd');
  text(world, 400, 100, -6, 'USB SSD', 'iso-label is-strong');
  text(world, 400, 100, -22, 'all 704 experts · 4.3 GB', 'iso-label');
  const cable = [[330, 72, 5], [290, 72, 5], [290, 40, 5], [240, 40, 17]];
  el('polyline', { class: 'iso-cable', points: pts(cable) }, world);
  fit(svg, 16);

  // an expert read from the drive: along the cable, into the console, up to its shelf
  const route = [[372, 72, 11], ...cable, [120, 40, 17], [120, 40, 60], [120, 75, 180], [120, 75, 273]]
    .map(p => P(...p).map(v => v.toFixed(1)).join(','));
  const path = 'M' + route.join(' L');
  if (!still) for (let i = 0; i < 3; i++) {
    const g = el('g', { class: 'iso-packet' }, world);
    box(g, -6, -6, 0, 12, 12, 12, 'is-packet');
    el('animateMotion', { path, dur: '4.2s', begin: (i * 1.4) + 's', repeatCount: 'indefinite', calcMode: 'linear' }, g);
  }

  // each word uses 4 experts in a layer: they light up, almost always on the GPU shelf
  const gpu = cells.filter(c => c.gpu), ram = cells.filter(c => !c.gpu);
  let timer = 0;
  const tick = () => {
    cells.forEach(c => c.g.classList.remove('is-hot'));
    for (let k = 0; k < 4; k++) {
      const from = Math.random() < .9 ? gpu : ram;
      from[Math.floor(Math.random() * from.length)].g.classList.add('is-hot');
    }
  };
  tick();
  if (still) { svg.pauseAnimations && svg.pauseAnimations(); return; }
  whileVisible(svg, on => {
    clearInterval(timer);
    if (on) { svg.unpauseAnimations(); timer = setInterval(tick, 650); } else svg.pauseAnimations();
  });
}

/* 2. Writing speed as the conversation grows, before and after -------------------------------------- */
function speedScene(svg) {
  // the same stress test, second round: tokens of conversation already written, tokens per second
  const points = [['30', 10.8, 10.8], ['1,000', 8.8, 9.7], ['2,100', 6.9, 9.9], ['3,400', 6.1, 10.6], ['4,000', 5.6, 10.3], ['4,800', 5.4, 9.8]];
  const unit = 9, w = 22, d = 22, pitch = 62, world = el('g', {}, svg), cols = [];
  // the floor, with a line every 2 tokens per second on the back wall (the values are on the columns)
  box(world, -20, -10, -4, points.length * pitch + 10, 2 * d + 46, 4, 'is-floor');
  for (let v = 2; v <= 12; v += 2)
    el('polyline', { class: 'iso-grid', points: pts([[-20, -10, v * unit], [points.length * pitch - 10, -10, v * unit]]) }, world);
  points.forEach(([label, before, after], i) => {
    const x = i * pitch;
    // the taller columns behind, so that both stay in sight
    cols.push({ g: el('g', {}, world), x, y: 4, v: after, cls: 'is-after' });
    cols.push({ g: el('g', {}, world), x, y: 4 + d + 10, v: before, cls: 'is-before' });
    text(world, x + w + 4, 2 * d + 40, -6, label, 'iso-axis', 'middle');
  });
  const labels = cols.map(c => text(world, c.x + w / 2, c.y + d / 2, 0, '', 'iso-value', 'middle'));
  // the values sit where the columns end, and the columns grow up to them
  cols.forEach((c, i) => {
    const [px, py] = P(c.x + w / 2, c.y + d / 2, c.v * unit + 6);
    labels[i].setAttribute('x', px.toFixed(1));
    labels[i].setAttribute('y', py.toFixed(1));
    labels[i].textContent = c.v.toFixed(1);
  });
  const draw = k => cols.forEach(c => {
    c.g.replaceChildren();
    box(c.g, c.x, c.y, 0, w, d, Math.max(.01, c.v * unit * k), c.cls);
  });
  draw(1);
  fit(svg, 12);
  if (still) return;
  draw(0);
  let done = false;
  whileVisible(svg, on => {
    if (!on || done) return;
    done = true;
    const t0 = performance.now();
    const step = now => {
      const k = Math.min(1, (now - t0) / 1400);
      draw(1 - Math.pow(1 - k, 3));
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

/* 3. The drive, prepared: the model goes into a folder named models ------------------------------- */
function driveScene(svg) {
  const world = el('g', {}, svg);
  box(world, 0, 0, 0, 200, 130, 22, 'is-ssd is-big');
  text(world, 200, 132, -8, 'USB SSD · NTFS', 'iso-label is-strong');
  // the folder, open at the top: its back walls and tab, the file, then its front walls
  const [x, y, z, w, d, h] = [40, 30, 22, 120, 76, 34];
  el('polygon', { class: 'iso-wall', points: pts([[x, y, z], [x + w, y, z], [x + w, y, z + h], [x, y, z + h]]) }, world);
  el('polygon', { class: 'iso-wall', points: pts([[x, y, z], [x, y + d, z], [x, y + d, z + h], [x, y, z + h]]) }, world);
  el('polygon', { class: 'iso-wall is-tab', points: pts([[x, y, z + h], [x + 46, y, z + h], [x + 40, y, z + h + 8], [x + 6, y, z + h + 8]]) }, world);
  // the file, falling into the folder again and again
  const file = el('g', { class: 'iso-file' }, world);
  box(file, 70, 50, 70, 60, 6, 74, 'is-file');
  text(file, 100, 56, 104, '.gguf', 'iso-file-name', 'middle');
  const front = el('g', { class: 'iso-box is-folder' }, world);
  el('polygon', { class: 'f-right', points: pts([[x + w, y, z], [x + w, y + d, z], [x + w, y + d, z + h], [x + w, y, z + h]]) }, front);
  el('polygon', { class: 'f-left', points: pts([[x, y + d, z], [x + w, y + d, z], [x + w, y + d, z + h], [x, y + d, z + h]]) }, front);
  text(world, x + w / 2, y + d, z + h / 2 - 5, 'models', 'iso-folder-name', 'middle');
  fit(svg, 16);
  if (still) file.classList.add('is-in');
}

document.querySelectorAll('svg[data-iso]').forEach(svg => {
  ({ flow: flowScene, speed: speedScene, drive: driveScene })[svg.dataset.iso](svg);
});
})();
