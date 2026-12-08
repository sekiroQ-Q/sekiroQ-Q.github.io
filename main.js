(() => {
  // Background: a 3D embedding space. Points start as a random init and are
  // pulled into semantic clusters as "contrastive training" runs (epoch 0 → 100).
  // The cursor acts as a query vector: nearby points make room and its k nearest
  // neighbours are linked to it.
  const $ = id => document.getElementById(id);
  const cv = $('field'), cx = cv.getContext('2d'), slider = $('ep');
  const RM = matchMedia('(prefers-reduced-motion: reduce)'), hover = matchMedia('(hover: hover)');
  let reduce = RM.matches;
  // Colour theme: CSS decides (system preference or the saved toggle); JS reads it back.
  const root = document.documentElement, DARK = matchMedia('(prefers-color-scheme: dark)');
  const readTheme = () => getComputedStyle(root).getPropertyValue('--mode').trim() === 'light';
  let light = readTheme();
  const mobile = innerWidth < 700, N = mobile ? 520 : 1100, KNN = 8, EPOCHS = 100;
  const HUE = 217; // matches --ac in styles.css
  const CL = [
    { name: 'diffusion' }, { name: 'distillation' }, { name: 'deep RL' },
    { name: 'point clouds' }, { name: 'language models' }, { name: 'CUDA / systems' }
  ];
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());

  // Cluster centres on a Fibonacci sphere, each with its own anisotropic spread
  CL.forEach((c, i) => {
    const y = 1 - 2 * (i + .5) / CL.length, r = Math.sqrt(1 - y * y), th = i * 2.39996;
    c.c = [Math.cos(th) * r * .8, y * .8, Math.sin(th) * r * .8];
    c.s = [.07 + rnd() * .14, .07 + rnd() * .14, .07 + rnd() * .14];
  });
  const P = [];
  for (let i = 0; i < N; i++) {
    const k = i % CL.length, c = CL[k];
    P.push({
      k, i0: [gauss() * .6, gauss() * .6, gauss() * .6],
      t0: [c.c[0] + gauss() * c.s[0], c.c[1] + gauss() * c.s[1], c.c[2] + gauss() * c.s[2]],
      ph: rnd() * 6.283, ox: 0, oy: 0
    });
  }
  const SX = new Float32Array(N), SY = new Float32Array(N), SS = new Float32Array(N);
  const V = new Float32Array(N * 3);

  let W, H, dpr, epoch = reduce ? EPOCHS : 0, playing = !reduce, last = 0, running = false;
  let mx = -1e4, my = -1e4, hasPtr = false, tiltX = 0, tiltY = 0, frameNo = 0;
  const ease = x => x < .5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2;

  function size() {
    dpr = Math.min(devicePixelRatio || 1, 2); W = innerWidth; H = innerHeight;
    cv.width = W * dpr; cv.height = H * dpr; cx.setTransform(dpr, 0, 0, dpr, 0, 0);
    kick();
  }
  function setEpoch(v) {
    epoch = Math.max(0, Math.min(EPOCHS, v)); slider.value = epoch;
    const p = ease(epoch / EPOCHS);
    $('ev').textContent = Math.round(epoch);
    $('lv').textContent = (Math.log(N) * (1 - p) + .21 * p).toFixed(3);
    $('eq1').style.opacity = .4 + .6 * p; $('eq2').style.opacity = .35 + .65 * p;
  }

  function render(time) {
    const p = ease(epoch / EPOCHS), q = 1 - p;
    const R = Math.min(W, H) * (mobile ? .42 : .36), ox0 = W * (mobile ? .5 : .7), oy0 = H * (mobile ? .36 : .5);
    const yaw = (reduce ? .6 : time * 6e-5) + tiltX * .25, pitch = .32 + tiltY * .15;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), D = 3.2;
    const amp = reduce ? 0 : .018 + .05 * q, tt = time * 4e-4;
    const project = (x, y, z, out) => {
      const x1 = x * cy - z * sy, z1 = x * sy + z * cy, y1 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
      const s = D / (D + z2); out[0] = ox0 + x1 * R * s; out[1] = oy0 + y1 * R * s; out[2] = s;
    };
    const o = [0, 0, 0], rr = mobile ? 60 : 95, rr2 = rr * rr;
    for (let i = 0; i < N; i++) {
      const a = P[i], j = i * 3;
      const x = a.i0[0] * q + a.t0[0] * p + Math.sin(tt + a.ph) * amp;
      const y = a.i0[1] * q + a.t0[1] * p + Math.cos(tt * 1.3 + a.ph) * amp;
      const z = a.i0[2] * q + a.t0[2] * p + Math.sin(tt * .8 + a.ph * 2) * amp;
      V[j] = x; V[j + 1] = y; V[j + 2] = z;
      project(x, y, z, o);
      // query repulsion: points near the cursor ease out of its way
      let tx = 0, ty = 0;
      if (hasPtr) {
        const dx = o[0] - mx, dy = o[1] - my, d2 = dx * dx + dy * dy;
        if (d2 < rr2) { const d = Math.sqrt(d2) + 1e-3, f = (rr - d) / rr * 28; tx = dx / d * f; ty = dy / d * f; }
      }
      const k = reduce ? 1 : .12; a.ox += (tx - a.ox) * k; a.oy += (ty - a.oy) * k;
      SX[i] = o[0] + a.ox; SY[i] = o[1] + a.oy; SS[i] = o[2];
    }

    cx.clearRect(0, 0, W, H);
    cx.globalCompositeOperation = light ? 'source-over' : 'lighter';
    for (let i = 0; i < N; i++) {
      const s = SS[i], al = (.55 + .15 * p) * Math.min(1, Math.max(.25, (s - .7) * 2.2));
      // one accent hue: points start neutral grey and take on the accent as clusters form,
      // each cluster at a slightly different lightness
      cx.fillStyle = light
        ? `hsla(${HUE},${75 * p}%,${52 - (P[i].k % 3) * 8 * p}%,${Math.min(1, al * 1.1)})`
        : `hsla(${HUE},${70 * p}%,${76 - (P[i].k % 3) * 7 * p}%,${al})`;
      const z = (1.8 + .7 * p) * s; cx.fillRect(SX[i] - z / 2, SY[i] - z / 2, z, z);
    }

    // cluster labels fade in as clusters form
    if (p > .35) {
      cx.globalCompositeOperation = 'source-over';
      cx.font = `${mobile ? 10 : 11}px "JetBrains Mono", monospace`; cx.textAlign = 'center';
      for (const c of CL) {
        project(c.c[0], c.c[1], c.c[2], o);
        cx.fillStyle = `hsla(${HUE},12%,${light ? 38 : 70}%,${(p - .35) / .65 * .8 * Math.min(1, Math.max(.45, (o[2] - .7) * 2.2))})`;
        cx.fillText(c.name, o[0], o[1] - (mobile ? 28 : 42) * o[2]);
      }
    }

    // k-nearest neighbours of the cursor query
    cx.globalCompositeOperation = light ? 'source-over' : 'lighter';
    let readout = 'hover the space';
    if (hasPtr) {
      const best = [], bd = [];
      for (let i = 0; i < N; i++) {
        const dx = SX[i] - mx, dy = SY[i] - my, d = dx * dx + dy * dy;
        if (best.length < KNN) { best.push(i); bd.push(d); }
        else if (d < bd[KNN - 1]) { best[KNN - 1] = i; bd[KNN - 1] = d; }
        else continue;
        for (let a = best.length - 1; a > 0 && bd[a - 1] > bd[a]; a--) {
          [bd[a - 1], bd[a]] = [bd[a], bd[a - 1]]; [best[a - 1], best[a]] = [best[a], best[a - 1]];
        }
      }
      const votes = new Array(CL.length).fill(0), qv = [0, 0, 0];
      cx.lineWidth = 1;
      const reach = (mobile ? 90 : 150) ** 2;
      for (let n = best.length - 1; n >= 0; n--) if (bd[n] > reach) { best.splice(n, 1); bd.splice(n, 1); }
      for (const i of best) {
        votes[P[i].k]++;
        qv[0] += V[i * 3]; qv[1] += V[i * 3 + 1]; qv[2] += V[i * 3 + 2];
        cx.strokeStyle = `hsla(${HUE},${80 * p}%,${light ? 45 : 75}%,.45)`;
        cx.beginPath(); cx.moveTo(mx, my); cx.lineTo(SX[i], SY[i]); cx.stroke();
        cx.fillStyle = `hsla(${HUE},${85 * p}%,${light ? 42 : 80}%,.95)`; cx.fillRect(SX[i] - 1.5, SY[i] - 1.5, 3, 3);
      }
      cx.strokeStyle = light ? 'rgba(21,22,26,.75)' : 'rgba(232,232,236,.8)';
      cx.beginPath(); cx.arc(mx, my, 4, 0, 6.283); cx.stroke();
      if (!best.length) readout = 'empty region'; else {
        const top = votes.indexOf(Math.max(...votes)), c = CL[top].c;
        const cos = (qv[0] * c[0] + qv[1] * c[1] + qv[2] * c[2]) / (Math.hypot(...qv) * Math.hypot(...c) + 1e-9);
        readout = p < .3 ? `no structure yet · cos = ${cos.toFixed(2)}` : `${CL[top].name} · cos = ${cos.toFixed(2)}`;
      }
    }
    cx.globalCompositeOperation = 'source-over';
    if (frameNo++ % 6 === 0 || reduce) $('qv').textContent = readout;
  }

  function frame(time) {
    const dt = Math.min(64, time - (last || time)); last = time;
    if (playing) {
      setEpoch(epoch + dt / 32);
      if (epoch >= EPOCHS) { playing = false; $('play').textContent = '↺ retrain'; }
    }
    render(time);
    if (!reduce || playing) requestAnimationFrame(frame); else running = false;
  }
  function kick() { if (!running) { running = true; last = 0; requestAnimationFrame(frame); } }

  addEventListener('pointermove', e => {
    mx = e.clientX; my = e.clientY; hasPtr = hover.matches && e.pointerType !== 'touch';
    tiltX = mx / W - .5; tiltY = my / H - .5; kick();
  }, { passive: true });
  document.documentElement.addEventListener('pointerleave', () => { hasPtr = false; kick(); });
  slider.addEventListener('input', () => { playing = false; $('play').textContent = '▶ train'; setEpoch(+slider.value); kick(); });
  $('play').onclick = () => { if (epoch >= EPOCHS) setEpoch(0); playing = true; $('play').textContent = '… training'; kick(); };
  RM.addEventListener?.('change', e => { reduce = e.matches; kick(); dn.refresh(); });

  // Denoising on scroll, as in a diffusion model's forward/reverse process.
  // Every text block is a clean sample x0. A fixed overlay canvas paints per-pixel
  // RGB Gaussian noise over the exact line boxes of its text, so what you see is
  //   x_t = sqrt(ᾱ_t)·x0 + sqrt(1 − ᾱ_t)·ε
  // with ᾱ_t on a cosine schedule. The timestep t is tied to where the block sits in
  // the viewport: entering from the bottom it is pure noise (t = 1), and by ~55% of
  // the way up it has been denoised to x0 (t = 0). Scrolling back re-noises it.
  // The text itself is never touched, so it stays selectable and readable by
  // screen readers; without JS or with reduced motion there is no overlay at all.
  const dn = (() => {
    const SEL = '.sec-h > *, .row-m, .row-c > *, .honors li, .chips > span, .course, .contact > *';
    const BOX = '.chips > span, .cta'; // pill-shaped: noise the whole box, not just the glyphs
    const PX = 2, TILE = 160; // noise "pixel" size in CSS px; tile size in noise pixels
    const nc = document.createElement('canvas'), ncx = nc.getContext('2d');
    nc.id = 'noise'; nc.setAttribute('aria-hidden', 'true'); document.body.append(nc);
    // a few pre-sampled ε tiles, each channel ~ N(0,1), mapped around a mean that sits on
    // the page: darker static on the dark theme, lighter static on the light one
    const makeTiles = (mean, sd) => [0, 1, 2].map(() => {
      const t = document.createElement('canvas'); t.width = t.height = TILE;
      const tc = t.getContext('2d'), img = tc.createImageData(TILE, TILE), d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        for (let c = 0; c < 3; c++) d[i + c] = Math.max(0, Math.min(255, mean + sd * gaussR()));
        d[i + 3] = 255;
      }
      tc.putImageData(img, 0, 0);
      const big = document.createElement('canvas'); big.width = big.height = TILE * PX;
      const bc = big.getContext('2d'); bc.imageSmoothingEnabled = false; bc.drawImage(t, 0, 0, TILE * PX, TILE * PX);
      return big;
    });
    let tiles = [];
    const retheme = () => { tiles = light ? makeTiles(178, 64) : makeTiles(96, 72); if (on) { pats = tiles.map(t => ncx.createPattern(t, 'repeat')); queue(); } };
    function gaussR() { return Math.sqrt(-2 * Math.log(Math.random() + 1e-9)) * Math.cos(6.283185 * Math.random()); }
    let pats = [], blocks = [], on = false, queued = false, W2 = 0, H2 = 0;

    function size() {
      const r = Math.min(devicePixelRatio || 1, 2); W2 = innerWidth; H2 = innerHeight;
      nc.width = W2 * r; nc.height = H2 * r; ncx.setTransform(r, 0, 0, r, 0, 0); ncx.imageSmoothingEnabled = false;
      pats = tiles.map(t => ncx.createPattern(t, 'repeat'));
    }
    // cache each block's line boxes in page coordinates (no layout reads while scrolling)
    function measure() {
      const rg = document.createRange(), sy = scrollY, old = new Map(blocks.map(B => [B.el, B]));
      // measure sticky section headers at their natural (unstuck) position
      const sticky = [...document.querySelectorAll('.sec-h')];
      sticky.forEach(h => h.style.position = 'static');
      blocks = [...document.querySelectorAll('main ' + SEL.split(', ').join(', main '))].map(el => {
        let rs;
        if (el.matches(BOX)) rs = [el.getBoundingClientRect()];
        else { rg.selectNodeContents(el); rs = [...rg.getClientRects()]; }
        const lines = [];
        for (const r of rs) {
          if (r.width < 1 || r.height < 1) continue;
          const l = lines.find(l => r.top < l.b && r.bottom > l.t);
          if (l) { l.l = Math.min(l.l, r.left); l.r = Math.max(l.r, r.right); l.t = Math.min(l.t, r.top); l.b = Math.max(l.b, r.bottom); }
          else lines.push({ l: r.left, r: r.right, t: r.top, b: r.bottom });
        }
        // snap to the noise grid so the pixels line up between lines
        const g = v => Math.round(v / PX) * PX;
        const L = lines.map(l => ({ x: g(l.l - 2), y: g(l.t + sy), w: g(l.r - l.l + 4), h: g(l.b - l.t) }));
        const box = el.getBoundingClientRect();
        const prev = old.get(el), mid = (box.top + box.bottom) / 2 + sy;
        // keep each block's progress across re-measures; a block already past the
        // trigger when the page loads starts clean so nothing flickers on reload
        const t = prev ? prev.t : (box.top < H2 * TRIG ? 0 : 1);
        return { el, L, mid, top: box.top + sy, t, target: t, dur: DUR * (.85 + Math.random() * .15) };
      });
      sticky.forEach(h => h.style.position = '');
    }
    // Scroll only starts the process; time runs it. As soon as a block's top enters
    // the viewport it denoises from t = 1 to 0 over at most DUR ms, even if scrolling stops,
    // so nothing on screen is left in static. Once it is back below the fold it is
    // re-noised the same way, ready to replay.
    const TRIG = .97, DUR = 1000;
    let last = 0;
    function draw(time) {
      queued = false;
      const dt = Math.min(64, time - (last || time)); last = time;
      ncx.clearRect(0, 0, W2, H2);
      if (!on || reduce) return;
      let live = false;
      const sy = scrollY, k = (time / 45) | 0; // resample ε ~22 times a second, like live static
      for (let b = 0; b < blocks.length; b++) {
        const B = blocks[b], top = B.top - sy;
        if (top < H2 * TRIG) B.target = 0; else if (top > H2) B.target = 1;
        if (B.t !== B.target) {
          B.t = Math.max(0, Math.min(1, B.t + Math.sign(B.target - B.t) * dt / B.dur));
          live = true;
        }
        const t = B.t;
        if (t <= 0) continue;
        const ab = Math.cos(t * Math.PI / 2) ** 2;          // ᾱ_t, cosine schedule
        const s = Math.sqrt(ab), n = Math.sqrt(1 - ab);      // signal and noise scales
        const a = n / (s + n);                               // noise share in the composite
        let vis = false;
        for (const r of B.L) {
          const y = r.y - sy;
          if (y > H2 || y + r.h < 0) continue;
          if (!vis) {
            vis = true; live = true;
            const p = pats[(k + b) % pats.length], h = (k * 7919 + b * 104729) % (TILE * PX);
            p.setTransform(new DOMMatrix([1, 0, 0, 1, h - (h % PX), ((h * 3) % (TILE * PX)) - (h % PX)]));
            ncx.fillStyle = p; ncx.globalAlpha = a;
          }
          ncx.fillRect(r.x, y, r.w, r.h);
        }
      }
      ncx.globalAlpha = 1;
      if (live) queue(); else last = 0;
    }
    function queue() { if (on && !queued) { queued = true; requestAnimationFrame(draw); } }
    function start() {
      if (on) return;
      on = true; retheme(); size(); measure(); queue();
      addEventListener('scroll', queue, { passive: true });
      addEventListener('resize', () => { size(); measure(); queue(); });
      // body height changes whenever anything above a block moves it (e.g. the hero readout wrapping)
      new ResizeObserver(() => { measure(); queue(); }).observe(document.body);
      // a late web font or image can move text without changing the page height
      const again = () => { measure(); queue(); };
      document.fonts?.addEventListener?.('loadingdone', again);
      addEventListener('load', again);
    }
    return {
      start, retheme,
      refresh() { if (reduce) { ncx.clearRect(0, 0, W2, H2); } else { start(); queue(); } }
    };
  })();
  // measure line boxes with the real web fonts, not the fallback
  if (!reduce) (document.fonts ? document.fonts.ready : Promise.resolve()).then(dn.start);
  // Theme toggle: flips between light and dark and remembers the choice.
  const tbtn = $('theme'), metas = document.querySelectorAll('meta[name=theme-color]');
  const applyTheme = () => {
    light = readTheme();
    tbtn.setAttribute('aria-checked', String(!light));
    $('theme-label').textContent = light ? 'Light' : 'Dark';
    tbtn.title = light ? 'Switch to dark mode' : 'Switch to light mode';
    metas.forEach(m => { m.content = light ? '#f5f4ef' : '#0b0c10'; });
    dn.retheme(); kick();
  };
  tbtn.hidden = false;
  tbtn.addEventListener('click', () => {
    const next = light ? 'dark' : 'light';
    root.dataset.theme = next;
    try { localStorage.setItem('theme', next); } catch (e) {}
    applyTheme();
  });
  DARK.addEventListener?.('change', applyTheme);
  applyTheme();

  // Nav: border once scrolled, highlight the current section, and on phones a
  // menu button that opens the links (without JS they simply wrap; see styles.css).
  const nav = $('nav'), menu = $('menu'), links = [...nav.querySelectorAll('nav a')];
  menu.hidden = false;
  const setOpen = o => { nav.classList.toggle('open', o); menu.setAttribute('aria-expanded', o); menu.textContent = o ? 'close' : 'menu'; };
  menu.addEventListener('click', () => setOpen(!nav.classList.contains('open')));
  links.forEach(a => a.addEventListener('click', () => setOpen(false)));
  addEventListener('keydown', e => { if (e.key === 'Escape' && nav.classList.contains('open')) { setOpen(false); menu.focus(); } });
  addEventListener('click', e => { if (!nav.contains(e.target)) setOpen(false); });
  const onScroll = () => nav.classList.toggle('scrolled', scrollY > 8);
  addEventListener('scroll', onScroll, { passive: true }); onScroll();
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return;
      links.forEach(a => a.classList.toggle('on', a.hash === '#' + e.target.id));
    }), { rootMargin: '-45% 0px -50% 0px' });
    links.forEach(a => { const t = document.querySelector(a.hash); if (t) io.observe(t); });
  }

  addEventListener('resize', size);
  setEpoch(epoch); size();
  if (playing) $('play').textContent = '… training';
})();
