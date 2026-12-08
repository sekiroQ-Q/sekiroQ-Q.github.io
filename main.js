(() => {
  // Background: a 3D embedding space. Points start as a random init and are
  // pulled into semantic clusters as "contrastive training" runs (epoch 0 → 100).
  // The cursor acts as a query vector: nearby points make room and its k nearest
  // neighbours are linked to it.
  const $ = id => document.getElementById(id);
  const cv = $('field'), cx = cv.getContext('2d'), slider = $('ep');
  const RM = matchMedia('(prefers-reduced-motion: reduce)'), hover = matchMedia('(hover: hover)');
  let reduce = RM.matches;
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
    cx.globalCompositeOperation = 'lighter';
    for (let i = 0; i < N; i++) {
      const s = SS[i], al = (.55 + .15 * p) * Math.min(1, Math.max(.25, (s - .7) * 2.2));
      // one accent hue: points start neutral grey and take on the accent as clusters form,
      // each cluster at a slightly different lightness
      cx.fillStyle = `hsla(${HUE},${70 * p}%,${76 - (P[i].k % 3) * 7 * p}%,${al})`;
      const z = (1.8 + .7 * p) * s; cx.fillRect(SX[i] - z / 2, SY[i] - z / 2, z, z);
    }

    // cluster labels fade in as clusters form
    if (p > .35) {
      cx.globalCompositeOperation = 'source-over';
      cx.font = `${mobile ? 10 : 11}px "JetBrains Mono", monospace`; cx.textAlign = 'center';
      for (const c of CL) {
        project(c.c[0], c.c[1], c.c[2], o);
        cx.fillStyle = `hsla(${HUE},12%,70%,${(p - .35) / .65 * .8 * Math.min(1, Math.max(.45, (o[2] - .7) * 2.2))})`;
        cx.fillText(c.name, o[0], o[1] - (mobile ? 28 : 42) * o[2]);
      }
    }

    // k-nearest neighbours of the cursor query
    cx.globalCompositeOperation = 'lighter';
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
        cx.strokeStyle = `hsla(${HUE},${80 * p}%,75%,.45)`;
        cx.beginPath(); cx.moveTo(mx, my); cx.lineTo(SX[i], SY[i]); cx.stroke();
        cx.fillStyle = `hsla(${HUE},${85 * p}%,80%,.95)`; cx.fillRect(SX[i] - 1.5, SY[i] - 1.5, 3, 3);
      }
      cx.strokeStyle = 'rgba(232,232,236,.8)';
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
  RM.addEventListener?.('change', e => { reduce = e.matches; kick(); if (reduce) { for (const b of blocks) b.t = -1; queueDenoise(); } else startDenoise(); });

  // Denoising text: each text block's noise level t is tied to where it sits in the
  // viewport. Near the bottom edge t = 1 (pure noise); as it scrolls up past ~60% of
  // the viewport t falls to 0 and the clean text is recovered, one character at a time,
  // each character with its own random denoising threshold. Nothing is touched without
  // JS or with prefers-reduced-motion, so the text is always readable there.
  const SEL = 'h2,h3,p,li,.chips>span,.links a';
  const GLY = 'abcdefghijklmnopqrstuvwxyz0123456789#%&*+=<>/\\░▒▓';
  const blocks = [];
  let dnOn = false, dnQueued = false;
  function prepareText() {
    document.querySelectorAll('main .step').forEach(sec => sec.querySelectorAll(SEL).forEach(el => {
      if (el.parentElement.closest(SEL)) return;
      const tw = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), nodes = [], words = [];
      while (tw.nextNode()) if (tw.currentNode.nodeValue.trim()) nodes.push(tw.currentNode);
      for (const n of nodes) {
        // screen readers get the clean text; the animated copy is hidden from them
        const sr = document.createElement('span'), vis = document.createElement('span');
        sr.className = 'sr'; sr.textContent = n.nodeValue; vis.setAttribute('aria-hidden', 'true');
        // split after hyphens and slashes too, so the browser keeps those line-break points
        for (const part of n.nodeValue.split(/(\s+)|(?<=[-\u2013\u2014\/])(?=\S)/)) {
          if (!part) continue;
          if (/^\s+$/.test(part)) { vis.append(part); continue; }
          const w = document.createElement('span'), ch = Array.from(part);
          w.className = 'w'; w.textContent = part; vis.append(w);
          words.push({ el: w, ch, r: ch.map(() => Math.random()), cur: part });
        }
        n.replaceWith(sr, vis);
      }
      el.classList.add('dn');
      blocks.push({ el, words, t: -1 });
    }));
    // fix each word's width (in em, so it scales with font size) so swapping glyphs never reflows
    const ws = blocks.flatMap(b => b.words), px = ws.map(w => [w.el.getBoundingClientRect().width, parseFloat(getComputedStyle(w.el).fontSize)]);
    ws.forEach((w, i) => { w.el.style.width = (px[i][0] / px[i][1]).toFixed(4) + 'em'; });
  }
  function denoise(time) {
    dnQueued = false;
    const H = innerHeight, tick = Math.floor(time / 70);
    let busy = false;
    for (const b of blocks) {
      const r = b.el.getBoundingClientRect();
      const t = reduce ? 0 : Math.max(0, Math.min(1, ((r.top + r.bottom) / 2 - H * .6) / (H * .32)));
      if (t > 0 && t < 1) busy = true;
      if (t === b.t && (t === 0 || t === 1 || b.tick === tick)) continue;
      if (!reduce && (r.bottom < -H || r.top > 2 * H)) continue; // far off screen: update when it nears
      b.t = t; b.tick = tick;
      b.el.classList.toggle('noisy', t > 0);
      b.el.style.opacity = (1 - .65 * t).toFixed(3);
      for (const w of b.words) {
        let s = '';
        for (let i = 0; i < w.ch.length; i++) s += w.r[i] < t ? GLY[(Math.random() * GLY.length) | 0] : w.ch[i];
        if (s !== w.cur) { w.el.textContent = s; w.cur = s; }
      }
    }
    if (busy && !reduce) queueDenoise();
  }
  function queueDenoise() { if (dnOn && !dnQueued) { dnQueued = true; requestAnimationFrame(denoise); } }
  function startDenoise() {
    if (dnOn || reduce) return;
    prepareText(); dnOn = true; queueDenoise();
    addEventListener('scroll', queueDenoise, { passive: true });
    addEventListener('resize', queueDenoise);
  }
  // measure word widths with the real web fonts, not the fallback
  if (!reduce) (document.fonts ? document.fonts.ready : Promise.resolve()).then(startDenoise);
  addEventListener('resize', size);
  setEpoch(epoch); size();
  if (playing) $('play').textContent = '… training';
})();
