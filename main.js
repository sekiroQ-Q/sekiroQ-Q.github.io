(() => {
  const cv = document.getElementById('field'), cx = cv.getContext('2d');
  const slider = document.getElementById('t'), $ = id => document.getElementById(id);
  const mobile = innerWidth < 700, N = mobile ? 900 : 2200, T = 1000;
  let W, H, dpr, P = [], t = T, playing = false, userDrag = false;
  // Fixed-seed Gaussian noise (Box–Muller) so the trajectory is deterministic and scrub-able
  let seed = 1337; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
  // Cosine noise schedule: ᾱ_t
  const abar = t => { const f = x => Math.cos((x / T + .008) / 1.008 * Math.PI / 2) ** 2; return f(t) / f(0); };
  // Data manifold x0: two concentric rose curves (a clean geometric structure)
  function manifold(i) {
    const k = i % 3, th = rnd() * Math.PI * 2;
    const r = k === 0 ? 1 + .35 * Math.cos(5 * th) : k === 1 ? .55 + .18 * Math.cos(5 * th + Math.PI / 5) : .2 + .05 * Math.cos(3 * th);
    return [r * Math.cos(th), r * Math.sin(th)];
  }
  function build() {
    seed = 1337; P = [];
    for (let i = 0; i < N; i++) { const [x, y] = manifold(i); P.push({ x0: x, y0: y, ex: gauss(), ey: gauss(), h: rnd() }); }
  }
  function size() {
    dpr = Math.min(devicePixelRatio || 1, 2); W = innerWidth; H = innerHeight;
    cv.width = W * dpr; cv.height = H * dpr; cx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function setT(v) {
    t = Math.max(0, Math.min(T, v)); slider.value = t;
    const a = abar(t), s = Math.sqrt(a), n = Math.sqrt(1 - a);
    $('tv').textContent = Math.round(t); $('av').textContent = a.toFixed(3); $('sv').textContent = (a / (1 - a + 1e-6)).toFixed(2);
    const g = a; // glow scales with signal
    $('eq1').style.textShadow = `0 0 ${4 + 14 * g}px rgba(167,139,250,${.15 + .6 * g})`;
    $('eq1').style.opacity = .35 + .65 * g; $('eq2').style.opacity = .3 + .7 * g;
    $('eq2').style.filter = `blur(${(1 - g) * 2.2}px)`;
  }
  function draw(time) {
    cx.clearRect(0, 0, W, H);
    const a = abar(t), s = Math.sqrt(a), n = Math.sqrt(1 - a);
    const R = Math.min(W, H) * (mobile ? .36 : .34), cxp = W * (mobile ? .5 : .68), cyp = H * (mobile ? .32 : .5);
    const hue0 = 190 + 90 * (1 - a); // cyan → violet at noise
    const wob = 1.5 * n * Math.sin(time / 600);
    cx.globalCompositeOperation = 'lighter';
    for (let i = 0; i < N; i++) {
      const p = P[i];
      // forward marginal: x_t = √ᾱ x0 + √(1-ᾱ) ε  (we render it at the current t)
      const ux = s * p.x0 + n * p.ex * .9, uy = s * p.y0 + n * p.ey * .9;
      const x = cxp + ux * R + Math.sin(time / 700 + i) * wob, y = cyp + uy * R + Math.cos(time / 800 + i) * wob;
      cx.fillStyle = a > .97 && p.h > .85 ? `hsla(42,95%,62%,.9)` : `hsla(${hue0 + p.h * 40},90%,${58 + 12 * a}%,${.35 + .5 * a})`;
      const sz = .8 + 1.2 * a; cx.fillRect(x, y, sz, sz);
      // score-field vectors ∇ log p_t, strongest mid-trajectory, drawn for a subset
      if (i % 22 === 0) {
        const m = 4 * a * (1 - a); if (m < .03) continue;
        const dx = (s * p.x0 - ux) / (n * n + .05) * R * .1, dy = (s * p.y0 - uy) / (n * n + .05) * R * .1;
        const L = Math.hypot(dx, dy), k = Math.min(1, 26 / (L + 1e-6));
        cx.strokeStyle = `rgba(251,191,36,${.55 * m})`; cx.lineWidth = 1;
        cx.beginPath(); cx.moveTo(x, y); cx.lineTo(x + dx * k, y + dy * k); cx.stroke();
      }
    }
    cx.globalCompositeOperation = 'source-over';
    if (playing) { setT(t - 4); if (t <= 0) playing = false, $('play').textContent = '↺ replay'; }
    requestAnimationFrame(draw);
  }
  // Scroll drives t over the first viewport, unless the user is scrubbing manually
  addEventListener('scroll', () => { if (userDrag || playing) return; setT(T * (1 - Math.min(1, scrollY / (innerHeight * .85)))); }, { passive: true });
  slider.addEventListener('input', () => { userDrag = true; playing = false; setT(+slider.value); });
  slider.addEventListener('change', () => setTimeout(() => userDrag = false, 1500));
  $('play').onclick = () => { if (t <= 0) setT(T); playing = true; $('play').textContent = '… denoising'; };
  // Section reveal = a denoising step: blur(10px) → clear
  const io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting && e.target.classList.add('clear')), { threshold: .12 });
  document.querySelectorAll('.step').forEach(el => io.observe(el));
  addEventListener('resize', size);
  build(); size(); setT(T);
  if (scrollY > 0) dispatchEvent(new Event('scroll'));
  requestAnimationFrame(draw);
})();
