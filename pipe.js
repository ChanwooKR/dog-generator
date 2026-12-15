// Shared sampling logic for the page and the node test. Mirrors analysis_r29/final_bok_r29.py:
// DMD 4-step sampler (t = 899/699/499/299), eps from the first 4 output channels, fresh noise between steps,
// best-of-4 by the latent judge, TAESD decode of the pick.
(function (root) {
  const N = 4 * 32 * 32;
  function mulberry32(a) { return function () { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function gaussian(seed) {
    const u = mulberry32(seed >>> 0); let spare = null;
    return function () {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let a; do { a = u(); } while (a <= 1e-12);
      const b = u(), r = Math.sqrt(-2 * Math.log(a)); spare = r * Math.sin(2 * Math.PI * b); return r * Math.cos(2 * Math.PI * b);
    };
  }
  // noise[c][k]: candidate c, step k, each Float32Array(4096). One stream per (seed, candidate).
  function makeNoise(seed, nCand) {
    const out = [];
    for (let c = 0; c < nCand; c++) {
      const g = gaussian((seed * 7919 + c * 104729 + 1) >>> 0), per = [];
      for (let k = 0; k < 4; k++) { const a = new Float32Array(N); for (let i = 0; i < N; i++) a[i] = g(); per.push(a); }
      out.push(per);
    }
    return out;
  }
  const i64 = (ort, v, n) => new ort.Tensor("int64", BigInt64Array.from(Array(n).fill(BigInt(v))), [n]);
  // rec (optional array): receives [input of step 1, x0 after step 1, input of step 2, x0 after step 2, ...] (8 latents)
  // onStep(k, phase): phase "in" before step k runs (its input is rec's last entry), "out" after (its x0 is rec's last entry)
  async function genOne(ort, sess, meta, j, noise, onStep, rec) {
    let x = noise[0], x0 = null; const y = i64(ort, j, 1);
    for (let k = 0; k < meta.ts.length; k++) {
      const a = meta.ab[k], sa = Math.sqrt(a), s1 = Math.sqrt(1 - a);
      if (rec) rec.push(x);
      if (onStep) await onStep(k, "in");
      const out = await sess.run({ x: new ort.Tensor("float32", x, [1, 4, 32, 32]), t: i64(ort, meta.ts[k], 1), y });
      const o = out[sess.outputNames[0]].data; x0 = new Float32Array(N);
      for (let i = 0; i < N; i++) x0[i] = (x[i] - s1 * o[i]) / sa;
      if (rec) rec.push(x0);
      if (k + 1 < meta.ts.length) {
        const b = meta.ab[k + 1], sb = Math.sqrt(b), s2 = Math.sqrt(1 - b), nz = noise[k + 1], xn = new Float32Array(N);
        for (let i = 0; i < N; i++) xn[i] = sb * x0[i] + s2 * nz[i];
        x = xn;
      }
      if (onStep) await onStep(k, "out");
    }
    return x0;
  }
  async function judge(ort, sess, j, cands) {
    const z = new Float32Array(cands.length * N); cands.forEach((c, i) => z.set(c, i * N));
    const out = await sess.run({ z: new ort.Tensor("float32", z, [cands.length, 4, 32, 32]), y: i64(ort, j, cands.length) });
    return Array.from(out[sess.outputNames[0]].data);
  }
  async function decode(ort, sess, lat) {
    const out = await sess.run({ z: new ort.Tensor("float32", lat, [1, 4, 32, 32]) });
    return out[sess.outputNames[0]].data; // 3x256x256, range about -1..1
  }
  function toRGBA(img) {
    const P = 256 * 256, px = new Uint8ClampedArray(P * 4);
    for (let i = 0; i < P; i++) {
      for (let ch = 0; ch < 3; ch++) { const v = Math.max(-1, Math.min(1, img[ch * P + i])); px[i * 4 + ch] = Math.round((v + 1) * 127.5); }
      px[i * 4 + 3] = 255;
    }
    return px;
  }
  root.DogPipe = { N, makeNoise, genOne, judge, decode, toRGBA };
})(typeof globalThis !== "undefined" ? globalThis : this);
