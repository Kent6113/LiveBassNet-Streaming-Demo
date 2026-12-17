// LiveBassNet v2 in the browser: the causal loop of LeanBass._predict_rfb (bassnet/v2/model.py)
// around the exported step graph (bassnet/v2/web_export.py).  Each call of the graph advances
// the model by cfg.ch frames; after it, the onset rule commits the note starts it can (frame p
// needs frame p + 1), and frame t sees the decisions of frame t - cfg.shift (rhythm feedback).
// The onset threshold is automatic (bassnet/v2/autothr.py, variant cum3b): the notes played
// since the start track c x the onset probability mass since the start.  z comes from the
// band-only prior inside the graph, on the pitch path only.  No reference bass is used.
// Shared by the page's worker and the Node check (scripts/check_v2_web.mjs).

export async function runSong(ort, session, cfg, cqt, n, opts = {}) {
  const CH = cfg.ch, SH = cfg.shift, S = cfg.semis, BINS = 264, RD = cfg.rfb_dim;
  const scale = opts.density ?? 1.0;                  // user's density factor on c (1 = calibrated)
  const onProgress = opts.onProgress || (() => {});
  const A = cfg.auto, R = cfg.rule;
  const T = (d, dims) => new ort.Tensor('float32', d, dims);
  // states
  let lk = new Float32Array(cfg.taus.length * S), x88p = null, zl = new Float32Array(cfg.zp_taus.length * (S + 1));
  let sre = new Float32Array(cfg.layers * cfg.d * cfg.n), sim = new Float32Array(cfg.layers * cfg.d * cfg.n);
  // outputs
  const on = new Float32Array(n), vo = new Float32Array(n), lv = new Float32Array(n), post = new Float32Array(n * S);
  const ev = new Uint8Array(n), av = new Uint8Array(n), thrAt = new Float32Array(n);
  // rhythm-feature state (exact recurrences of rhythm_features)
  const ra = cfg.rfb_taus.map(t => Math.exp(-1 / (t * 100)));
  const rm = new Float64Array(ra.length);
  let lastEv = -1e4;
  // decision state
  let thr = A.thr0, last = -1e9, armed = true, nxt = A.every, cumOn = 0, cumEv = 0;
  const x = new Float32Array(CH * BINS), rh = new Float32Array(CH * RD);
  for (let s0 = 0; s0 < n; s0 += CH) {
    const e = Math.min(n, s0 + CH);
    x.fill(0); rh.fill(0);
    for (let t = s0; t < e; t++) {
      x.set(cqt.subarray(t * BINS, (t + 1) * BINS), (t - s0) * BINS);
      const p = t - SH, ok = p >= 0 && av[p] ? 1 : 0, et = ok ? ev[p] : 0, vt = ok ? (vo[p] >= R.voicing ? 1 : 0) : 0;
      for (let k = 0; k < ra.length; k++) rm[k] = ra[k] * rm[k] + (1 - ra[k]) * et;
      if (et > 0) lastEv = t;
      const dt = (t - lastEv) / 100, o = (t - s0) * RD;
      rh[o] = et * ok; rh[o + 1] = vt * ok; rh[o + 2] = ok;
      for (let k = 0; k < ra.length; k++) rh[o + 3 + k] = Math.log1p(rm[k] * cfg.rfb_taus[k] * 100) * ok;
      rh[o + 3 + ra.length] = Math.exp(-dt / 0.15) * ok; rh[o + 4 + ra.length] = Math.exp(-dt / 0.6) * ok;
    }
    if (x88p === null) {                              // the first frame's flux is 0: previous = itself
      x88p = new Float32Array(S);
      for (let s = 0; s < S; s++) {                   // fold(): semitone s owns bins 3s-1, 3s, 3s+1
        let m = 0; for (let b = 3 * s - 1; b <= 3 * s + 1; b++) if (b >= 0 && b < BINS) m += Math.expm1(Math.max(x[b], 0));
        x88p[s] = Math.log1p(m);
      }
    }
    const r = await session.run({
      x: T(x, [1, CH, BINS]), rhythm: T(rh, [1, CH, RD]), lk: T(lk, [1, cfg.taus.length, S]), x88p: T(x88p, [1, S]),
      zl: T(zl, [1, cfg.zp_taus.length, S + 1]), s_re: T(sre, [cfg.layers, cfg.d, cfg.n]), s_im: T(sim, [cfg.layers, cfg.d, cfg.n]),
    });
    if (e - s0 === CH) {                              // states advance only on full chunks (the song's tail is padding)
      lk = r.lk_out.data.slice(); x88p = r.x88p_out.data.slice(); zl = r.zl_out.data.slice();
      sre = r.s_re_out.data.slice(); sim = r.s_im_out.data.slice();
    }
    const pd = r.pitch.data, od = r.onset.data, vd = r.voicing.data, ld = r.level.data;
    for (let t = s0; t < e; t++) {
      const i = t - s0;
      on[t] = 1 / (1 + Math.exp(-od[i])); vo[t] = 1 / (1 + Math.exp(-vd[i])); lv[t] = 1 / (1 + Math.exp(-ld[i]));
      let mx = -Infinity; for (let s = 0; s < S; s++) mx = Math.max(mx, pd[i * S + s]);
      let z = 0; for (let s = 0; s < S; s++) z += Math.exp(pd[i * S + s] - mx);
      for (let s = 0; s < S; s++) post[t * S + s] = Math.exp(pd[i * S + s] - mx) / z;
      thrAt[t] = thr;
    }
    // the onset rule (bassnet/v2/model.decide_events): frame p = t - 1 starts a note
    for (let t = Math.max(2, s0); t < e; t++) {
      if (on[t] < thr * R.rearm) armed = true;
      const p = t - 1;
      const fire = armed && on[p] >= thr && on[p] >= on[p - 1] && on[p] > on[t] && p - last >= R.min_dist;
      ev[p] = fire && vo[t] >= R.voicing ? 1 : 0;
      if (fire) { last = p; armed = false; }
    }
    for (let p = Math.max(0, s0 - 1); p < e - 1; p++) av[p] = 1;
    // the automatic threshold, once a second (cumulative since the start, bounded)
    if (e - 1 >= nxt) {
      let o = 0, k = 0; for (let t = 0; t < nxt; t++) { o += on[t]; k += ev[t]; }
      const target = A.c * scale * o;
      thr = Math.min(A.hi, Math.max(A.lo, thr * Math.pow((k + 1) / (target + 1), A.gain)));
      nxt += A.every;
    }
    if ((s0 / CH) % 250 === 0) onProgress(e / n);
  }
  onProgress(1);
  return { on, vo, lv, post, ev, thr: thrAt, notes: decideNotes(post, vo, ev, n, S, R) };
}

// bassnet/streaming/jitter.decide with follow=False, the note starts given (ev, from the loop
// above), the voicing as the gate: a note starts one frame after its onset frame with the
// pitch of the causally filtered posterior and lasts to the next start or to silence.
export function decideNotes(post, vo, ev, n, S, R) {
  let alpha = new Float64Array(S).fill(1 / S);
  const notes = []; let active = null, low = 0, last = -1e9, armed = true;
  for (let t = 0; t < n; t++) {
    let s = 0; const a = new Float64Array(S);
    for (let k = 0; k < S; k++) { a[k] = post[t * S + k] * (R.stay * alpha[k] + (1 - R.stay) / S); s += a[k]; }
    if (s > 1e-30) for (let k = 0; k < S; k++) alpha[k] = a[k] / s; else alpha.fill(1 / S);
    let m = 0; for (let k = 1; k < S; k++) if (alpha[k] > alpha[m]) m = k;
    low = vo[t] < R.voicing ? low + 1 : 0;
    let fire = false;
    if (t >= 2) {
      const o = ev, p = t - 1;
      if (o[t] < 0.5 * R.rearm) armed = true;
      fire = armed && o[p] >= 0.5 && o[p] >= o[p - 1] && o[p] > o[t] && p - last >= R.min_dist;
    }
    if (fire) {
      last = t - 1; armed = false;
      if (active) { active.end = t; notes.push(active); active = null; }
      if (vo[t] >= R.voicing) active = { start: t, pitch: 21 + m };
    } else if (active && low >= 1 && t - active.start >= R.min_len) {
      active.end = t; notes.push(active); active = null;
    }
  }
  if (active) { active.end = n; notes.push(active); }
  return notes;
}
