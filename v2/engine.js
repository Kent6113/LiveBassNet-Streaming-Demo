// LiveBassNet v2 in the browser: the causal loop of LeanBass._predict_rfb (bassnet/v2/model.py)
// around the exported step graphs (bassnet/v2/web_export.py).  Each call of a graph advances
// the model by cfg.ch frames; after it, the onset rule commits the note starts it can (frame p
// needs frame p + 1), and frame t sees the decisions of frame t - cfg.shift (rhythm feedback).
//
//   automatic  graph model.onnx: z from the band-only prior, on the pitch path only; the onset
//              threshold is automatic (bassnet/v2/autothr.py, cum3b): the notes played since
//              the start track c x density x the onset probability mass since the start.
//   manual     graph model_manual.onnx: the user's z (the pad) on the whole model, as in
//              training; the onset threshold set by hand.
//
// Engine advances on demand (live playback: a little ahead of the playhead), so z, the
// threshold and the density can change while it plays; notes are decoded incrementally
// (bassnet/streaming/jitter.decide with follow=False, the voicing as the gate).  Shared by
// the page's worker and the Node check (scripts/check_v2_web.mjs, through runSong).

export class Engine {
  constructor(ort, session, cfg, cqt, n, mode) {
    Object.assign(this, { ort, session, cfg, cqt, n, mode });
    const S = cfg.semis;
    this.feedNames = new Set(session.inputNames);
    this.lk = new Float32Array(cfg.taus.length * S); this.x88p = null; this.zl = new Float32Array(cfg.zp_taus.length * (S + 1));
    this.sre = new Float32Array(cfg.layers * cfg.d * cfg.n); this.sim = new Float32Array(cfg.layers * cfg.d * cfg.n);
    this.on = new Float32Array(n); this.vo = new Float32Array(n); this.post = new Float32Array(n * S);
    this.ev = new Uint8Array(n); this.av = new Uint8Array(n); this.thrAt = new Float32Array(n);
    this.ra = cfg.rfb_taus.map(t => Math.exp(-1 / (t * 100))); this.rm = new Float64Array(this.ra.length); this.lastEv = -1e4;
    this.thr = cfg.auto.thr0; this.last = -1e9; this.armed = true; this.nxt = cfg.auto.every;
    this.s0 = 0;                                    // next frame to run
    // incremental note decoding
    this.dt = 0; this.alpha = new Float64Array(S).fill(1 / S); this.active = null; this.low = 0; this.dLast = -1e9; this.dArmed = true;
    this.notes = [];
  }

  get frame() { return this.s0; }

  // Run the model up to frame `to` (exclusive, rounded up to a chunk).  p: {density, z: [..],
  // thr} (manual) -- read at every chunk.  Returns the notes started and ended meanwhile.
  async advance(to, p = {}) {
    const { cfg, n, cqt } = this, CH = cfg.ch, SH = cfg.shift, S = cfg.semis, BINS = 264, RD = cfg.rfb_dim;
    const A = cfg.auto, R = cfg.rule, T = (d, dims) => new this.ort.Tensor('float32', d, dims);
    const started = [], ended = [];
    const x = new Float32Array(CH * BINS), rh = new Float32Array(CH * RD), zt = new Float32Array(CH * cfg.manual.latent);
    while (this.s0 < Math.min(to, n)) {
      const s0 = this.s0, e = Math.min(n, s0 + CH), { on, vo, ev, av, post, ra, rm } = this;
      x.fill(0); rh.fill(0);
      for (let t = s0; t < e; t++) {
        x.set(cqt.subarray(t * BINS, (t + 1) * BINS), (t - s0) * BINS);
        const q = t - SH, ok = q >= 0 && av[q] ? 1 : 0, et = ok ? ev[q] : 0, vt = ok ? (vo[q] >= R.voicing ? 1 : 0) : 0;
        for (let k = 0; k < ra.length; k++) rm[k] = ra[k] * rm[k] + (1 - ra[k]) * et;
        if (et > 0) this.lastEv = t;
        const dt = (t - this.lastEv) / 100, o = (t - s0) * RD;
        rh[o] = et * ok; rh[o + 1] = vt * ok; rh[o + 2] = ok;
        for (let k = 0; k < ra.length; k++) rh[o + 3 + k] = Math.log1p(rm[k] * cfg.rfb_taus[k] * 100) * ok;
        rh[o + 3 + ra.length] = Math.exp(-dt / 0.15) * ok; rh[o + 4 + ra.length] = Math.exp(-dt / 0.6) * ok;
      }
      if (this.x88p === null) {                     // the first frame's flux is 0: previous = itself
        this.x88p = new Float32Array(S);
        for (let s = 0; s < S; s++) {               // fold(): semitone s owns bins 3s-1, 3s, 3s+1
          let m = 0; for (let b = 3 * s - 1; b <= 3 * s + 1; b++) if (b >= 0 && b < BINS) m += Math.expm1(Math.max(x[b], 0));
          this.x88p[s] = Math.log1p(m);
        }
      }
      const z = p.z || [0, 0];
      for (let i = 0; i < CH; i++) for (let k = 0; k < z.length; k++) zt[i * z.length + k] = z[k];
      const feeds = {
        x: T(x, [1, CH, BINS]), rhythm: T(rh, [1, CH, RD]), lk: T(this.lk, [1, cfg.taus.length, S]), x88p: T(this.x88p, [1, S]),
        zl: T(this.zl, [1, cfg.zp_taus.length, S + 1]), s_re: T(this.sre, [cfg.layers, cfg.d, cfg.n]),
        s_im: T(this.sim, [cfg.layers, cfg.d, cfg.n]), z: T(zt, [1, CH, cfg.manual.latent]),
      };
      for (const k of Object.keys(feeds)) if (!this.feedNames.has(k)) delete feeds[k];
      const r = await this.session.run(feeds);
      if (e - s0 === CH) {                          // states advance only on full chunks (the song's tail is padding)
        this.lk = r.lk_out.data.slice(); this.x88p = r.x88p_out.data.slice(); this.zl = r.zl_out.data.slice();
        this.sre = r.s_re_out.data.slice(); this.sim = r.s_im_out.data.slice();
      }
      const pd = r.pitch.data, od = r.onset.data, vd = r.voicing.data;
      const thr = this.mode === 'manual' ? (p.thr ?? cfg.manual.thr) : this.thr;
      for (let t = s0; t < e; t++) {
        const i = t - s0;
        on[t] = 1 / (1 + Math.exp(-od[i])); vo[t] = 1 / (1 + Math.exp(-vd[i]));
        let mx = -Infinity; for (let s = 0; s < S; s++) mx = Math.max(mx, pd[i * S + s]);
        let zs = 0; for (let s = 0; s < S; s++) zs += Math.exp(pd[i * S + s] - mx);
        for (let s = 0; s < S; s++) post[t * S + s] = Math.exp(pd[i * S + s] - mx) / zs;
        this.thrAt[t] = thr;
      }
      // the onset rule (bassnet/v2/model.decide_events): frame q = t - 1 starts a note
      for (let t = Math.max(2, s0); t < e; t++) {
        if (on[t] < thr * R.rearm) this.armed = true;
        const q = t - 1;
        const fire = this.armed && on[q] >= thr && on[q] >= on[q - 1] && on[q] > on[t] && q - this.last >= R.min_dist;
        ev[q] = fire && vo[t] >= R.voicing ? 1 : 0;
        if (fire) { this.last = q; this.armed = false; }
      }
      for (let q = Math.max(0, s0 - 1); q < e - 1; q++) av[q] = 1;
      // the automatic threshold, once a second (cumulative since the start, bounded)
      if (this.mode !== 'manual' && e - 1 >= this.nxt) {
        let o = 0, k = 0; for (let t = 0; t < this.nxt; t++) { o += on[t]; k += ev[t]; }
        const target = A.c * (p.density ?? 1) * o;
        this.thr = Math.min(A.hi, Math.max(A.lo, this.thr * Math.pow((k + 1) / (target + 1), A.gain)));
        this.nxt += A.every;
      }
      this.s0 = e;
      this.decode(e === n ? n : e - 1, started, ended);   // ev is final up to e - 2: decide frames < e - 1
    }
    return { started, ended };
  }

  // jitter.decide (follow=False) on frames [this.dt, upTo): a note starts one frame after its
  // onset frame, with the pitch of the causally filtered posterior, and lasts to the next start
  // or to silence (voicing below 0.5, not before min_len frames).
  decode(upTo, started, ended) {
    const { cfg, ev, vo, post, alpha } = this, S = cfg.semis, R = cfg.rule;
    const a = new Float64Array(S);
    for (; this.dt < upTo; this.dt++) {
      const t = this.dt;
      let s = 0;
      for (let k = 0; k < S; k++) { a[k] = post[t * S + k] * (R.stay * alpha[k] + (1 - R.stay) / S); s += a[k]; }
      if (s > 1e-30) for (let k = 0; k < S; k++) alpha[k] = a[k] / s; else alpha.fill(1 / S);
      let m = 0; for (let k = 1; k < S; k++) if (alpha[k] > alpha[m]) m = k;
      this.low = vo[t] < R.voicing ? this.low + 1 : 0;
      let fire = false;
      if (t >= 2) {
        const q = t - 1;
        if (ev[t] < 0.5 * R.rearm) this.dArmed = true;
        fire = this.dArmed && ev[q] >= 0.5 && ev[q] >= ev[q - 1] && ev[q] > ev[t] && q - this.dLast >= R.min_dist;
      }
      if (fire) {
        this.dLast = t - 1; this.dArmed = false;
        if (this.active) { this.active.end = t; ended.push(this.active); this.notes.push(this.active); this.active = null; }
        if (vo[t] >= R.voicing) { this.active = { start: t, pitch: 21 + m }; started.push(this.active); }
      } else if (this.active && this.low >= 1 && t - this.active.start >= R.min_len) {
        this.active.end = t; ended.push(this.active); this.notes.push(this.active); this.active = null;
      }
    }
    if (upTo >= this.n && this.active) { this.active.end = this.n; ended.push(this.active); this.notes.push(this.active); this.active = null; }
  }
}

// The whole song at once (the Node check).
export async function runSong(ort, session, cfg, cqt, n, opts = {}) {
  const eng = new Engine(ort, session, cfg, cqt, n, opts.mode || 'auto');
  const step = 2000;
  for (let f = 0; f < n; f += step) { await eng.advance(f + step, opts); (opts.onProgress || (() => {}))(Math.min(1, (f + step) / n)); }
  return { on: eng.on, vo: eng.vo, post: eng.post, ev: eng.ev, thr: eng.thrAt, notes: eng.notes };
}
