// Worker of the v2 page: the causal v2 loop (engine.js) on the step graphs with
// onnxruntime-web (CPU / WebAssembly), given the CQT (computed in parallel by helper workers
// running ../upload/core.js, as in training).  Live: the page asks it to advance a little
// ahead of the playhead, with the current controls.  The page concatenates core.js,
// engine.js and this file (with their `export`s removed) into a classic worker script;
// onnxruntime-web's UMD build provides the global `ort`.
importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js');
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = 1;

let sessions = null, cfg = null, cqt = null, n = 0, eng = null, gen = 0;

onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'init') {
      cfg = m.cfg;
      const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
      sessions = {
        auto: await ort.InferenceSession.create(new Uint8Array(m.auto), opt),
        manual: await ort.InferenceSession.create(new Uint8Array(m.manual), opt),
      };
      postMessage({ type: 'ready' });
    } else if (m.type === 'song') {
      cqt = m.cqt; n = m.n; eng = null;
      postMessage({ type: 'loaded', n });
    } else if (m.type === 'reset') {          // a fresh run in `mode`, caught up to frame m.to (no playback)
      const my = ++gen;
      eng = new Engine(ort, sessions[m.mode], cfg, cqt, n, m.mode);
      for (let f = 0; f < m.to; f += 400) {
        await eng.advance(Math.min(m.to, f + 400), m.params);
        if (my !== gen) return;                 // superseded by a newer reset
        postMessage({ type: 'progress', f: Math.min(1, (f + 400) / Math.max(1, m.to)) });
      }
      postMessage({ type: 'reset', id: m.id, frame: eng.frame, notes: eng.notes, active: eng.active });
    } else if (m.type === 'advance') {
      if (!eng) return;
      const my = gen;
      const r = await eng.advance(m.to, m.params);
      if (my === gen) postMessage({ type: 'notes', frame: eng.frame, started: r.started, ended: r.ended });
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message || e) });
  }
};
