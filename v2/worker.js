// Worker of the v2 page: the causal v2 loop
// (engine.js) on the step graph with onnxruntime-web (CPU / WebAssembly), given the CQT
// (computed in parallel by helper workers running ../upload/core.js, as in training).  The page
// concatenates core.js, engine.js and this file (with their `export`s removed) into a
// classic worker script; onnxruntime-web's UMD build provides the global `ort`.
importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js');
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = 1;

let session = null, cfg = null, cqt = null, n = 0;

onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'init') {
      cfg = m.cfg;
      session = await ort.InferenceSession.create(new Uint8Array(m.model), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      postMessage({ type: 'ready' });
    } else if (m.type === 'song') {           // the CQT, computed by the page's helper workers
      cqt = m.cqt; n = m.n;
      await generate(m.density);
    } else if (m.type === 'redo') {
      await generate(m.density);
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message || e) });
  }
};

async function generate(density) {
  const t0 = performance.now();
  const r = await runSong(ort, session, cfg, cqt, n, {
    density, onProgress: f => postMessage({ type: 'progress', stage: 'Playing along (causally)', f }),
  });
  let s = 0; for (let t = 0; t < n; t++) s += r.thr[t];
  postMessage({ type: 'done', n, notes: r.notes, thrMean: s / n, seconds: (performance.now() - t0) / 1000 });
}
