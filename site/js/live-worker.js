/* Runs our ViT-Tiny with ONNX Runtime Web in a background thread, so the page never freezes.
   Tries the graphics card first (WebGPU), then plain WebAssembly. */
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
let sess = null, ep = null;

function loadOrt(preferCpu) {
  if (typeof ort !== "undefined") return;
  const gpu = !preferCpu && !!(self.navigator && navigator.gpu);
  try { importScripts(ORT + (gpu ? "ort.webgpu.min.js" : "ort.min.js")); }
  catch (e) { importScripts(ORT + "ort.min.js"); }
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") {
      loadOrt(m.prefer === "wasm");
      if (sess) { try { await sess.release(); } catch (err) {} sess = null; }
      const bytes = new Uint8Array(m.model);
      const gpuOk = m.prefer !== "wasm" && self.navigator && navigator.gpu && typeof ort.env.webgpu !== "undefined";
      const tries = gpuOk ? [["webgpu"], ["wasm"]] : [["wasm"]];
      let last = null;
      for (const list of tries) {
        try {
          sess = await ort.InferenceSession.create(bytes, { executionProviders: list });
          await sess.run({ frames: new ort.Tensor("float32", new Float32Array(3 * 128 * 64), [1, 3, 128, 64]) });   // warm-up
          ep = list[0];
          break;
        } catch (err) { last = err; sess = null; }
      }
      if (!sess) throw last || new Error("no backend");
      self.postMessage({ id: m.id, type: "loaded", ep });
    } else if (m.type === "run") {
      const t0 = performance.now();
      const r = await sess.run({ frames: new ort.Tensor("float32", new Float32Array(m.data), [m.n, 3, 128, 64]) });
      const out = new Float32Array(await r.fingerprint.getData());
      self.postMessage({ id: m.id, type: "out", data: out.buffer, D: out.length / m.n, ms: performance.now() - t0 }, [out.buffer]);
    }
  } catch (err) {
    self.postMessage({ id: m.id, type: "error", message: String((err && err.message) || err) });
  }
};
