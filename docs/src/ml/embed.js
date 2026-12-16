// On-device embedding: vendored onnxruntime-web (WASM, numThreads=1 — no COOP/COEP needed).
// Model outputs: feat960 (pooled) + logits1000 (ImageNet). One forward pass drives
// the twin embedding AND the dog/cat gate.
const DOG = [151, 268], CAT = [281, 285]; // ImageNet class ranges
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

let session = null, sessionP = null;
export function loadEmbed(modelUrl = "models/mobilenetv3_224_fp32.onnx") {
  if (!sessionP) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("../../lib/ort/", import.meta.url).href; // absolute — .mjs needs a valid module specifier
    sessionP = ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] })
      .then((s) => (session = s))
      .catch((e) => { sessionP = null; throw e; });
  }
  return sessionP;
}

// Decode -> 224x224 center-crop tensor (resize 256 short side first).
async function decodeToTensor(fileOrBlob) {
  const bmp = await createImageBitmap(fileOrBlob, { imageOrientation: "from-image" });
  const scale = 256 / Math.min(bmp.width, bmp.height);
  const w = Math.round(bmp.width * scale), h = Math.round(bmp.height * scale);
  const cv = document.createElement("canvas");
  cv.width = 224; cv.height = 224;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 224, 224); // transparent pixels -> white, not black
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, (w - 224) / -2, (h - 224) / -2, w, h);
  const { data } = ctx.getImageData(0, 0, 224, 224);
  const f32 = new Float32Array(3 * 224 * 224);
  for (let i = 0; i < 224 * 224; i++) {
    for (let c = 0; c < 3; c++) {
      f32[c * 224 * 224 + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  bmp.close();
  return new ort.Tensor("float32", f32, [1, 3, 224, 224]);
}

function softmax(logits) {
  const m = Math.max(...logits);
  const e = logits.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

export function petGate(logits) {
  const p = softmax(Array.from(logits));
  const sum = (a, b) => p.slice(a, b + 1).reduce((x, y) => x + y, 0);
  const dog = sum(...DOG), cat = sum(...CAT);
  return { dog, cat, isPet: dog + cat >= 0.35, species: dog >= cat ? "dog" : "cat" };
}

// -> {emb128: Float32Array, gate, feat960} — PCA applied in retrieval.js caller.
export async function embed(fileOrBlob) {
  const input = await decodeToTensor(fileOrBlob);
  const out = await session.run({ input });
  return {
    feat960: out.feat960.data,
    logits1000: out.logits1000.data,
    gate: petGate(out.logits1000.data),
  };
}
