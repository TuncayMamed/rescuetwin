// Gallery retrieval: PCA -> L2-normalize -> int8 shard -> brute-force dot (ms-fast).
let manifest = null, pca = null;
const shards = {}; // species -> {emb: Int8Array, meta: [], scale, n}

export async function loadGallery(base = "gallery/") {
  [manifest, pca] = await Promise.all([
    fetch(base + "manifest.json").then((r) => r.json()),
    fetch("models/pca.json").then((r) => r.json()),
  ]);
  return manifest;
}

async function ensureLoaded() {
  if (!manifest || !pca) await loadGallery();
}

async function loadShard(species) {
  if (shards[species]) return shards[species];
  const sp = manifest.species.find((s) => s.species === species);
  const [buf, meta] = await Promise.all([
    fetch(`gallery/${sp.file}`).then((r) => { if (!r.ok) throw new Error(`shard ${r.status}`); return r.arrayBuffer(); }),
    fetch(`gallery/${species}.meta.json`).then((r) => r.json()),
  ]);
  if (buf.byteLength !== sp.n * sp.dim) throw new Error(`shard size mismatch: ${buf.byteLength} != ${sp.n * sp.dim}`);
  if (meta.length !== sp.n) throw new Error(`meta length mismatch: ${meta.length} != ${sp.n}`);
  shards[species] = { emb: new Int8Array(buf), meta, scale: manifest.scale, n: sp.n };
  return shards[species];
}

export function applyPca(feat960) {
  if (!pca) throw new Error("call loadGallery() first");
  // kernel fit PCA on L2-normalized features — normalize input the same way
  const nf = Math.hypot(...feat960) || 1;
  const d = new Float32Array(128);
  for (let k = 0; k < 128; k++) {
    let a = 0;
    for (let j = 0; j < 960; j++) a += pca.components[k][j] * (feat960[j] / nf - pca.mean[j]);
    d[k] = a;
  }
  const n = Math.hypot(...d) || 1;
  return new Float32Array(d.map((x) => x / n));
}

// topK twins in a species shard; returns [{meta, sim, pctRank}]
export async function topK(emb128, species, k = 3) {
  await ensureLoaded();
  const { emb, meta, scale, n } = await loadShard(species);
  const sims = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let a = 0;
    const off = i * 128;
    for (let j = 0; j < 128; j++) a += emb[off + j] * emb128[j];
    sims[i] = a * scale; // int8 emb already l2-normalized pre-quantize
  }
  const idx = [...sims.keys()].sort((a, b) => sims[b] - sims[a]).slice(0, k);
  const sorted = Float32Array.from(sims).sort();
  return idx.map((i) => ({
    meta: meta[i],
    sim: sims[i],
    pctRank: Math.round((sorted.findIndex((v) => v >= sims[i]) / n) * 100),
  }));
}
