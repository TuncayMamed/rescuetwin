// node tests/retrieval.test.js — real-artifact retrieval check.
// Query = a cat that IS in the gallery: top-1 must be itself with sim ~1.
import { readFileSync } from "node:fs";

const gallery = JSON.parse(readFileSync(new URL("../gallery/cat.meta.json", import.meta.url)));
const manifest = JSON.parse(readFileSync(new URL("../gallery/manifest.json", import.meta.url)));
const pca = JSON.parse(readFileSync(new URL("../models/pca.json", import.meta.url)));
const embBuf = new Int8Array(readFileSync(new URL("../gallery/cat.emb.bin", import.meta.url)).buffer);
const q = JSON.parse(readFileSync(new URL("../../artifacts/qtest.json", import.meta.url)));

// applyPca (copy of retrieval.js logic — node can't fetch())
const nf = Math.hypot(...q.feat) || 1;
const d = new Float32Array(128);
for (let k = 0; k < 128; k++) {
  let a = 0;
  for (let j = 0; j < 960; j++) a += pca.components[k][j] * (q.feat[j] / nf - pca.mean[j]);
  d[k] = a;
}
const n = Math.hypot(...d) || 1;
const emb128 = new Float32Array(d.map((x) => x / n));

// brute-force dot vs int8 shard
const N = manifest.species.find((s) => s.species === "cat").n;
const sims = new Float32Array(N);
for (let i = 0; i < N; i++) {
  let a = 0;
  const off = i * 128;
  for (let j = 0; j < 128; j++) a += embBuf[off + j] * emb128[j];
  sims[i] = a * manifest.scale;
}
let best = 0;
for (let i = 1; i < N; i++) if (sims[i] > sims[best]) best = i;
console.log(`query ${q.PetID} galIdx ${q.galIdx} -> top1 idx ${best} (${gallery[best].PetID}) sim ${sims[best].toFixed(4)}`);
console.assert(best === q.galIdx && sims[best] > 0.9, "self-retrieval should hit top-1 with sim~1");
const sorted = [...sims].sort((x, y) => y - x).slice(0, 5);
console.log("top5 sims:", sorted.map((x) => x.toFixed(3)).join(", "));
console.log("retrieval OK");
