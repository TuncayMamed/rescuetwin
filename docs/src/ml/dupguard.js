// Duplicate-photo guard: embedding cosine vs the species shard.
// pHash check is evaluated in the notebook; cosine alone ships (validated there).
import { topK } from "./retrieval.js";

const DUP_THRESHOLD = 0.97; // near-identical image

export async function isDuplicate(emb128, species) {
  const hits = await topK(emb128, species, 1);
  return hits.length > 0 && hits[0].sim >= DUP_THRESHOLD;
}
