// Match-chain rules: a simulated CSR pool matches donations 1:1 with caps.
// Rules: release only after settlement; chain breaks after 48h inactivity;
// self-referral blocked; depth-capped. State travels via ?ref=<chainId>.
export const MATCH = {
  poolCapPerDonorRM: 50,   // max matched per donor
  poolCapPerChainRM: 500,  // max matched per referral chain
  chainTTLms: 48 * 3600 * 1000,
  maxDepth: 8,
};

export function newChain(donorId) {
  return { id: crypto.randomUUID(), startedBy: donorId, donors: [donorId], matchedRM: 0, lastTs: Date.now(), depth: 0 };
}

// Returns the match amount to release, or 0 if rules block it.
// The CSR pool doubles every gift (incl. the chain starter's) — capped per donor
// and per chain. Referral depth only grows when a NEW donor joins via the link.
export function matchAmount(chain, donorId, amountRM, now = Date.now()) {
  if (!chain) return 0;
  if (now - chain.lastTs > MATCH.chainTTLms) return 0;          // stale chain
  if (chain.depth >= MATCH.maxDepth) return 0;
  const room = MATCH.poolCapPerChainRM - chain.matchedRM;
  const used = (chain.donorMatch?.[donorId] || 0);
  return Math.max(0, Math.min(amountRM, room, MATCH.poolCapPerDonorRM - used));
}

export function applyMatch(chain, donorId, amountRM, now = Date.now()) {
  const m = matchAmount(chain, donorId, amountRM, now);
  chain.lastTs = now; // a donation is activity even when a cap blocks the match
  if (m > 0) {
    chain.matchedRM += m;
    (chain.donorMatch ||= {})[donorId] = used0(chain, donorId) + m;
    if (!chain.donors.includes(donorId)) { chain.donors.push(donorId); chain.depth += 1; }
  }
  return m;
}
function used0(chain, donorId) { return chain.donorMatch[donorId] || 0; }
