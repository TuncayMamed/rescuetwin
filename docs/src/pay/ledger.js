// Append-only, hash-chained donation ledger (SIMULATED — no money moves).
// Entries: {id, ts, type, petId, shelterId, amountRM, days, fee, synthetic, prevHash, hash}
const STORE_KEY = "rescuetwin.ledger.v1";

async function sha256hex(str) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function safeStorage() {
  try {
    localStorage.setItem("__rt_probe", "1");
    localStorage.removeItem("__rt_probe");
    return localStorage;
  } catch {
    const m = new Map();
    return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k) };
  }
}

export class Ledger {
  constructor(storage = safeStorage()) {
    this.storage = storage;
    try { this.entries = JSON.parse(storage.getItem(STORE_KEY) || "[]"); }
    catch { this.entries = []; }
    this._q = Promise.resolve();
  }

  get last() {
    return this.entries[this.entries.length - 1] || null;
  }

  // Serialized: concurrent appends must not read the same prevHash.
  // A failed append must not poison the queue for all later appends.
  append(entry) {
    const run = this._q.then(() => this._append(entry));
    this._q = run.catch(() => {});
    return run;
  }

  async _append(entry) {
    const prevHash = this.last ? this.last.hash : "GENESIS";
    const full = { id: crypto.randomUUID(), ts: Date.now(), prevHash, synthetic: false, ...entry };
    full.hash = await sha256hex(JSON.stringify({ ...full, hash: undefined }));
    const next = [...this.entries, full];
    this.storage.setItem(STORE_KEY, JSON.stringify(next));
    this.entries = next;
    return full;
  }

  async verify() {
    let prev = "GENESIS";
    for (const e of this.entries) {
      if (e.prevHash !== prev) return { ok: false, at: e.id };
      const expect = await sha256hex(JSON.stringify({ ...e, hash: undefined }));
      if (expect !== e.hash) return { ok: false, at: e.id };
      prev = e.hash;
    }
    return { ok: true, n: this.entries.length };
  }

  totals() {
    const t = { donatedRM: 0, matchedRM: 0, real: 0, synthetic: 0, daysFunded: 0 };
    for (const e of this.entries) {
      if (e.type === "donation") { t.donatedRM += e.amountRM; t.daysFunded += e.days || 0; }
      if (e.type === "match") { t.matchedRM += e.amountRM; t.daysFunded += e.days || 0; }
      if (e.synthetic) t.synthetic++; else t.real++;
    }
    return t;
  }

  reset() {
    this.entries = [];
    this.storage.removeItem(STORE_KEY);
  }
}
