// Append-only, hash-chained donation ledger (SIMULATED — no money moves).
// Entries: {id, ts, type, petId, shelterId, amountRM, days, fee, synthetic, prevHash, hash}
const STORE_KEY = "rescuetwin.ledger.v1";

async function sha256hex(str) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export class Ledger {
  constructor(storage = localStorage) {
    this.storage = storage;
    try { this.entries = JSON.parse(storage.getItem(STORE_KEY) || "[]"); }
    catch { this.entries = []; }
    this._q = Promise.resolve();
  }

  get last() {
    return this.entries[this.entries.length - 1] || null;
  }

  // Serialized: concurrent appends must not read the same prevHash.
  append(entry) {
    return (this._q = this._q.then(() => this._append(entry)));
  }

  async _append(entry) {
    const prevHash = this.last ? this.last.hash : "GENESIS";
    const full = { id: crypto.randomUUID(), ts: Date.now(), prevHash, synthetic: false, ...entry };
    full.hash = await sha256hex(JSON.stringify({ ...full, hash: undefined }));
    this.entries.push(full);
    this.storage.setItem(STORE_KEY, JSON.stringify(this.entries));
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
