// PaymentProvider interface + SimulatedProvider.
// States: create -> pending -> paid | failed | abandoned (idempotent settle).
// Production path: Cloudflare Worker + D1 behind the same interface,
// provider = Billplz/ToyyibPay/Stripe MY with split payouts to verified shelters.

export class SimulatedProvider {
  // feeModel: {pct: 0.015, flat: 0.50} — e.g. FPX-style; net = gross - fee.
  constructor({ pct = 0.015, flat = 0.5 } = {}) {
    this.fee = { pct, flat };
    this.sessions = new Map();
  }

  feeFor(amountRM) {
    return +(amountRM * this.fee.pct + this.fee.flat).toFixed(2);
  }

  async create({ amountRM, petId, shelterId }) {
    const id = crypto.randomUUID();
    this.sessions.set(id, { id, state: "pending", amountRM, petId, shelterId });
    return this.sessions.get(id);
  }

  // outcome: 'success' | 'decline' | 'abandon' — simulates gateway responses.
  async settle(id, outcome) {
    const s = this.sessions.get(id);
    if (!s) throw new Error("unknown session");
    if (s.state !== "pending") return s; // idempotent
    s.state = outcome === "success" ? "paid" : outcome === "decline" ? "failed" : "abandoned";
    if (s.state === "paid") {
      s.feeRM = this.feeFor(s.amountRM);
      s.netToShelterRM = +(s.amountRM - s.feeRM).toFixed(2);
    }
    return s;
  }
}
