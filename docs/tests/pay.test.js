// node tests/pay.test.js — ledger chain integrity, match rules, provider states.
import { Ledger } from "../src/pay/ledger.js";
import { SimulatedProvider } from "../src/pay/provider.js";
import { newChain, applyMatch, MATCH } from "../src/pay/match.js";

const store = new Map();
const storage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) };

const led = new Ledger(storage);
await led.append({ type: "donation", petId: "p1", shelterId: "s1", amountRM: 20, days: 2 });
await led.append({ type: "match", petId: "p1", shelterId: "s1", amountRM: 20, days: 2 });
const v = await led.verify();
console.assert(v.ok && v.n === 2, "ledger verify", v);
// tamper -> must fail
led.entries[0].amountRM = 999;
const v2 = await led.verify();
console.assert(!v2.ok, "tamper detected");
led.entries[0].amountRM = 20;
const t = led.totals();
console.assert(t.donatedRM === 20 && t.matchedRM === 20 && t.daysFunded === 4, "totals", t);

const prov = new SimulatedProvider({ pct: 0.015, flat: 0.5 });
console.assert(Math.abs(prov.feeFor(20) - 0.8) < 1e-9, "fee");
const s = await prov.create({ amountRM: 20, petId: "p1" });
const paid = await prov.settle(s.id, "success");
console.assert(paid.state === "paid" && paid.netToShelterRM === 19.2, "paid", paid);
const again = await prov.settle(s.id, "decline"); // idempotent
console.assert(again.state === "paid", "idempotent");
const s2 = await prov.create({ amountRM: 10, petId: "p1" });
console.assert((await prov.settle(s2.id, "decline")).state === "failed", "decline");

// match rules
const chain = newChain("d0");
console.assert(applyMatch(chain, "d0", 20) === 0, "self-referral blocked");
console.assert(applyMatch(chain, "d1", 60) === MATCH.poolCapPerDonorRM, "donor cap");
console.assert(applyMatch(chain, "d1", 10) === 0, "same donor twice");
let total = chain.matchedRM;
for (let i = 0; i < 20; i++) total += applyMatch(chain, "dx" + i, 100);
console.assert(total <= MATCH.poolCapPerChainRM, "chain cap", total);
console.assert(applyMatch(newChain("z"), "q", 10, Date.now() + MATCH.chainTTLms + 1) === 0, "stale chain");

console.log("pay tests OK");
