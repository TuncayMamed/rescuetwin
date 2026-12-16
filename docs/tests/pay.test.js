// node tests/pay.test.js — ledger chain integrity, match rules, provider states.
import assert from "node:assert/strict";
import { Ledger } from "../src/pay/ledger.js";
import { SimulatedProvider } from "../src/pay/provider.js";
import { newChain, applyMatch, MATCH } from "../src/pay/match.js";

const store = new Map();
const storage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) };

const led = new Ledger(storage);
await led.append({ type: "donation", petId: "p1", shelterId: "s1", amountRM: 20, days: 2 });
await led.append({ type: "match", petId: "p1", shelterId: "s1", amountRM: 20, days: 2 });
const v = await led.verify();
assert(v.ok && v.n === 2, "ledger verify", v);
// tamper -> must fail
led.entries[0].amountRM = 999;
const v2 = await led.verify();
assert(!v2.ok, "tamper detected");
led.entries[0].amountRM = 20;
const t = led.totals();
assert(t.donatedRM === 20 && t.matchedRM === 20 && t.daysFunded === 4, "totals", t);

const prov = new SimulatedProvider({ pct: 0.015, flat: 0.5 });
assert(Math.abs(prov.feeFor(20) - 0.8) < 1e-9, "fee");
const s = await prov.create({ amountRM: 20, petId: "p1" });
const paid = await prov.settle(s.id, "success");
assert(paid.state === "paid" && paid.netToShelterRM === 19.2, "paid", paid);
const again = await prov.settle(s.id, "decline"); // idempotent
assert(again.state === "paid", "idempotent");
const s2 = await prov.create({ amountRM: 10, petId: "p1" });
assert((await prov.settle(s2.id, "decline")).state === "failed", "decline");

// match rules — pool doubles every gift; per-donor & per-chain caps; depth grows on new donors
const chain = newChain("d0");
assert(applyMatch(chain, "d0", 20) === 20, "starter gift matched");
assert(applyMatch(chain, "d0", 40) === 30, "per-donor cap remainder", chain.donorMatch.d0);
assert(applyMatch(chain, "d0", 10) === 0, "per-donor cap exhausted");
assert(chain.depth === 0, "self gift adds no referral depth");
assert(applyMatch(chain, "d1", 60) === MATCH.poolCapPerDonorRM, "donor cap");
assert(applyMatch(chain, "d1", 10) === 0, "same donor twice");
assert(chain.depth === 1, "new donor adds depth");
let total = chain.matchedRM;
for (let i = 0; i < 20; i++) total += applyMatch(chain, "dx" + i, 100);
assert(total <= MATCH.poolCapPerChainRM, "chain cap", total);
assert(applyMatch(newChain("z"), "q", 10, Date.now() + MATCH.chainTTLms + 1) === 0, "stale chain");

// concurrent appends keep the hash chain intact
const led2 = new Ledger(storage);
await Promise.all([...Array(10)].map((_, i) => led2.append({ type: "donation", petId: "p" + i, amountRM: 1, days: 0.1 })));
assert((await led2.verify()).ok, "concurrent append chain intact");

console.log("pay tests OK");
