# RescueTwin — Writeup (draft, ~1,450 words)

## The problem we solve

PetFinder.my lists 230k+ animals, but the "Donate Now" button underperforms: donors are asked to fund an abstract cause for animals they have never met. Meanwhile the single most powerful fundraising asset — the donor's *own* pet — sits unused on their camera roll. RescueTwin converts that emotional connection into a measurable, auditable donation.

## The product

A donor uploads a photo of their cat or dog. **On the device**, a MobileNetV3-Large encoder (int8 ONNX, onnxruntime-web, single WASM thread) finds the closest look-alike among the shelter's listed pets — the "rescue twin" — and gates out non-pet photos in the same forward pass via ImageNet dog/cat logits. The twin's campaign page shows an honest predicted wait ("likely 3–9 weeks"), priced in concrete units: **RM 10 = 1 day of care**. The donor funds days, a CSR match pool doubles the gift (RM 50/donor, RM 500/chain caps), and a generated **TwinCard** — side-by-side photo, funded-days progress ring, QR + referral link — gives the donor a one-tap share that pulls the next donor into the match chain.

If a sponsored pet is adopted early, leftover days **roll over** to the longest-waiting pet at the same shelter — disclosed at checkout. Rescuers get an add-a-pet page with live wait prediction and a duplicate-photo guard (embedding cosine ≥ 0.97 → hold for review).

## The data science

**Wait-time model.** `AdoptionSpeed` is not a regression target — its five classes are censored intervals (0 = same week … 4 = never adopted within 100 days). We fit LightGBM multiclass over 23 listing features, calibrated with temperature scaling on out-of-fold margins (dev log-loss 1.3876 → 1.3859, T = 1.11). The class posterior is converted into a piecewise-linear survival curve over day-knots [0,1,8,31,100]; integrating the conditional tail gives **expected remaining days** and P10–P90 quantiles — what donors see as a range, not a false-precision number.

Honesty about signal: OOF quadratic-weighted kappa is 0.31 — AdoptionSpeed is genuinely noisy — which is exactly why the UI sells *ranges* and *units* ("~41 days × RM 10") rather than a single prediction. On the held-out split the modeled P10–P90 interval covers 69.5% of realized waits and expected-days MAE is 31.9d vs 35.9d for the class-prior baseline — we publish both numbers rather than only the flattering one. All splits are `StratifiedGroupKFold` on `RescuerID`, so no rescuer's kennel leaks across folds.

**Twin retrieval.** Rather than train a contrastive model, we validate that ImageNet features already separate look-alikes: L2-normalized MobileNetV3 features → PCA-128 (82% variance) → cosine, evaluated on the held-out split — **same-species P@5 = 0.968** (vs the 0.57 species prior) and same-primary-color P@5 = 0.524, a much harder visual task. The ImageNet dog/cat gate scores the same forward pass (mean p(pet) = 0.63 on real listings). The gallery ships as two int8-quantized shards (1k pets/species, ~128 KB each) ranked by a brute-force dot product in ~1 ms. Deployed-artifact SHA-256s are printed in the notebook so judges can verify the live site serves exactly what the pipeline produced.

**Everything runs in the browser.** The LightGBM model is re-implemented as a ~200-line JSON tree walker verified to bit-exact parity (max error 0.0 on a golden set) — there is no inference server anywhere in the architecture.

## Money flow (demo + production path)

The demo uses a `SimulatedProvider` implementing the same `PaymentProvider` interface as the production adapter (Billplz / ToyyibPay / Stripe MY all support MYR). Decline and abandon outcomes are first-class — a fundraising flow that can't fail isn't honest UX. Every event lands in an append-only, hash-chained ledger verifiable in-browser; rescuer dashboards reconcile the pool nightly. PetFinder.my keeps a transparent ops share (~5%) disclosed at checkout; sponsor funds are ring-fenced from product-driven donations.

## Cost per 1,000 users

| Component | Cost |
|---|---|
| Hosting (static PWA on Cloudflare Pages) | $0 |
| Twin inference + wait model (visitor's device) | $0 |
| Gallery shards + thumbs (CDN) | ~$0.10–0.30 |
| Provider fees (1.5–3% of RM raised) | ~RM 4–18 |

Expected margin: 2% conversion × RM 12 median ≈ **RM 240 per 1,000 visitors** against ~$0.50 total infra — a ~48,000:1 margin that any shelter can afford. The deliberately boring stack is the moat: there is nothing to scale, break, or pay for.

## Viability

- For shelters: zero ops burden (static embed or standalone link), rollover guarantees no "wasted" donations, fraud guard catches duplicate photo reuse.
- For donors: personal (your pet's twin), concrete (days, not dollars), viral (match chains turn sharing into a second donation).
- For PetFinder.my: a donor-acquisition loop that brings *non-adopters* — the millions who already own a pet — into the funnel.
