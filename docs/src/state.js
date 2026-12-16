// Shared app state: models, gallery, ledger, provider, pet store.
import { Ledger } from "./pay/ledger.js";
import { SimulatedProvider } from "./pay/provider.js";
import { GbmMulticlass } from "./ml/gbm.js";
import { applyCalibration } from "./ml/calib.js";
import { remaining } from "./ml/waitmath.js";

export const RM_PER_DAY = 10;      // shelter-set daily care cost (assumption, configurable)
export const MATCH_POOL = { perDonorRM: 50, perChainRM: 500 };

const CHAIN_KEY = "rescuetwin.chains.v1";

function loadJSON(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function stableDonorId() {
  try {
    let d = localStorage.getItem("rescuetwin.donor");
    if (!d) { d = "donor-" + crypto.randomUUID().slice(0, 8); localStorage.setItem("rescuetwin.donor", d); }
    return d;
  } catch { return "donor-anon"; }
}

export const state = {
  ledger: new Ledger(),
  provider: new SimulatedProvider({ pct: 0.015, flat: 0.5 }),
  gbm: null, calib: null, galleryManifest: null,
  pets: new Map(),          // petId -> enriched meta {..,p:[5],daysFunded,daysListed}
  chains: new Map(loadJSON(CHAIN_KEY, [])),
  donorId: stableDonorId(), // one simulated identity per browser (per-donor caps depend on it)
  pendingTwin: null,        // {emb128, gate, file, pct}
  refChain: null, payCtx: null, lastChainId: null, tour: 0,
  ready: false,
};

export function saveChains() {
  localStorage.setItem(CHAIN_KEY, JSON.stringify([...state.chains.entries()]));
}

export async function loadModels() {
  if (state.ready) return;
  const [gbmJ, calJ, galJ, probsJ] = await Promise.all([
    fetch("models/gbm.json").then((r) => r.json()),
    fetch("models/calib.json").then((r) => r.json()),
    fetch("gallery/manifest.json").then((r) => r.json()),
    fetch("gallery/pet_probs.json").then((r) => r.json()).catch(() => null),
  ]);
  state.gbm = new GbmMulticlass(gbmJ);
  state.calib = calJ;
  state.galleryManifest = galJ;
  // hydrate pet store from both species meta files
  for (const sp of galJ.species) {
    const meta = await fetch(`gallery/${sp.species}.meta.json`).then((r) => r.json());
    for (const m of meta) {
      const p = probsJ?.[m.PetID] || null;
      state.pets.set(m.PetID, {
        ...m, p,
        daysFunded: 0,
        daysListed: Math.floor(Math.random() * 60),   // demo slider default; prod = real listing age
        species: sp.species,
        adopted: false,
      });
    }
  }
  state.ready = true;
}

// Calibrated AdoptionSpeed probs for a pet (OOF probs if shipped, else live GBM).
export function petProbs(pet) {
  if (pet.p) return pet.p;
  const row = {};
  for (const f of state.gbm.features) row[f] = pet[f] ?? NaN;
  return applyCalibration(state.gbm.raw(row), state.calib);
}

export function predictedRemainingDays(pet) {
  return remaining(petProbs(pet), pet.daysListed || 0);
}
