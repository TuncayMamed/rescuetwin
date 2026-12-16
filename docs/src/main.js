// RescueTwin SPA — hash router + views. No build step.
import { loadEmbed, embed } from "./ml/embed.js";
import { loadGallery, applyPca, topK } from "./ml/retrieval.js";
import { GbmMulticlass } from "./ml/gbm.js";
import { applyCalibration } from "./ml/calib.js";
import { remaining, waitRange, campaignTarget } from "./ml/waitmath.js";
import { drawTwinCard, shareCard } from "./card/twincard.js";
import { state, loadModels, petProbs, predictedRemainingDays, RM_PER_DAY, saveChains, resetDemo } from "./state.js";
import { newChain, applyMatch, MATCH } from "./pay/match.js";
import { isDuplicate } from "./ml/dupguard.js";

const app = document.getElementById("app");
const BREEDS = await fetch("models/breeds.json").then(r=>r.json()).catch(()=>({}));
// PetFinder StateLabels.csv — code -> name (verified against the dataset)
const STATES = {41336:"Johor",41325:"Kedah",41367:"Kelantan",41401:"Kuala Lumpur",41415:"Labuan",41324:"Melaka",41332:"Negeri Sembilan",41335:"Pahang",41330:"Perak",41380:"Perlis",41327:"Pulau Pinang",41345:"Sabah",41342:"Sarawak",41326:"Selangor",41361:"Terengganu"};

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const petThumb = (id) => `gallery/thumbs/${id}.webp`;
const nav = (h) => (location.hash = h);
const fmtRM = (x) => "RM " + (+x).toFixed(2).replace(/\.00$/, "");

function view(html, { keepScroll = false } = {}) {
  app.innerHTML = html;
  if (!keepScroll) window.scrollTo(0, 0);
}

// ---------- home / upload ----------
async function vHome() {
  const t = state.ledger.totals();
  view(`
  <div class="card"><span class="badge">PetFinder.my · AI Fur Good</span>
    <h1 style="margin:10px 0 6px">Find your pet's <span style="color:var(--acc)">rescue twin</span></h1>
    <p class="mut">Upload a photo of your own cat or dog. On-device AI finds a look-alike shelter pet —
    sponsor its wait, a match pool doubles it, and your TwinCard brings the next donor.</p>
    <p class="mut ok">✓ photo never leaves your device</p>
    <p style="margin-top:10px"><button id="tour">▶ 90-second judge tour</button></p>
  </div>
  <div class="card">
    <div class="drop" id="drop">
      <div class="big">Drop a photo</div>
      <p>or <button class="ghost sm" onclick="document.getElementById('file').click()">browse</button></p>
      <input type="file" id="file" accept="image/*" hidden>
      <p class="mut">no pet? <a href="#/" id="samp">try a sample photo</a> · <a href="#/gallery">browse the gallery</a></p>
    </div>
    <div id="work" class="mut" style="margin-top:10px"></div>
  </div>
  <div class="card grid g3" style="text-align:center">
    <div><div class="big" id="t1">—</div><div class="mut">RM raised (incl. simulated)</div></div>
    <div><div class="big" id="t2">—</div><div class="mut">care-days funded</div></div>
    <div><div class="big" id="t3">${state.pets.size}</div><div class="mut">pets in gallery</div></div>
  </div>
  <p class="mut"><a href="#/method">How it works & costs</a> · <a href="#/ledger">Transparent ledger</a> · <a href="#/add">I'm a rescuer</a></p>`);
  document.getElementById("t1").textContent = fmtRM(t.donatedRM + t.matchedRM);
  document.getElementById("t2").textContent = Math.round(t.daysFunded);
  const file = document.getElementById("file"), drop = document.getElementById("drop"), work = document.getElementById("work");
  const go = async (f) => {
    if (!f) return;
    file.value = ""; // allow re-selecting the same file after an error
    work.innerHTML = `<span class="spin"></span> loading model…`;
    try {
      await loadEmbed();
    } catch (e) {
      work.innerHTML = `<span class="err">Couldn't load the photo model (${esc(e.message)}). Check connection and retry.</span>`;
      return;
    }
    try {
      work.innerHTML = `<span class="spin"></span> finding twins…`;
      const [r] = await Promise.all([embed(f), loadGallery()]);
      if (!r.gate.isPet) {
        work.innerHTML = `<span class="err">We can't clearly see a cat or dog in that photo.</span>
          <button class="ghost sm" id="anyway">it's my pet anyway (${r.gate.species}) →</button>
          <button class="ghost sm" onclick="location.reload()">try another</button>`;
        document.getElementById("anyway").onclick = () => {
          state.pendingTwin = { emb128: applyPca(r.feat960), gate: r.gate, file: f };
          nav("#/twin");
        };
        return;
      }
      state.pendingTwin = { emb128: applyPca(r.feat960), gate: r.gate, file: f };
      nav("#/twin");
    } catch (e) { work.innerHTML = `<span class="err">Couldn't read that image (${esc(e.message)}). Try a JPEG/PNG.</span>`; }
  };
  file.onchange = () => go(file.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); go(e.dataTransfer.files[0]); };
  document.getElementById("samp").onclick = async (e) => {
    e.preventDefault();
    const ids = [...state.pets.keys()];
    nav("#/pet/" + ids[Math.floor(Math.random() * ids.length)]);
  };
  document.getElementById("tour").onclick = () => {
    state.tour = 1;
    const ids = [...state.pets.keys()];
    nav("#/pet/" + ids[Math.floor(Math.random() * ids.length)]);
  };
}

// tour hint bar injected on pet/card pages
function tourBar(step, text) {
  if (!state.tour) return "";
  return `<div class="card" style="border-color:var(--acc)"><b>Judge tour · step ${step}/3</b> — ${text}</div>`;
}

// ---------- twin results ----------
async function vTwin() {
  const tw = state.pendingTwin;
  if (!tw) return nav("#/");
  view(`<div class="card"><div class="big"><span class="spin"></span> searching ${tw.gate.species} gallery…</div></div>`);
  const k = (await topK(tw.emb128, tw.gate.species, 6)).filter((c) => state.pets.has(c.meta.PetID));
  if (!k.length) { view(`<div class="card"><span class="err">no gallery matches — try another photo</span></div>`); return; }
  const render = (mode) => {
    const list = (mode === "need"
      ? [...k].sort((a, b) => remaining(petProbs(state.pets.get(b.meta.PetID)), state.pets.get(b.meta.PetID).daysListed)
                              - remaining(petProbs(state.pets.get(a.meta.PetID)), state.pets.get(a.meta.PetID).daysListed))
      : [...k]).slice(0, 3);
    const cards = list.map((c) => {
      const pet = state.pets.get(c.meta.PetID);
      const p = petProbs(pet);
      const rem = Math.round(remaining(p, pet.daysListed));
      return `<div class="twin" data-pet="${c.meta.PetID}" data-pct="${Math.max(1, Math.round(100 - c.pctRank))}">
        <img src="${petThumb(c.meta.PetID)}" loading="lazy" alt="">
        <div class="in"><b>${esc(c.meta.Name || "Unnamed")}</b>
        <div class="mut">visual match: top ${Math.max(1, Math.round(100 - c.pctRank))}% of gallery · est. wait ~${rem}d</div>
        <div class="mut">${esc(STATES[c.meta.State] || c.meta.State)} · age ${c.meta.Age}mo</div></div>
      </div>`;
    }).join("");
    view(`<div class="card"><div class="big">Your ${tw.gate.species} has rescue twins</div>
      <p class="mut">ranked by visual similarity percentile — cosine over the ${tw.gate.species} gallery</p>
      <div style="margin:8px 0">
        <button class="${mode === "sim" ? "" : "ghost"} sm" data-mode="sim">most similar</button>
        <button class="${mode === "need" ? "" : "ghost"} sm" data-mode="need">longest-waiting matches</button>
      </div></div>
      <div class="grid g3">${cards}</div>
      <div class="card"><button class="ghost" onclick="location.hash='#/'">try another photo</button></div>`);
    document.querySelectorAll(".twin").forEach((el) => (el.onclick = () => {
      tw.pct = +el.dataset.pct;
      tw.petId = el.dataset.pet; // key the match claim to this pet
      nav("#/pet/" + el.dataset.pet);
    }));
    document.querySelectorAll("[data-mode]").forEach((b) => (b.onclick = () => render(b.dataset.mode)));
  };
  render("sim");
}

// ---------- pet / campaign page ----------
async function vPet(id, keepScroll = false) {
  const pet = state.pets.get(id);
  if (!pet) return nav("#/");
  const p = petProbs(pet);
  const r = waitRange(p, pet.daysListed);
  const rem = remaining(p, pet.daysListed);
  const target = campaignTarget(p, pet.daysListed, RM_PER_DAY);
  const fundedRM = pet.daysFunded * RM_PER_DAY;
  const pct = Math.min(100, (pet.daysFunded / Math.max(rem, 1)) * 100);
  const weeks = (x) => (x >= 7 ? `${Math.round(x / 7)} wk` : `${Math.round(x)} d`);
  view(`${tourBar(1, "a real listing's campaign page — estimated wait drives the day-price. Pick an amount below.")}
  <div class="card grid g2">
    <img class="petface" src="${petThumb(id)}" onerror="this.style.display='none'">
    <div>
      <span class="badge">sample data — not a real animal</span>
      <h2>${esc(pet.Name || "Unnamed")}</h2>
      <p class="mut">${pet.Type === 1 ? "Dog" : "Cat"} · ${esc(BREEDS[pet.Breed1] || "breed " + pet.Breed1)} · age ${pet.Age}mo · ${esc(STATES[pet.State] || "")}</p>
      <p>estimated remaining wait: <b>${weeks(r.p10)}–${weeks(r.p90)}</b> <span class="mut">(median ~${weeks(r.p50)} · model range, not a promise)</span></p>
      <p>care cost ~<b>${fmtRM(RM_PER_DAY)}/day</b> → target <b>${fmtRM(target)}</b> <span class="mut">(shelter-set)</span></p>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <p class="mut">${Math.round(pet.daysFunded)} of ~${Math.round(rem)} expected days funded</p>
      ${pet.adopted ? '<p class="ok"><b>ADOPTED — gifts roll to the next waiting pet</b></p>' : ""}
    </div>
  </div>
  ${pet.adopted ? `<div class="card"><div class="big">This one went home — gifts roll to the longest-waiting pet at the same shelter</div></div>` : `
  <div class="card">
    <div class="big">Fund days of care</div>
    <div class="grid g3" style="margin:10px 0">
      ${[10, 20, 50].map((rm) => `<button data-rm="${rm}">${fmtRM(rm)}<br><small>${(rm / RM_PER_DAY).toFixed(1)} day${rm / RM_PER_DAY === 1 ? "" : "s"}</small></button>`).join("")}
    </div>
    <p class="mut">1:1 sponsor match up to RM ${50} per donor · if ${esc(pet.Name || "this pet")} is adopted first, leftover days roll to the next pet at this shelter</p>
  </div>`}
  <div class="card">
    <label>demo only — simulate time passing (updates the conditional estimate, changes nothing else)</label>
    <input type="range" id="days" min="0" max="120" value="${pet.daysListed}">
    <span id="dval" class="mut">${pet.daysListed} days listed</span>
  </div>`, { keepScroll });
  const daysEl = document.getElementById("days");
  daysEl.oninput = (e) => {
    pet.daysListed = +e.target.value;
    document.getElementById("dval").textContent = `${pet.daysListed} days listed`;
  };
  daysEl.onchange = () => vPet(id, true); // full re-render only on release (keeps drag smooth)
  document.querySelectorAll("[data-rm]").forEach((b) => (b.onclick = () => {
    state.payCtx = { petId: id, amountRM: +b.dataset.rm };
    nav("#/pay");
  }));
}

// ---------- checkout ----------
async function vPay() {
  const ctx = state.payCtx;
  const pet = ctx && state.pets.get(ctx.petId);
  if (!ctx || !pet) return nav("#/");
  const days = ctx.amountRM / RM_PER_DAY;
  const ref = state.refChain; // stashed by router when arriving via ?ref=<chainId>
  const fee = state.provider.feeFor(ctx.amountRM);
  view(`${tourBar(2, "simulated checkout — note the honest fee math and the decline/abandon paths.")}
  <div class="card"><div class="big">Checkout — SIMULATED</div>
    <p>${fmtRM(ctx.amountRM)} → ${days.toFixed(1)} care-days for <b>${esc(pet.Name || ctx.petId)}</b></p>
    <table><tr><td>donation</td><td>${fmtRM(ctx.amountRM)}</td></tr>
      <tr><td>gateway fee (est., FPX-style)</td><td>- ${fmtRM(fee)} <span class="mut">(${(100 * fee / ctx.amountRM).toFixed(1)}% eff. — demo assumes the platform absorbs it, so the full amount funds care days)</span></td></tr>
      <tr><td>net to shelter</td><td><b>${fmtRM(ctx.amountRM - fee)}</b></td></tr>
      <tr><td>sponsor match (1:1)</td><td class="ok">+ up to ${fmtRM(ctx.amountRM)}</td></tr></table>
    <p class="mut">funds pool to the verified shelter care fund · rollover disclosed at checkout</p>
    <div style="margin-top:14px">
      <button id="ok">pay ${fmtRM(ctx.amountRM)}</button>
      <button class="ghost" id="decline">simulate decline</button>
      <button class="ghost" id="abandon">simulate abandon</button>
    </div>
    <div id="msg" style="margin-top:10px"></div>
  </div>`);
  const msg = document.getElementById("msg");
  let busy = false;
  const settle = async (outcome) => {
    if (busy) return;
    busy = true;
    ["ok", "decline", "abandon"].forEach((x) => (document.getElementById(x).disabled = true));
    if (pet.adopted) {
      msg.innerHTML = `<span class="err">${esc(pet.Name || "This pet")} was just adopted — nothing charged. Gifts roll to the next waiting pet.</span>`;
      return;
    }
    const sess = await state.provider.create(ctx);
    const s = await state.provider.settle(sess.id, outcome);
    if (s.state !== "paid") {
      msg.innerHTML = `<span class="err">${s.state === "failed" ? "Card declined — try again." : "Checkout abandoned — nothing charged."}</span>`;
      await state.ledger.append({ type: s.state === "failed" ? "decline" : "abandon", petId: ctx.petId, shelterId: pet.RescuerID || "shelter", amountRM: 0 });
      ["ok", "decline", "abandon"].forEach((x) => (document.getElementById(x).disabled = false));
      busy = false;
      return;
    }
    await state.ledger.append({ type: "donation", petId: ctx.petId, shelterId: pet.RescuerID || "shelter", amountRM: ctx.amountRM, days, fee: s.feeRM });
    // match chain — stable donor identity (per-donor cap) + pool match credited as days
    let chain = ref ? state.chains.get(ref) : null;
    if (ref && !chain) chain = { ...newChain(state.donorId), id: ref }; // friend opened the link on another device — keep the chain id
    if (!chain && state.lastChainId) chain = state.chains.get(state.lastChainId); // same donor keeps one chain (caps persist)
    if (!chain) chain = newChain(state.donorId);
    state.chains.set(chain.id, chain);
    // per-donor cap must hold across ALL of this donor's chains, not just this one
    const usedAll = [...state.chains.values()].reduce((a, c) => a + ((c.donorMatch || {})[state.donorId] || 0), 0);
    const m = applyMatch(chain, state.donorId, Math.min(ctx.amountRM, Math.max(0, MATCH.poolCapPerDonorRM - usedAll)));
    saveChains();
    pet.daysFunded += days + m / RM_PER_DAY;
    pet.fundedAt ??= pet.daysListed;
    if (m > 0) await state.ledger.append({ type: "match", petId: ctx.petId, shelterId: pet.RescuerID || "shelter", amountRM: m, days: m / RM_PER_DAY });
    state.lastChainId = chain.id;
    state.payCtx = null;
    state.refChain = null; // consumed
    msg.innerHTML = `<p class="ok big">✓ funded ${days.toFixed(1)} days${m ? ` + RM ${m} matched` : ""}</p>
      <button id="card">create my TwinCard →</button>
      <p class="mut" style="margin-top:8px">chain link: <a href="#/pet/${ctx.petId}?ref=${chain.id}">ref=${chain.id.slice(0, 8)}</a></p>`;
    document.getElementById("card").onclick = () => nav("#/card/" + ctx.petId);
  };
  document.getElementById("ok").onclick = () => settle("success");
  document.getElementById("decline").onclick = () => settle("decline");
  document.getElementById("abandon").onclick = () => settle("abandon");
}

// ---------- twincard ----------
async function vCard(id) {
  const pet = state.pets.get(id);
  if (!pet) return nav("#/");
  const tw = state.pendingTwin;
  const myTw = tw?.petId === id ? tw : null; // match claim only applies to the pet it was made for
  view(`${tourBar(3, "your TwinCard — the shareable receipt carrying the referral QR. Try share/download.")}
  <div class="card"><div class="big">Your TwinCard</div><div id="cw"><span class="spin"></span></div></div>`);
  state.tour = 0; // tour ends on the card
  const cv = document.createElement("canvas");
  let userBmp;
  try {
    if (myTw?.file) userBmp = await createImageBitmap(myTw.file);
    else { userBmp = new Image(); userBmp.src = petThumb(id); await userBmp.decode(); }
  } catch { userBmp = new Image(); }
  const p = petProbs(pet);
  try {
    await drawTwinCard(cv, {
      userImg: userBmp, twinThumbUrl: petThumb(id),
      twin: { name: pet.Name || "Unnamed", p, daysListed: pet.daysListed, pctRank: myTw?.pct ?? null },
      fundedDays: Math.round(pet.daysFunded), targetDays: Math.round(remaining(p, pet.daysListed)),
      chainUrl: location.origin + location.pathname + "#/pet/" + id + "?ref=" + (state.lastChainId || "demo"),
    });
  } catch (e) {
    const cw0 = document.getElementById("cw");
    if (cw0) cw0.innerHTML = `<span class="err">Couldn't draw the card (${esc(e.message)})</span>`;
    return;
  }
  const cw = document.getElementById("cw");
  if (!cw) return; // user navigated away while drawing
  cw.innerHTML = "";
  cv.style.maxWidth = "420px"; cv.style.width = "100%";
  cw.appendChild(cv);
  const btn = document.createElement("button");
  btn.textContent = "share / download";
  btn.style.marginTop = "12px";
  btn.onclick = () => shareCard(cv);
  cw.appendChild(btn);
}

// ---------- rescuer add-pet ----------
async function vAdd() {
  view(`<div class="card"><div class="big">Rescuer: add a pet</div>
    <p class="mut">live wait prediction from the same calibrated model that powers the gallery</p>
    <div class="grid g2">
      <div><label>species</label><select id="type"><option value="1">dog</option><option value="2">cat</option></select></div>
      <div><label>age (months)</label><input id="age" type="number" value="12"></div>
      <div><label>gender</label><select id="gender"><option value="1">male</option><option value="2">female</option><option value="3">mixed</option></select></div>
      <div><label>size</label><select id="size"><option value="1">small</option><option value="2" selected>medium</option><option value="3">large</option><option value="4">xlarge</option></select></div>
      <div><label>fur</label><select id="fur"><option value="1">short</option><option value="2">medium</option><option value="3">long</option></select></div>
      <div><label>vaccinated</label><select id="vacc"><option value="1">yes</option><option value="2">no</option><option value="3">unknown</option></select></div>
      <div><label>sterilized</label><select id="ster"><option value="1">yes</option><option value="2">no</option><option value="3">unknown</option></select></div>
      <div><label>health</label><select id="health"><option value="1">healthy</option><option value="2">minor injury</option><option value="3">serious</option></select></div>
      <div><label>fee (RM)</label><input id="fee" type="number" value="0"></div>
      <div><label>state</label><select id="st">${Object.entries(STATES).map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select></div>
    </div>
    <label>description</label><textarea id="desc" rows="3" placeholder="Sweet rescue looking for a home…"></textarea>
    <label>photo</label><input type="file" id="ph" accept="image/*">
    <div style="margin-top:14px"><button id="go">predict wait & check photo</button></div>
    <div id="out"></div></div>`);
  document.getElementById("go").onclick = async () => {
    const g = (id) => document.getElementById(id).value;
    const desc = g("desc");
    const f = document.getElementById("ph").files[0];
    let photoAmt = f ? 1 : 0, dup = false, gate = null, photoErr = null;
    if (f) {
      try {
        await loadEmbed();
        const [r] = await Promise.all([embed(f), loadGallery()]);
        gate = r.gate;
        dup = await isDuplicate(applyPca(r.feat960), r.gate.species);
      } catch (e2) { photoErr = e2.message; }
    }
    const row = {
      Type: +g("type"), Age: +g("age"), Breed1: 307, Gender: +g("gender"),
      Color1: 1, MaturitySize: +g("size"), FurLength: +g("fur"),
      Vaccinated: +g("vacc"), Dewormed: 3, Sterilized: +g("ster"), Health: +g("health"),
      Quantity: 1, Fee: +g("fee"), State: +g("st"), PhotoAmt: photoAmt, VideoAmt: 0,
      pure_breed: 0, is_free: +g("fee") === 0 ? 1 : 0, n_colors: 1, has_name: 1,
      desc_chars: desc.length, desc_words: desc.split(/\s+/).filter(Boolean).length,
    };
    const p = applyCalibration(state.gbm.raw(row), state.calib);
    const r = waitRange(p, 0);
    const wk = (x) => (x >= 14 ? `${Math.round(x / 7)} wk` : `${Math.max(1, Math.round(x))} d`);
    document.getElementById("out").innerHTML = `
      <div class="card" style="border-color:${dup ? "var(--err)" : "var(--ok)"}">
        ${dup ? `<p class="err"><b>⚠ possible duplicate photo</b> — similarity over threshold. Campaign held for review.</p>` : ""}
        ${gate && !gate.isPet ? `<p class="err">photo doesn't look like a cat/dog</p>` : ""}
        ${photoErr ? `<p class="err">photo check failed (${esc(photoErr)}) — duplicate check unavailable</p>` : ""}
        <p>predicted wait: <b>${wk(r.p10)}–${wk(r.p90)}</b> (median ~${wk(r.p50)}) · expected ${Math.round(remaining(p, 0))} billed days</p>
        <p class="mut">suggested target ≈ ${fmtRM(campaignTarget(p, 0, RM_PER_DAY))} at RM ${RM_PER_DAY}/day</p>
        <div class="mut">P(fast) = ${(p[0] + p[1]).toFixed(2)} · P(long) = ${(p[3] + p[4]).toFixed(2)}</div>
      </div>`;
  };
}

// ---------- gallery / mark-adopted demo ----------
async function vGallery() {
  const pets = [...state.pets.values()].slice(0, 60);
  view(`<div class="card"><div class="big">Gallery</div><p class="mut">click a pet to sponsor · rescuer tools on each card</p></div>
    <div class="grid g3">${pets.map((p) => `
      <div class="twin" data-pet="${p.PetID}">
        <img src="${petThumb(p.PetID)}" loading="lazy">
        <div class="in"><b>${esc(p.Name || "Unnamed")}</b>
        <div class="mut">~${Math.round(remaining(petProbs(p), p.daysListed))}d expected wait · ${Math.round(p.daysFunded)}d funded</div>
        <button class="ghost sm" data-adopt="${p.PetID}">mark adopted (demo)</button></div>
      </div>`).join("")}</div>`);
  document.querySelectorAll(".twin").forEach((el) => (el.onclick = (e) => {
    if (e.target.dataset.adopt) return;
    nav("#/pet/" + el.dataset.pet);
  }));
  document.querySelectorAll("[data-adopt]").forEach((b) => (b.onclick = async (e) => {
    e.stopPropagation();
    const pet = state.pets.get(b.dataset.adopt);
    if (!pet || pet.adopted) return; // idempotent
    pet.adopted = true;
    await state.ledger.append({ type: "adoption", petId: pet.PetID, shelterId: pet.RescuerID || "shelter", amountRM: 0 });
    // rollover: only days funded but not yet consumed by the stay roll over.
    // Consumption = listing days elapsed SINCE first funding (fundedAt), not total listing age.
    const consumed = Math.max(0, pet.daysListed - (pet.fundedAt ?? pet.daysListed));
    const left = Math.max(0, pet.daysFunded - consumed);
    pet.daysFunded = Math.max(0, pet.daysFunded - left);
    if (left > 0) {
      const cand = [...state.pets.values()].filter((q) => !q.adopted && q.PetID !== pet.PetID);
      const byWait = (arr) => arr.sort((a, b2) => predictedRemainingDays(b2) - predictedRemainingDays(a))[0];
      // promise says "same shelter" — prefer RescuerID, fall back to same species
      const next = byWait(cand.filter((q) => q.RescuerID === pet.RescuerID)) || byWait(cand.filter((q) => q.species === pet.species));
      if (next) {
        next.daysFunded += left;
        next.fundedAt ??= next.daysListed;
        await state.ledger.append({ type: "rollover", petId: next.PetID, fromPetId: pet.PetID, shelterId: pet.RescuerID || "shelter", amountRM: 0, days: left });
      } else {
        await state.ledger.append({ type: "rollover_unassigned", petId: null, fromPetId: pet.PetID, shelterId: pet.RescuerID || "shelter", amountRM: 0, days: left });
      }
    }
    vGallery();
  }));
}

// ---------- ledger ----------
async function vLedger() {
  const t = state.ledger.totals();
  const rows = state.ledger.entries.slice(-40).reverse().map((e) => `
    <tr><td>${new Date(e.ts).toLocaleTimeString()}</td><td>${e.type}</td>
    <td>${String(e.petId ?? "").slice(0, 9)}${e.synthetic ? ' <span class="badge">sim</span>' : ""}</td>
    <td>${e.amountRM ? fmtRM(e.amountRM) : "—"}</td><td>${e.days ? e.days.toFixed(1) + "d" : "—"}</td></tr>`).join("");
  view(`<div class="card"><div class="big">Simulated local event ledger</div>
    <p class="mut">append-only, hash-chained — verifies internal event consistency in-browser.
    Production: shared DB + payment webhooks + idempotent disbursement records.</p>
    <div class="grid g3" style="text-align:center">
      <div><div class="big">${fmtRM(t.donatedRM)}</div><div class="mut">donated</div></div>
      <div><div class="big ok">${fmtRM(t.matchedRM)}</div><div class="mut">matched</div></div>
      <div><div class="big">${Math.round(t.daysFunded)}</div><div class="mut">days funded</div></div>
    </div>
    <p style="margin:10px 0"><button class="sm ghost" id="ver">verify chain</button>
    <button class="sm ghost" id="rst">reset demo</button> <span id="vr" class="mut"></span></p>
    <table><tr><th>time</th><th>type</th><th>pet</th><th>RM</th><th>days</th></tr>${rows}</table></div>`);
  document.getElementById("ver").onclick = async () => {
    const r = await state.ledger.verify();
    document.getElementById("vr").textContent = r.ok ? `✓ ${r.n} entries verified` : `✗ broken at ${r.at}`;
  };
  document.getElementById("rst").onclick = () => { resetDemo(); location.reload(); };
}

// ---------- method / costs ----------
async function vMethod() {
  view(`<div class="card"><div class="big">How it works — and what it costs</div>
  <h3 style="margin:12px 0 4px">The loop</h3>
  <ol><li>Upload your pet's photo → <b>on-device</b> MobileNetV3 finds its shelter twin (photo never leaves the device).</li>
  <li>Sponsor the twin's wait in concrete units — RM ${RM_PER_DAY} = 1 day of care, priced by a calibrated LightGBM wait model.</li>
  <li>A CSR match pool doubles gifts (capped); leftover days roll over if the pet is adopted first.</li>
  <li>Your TwinCard carries a referral link — friends match you, the chain compounds.</li></ol>
  <h3 style="margin:12px 0 4px">Honesty box — evidence, assumptions &amp; limits</h3>
  <ul class="mut"><li>All pets are sample listings from the 2019 PetFinder dataset — no real fundraising happens.</li>
  <li>The wait model has modest signal — we show ranges, not promises.</li>
  <li>Checkout + ledger are simulations of the real provider interface (Billplz/ToyyibPay/Stripe MY in production).</li>
  <li>RM10/day and the CSR match pool are stated assumptions, pending shelter validation.</li>
  <li>This is a discovery + care-day funding mechanism — we make no claim donations shorten adoption waits.</li></ul>
  <h3 style="margin:12px 0 4px">Measured results (held-out)</h3>
  <table><tr><th>metric</th><th>baseline</th><th>model</th><th>split</th></tr>
  <tr><td>wait E[T100] MAE</td><td>35.9d prior</td><td><b>31.9d</b> (−11%)</td><td>20% holdout</td></tr>
  <tr><td>80% interval coverage</td><td>—</td><td>0.695</td><td>holdout</td></tr>
  <tr><td>AdoptionSpeed logloss</td><td>uniform</td><td>1.39 (T-calibrated)</td><td>OOF, grouped by rescuer</td></tr>
  <tr><td>AdoptionSpeed QWK</td><td>0</td><td>0.31</td><td>OOF</td></tr>
  <tr><td>retrieval P@5 (same species)</td><td>chance</td><td>0.968</td><td>held-out queries</td></tr>
  <tr><td>retrieval P@5 (same primary color)</td><td>chance</td><td>0.524</td><td>held-out</td></tr></table>
  <p class="mut" style="margin-top:8px">JS inference verified bit-exact vs the Python golden (GBM raw maxErr 0.0).
  Retrieval similarity is a visual-match percentile, not an adoption-compatibility score.
  Limits: labels binned at ~100 days; still-listed pets are right-censored; no human twin-similarity study yet.</p>
  <h3 style="margin:12px 0 4px">Cost per 1,000 users (assumption-driven)</h3>
  <table><tr><th></th><th>low</th><th>base</th><th>high</th></tr>
  <tr><td>infra + compute (this demo)</td><td>$0.10</td><td>$0.30</td><td>$0.50</td></tr>
  <tr><td>production min. (Workers/D1 ledger + gateway fees)</td><td colspan="3">~$3–8 + 1.5–3% of raised volume</td></tr>
  <tr><td>conversion</td><td>0.8% × RM10</td><td>2% × RM12</td><td>4% × RM15</td></tr>
  <tr><td>funds raised</td><td>RM 80</td><td><b>RM 240</b></td><td>RM 600</td></tr></table>
  <p class="mut" style="margin-top:8px">inference runs on visitors' devices — zero server GPU. Gallery shards + thumbs are static CDN files.
  Matched funds come from sponsors, not product-driven donations.</p></div>`);
}

// ---------- router ----------
const routes = {
  "": vHome, "/": vHome, "/twin": vTwin, "/pay": vPay,
  "/ledger": vLedger, "/add": vAdd, "/method": vMethod, "/gallery": vGallery,
};
async function route() {
  const [path, qs] = location.hash.slice(1).split("?");
  const ref = new URLSearchParams(qs || "").get("ref");
  if (ref) state.refChain = ref;
  if (!state.ready) {
    view(`<div class="card"><span class="spin"></span> loading models…</div>`);
    try { await loadModels(); }
    catch (e) {
      view(`<div class="card"><span class="err">Couldn't load the gallery models (${esc(e.message)}). Check your connection and reload.</span></div>`);
      return;
    }
  }
  if (path.startsWith("/pet/")) return vPet(path.slice(5));
  if (path.startsWith("/card/")) return vCard(path.slice(6));
  (routes[path] || vHome)();
}
addEventListener("hashchange", route);
route();
