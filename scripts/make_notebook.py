import json

cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":[l+"\n" for l in s.split("\n")]})
def code(s): cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[l+"\n" for l in s.split("\n")]})

md("""# RescueTwin — end-to-end ML pipeline (PetFinder.my AI Fur Good)

**What this notebook does**

1. Trains a **calibrated wait-time model**: LightGBM over 5 `AdoptionSpeed` buckets → trapezoid survival-curve math → *expected remaining days* and an honest P10–P90 range per pet.
2. Uses **MobileNetV3-Large ImageNet features + PCA-128** for visual "twin" retrieval — validated with same-species P@5 on a rescuer-grouped holdout.
3. Exports every artifact the RescueTwin web app consumes on-device: `gbm.json` (tree dump), `calib.json`, `pet_probs.json`, `pca.json`, int8 gallery shards, 192-px thumbs, and an int8 ONNX twin-encoder.

**Design constraints from the brief**: no live PetFinder.my scraping (2018–19 sample data, labeled as such in the app), inference must be affordable for shelters (everything runs *in the donor's browser* — zero server GPU), and predictions are shown as ranges, not promises.

> Validation hygiene: every split is `StratifiedGroupKFold` on `RescuerID` — no rescuer appears on both sides of a fold, the dominant leakage mode in this dataset.""")

md("""## 0 · Setup & inputs

Two mounted datasets: `datuman/petfinder-adoption-tabular-only-tables` (the competition tabular data, same `train.csv`) and `jgomezromero/petfinder-images` (image mirror).""")

code("""import json, os, re, sys, glob, hashlib, subprocess, itertools

def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
for mod, pkg in [("lightgbm","lightgbm"),("onnxruntime","onnxruntime"),("onnx","onnx"),("onnxscript","onnxscript")]:
    try: __import__(mod)
    except ImportError: pip(pkg)

import numpy as np, pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, log_loss
import lightgbm as lgb

np.random.seed(42)
OUT = "/kaggle/working/artifacts"; os.makedirs(OUT, exist_ok=True)
TAB = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True))
print("TAB:", TAB)

df = pd.read_csv(f"{TAB}/train.csv").dropna(subset=["AdoptionSpeed"]).copy()
df["AdoptionSpeed"] = df.AdoptionSpeed.astype(int)
print("train:", df.shape, "| rescuers:", df.RescuerID.nunique())""")

md("""## 1 · Features — everything must be computable in the browser

The app never sees a server. Features are deliberately boring: listing fields plus three text stats that cost a regex. Categoricals stay raw ints — the JS tree-walker applies the same `decision_type` rules LightGBM does.""")

code("""df["desc_chars"] = df.Description.fillna("").str.len()
df["desc_words"] = df.Description.fillna("").str.split().str.len()
df["has_name"]   = df.Name.notna().astype(int)
df["pure_breed"] = (df.Breed2 == 0).astype(int)
df["is_free"]    = (df.Fee == 0).astype(int)
df["n_colors"]   = (df[["Color1","Color2","Color3"]] != 0).sum(axis=1)

FEATS = ["Type","Age","Breed1","Gender","Color1","MaturitySize","FurLength",
         "Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","State",
         "PhotoAmt","VideoAmt","pure_breed","is_free","n_colors","has_name",
         "desc_chars","desc_words"]
CATS  = ["Type","Breed1","Gender","Color1","MaturitySize","FurLength",
         "Vaccinated","Dewormed","Sterilized","Health","State"]
X = df[FEATS].copy()
for c in CATS: X[c] = X[c].astype("category")
y = df.AdoptionSpeed.values
groups = df.RescuerID.values""")

md("""## 2 · Rescuer-grouped split + baselines

`StratifiedGroupKFold` keeps a rescuer's whole kennel on one side. Baselines: class prior and a get_dummies logistic — if the GBM can't beat a linear model on grouped data it doesn't ship.""")

code("""hold = StratifiedGroupKFold(5, shuffle=True, random_state=42)
dev_i, hold_i = next(hold.split(X, y, groups))
X_dev, X_hold, y_dev, y_hold = X.iloc[dev_i], X.iloc[hold_i], y[dev_i], y[hold_i]
g_dev, g_hold = groups[dev_i], groups[hold_i]
assert not set(g_dev) & set(g_hold)
print(f"dev={len(X_dev)} holdout={len(X_hold)} (0 shared rescuers)")

qwk = lambda yt, yp: cohen_kappa_score(yt, yp, weights="quadratic")
base = {}
prior = np.bincount(y_dev, minlength=5) / len(y_dev)
base["class_prior"] = dict(logloss=log_loss(y_hold, np.tile(prior,(len(y_hold),1))),
                           qwk=qwk(y_hold, np.repeat(prior.argmax(), len(y_hold))))
lr = LogisticRegression(max_iter=2000).fit(pd.get_dummies(X_dev), y_dev)
p_lr = lr.predict_proba(pd.get_dummies(X_hold).reindex(columns=pd.get_dummies(X_dev).columns, fill_value=0))
base["logreg_tabular"] = dict(logloss=log_loss(y_hold, p_lr), qwk=qwk(y_hold, p_lr.argmax(1)))
print(json.dumps(base, indent=1))""")

md("""## 3 · LightGBM with grouped OOF + early stopping""")

code("""params = dict(objective="multiclass", num_class=5, learning_rate=0.05,
              num_leaves=63, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, min_data_in_leaf=30, verbose=-1, seed=42)

skf = StratifiedGroupKFold(5, shuffle=True, random_state=7)
oof = np.zeros((len(X_dev), 5)); iters = []
for tr, va in skf.split(X_dev, y_dev, g_dev):
    tr2, es = next(StratifiedGroupKFold(9, shuffle=True, random_state=1)
                   .split(X_dev.iloc[tr], y_dev[tr], g_dev[tr]))
    dtr = lgb.Dataset(X_dev.iloc[tr].iloc[tr2], y_dev[tr][tr2], categorical_feature=CATS)
    des = lgb.Dataset(X_dev.iloc[tr].iloc[es], y_dev[tr][es], categorical_feature=CATS, reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[des],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = m.predict(X_dev.iloc[va])
    iters.append(m.best_iteration or 1500)
med_it = int(np.median(iters))
oof_ll, oof_qwk = log_loss(y_dev, oof), qwk(y_dev, oof.argmax(1))
print(f"median best_iter={med_it} | OOF logloss={oof_ll:.4f} qwk={oof_qwk:.4f}")""")

md("""## 4 · Calibration — temperature scaling (isotonic compared, not shipped)

AdoptionSpeed is genuinely fuzzy, so calibrated probabilities matter more than the argmax. Temperature on OOF margins; isotonic is fitted and compared on dev.""")

code("""def softmax_T(z, T):
    z = z / T; z -= z.max(1, keepdims=True)
    e = np.exp(z); return e / e.sum(1, keepdims=True)

res = minimize_scalar(lambda T: log_loss(y_dev, softmax_T(oof, T)),
                      bounds=(0.2, 20), method="bounded")
T = float(res.x); oof_temp = softmax_T(oof, T)
print(f"temperature T={T:.3f} -> dev logloss {res.fun:.4f} (uncal {oof_ll:.4f})")

iso = [IsotonicRegression(out_of_bounds="clip").fit(oof_temp[:, k], (y_dev == k)) for k in range(5)]
oof_iso = np.column_stack([iso[k].predict(oof_temp[:, k]) for k in range(5)])
oof_iso /= oof_iso.sum(1, keepdims=True)
print(f"isotonic dev logloss {log_loss(y_dev, oof_iso):.4f}")

final = lgb.train(params, lgb.Dataset(X_dev, y_dev, categorical_feature=CATS), num_boost_round=med_it)
p_hold_raw = final.predict(X_hold)
p_hold = softmax_T(p_hold_raw, T)
base["lgbm_deployed_feats"] = dict(logloss=log_loss(y_hold, p_hold), qwk=qwk(y_hold, p_hold.argmax(1)),
                                   oof_logloss=oof_ll, oof_qwk=oof_qwk)
print("HOLDOUT:", json.dumps(base, indent=1, default=float))""")

md("""## 5 · Probabilities → days of care (the wait math)

`AdoptionSpeed` buckets are **censored intervals**, not durations. The 5-class posterior becomes a piecewise-linear survival curve over knots `[0,1,8,31,100]` days:

- **expected remaining days** = ∫ survival ÷ survival at days-listed (a pet already waiting 30 days is past the fast buckets)
- **P10–P90 range** = the quantiles donors see on the campaign card
- sanity: 80% interval bucket coverage + MAE vs bucket midpoints""")

code("""KNOTS = [0, 1, 8, 31, 100]
def s_knots(p):
    c = np.cumsum(p); return np.array([1, 1-c[0], 1-c[1], 1-c[2], p[4]])
def S(t, s):
    if t >= 100: return s[4]
    for i in range(4):
        if t <= KNOTS[i+1]:
            return s[i]+(s[i+1]-s[i])*(t-KNOTS[i])/(KNOTS[i+1]-KNOTS[i])
    return s[4]
def remaining(p, d):
    s = s_knots(p); sd = S(d, s)
    if d >= 100 or sd < 1e-3: return 30.0
    ts = [d] + [t for t in KNOTS if t > d]
    area = sum((S(ts[i],s)+S(ts[i+1],s))/2*(ts[i+1]-ts[i]) for i in range(len(ts)-1))
    return area/sd
def bucket_of(q):
    for i in range(4):
        if q <= KNOTS[i+1]: return i
    return 4
def quant_rem(p, d, u):
    s = s_knots(p); sd = S(d, s); lo = sd*(1-u)
    if lo <= s[4]: return 100-d
    t = d
    while t < 100:
        i = next(i for i in range(4) if t <= KNOTS[i+1])
        t_next = min(KNOTS[i+1], 100); s_next = S(t_next, s)
        if s_next <= lo:
            return t + (S(t,s)-lo)/(S(t,s)-s_next+1e-12)*(t_next-t)
        t = t_next
    return 100-d

MIDS = [0.5, 4.5, 19.5, 65.5]
e_t100 = np.array([remaining(p, 0) for p in p_hold])
proxy  = np.array([MIDS[min(v,3)] if v < 4 else 100.0 for v in y_hold])
print(f"E[T100] MAE={np.abs(e_t100-proxy).mean():.2f}d vs prior baseline "
      f"{np.abs(np.repeat((prior*np.array(MIDS+[100])).sum(), len(y_hold)) - proxy).mean():.2f}d")
cov = np.mean([bucket_of(quant_rem(p_hold[i],0,0.1)) <= y_hold[i] <= bucket_of(quant_rem(p_hold[i],0,0.9))
               for i in range(len(y_hold))])
print(f"80% interval bucket coverage: {cov:.3f}")

sl = pd.DataFrame({"err": np.abs(e_t100-proxy)})
sl["species"] = X_hold.Type.map({1:"dog",2:"cat"})
sl["age_band"] = pd.cut(X_hold.Age, [-1,2,12,60,255], labels=["baby","young","adult","senior"])
sl["photos"]   = pd.cut(X_hold.PhotoAmt, [-1,0,3,10,100], labels=["0","1-3","4-10","10+"])
for c in ["species","age_band","photos"]:
    print(sl.groupby(c, observed=True).err.agg(["mean","count"]).round(2).to_string())""")

md("""## 6 · Export wait-model artifacts""")

code("""dump = final.dump_model()
gbm = {"num_class":5,"features":FEATS,"cats":CATS,"trees":dump["tree_info"],
       "max_cat_threshold":dump.get("max_cat_threshold",32),
       "pandas_categorical":dump.get("pandas_categorical")}
def w(name, obj):
    b = json.dumps(obj).encode(); open(f"{OUT}/{name}","wb").write(b)
    return hashlib.sha256(b).hexdigest()[:16]

golden = {"input": json.loads(X_hold.head(20).astype(float).to_json(orient="records")),
          "raw": [list(map(float,r)) for r in p_hold_raw[:20]],
          "calibrated": [list(map(float,r)) for r in p_hold[:20]]}
all_probs = np.zeros((len(df), 5))
all_probs[dev_i] = oof_temp
all_probs[hold_i] = p_hold
hashes = {
 "gbm.json": w("gbm.json", gbm),
 "calib.json": w("calib.json", {"T": T}),
 "feature_spec.json": w("feature_spec.json", {"features":FEATS,"cats":CATS,
                        "desc_stats":["desc_chars","desc_words"]}),
 "golden.json": w("golden.json", golden),
 "pet_probs.json": w("pet_probs.json", {pid: list(map(float,r))
                    for pid, r in zip(df.PetID, all_probs)}),
}
print("ARTIFACT HASHES:", json.dumps(hashes, indent=1))""")

md("""## 7 · Twin embeddings — MobileNetV3-Large + PCA-128

No contrastive fine-tuning: ImageNet features already separate breeds/colors well enough for a look-alike demo, and skipping training keeps the story honest and the notebook fast. Validated with same-species P@5 on holdout; the same forward pass also yields the ImageNet dog/cat gate.""")

code("""import torch, torch.nn as nn
import torchvision.models as models
from torchvision import transforms

IMGIDX = {}
for root, _, files in os.walk("/kaggle/input/datasets/jgomezromero/petfinder-images"):
    for fn in files:
        if fn.startswith("._") or not fn.lower().endswith((".jpg",".jpeg",".png")): continue
        m = re.match(r"^([0-9a-z]+)-\\d+\\.(jpe?g|png)$", fn, re.I)
        if m: IMGIDX.setdefault(m.group(1), []).append(os.path.join(root, fn))
print("image index pets:", len(IMGIDX))

def primary(petid):
    g = IMGIDX.get(str(petid).lower())
    if not g: return None
    g.sort()
    one = [p for p in g if p.rsplit("-",1)[-1].startswith("1.")]
    return (one or g)[0]

df["split"] = "dev"; df.loc[df.index[hold_i], "split"] = "holdout"
df["img"] = [primary(p) for p in df.PetID]
have = df[df.img.notna()].copy()
print(f"pets with images: {len(have)}/{len(df)}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT).eval().to(dev)
backbone = nn.Sequential(net.features, net.avgpool, nn.Flatten(1)).eval()
classifier = net.classifier
PRE = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])

feats = np.zeros((len(have),960), np.float32); logits = np.zeros((len(have),1000), np.float32)
paths = have.img.tolist(); idx = 0
for chunk in itertools.batched(range(len(paths)), 64):
    xs = []
    for i in chunk:
        try: xs.append(PRE(Image.open(paths[i]).convert("RGB")))
        except Exception: xs.append(torch.zeros(3,224,224))
    with torch.no_grad():
        f = backbone(torch.stack(xs).to(dev))
        feats[idx:idx+len(xs)] = f.cpu().numpy()
        logits[idx:idx+len(xs)] = classifier(f).cpu().numpy()
    idx += len(xs)
print("feats:", feats.shape)""")

md("""## 8 · Gate stats, PCA, retrieval eval""")

code("""def smax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e/e.sum(-1, keepdims=True)
pr = smax(logits)
p_pet = pr[:,151:269].sum(1) + pr[:,281:286].sum(1)
print("pet-gate: mean p(cat|dog)=%.3f | frac<0.5=%.3f" % (p_pet.mean(), (p_pet<0.5).mean()))

is_dev = (have.split == "dev").values
f_l2 = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
pca = PCA(n_components=128, random_state=42).fit(f_l2[is_dev])
emb = pca.transform(f_l2)
emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
print("PCA explained var:", round(float(pca.explained_variance_ratio_.sum()),3))

qh = np.where(~is_dev)[0]; gi = np.where(is_dev)[0]
G = emb[gi]; meta_g = have.iloc[gi].reset_index(drop=True)
def p_at(k=5, key="Type"):
    hits = []
    for qi in qh[:: max(1, len(qh)//400)]:
        sim = G @ emb[qi]
        top = sim.argsort()[::-1][:k]
        hits.append((meta_g.iloc[top][key].values == have.iloc[qi][key]).mean())
    return float(np.mean(hits))
print(f"holdout retrieval: same-species P@5={p_at(5,'Type'):.3f} same-Color1 P@5={p_at(5,'Color1'):.3f}")""")

md("""## 9 · Export embedding artifacts — int8 gallery, thumbs, ONNX

Gallery ≈ 1k pets/species (dev only), int8-quantized → ~128 KB per shard. The ONNX encoder outputs pooled features **and** ImageNet logits in one pass — one model drives twin search *and* the pet gate.""")

code("""have2 = have[is_dev].copy(); have2["emb_i"] = np.where(is_dev)[0]
gal = (have2.sort_values("PhotoAmt", ascending=False)
       .groupby("Type", group_keys=False).apply(lambda g: g.head(1000)))
gal_idx = gal.emb_i.values.astype(int)
E = emb[gal_idx]
q = np.quantile(np.abs(E).max(1), 0.999) or np.abs(E).max()
Ei = np.clip(np.round(E/(q/127)), -127, 127).astype(np.int8)

os.makedirs(f"{OUT}/gallery", exist_ok=True); manifest = []
for t, name in [(1,"dog"),(2,"cat")]:
    sel = gal.Type.values == t
    Ei[sel].tofile(f"{OUT}/gallery/{name}.emb.bin")
    gal[sel][["PetID","Type","Breed1","Color1","State","Name","Age","PhotoAmt"]].to_json(
        f"{OUT}/gallery/{name}.meta.json", orient="records")
    manifest.append({"species":name,"file":f"{name}.emb.bin","n":int(sel.sum()),"dim":128})
json.dump({"dim":128,"scale":float(q/127),"species":manifest}, open(f"{OUT}/gallery/manifest.json","w"))
print("gallery:", {m["species"]: m["n"] for m in manifest})

os.makedirs(f"{OUT}/gallery/thumbs", exist_ok=True)
n_th = 0
for pid in gal.PetID:
    try:
        im = Image.open(primary(pid)).convert("RGB"); im.thumbnail((192,192))
        im.save(f"{OUT}/gallery/thumbs/{pid}.webp","WEBP",quality=80); n_th += 1
    except Exception: pass
print("thumbs:", n_th)

hashes["pca.json"] = w("pca.json", {"mean":pca.mean_.tolist(),"components":pca.components_.tolist()})

class Wrap(nn.Module):
    def __init__(self):
        super().__init__(); self.f = backbone; self.c = classifier
    def forward(self, x):
        f = self.f(x); return f, self.c(f)
torch.onnx.export(Wrap(), torch.zeros(1,3,224,224,device=dev), f"{OUT}/mobilenetv3_224.onnx",
    input_names=["input"], output_names=["feat960","logits1000"],
    dynamic_axes={"input":{0:"b"},"feat960":{0:"b"},"logits1000":{0:"b"}}, opset_version=17)
print("onnx MB:", round(os.path.getsize(f"{OUT}/mobilenetv3_224.onnx")/1e6,1))
try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(f"{OUT}/mobilenetv3_224.onnx", f"{OUT}/mobilenetv3_224_int8.onnx", weight_type=QuantType.QInt8)
    print("int8 MB:", round(os.path.getsize(f"{OUT}/mobilenetv3_224_int8.onnx")/1e6,1))
except Exception as e: print("quantize failed:", e)

print("ALL HASHES:", json.dumps(hashes, indent=1))
print("DONE")""")

md("""## Appendix — what the web app does with these artifacts

| Artifact | Consumer |
|---|---|
| `gbm.json` + `calib.json` | `gbm.js` — ~200-line LightGBM JSON tree walker (verified against `golden.json`, max error 0) + temperature softmax |
| `pet_probs.json` | gallery cards — calibrated probs per pet |
| `pca.json` + `*.emb.bin` + `*.meta.json` | `retrieval.js` — embed → PCA → L2-norm → brute-force dot vs int8 shard (~ms for 1k) |
| `mobilenetv3_224_int8.onnx` | `embed.js` — onnxruntime-web WASM, 1 thread, photo never leaves the device |
| `thumbs/*.webp` | gallery + TwinCard canvas |

The app is a static PWA (no build step): hash routing, hash-chained localStorage ledger, simulated provider behind a `PaymentProvider` interface, CSR match-pool caps, rollover on adoption, duplicate-photo guard. Funded "days of care" = calibrated expected remaining days × shelter-set daily rate (RM 10).""")

nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
 "language_info":{"name":"python","version":"3"}},"nbformat":4,"nbformat_minor":5}
import os; os.makedirs("notebook", exist_ok=True)
json.dump(nb, open("notebook/rescuetwin_pipeline.ipynb","w"), indent=1)
print("cells:", len(cells))
