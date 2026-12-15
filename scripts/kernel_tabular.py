# PetFinder AI Fur Good — Stage A: tabular wait-time pipeline (CPU)
# Runs on Kaggle kernels. Input: datuman/petfinder-adoption-tabular-only-tables
import json, os, sys, hashlib, subprocess

def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

for mod, pkg in [("lightgbm", "lightgbm"), ("onnx", "onnx")]:
    try:
        __import__(mod)
    except ImportError:
        pip(pkg)

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, log_loss

np.random.seed(42)
OUT = "/kaggle/working/artifacts"
os.makedirs(OUT, exist_ok=True)

# discover mounted inputs
import glob
print("INPUT TREE:")
for p in sorted(glob.glob("/kaggle/input/**", recursive=True))[:50]:
    print("  ", p)
IN = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True))
print("IN =", IN)

# ---------- 1. load ----------
df = pd.read_csv(f"{IN}/train.csv")
breeds = pd.read_csv(f"{IN}/PetFinder-BreedLabels.csv")
print("train:", df.shape, "| rescuers:", df.RescuerID.nunique())
df = df.dropna(subset=["AdoptionSpeed"]).copy()
df["AdoptionSpeed"] = df.AdoptionSpeed.astype(int)

# ---------- 2. browser-computable features ----------
def desc_stats(s):
    s = s.fillna("")
    return s.str.len(), s.str.split().str.len().fillna(0)

df["desc_chars"], df["desc_words"] = desc_stats(df.Description)
df["has_name"] = df.Name.notna().astype(int)
df["pure_breed"] = (df.Breed2 == 0).astype(int)
df["is_free"] = (df.Fee == 0).astype(int)
df["n_colors"] = (df[["Color1","Color2","Color3"]] != 0).sum(axis=1)

FEATS = ["Type","Age","Breed1","Gender","Color1","MaturitySize","FurLength",
         "Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","State",
         "PhotoAmt","VideoAmt","pure_breed","is_free","n_colors","has_name",
         "desc_chars","desc_words"]
CATS = ["Type","Breed1","Gender","Color1","MaturitySize","FurLength",
        "Vaccinated","Dewormed","Sterilized","Health","State"]
X = df[FEATS].copy()  # ints stay ints -> LightGBM treats them as cat codes directly
y = df.AdoptionSpeed.values
groups = df.RescuerID.values

# ---------- 3. splits ----------
hold = StratifiedGroupKFold(5, shuffle=True, random_state=42)
dev_i, hold_i = next(hold.split(X, y, groups))
X_dev, X_hold, y_dev, y_hold = X.iloc[dev_i], X.iloc[hold_i], y[dev_i], y[hold_i]
g_dev, g_hold = groups[dev_i], groups[hold_i]
assert not set(g_dev) & set(g_hold)
print(f"dev={len(X_dev)} holdout={len(X_hold)} (0 shared rescuers)")

def qwk(yt, yp):
    return cohen_kappa_score(yt, yp, weights="quadratic")

# ---------- 4. baselines (holdout) ----------
base = {}
prior = np.bincount(y_dev, minlength=5) / len(y_dev)
base["class_prior"] = dict(logloss=log_loss(y_hold, np.tile(prior,(len(y_hold),1))),
                            qwk=qwk(y_hold, np.repeat(prior.argmax(), len(y_hold))))
lr = LogisticRegression(max_iter=2000).fit(pd.get_dummies(X_dev), y_dev)
p = lr.predict_proba(pd.get_dummies(X_hold).reindex(columns=pd.get_dummies(X_dev).columns, fill_value=0))
base["logreg_tabular"] = dict(logloss=log_loss(y_hold, p), qwk=qwk(y_hold, p.argmax(1)))

params = dict(objective="multiclass", num_class=5, learning_rate=0.05,
              num_leaves=63, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, min_data_in_leaf=30, verbose=-1, seed=42)

def fit_lgbm(Xtr, ytr, n_est):
    return lgb.train(params, lgb.Dataset(Xtr, ytr, categorical_feature=CATS),
                     num_boost_round=n_est)

# ---------- 5. OOF with inner ES ----------
skf = StratifiedGroupKFold(5, shuffle=True, random_state=7)
oof = np.zeros((len(X_dev), 5)); oof_m = np.zeros((len(X_dev), 5)); iters = []
for tr, va in skf.split(X_dev, y_dev, g_dev):
    tr2, es = next(StratifiedGroupKFold(9, shuffle=True, random_state=1)
                   .split(X_dev.iloc[tr], y_dev[tr], g_dev[tr]))
    dtr = lgb.Dataset(X_dev.iloc[tr].iloc[tr2], y_dev[tr][tr2], categorical_feature=CATS)
    des = lgb.Dataset(X_dev.iloc[tr].iloc[es], y_dev[tr][es], reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[des],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = m.predict(X_dev.iloc[va])
    oof_m[va] = m.predict(X_dev.iloc[va], raw_score=True)
    iters.append(m.best_iteration or 1500)
med_it = int(np.median(iters))
print("median best_iter:", med_it)
oof_ll = log_loss(y_dev, oof); oof_qwk = qwk(y_dev, oof.argmax(1))
print(f"OOF raw: logloss={oof_ll:.4f} qwk={oof_qwk:.4f}")

# ---------- 6. calibration (on margins) ----------
def softmax_T(z, T):
    z = z / T; z -= z.max(1, keepdims=True)
    e = np.exp(z); return e / e.sum(1, keepdims=True)

res = minimize_scalar(lambda T: log_loss(y_dev, softmax_T(oof_m, T)),
                      bounds=(0.1, 20), method="bounded")
T = float(res.x)
# guard: if the optimum sits at a bound or is worse than uncalibrated, ship T=1
if abs(T - 1) < 1e-6 or res.fun > log_loss(y_dev, softmax_T(oof_m, 1)):
    T = 1.0
oof_temp = softmax_T(oof_m, T)
print(f"temperature T={T:.3f} -> dev logloss {res.fun:.4f} (uncal {log_loss(y_dev, softmax_T(oof_m,1)):.4f})")

iso = []
for k in range(5):
    r = IsotonicRegression(out_of_bounds="clip").fit(oof_temp[:, k], (y_dev == k))
    iso.append(r)
oof_iso = np.column_stack([r.predict(oof_temp[:, k]) for k, r in enumerate(iso)])
oof_iso /= oof_iso.sum(1, keepdims=True)
print(f"isotonic dev logloss {log_loss(y_dev, oof_iso):.4f}")
# ship temperature-only calibrator (smoother; isotonic kept for reporting)
cal = lambda z: softmax_T(z, T)

# ---------- 7. final model on all dev ----------
final = fit_lgbm(X_dev, y_dev, med_it)
m_hold = final.predict(X_hold, raw_score=True)
p_hold_iso = cal(m_hold)
base["lgbm_deployed_feats"] = dict(
    logloss=log_loss(y_hold, p_hold_iso), qwk=qwk(y_hold, p_hold_iso.argmax(1)),
    oof_logloss=oof_ll, oof_qwk=oof_qwk)
print("HOLDOUT:", json.dumps(base, indent=1, default=float))

# ---------- 8. wait-days math (mirrors JS waitmath.js) ----------
KNOTS = [0, 1, 8, 31, 100]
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
MIDS = [0.5, 4.5, 19.5, 65.5]
e_t100 = np.array([remaining(p, 0) for p in p_hold_iso])
proxy = np.array([MIDS[min(yv,3)] if yv < 4 else 100.0 for yv in y_hold])
mae = np.abs(e_t100 - proxy).mean()
prior_exp = np.repeat((prior*np.array(MIDS+[100])).sum(), len(y_hold))
mae0 = np.abs(prior_exp - proxy).mean()
print(f"E[T100] MAE={mae:.2f}d vs prior baseline {mae0:.2f}d")

# interval coverage in bucket terms
def bucket_of(q):  # quantile day -> bucket idx
    for i in range(4):
        if q <= KNOTS[i+1]: return i
    return 4
def quant_rem(p, d, u):
    s = s_knots(p); sd = S(d, s)
    lo = sd*(1-u)
    if lo <= s[4]: return 100-d
    t = d
    while t < 100:
        t_next = next(k for k in KNOTS if k > t)
        s_next = S(t_next, s)
        if s_next <= lo:
            s_t = S(t, s)
            return t + (s_t-lo)/(s_t-s_next+1e-12)*(t_next-t)
        t = t_next
    return 100-d
cov = np.mean([bucket_of(quant_rem(p_hold_iso[i],0,0.1)) <= y_hold[i] <= bucket_of(quant_rem(p_hold_iso[i],0,0.9))
               for i in range(len(y_hold))])
print(f"80% interval bucket coverage: {cov:.3f}")

# ---------- 9. error slices ----------
sl = pd.DataFrame({"y":y_hold, "E":e_t100, "err":np.abs(e_t100-proxy)})
sl["species"] = X_hold.Type.map({1:"dog",2:"cat"})
sl["age_band"] = pd.cut(X_hold.Age, [-1,2,12,60,255], labels=["baby","young","adult","senior"])
sl["photos"] = pd.cut(X_hold.PhotoAmt, [-1,0,3,10,100], labels=["0","1-3","4-10","10+"])
for c in ["species","age_band","photos"]:
    print(sl.groupby(c, observed=True).err.agg(["mean","count"]).round(2).to_string())

# ---------- 10. export artifacts ----------
dump = final.dump_model()

def prune(n):
    if "leaf_value" in n:
        return {"leaf_value": n["leaf_value"]}
    out = {"split_feature": n["split_feature"], "decision_type": n["decision_type"],
           "threshold": n["threshold"], "default_left": n["default_left"],
           "missing_type": n["missing_type"],
           "left_child": prune(n["left_child"]), "right_child": prune(n["right_child"])}
    return out

gbm = {"num_class": 5, "features": FEATS, "cats": CATS,
       "trees": [{"tree_structure": prune(t["tree_structure"])} for t in dump["tree_info"]]}
def w(name, obj):
    b = json.dumps(obj, separators=(",", ":")).encode(); open(f"{OUT}/{name}","wb").write(b)
    return hashlib.sha256(b).hexdigest()[:16]
calib = {"T":T}  # temperature-only; isotonic evaluated in notebook, not shipped
golden_in = X_hold.head(20).copy()
nan_row = golden_in.iloc[0].copy(); nan_row["PhotoAmt"] = np.nan; nan_row["desc_chars"] = np.nan
golden_in = pd.concat([golden_in, nan_row.to_frame().T], ignore_index=True)
raw_scores = final.predict(golden_in, raw_score=True)
probs_cal = cal(raw_scores)
golden = {"input": json.loads(golden_in.to_json(orient="records")),
          "raw": [list(map(float,r)) for r in raw_scores],
          "calibrated": [list(map(float,r)) for r in probs_cal]}

# per-pet calibrated probs for gallery (OOF for dev, model preds for holdout)
pet_p_dev = cal(oof_m)
pet_p_hold = p_hold_iso
pet_probs = {pid: [round(float(x),4) for x in p] for pid, p in zip(df.iloc[dev_i].PetID, pet_p_dev)}
pet_probs.update({pid: [round(float(x),4) for x in p] for pid, p in zip(df.iloc[hold_i].PetID, pet_p_hold)})
json.dump(pet_probs, open(f"{OUT}/pet_probs.json","w"))
hashes = {
 "gbm.json": w("gbm.json", gbm),
 "calib.json": w("calib.json", calib),
 "feature_spec.json": w("feature_spec.json", {"features":FEATS,"cats":CATS,"desc_stats":["desc_chars","desc_words"]}),
 "golden.json": w("golden.json", golden),
}
print("ARTIFACT HASHES:", json.dumps(hashes, indent=1))
print("DONE")
