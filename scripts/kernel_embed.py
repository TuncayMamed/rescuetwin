# PetFinder AI Fur Good — Stage B: twin-encoder embeddings (GPU)
# Inputs: jgomezromero/petfinder-images (competition-structure mirror) + datuman tabular.
# Outputs: MobileNetV3 ONNX (feat960 + logits1000), int8 gallery bins, PCA, retrieval eval.
import json, os, sys, glob, hashlib, subprocess

def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

for mod, pkg in [("onnxruntime", "onnxruntime"), ("onnx", "onnx"), ("onnxscript", "onnxscript")]:
    try:
        __import__(mod)
    except ImportError:
        pip(pkg)

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold

np.random.seed(42); torch.manual_seed(42)
OUT = "/kaggle/working/artifacts"; os.makedirs(OUT, exist_ok=True)
IMGDIR = next(d for d in glob.glob("/kaggle/input/**/train_images", recursive=True))
TAB = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True))
print("IMGDIR:", IMGDIR, "| TAB:", TAB)

# recursive petid -> image paths index (handles flat, subdir, sorted layouts; skips macOS ._ junk)
import re
IMGIDX = {}
DROOT = next(d for d in glob.glob("/kaggle/input/datasets/*/*", recursive=False) if "image" in d.lower() or os.path.exists(f"{d}/petfinder-adoption-prediction"))
for root, _, files in os.walk("/kaggle/input/datasets/jgomezromero/petfinder-images"):
    for fn in files:
        if fn.startswith("._") or not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        m = re.match(r"^([0-9a-z]+)-\d+\.(jpe?g|png)$", fn, re.I)
        if m:
            IMGIDX.setdefault(m.group(1), []).append(os.path.join(root, fn))
print("image index pets:", len(IMGIDX))

df = pd.read_csv(f"{TAB}/train.csv").dropna(subset=["AdoptionSpeed"])
df["AdoptionSpeed"] = df.AdoptionSpeed.astype(int)

# same split as stage A
y = df.AdoptionSpeed.values; groups = df.RescuerID.values
hold = StratifiedGroupKFold(5, shuffle=True, random_state=42)
dev_i, hold_i = next(hold.split(np.zeros(len(df)), y, groups))
df["split"] = "dev"; df.loc[df.index[hold_i], "split"] = "holdout"

# ---------- MobileNetV3-Large: features + logits ----------
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)
weights = models.MobileNet_V3_Large_Weights.DEFAULT
net = models.mobilenet_v3_large(weights=weights).eval().to(dev)
backbone = nn.Sequential(net.features, net.avgpool, nn.Flatten(1)).eval()  # 960-d
classifier = net.classifier  # 960 -> 1000 logits

PRE = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def primary(petid):
    g = IMGIDX.get(str(petid).lower())
    if not g:
        return None
    g.sort()
    one = [p for p in g if p.rsplit("-", 1)[-1].startswith("1.")]
    return (one or g)[0]

df["img"] = [primary(p) for p in df.PetID]
have = df[df.img.notna()]
print(f"pets with images: {len(have)}/{len(df)}")

def batches(iterable, n):
    it = iter(iterable)
    while (b := list(__import__('itertools').islice(it, n))):
        yield b
import itertools

feats = np.zeros((len(have), 960), np.float32)
logits = np.zeros((len(have), 1000), np.float32)
paths = have.img.tolist()
idx = 0
for chunk in batches(range(len(paths)), 128):
    xs = []
    for i in chunk:
        try:
            xs.append(PRE(Image.open(paths[i]).convert("RGB")))
        except Exception:
            xs.append(torch.zeros(3,224,224))
    x = torch.stack(xs).to(dev)
    with torch.no_grad():
        f = backbone(x); feats[idx:idx+len(xs)] = f.cpu().numpy()
        logits[idx:idx+len(xs)] = classifier(f).cpu().numpy()
    idx += len(xs)
print("feats:", feats.shape)

np.save(f"{OUT}/feats960.npy", feats)
np.save(f"{OUT}/logits1000.npy", logits)
have[["PetID","Type","split","img"]].to_csv(f"{OUT}/meta.csv", index=False)

# ---------- pet gate stats (ImageNet dog 151-268, cat 281-285) ----------
def smax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e/e.sum(-1, keepdims=True)
pr = smax(logits)
p_pet = pr[:, 151:269].sum(1) + pr[:, 281:286].sum(1)
print("p_pet: mean %.3f | pct<0.5: %.3f" % (p_pet.mean(), (p_pet<0.5).mean()))

# ---------- PCA 128 on dev split only ----------
is_dev = (have.split == "dev").values
f_l2 = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
pca = PCA(n_components=128, random_state=42).fit(f_l2[is_dev])
emb = pca.transform(f_l2)
emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
print("PCA explained:", round(float(pca.explained_variance_ratio_.sum()), 3))
np.save(f"{OUT}/emb128.npy", emb.astype(np.float32))
np.save(f"{OUT}/pca_mean.npy", pca.mean_.astype(np.float32))
np.save(f"{OUT}/pca_components.npy", pca.components_.astype(np.float32))

# ---------- retrieval eval on holdout ----------
qh = np.where(~is_dev)[0]
gallery_idx = np.where(is_dev)[0]
G = emb[gallery_idx]
meta_g = have.iloc[gallery_idx].reset_index(drop=True)
def p_at(k=5, key="Type"):
    hits = []
    for qi in qh[:: max(1, len(qh)//400)]:  # ~400 queries
        sim = G @ emb[qi]
        top = sim.argsort()[::-1][:k]
        hits.append((meta_g.iloc[top][key].values == have.iloc[qi][key]).mean())
    return float(np.mean(hits))
print(f"holdout retrieval: same-species P@5={p_at(5,'Type'):.3f} same-Color1 P@5={p_at(5,'Color1'):.3f}")

# ---------- curate gallery ~2000 (dev pets, quality + spread of predicted wait) ----------
have2 = have[is_dev].copy()
have2["emb_i"] = np.where(is_dev)[0]
gal = (have2.sort_values("PhotoAmt", ascending=False)
       .groupby("Type", group_keys=False)
       .apply(lambda g: g.head(1000)))
gal_idx = gal.emb_i.values.astype(int)
E = emb[gal_idx]
q = np.quantile(np.abs(E).max(1), 0.999) or np.abs(E).max()
Ei = np.clip(np.round(E / (q/127)), -127, 127).astype(np.int8)

os.makedirs(f"{OUT}/gallery", exist_ok=True)
manifest = []
for t, name in [(1, "dog"), (2, "cat")]:
    sel = gal.Type.values == t
    Ei[sel].tofile(f"{OUT}/gallery/{name}.emb.bin")
    gm = gal[sel][["PetID","Type","Breed1","Color1","State","Name","Age","PhotoAmt"]]
    gm.to_json(f"{OUT}/gallery/{name}.meta.json", orient="records")
    manifest.append({"species": name, "file": f"{name}.emb.bin", "n": int(sel.sum()), "dim": 128})
json.dump({"dim":128,"scale":float(q/127),"species":manifest}, open(f"{OUT}/gallery/manifest.json","w"))
print("gallery:", {m["species"]: m["n"] for m in manifest})

# 192px webp thumbs for gallery pets
os.makedirs(f"{OUT}/gallery/thumbs", exist_ok=True)
n_th = 0
for pid in gal.PetID:
    try:
        im = Image.open(primary(pid)).convert("RGB")
        im.thumbnail((192, 192))
        im.save(f"{OUT}/gallery/thumbs/{pid}.webp", "WEBP", quality=80)
        n_th += 1
    except Exception:
        pass
print("thumbs:", n_th)

# pca.json for the app (mean + 128x960 components)
json.dump({"mean": pca.mean_.tolist(), "components": pca.components_.tolist()},
          open(f"{OUT}/pca.json", "w"))

# ---------- ONNX export (features+logits) ----------
class Wrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = backbone; self.c = classifier
    def forward(self, x):
        f = self.f(x)
        return f, self.c(f)
dummy = torch.zeros(1,3,224,224, device=dev)
torch.onnx.export(Wrap(), dummy, f"{OUT}/mobilenetv3_224.onnx",
                  input_names=["input"], output_names=["feat960","logits1000"],
                  dynamic_axes={"input":{0:"b"},"feat960":{0:"b"},"logits1000":{0:"b"}},
                  opset_version=17)
print("onnx size MB:", round(os.path.getsize(f"{OUT}/mobilenetv3_224.onnx")/1e6,1))

# int8 dynamic quantize
try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(f"{OUT}/mobilenetv3_224.onnx", f"{OUT}/mobilenetv3_224_int8.onnx",
                     weight_type=QuantType.QInt8)
    print("int8 size MB:", round(os.path.getsize(f"{OUT}/mobilenetv3_224_int8.onnx")/1e6,1))
except Exception as e:
    print("quantize failed:", e)

# ---------- hashes ----------
def h(path):
    b = open(path,'rb').read(); return hashlib.sha256(b).hexdigest()[:16]
print("ARTIFACT HASHES:", json.dumps({os.path.basename(p): h(p) for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p)}, indent=1))
print("DONE")
