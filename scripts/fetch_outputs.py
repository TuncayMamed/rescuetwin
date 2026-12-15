#!/usr/bin/env python
"""Download kernel output artifacts into docs/ (app static dirs)."""
import json, os, sys, urllib.request, re

TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
API = "https://www.kaggle.com/api/v1"
USER = "tuncaymamedov"

def api(path):
    req = urllib.request.Request(API + path, headers={"Authorization": "Bearer " + TOK})
    return json.load(urllib.request.urlopen(req))

def fetch(slug, dest_map, only=None):
    out = api(f"/kernels/output?userName={USER}&kernelSlug={slug}")
    os.makedirs("klog", exist_ok=True)
    json.dump(out, open(f"klog/{slug}.output.json", "w"))
    for f in out.get("files", []):
        name, url = f.get("fileName"), f.get("urlNullable")
        if not name or not url:
            continue
        base = os.path.basename(name)
        if only and base not in only and name not in only:
            continue
        dest = dest_map.get(base) or dest_map.get(name) or dest_map.get("*")
        if not dest:
            print("SKIP", name)
            continue
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        print("OK", name, "->", dest, os.path.getsize(dest))

if __name__ == "__main__":
    slug = sys.argv[1] if len(sys.argv) > 1 else "aifg-twin-embeddings"
    fetch(slug, {
        "mobilenetv3_224_int8.onnx": "docs/models/mobilenetv3_224_int8.onnx",
        "mobilenetv3_224.onnx": "docs/models/mobilenetv3_224.onnx",
        "pca.json": "docs/models/pca.json",
        "manifest.json": "docs/gallery/manifest.json",
        "dog.emb.bin": "docs/gallery/dog.emb.bin",
        "cat.emb.bin": "docs/gallery/cat.emb.bin",
        "dog.meta.json": "docs/gallery/dog.meta.json",
        "cat.meta.json": "docs/gallery/cat.meta.json",
        "*": "artifacts/",
    })
