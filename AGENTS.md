# RescueTwin — PetFinder.my AI Fur Good (Kaggle, id 179593)

Hybrid fundraising app: photo → on-device twin match (MobileNetV3 ONNX) → calibrated
wait-days pricing (LightGBM JSON) → simulated checkout → match chains → TwinCard share.

## Layout
- `docs/` — the static PWA (GitHub Pages source, no build step). Live: https://tuncaymamed.github.io/rescuetwin/
  - `src/ml/` — gbm.js (LightGBM JSON walker), embed.js (onnxruntime-web), retrieval.js, waitmath.js, calib.js, dupguard.js
  - `src/pay/` — provider.js (PaymentProvider + SimulatedProvider), ledger.js (hash-chained), match.js (CSR pool caps)
  - `models/` — gbm.json, calib.json, feature_spec.json, golden.json, pet_probs.json, breeds.json, pca.json, mobilenetv3_224_fp32.onnx
  - `gallery/` — manifest.json, {dog,cat}.emb.bin (int8 128-d), {dog,cat}.meta.json, pet_probs.json, thumbs/{PetID}.webp
- `scripts/` — kernel_tabular.py (stage A), kernel_embed.py (stage B), make_notebook.py (builds the public .ipynb)
- `notebook/rescuetwin_pipeline.ipynb` — public end-to-end notebook (pushed as kernel rescuetwin-end-to-end-ml-pipeline)
- `submission/` — writeup.md, video_script.md
- `data/tabular/` — datuman mirror CSVs

## Commands
- Parity test: `cd docs && node tests/gbm_parity.test.js` (JS vs golden.json — must stay maxErr 0)
- Pay tests: `node tests/pay.test.js`
- Local serve: `cd docs && python -m http.server 8901`
- Kernel push: POST https://www.kaggle.com/api/v1/kernels/push with Bearer ~/.kaggle/access_token
  (slug must be >=5 chars after username prefix; title must be unique ASCII)
- Kernel status: GET /api/v1/kernels/status?userName=tuncaymamed&kernelSlug=<slug>
- Kernel outputs: GET /api/v1/kernels/output?... -> files[].urlNullable (kaggleusercontent URLs)

## Gotchas
- Kaggle mounts: `/kaggle/input/datasets/<owner>/<slug>` (new scheme). GPU quota 30h/week — CPU only.
- jgomezromero/petfinder-images: images under `petfinder-adoption-prediction/**/` subdirs, names `{petid}-{n}.jpg`, may have `._` macOS junk + `unknown/` subdirs — walk recursively, regex filenames.
- Golden rows: export via `to_json` (NaN->null), never `to_dict` (NaN literal breaks JSON).
- LightGBM tree walk: trees interleaved `i % num_class`; missing_type "NaN"->default_left, "Zero"->fval=0; "==" thresholds are `||` code lists. Model trained on raw ints — app must feed raw ints (no pandas_categorical remap).
- Kaggle comp file downloads 403 until rules accepted (user must accept manually; also needed to submit).
- ort-web WASM has NO ConvInteger impl — kernel `quantize_dynamic` output is unusable in-browser; ship fp32 or weight-only QDQ.
