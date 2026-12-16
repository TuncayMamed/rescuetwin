# Submission checklist — what only YOU can do

1. **Accept the competition rules** at kaggle.com/competitions/petfinder-ai-fur-good/rules
   (required to download official data AND to submit — file downloads 403 until then)
2. **Join the competition** (identity verification may be asked)
3. **Make the two completed kernels public** (Sonnet+Kimi agreed: these are the official
   reproducibility path — the merged notebook is bonus):
   - kaggle.com/code/tuncaymamedov/petfinder-aifg-tabular-pipeline (wait model)
   - kaggle.com/code/tuncaymamedov/aifg-twin-embeddings (retrieval + artifacts)
   → each: Edit → Share → Public. If the merged notebook finishes, make it public too.
4. **Record the ≤3-min demo video** — script at submission/video_script.md
   (demo works offline after first load; airplane-mode trick: load once, then toggle)
5. **Paste the Writeup** (≤1500 words) — submission/writeup.md — into the Kaggle Writeup editor
6. **Submit**: working link https://tuncaymamed.github.io/rescuetwin/ + notebook + writeup + video + cost table

## Pre-submit sanity (arena advice)
- [ ] Open every public link **incognito** (app, notebooks, repo)
- [ ] Cold-cache test on real phone: sample photo → twin → donate → TwinCard, no console errors
- [ ] Say "test-mode / SIMULATED" wherever money appears (already in UI banner)
- [ ] Deployment freeze after submit — don't push to repo
- [ ] Video ≤2:50, writeup ≤1400 words, publicly viewable when logged out
- [ ] Note: app serves 2000 sample-data thumbnails — they're labeled "sample data";
      if judges ask, dataset is the official competition corpus (no live scraping)

## Status board
- [x] app live at GitHub Pages — all artifacts deployed (ONNX int8, gallery, thumbs, pca)
- [x] tabular model: OOF logloss 1.388 / QWK 0.30, holdout E[T100] MAE ~32d vs 36d prior
- [x] twin embeddings kernel — P@5 species 0.968, gallery 2000 pets
- [x] JS parity: gbm maxErr 0, retrieval self-hit sim 0.998, pay/ledger tests pass
- [ ] public notebook end-to-end run (running on Kaggle — long CPU queue; make public when done)
- [ ] rules accepted (USER — kaggle.com/competitions/petfinder-ai-fur-good/rules)
- [ ] video recorded (USER — script ready)
- [ ] writeup pasted + submitted (USER)
