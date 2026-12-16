# Submission checklist — what only YOU can do

1. **Accept the competition rules** at kaggle.com/competitions/petfinder-ai-fur-good/rules
   (required to download official data AND to submit — file downloads 403 until then)
2. **Join the competition** (identity verification may be asked)
3. Make the notebook **public**: kaggle.com/code/tuncaymamedov/rescuetwin-end-to-end-ml-pipeline
   → Share → Public (it's already pushed + running end-to-end)
4. **Record the ≤3-min demo video** — script at submission/video_script.md
   (demo works offline after first load; airplane-mode trick: load once, then toggle)
5. **Paste the Writeup** (≤1500 words) — submission/writeup.md — into the Kaggle Writeup editor
   on the competition page
6. **Submit**: working link https://tuncaymamed.github.io/rescuetwin/ + notebook + writeup + video + cost table

## Status board
- [x] app live at GitHub Pages — all artifacts deployed (ONNX int8, gallery, thumbs, pca)
- [x] tabular model: OOF logloss 1.388 / QWK 0.30, holdout E[T100] MAE ~32d vs 36d prior
- [x] twin embeddings kernel — P@5 species 0.968, gallery 2000 pets
- [x] JS parity: gbm maxErr 0, retrieval self-hit sim 0.998, pay/ledger tests pass
- [ ] public notebook end-to-end run (running on Kaggle — long CPU queue; make public when done)
- [ ] rules accepted (USER — kaggle.com/competitions/petfinder-ai-fur-good/rules)
- [ ] video recorded (USER — script ready)
- [ ] writeup pasted + submitted (USER)
