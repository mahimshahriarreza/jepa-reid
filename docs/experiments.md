# Experiment Log

> Full research log, in the order things were tried. A few entries describe a side experiment with MEVID cut-outs;
> its data builder is not part of the released code, and MEVID results are not used in the paper or the website.

One entry per run, including failed runs. Template:

## EXP-000 – <short name>
- **Date:**
- **Question:** what am I testing?
- **Change vs previous:** the one thing that differs
- **Config:** configs/<file>
- **Expectation (before running):**
- **Result:** mAP / Rank-1 / notes
- **Interpretation:** why did it behave this way?

## EXP-001 – Raw-pixel floor baseline
- **Date:** 2026-11-16
- **Question:** How well does matching by raw colours work, with no learning?
- **Change vs previous:** first experiment
- **Config:** scripts/eval_pixel_baseline.py (16x32 thumbnails, averaged over 16 frames, cosine distance)
- **Expectation (before running):** well above chance (0.67%) because clothing colour is a strong cue, but low because lighting differs between cameras
- **Result:** Rank-1 8.9% ± 1.5%, Rank-5 24.2% ± 1.4%, mAP 18.0% ± 1.1% (10 splits, 173 s)
- **Interpretation:** ~13x chance, so clothing colour is a real cue, but 91% of queries fail because
  lighting and viewpoint change colours between cameras. Split-to-split spread (6.7–10.7%) means
  differences under ~1.5 points between models are not meaningful. This is the floor every learned model must beat.

## EXP-002 – Untrained ViT-Tiny
- **Result:** Rank-1 0.7%, mAP 4.6% (split 0), i.e. chance
- **Interpretation:** random initial weights make the summary nearly independent of the input; all later performance comes from training

## EXP-003 – LeJEPA baseline, ViT-Tiny, iLIDS-VID split 0, 100 epochs, λ=0.05
- **Question:** Does image-level LeJEPA learn re-ID features from 150 unlabeled people?
- **Expectation:** modestly above the pixel floor (8.9%)
- **Result:** best Rank-1 8.7% (epoch 30), best mAP 16.7% (epoch 50); final Rank-1 2.7%, mAP 8.3%.
  Loss fell throughout (0.55 → 0.30 after epoch 30); effective rank rose to 121/192 (no collapse); 44 min
- **Interpretation:** never beat raw pixels; re-ID peaked early, then declined while the training loss kept improving,
  so the training task and re-ID diverge. Hypothesis: shortcut learning — crops of one frame share background and camera,
  and no cross-camera pairs are ever seen, so the model increasingly encodes scene/camera detail rather than identity.
  Contradicts LeJEPA's loss–performance correlation (shown on ImageNet), likely because "same image" ≠ "same identity across cameras".
- **Next:** diagnostic distance analysis to test the shortcut hypothesis; keep per-eval checkpoints

## EXP-004 – Shortcut diagnostic (split 0 test people)
- **Result:** nearest neighbour from same camera: pixels 90%, untrained 92%, LeJEPA ep100 99%.
  Same-person-cross-camera vs other-person-cross-camera distance: pixels 0.61 vs 0.80, LeJEPA 0.32 vs 0.35.
- **Interpretation:** camera bias is already present in raw pixels (camera difference > person difference).
  LeJEPA training strengthened it (90% → 99%) and weakened the person signal. Supports the shortcut hypothesis;
  "increasing over training" still to be shown (epoch 30 vs 100).

  ## EXP-005 – Camera-aware normalisation (test-time, split 0)
- **Change:** subtract each camera's mean fingerprint before matching (camera IDs only, no identity labels)
- **Result:** LeJEPA ep100 Rank-1 2.7% → 12.0%, mAP 8.3% → 20.4%; pixels 10.7% → 14.0% (10-split: 13.9% ± 1.1%, mAP 24.5%);
  untrained 0.7% → 1.3%. Nearest neighbour same camera: LeJEPA 99% → 98%.
- **Interpretation:** LeJEPA's identity information was largely hidden under a camera offset (4.4× gain vs 1.3× for pixels),
  confirming training made fingerprints camera-heavy. Still below the normalised pixel floor (13.9%).
  Camera grouping persists, so the camera effect is not just a constant offset → address it during training (EXP-A/B).

  ## EXP-006/007/008 – Augmentation ablation (split 0, 100 epochs, final epoch reported)
- v2 (baseline rerun): identical to EXP-003 (8.7% @30, 2.7% @100) → training is reproducible with fixed seed
- colour (channel gain ±0.2, grey 0.4): as is 6.7% / mAP 11.1%; normalised 9.3% / 19.2%; NN same cam 99%
- colour + crops (local 0.25–0.5, centre 0.5): as is 10.7% / mAP 21.3%; normalised 14.0% / 24.4%; NN same cam 86%
- **Interpretation:** colour alone did not reduce camera grouping; adding person-focused crops did, and removed the
  late-training decline. First trained model that is person-organised without normalisation. Matches but does not
  exceed the raw-pixel floor (14.0% normalised; mAP slightly higher). Crops-only run still needed to separate the effects.

  ## EXP-009 – + background swap (p=0.8), split 0
- Final (ep100): as is 10.7% / mAP 21.1%; normalised 14.0% / mAP 25.3%; NN same cam 75% (lowest of all, below pixels 82%)
- Peak: normalised Rank-1 20.7% (ep40), mAP 31.1% (ep50); as-is Rank-1 15.3% (ep50) — best of all runs
- **Interpretation:** background swap gives the highest peak and the weakest camera grouping, but every run
  (all four augmentation settings) peaks at epochs 30–50 and declines while the loss keeps falling → overfitting
  to 150 training people. Next: validation-based early stopping; then more data (MARS) or pretrained weights.

  ## EXP-010 – LeJEPA baseline on MARS (ViT-Tiny, 30 epochs, full recipe, early stopping on 100 val people)
- Recipe: colour (gain 0.2, grey 0.4) + crops (0.25–0.5, centre 0.5) + background swap 0.8; λ=0.05; 525 training people
- Pixel floor (test): Rank-1 8.6% / mAP 3.8% (normalised 10.2% / 4.9%); NN same cam 72% (chance 19%)
- FINAL (best validation mAP = epoch 22, scored on test): Rank-1 27.4% / mAP 12.8%; normalised 26.4% / 12.9%; NN same cam 76%
- Test stable over the final epochs (26.6–27.4% Rank-1); validation peaked at epoch 22, flat afterwards; eff. rank 125; 2.6 h
- **Interpretation:** 3.2× pixel Rank-1, 3.4× pixel mAP. No late-training decline, unlike iLIDS-VID → more people and cameras
  removed the overfitting. Camera normalisation no longer helps (training fixes prevent a constant camera offset),
  but same-camera nearest-neighbour grouping stays high (76% vs 19% chance).

  ## EXP-011 – Temporal LeJEPA on MARS (4 past → 4 future cached frames, same encoder/SIGReg/λ/recipe/compute as EXP-010)
- FINAL (best validation mAP = epoch 22, scored on test): Rank-1 33.9% / mAP 17.3% (vs LeJEPA 27.4% / 12.8%: +6.5 / +4.5 points)
- Ahead of LeJEPA at every evaluation from epoch 10; final epoch 32.6% / 16.9% vs 26.7% / 12.8%; 2.5 h
- Prediction error 0.039 vs copy-the-past 0.694 → the predictor models motion, not just identity
- NN same camera 78% (LeJEPA 69%, chance 19%): stronger within-camera identity, cross-camera gap not solved
- Caveats: one seed; uses tracklets ≥ 8 cached frames (~82%)

  ## EXP-012 – Camera analysis (MARS test, validation-chosen checkpoints)
  | | R1 | mAP | R1 cross-cam only | mAP cross-cam only | NN same cam | camera probe (chance 23%) |
  | raw pixels | 8.6 | 3.8 | 11.4 | 4.8 | 76% | 57% |
  | LeJEPA | 27.4 | 12.8 | 30.5 | 14.4 | 69% | 63% |
  | Temporal LeJEPA | 33.9 | 17.3 | 39.8 | 20.5 | 77% | 76% |
  - Temporal lead grows under cross-camera-only evaluation (+6.5 → +9.3 R1) → genuine cross-camera gain
  - Temporal model carries the most camera information (probe 76%) and pays the largest same-camera penalty (+5.9 R1 when removed)
  - Interpretation: temporal prediction amplifies both identity and camera features (single-camera clips); camera info is the next target

  ## EXP-013 – Cross-camera pseudo-pairs (top 50% mutual NN, ~94% correct, ~275 people), fine-tune 10 epochs from EXP-011
- vs control (same fine-tuning, no pairs), both chosen on validation (epoch 2):
  standard R1 36.1 vs 32.7, mAP 18.2 vs 17.3; cross-camera-only R1 40.1 vs 39.8, mAP 20.6 vs 20.9;
  camera probe 66% vs 78%; NN same cam 73% vs 77%
- Pairs re-mined every 2 epochs: 488–535 pairs, 93–95% correct, 270–282 people (stable, no growth)
- Validation peaks at epoch 2, then declines (mAP 32.1% → 26.6%); pair agreement → 0.01 (fixed pairs memorised)
- **Interpretation:** pairs reduce camera information and the same-camera penalty (7.1 → 4.0 R1 points) but don't
  improve cross-camera-only matching: confident pairs only cover already-matched identities. Next: all mutual pairs.

  ## EXP-013b – Pseudo-pairs, all mutual pairs (pull-together only)
- Pairs: 1000 → 1182 over re-mining, 449 → 494 people, precision 76% → 70% (drifting down)
- FINAL (epoch 2): R1 36.0 / mAP 18.1 — same peak as top-50% (36.1 / 18.2); far more stable later (ep10 35.1 vs 30.9)
- Pair ranking check (Temporal LeJEPA, camnorm, top 75%): similarity 85% correct / 370 people; margin 78% / 407
  → margin helps noisy features (pixels), not strong ones; use similarity for EXP-014

  ## EXP-014 – Cross-camera contrastive (InfoNCE, same-camera-pair negatives, τ=0.1, weight 0.1; top-75% pairs by similarity)
- Pairs: 750 → 779, 370 people, precision 85% → 90% (improves across re-mining, unlike pull-together)
- FINAL (epoch 3): standard R1 36.0 / mAP 18.9; cross-camera-only R1 41.2 / mAP 21.9; probe 72%; NN same cam 74%
- vs control: cross-camera R1 +1.4, mAP +1.0 — first method to improve cross-camera identity rather than only remove camera info
- Stable through epoch 10; InfoNCE 0.24 → 0.09 (confident pairs are easy)
- Across EXP-013/013b/014, all fine-tuning variants end within ~1.5 points → the ViT-Tiny encoder is the bottleneck

## EXP-015 – Frozen V-JEPA 2.1 ViT-B (87M), no MARS training; 16-frame clips at 256x128
- All tokens averaged, raw: R1 4.3% / mAP 1.8% (below raw pixels); camera probe 97%, NN same cam 86%
- Centre tokens + PCA whitening fitted on training tracklets: R1 29.1% / mAP 16.2%; cross-cam R1 39.3% / mAP 21.0%; probe 92%
  (test-fitted: 29.5 / 16.4 / 41.0 / 21.9 — nearly identical)
- Interpretation: strong identity information is present but hidden behind scene/camera directions;
  readout + normalisation matter as much as the model. Cross-camera ≈ Temporal LeJEPA (39.8%) with zero training,
  but camera penalty ~10 R1 points.
## EXP-016 – Split Temporal LeJEPA (identity part vs motion part of the fingerprint)
- **Date:** 2026-11-19
- **Question:** if the fingerprint is split into "who" and "how they move", is the "who" half a better re-ID feature?
- **Result:** identity half R1 30.6% / mAP 15.5% vs the whole encoder 33.9% / 17.3% (validation picked epoch 1)
- **Interpretation:** no label tells the split which half is "who", so it doesn't separate identity; dropped

## EXP-017 – Label-free heads on frozen V-JEPA 2.1 ViT-B ("who vs how" head)
- **Date:** 2026-11-19
- **Result:** head trained from scratch (017a) fell to R1 16.4% / mAP 8.4% vs the fixed readout's 27.3% / 15.3%;
  residual head never beat the readout (best = epoch 0)
- **Interpretation:** without labels nothing tells a head which directions are identity; it keeps the easy, camera-heavy ones

## EXP-018 – Supervised head on frozen V-JEPA ViT-B (ID + triplet), 3 seeds; re-ranking
- **Date:** 2026-11-19
- **Result:** labels only R1 54.0 ± 1.0 / mAP 38.5 ± 0.5; labels + future prediction 54.4 ± 0.5 / 38.6 ± 0.4 (neutral);
  camera probe 70–81%. k-reciprocal re-ranking: 59.0 / 51.7
- **Interpretation:** identity was inside V-JEPA all along; one minute of labelled training took it from 27% to 54%

## EXP-019 – Same supervised head on frozen V-JEPA ViT-L (300M), 3 seeds
- **Date:** 2026-11-19
- **Result:** frozen readout only 16.4 / 9.7 (worse than ViT-B); labels only 57.1 / 42.1; labels + future prediction 54.3 / 40.6 (hurts)
- **Interpretation:** the bigger model holds more scene detail: worse without labels, better with them (+3 R1)

## EXP-020 – Fine-tune the last 4 blocks of V-JEPA ViT-B (128x64 cache, P8)
- **Date:** 2026-11-20
- **Result:** val mAP 76.2; test R1 68.3 / mAP 53.8; re-ranked 71.8 / 67.9; camera probe 62%
- **Interpretation:** letting features adapt (+14 R1) beats a 3x bigger frozen model (ViT-L 57.1)

## EXP-021 – Our Temporal LeJEPA (ViT-Tiny) with the same supervised training, vs random start
- **Date:** 2026-11-20
- **Result:** pretrained: val 68.6, test 57.0 / 42.9; random start: val 62.3, test 52.6 / 38.4
- **Interpretation:** label-free pretraining is worth ~6 validation points; gap to V-JEPA ~11 R1

## EXP-022 – Full-resolution cache (native 256x128 instead of 128x64), 4 blocks
- **Date:** 2026-11-23
- **Result:** val 76.4 (vs 76.2); test 68.9 / 54.6; with 2 clips + mirror 70.1 / 56.3, re-ranked 74.3 / 69.9
- **Interpretation:** only +0.6: resolution was not the bottleneck; kept (no cost). Test-time extras worth +1 to 1.5

## EXP-023 – 8 blocks + random erasing (p=0.5); 12 blocks
- **Date:** 2026-11-23
- **Result:** 8 blocks: val 83.6, test 76.8 / 65.9, extras 78.2 / 67.4, re-ranked 81.1 / 79.0.
  12 blocks: val 83.3, test 77.0 / 65.6 (no gain)
- **Interpretation:** biggest single jump (+8 points); erasing forces several body parts to be used

## EXP-024 – Camera-adversarial loss (gradient reversal, weight 0.3)
- **Date:** 2026-11-23
- **Result:** val 84.2 (vs 83.6); test 77.8 / 66.4; extras + re-ranked 80.0 / 79.1; camera probe 58% → 49%
- **Interpretation:** small but consistent gain, camera information clearly reduced

## EXP-025 – Final recipe retrained on all 625 people (val people included, last epoch)
- **Date:** 2026-11-23
- **Result:** test 79.4 / 68.9; extras 80.5 / 70.3; extras + re-ranked 81.1 / 80.0; camera probe 43% (lowest so far)

## EXP-026 – Rematch: ViT-Tiny with the same tricks (erasing + camera loss), pretrained vs random start
- **Date:** 2026-11-23
- **Result (525):** Temporal LeJEPA val 69.5, test 60.0 / 45.2; random val 64.8, test 54.1 / 40.2.
  **625:** Temporal 62.3 / 48.2, extras + re-ranked 64.0 / 57.7 (probe 44%); random 55.5 / 41.7, extras + re-ranked 58.6 / 52.6
- **Interpretation:** the tricks help our model too (+3 R1); pretraining keeps a ~5-point lead

## EXP-027 – + 300 iLIDS-VID people as extra labelled training data (625 + iLIDS)
- **Date:** 2026-11-24
- **Result:** test 78.4 / 67.7 (vs 79.4 / 68.9); extras + re-ranked 81.8 / 79.3 (vs 81.1 / 80.0)
- **Interpretation:** ~1 point worse: different world (an airport), and the camera loss hid the dataset instead of the camera

## EXP-028 – Temporal LeJEPA adaptation of V-JEPA (future prediction, no labels) before fine-tuning
- **Date:** 2026-11-24
- **Result:** re-ID readout fell from 45.4 to 31.6 R1 over 10 epochs (mAP 14.3)
- **Interpretation:** V-JEPA learned to make fingerprints barely change over time, so the future became trivial to predict; abandoned

## EXP-029 – 32 people per step instead of 8 (gradient checkpointing)
- **Date:** 2026-11-24
- **Why:** 98% of triplets were already solved halfway through training with P8
- **Result (525):** val 86.2 (vs 84.2); test 80.1 / 68.8; extras + re-ranked 82.0 / 80.8.
  **625 (final ViT-B):** test 80.9 / 70.7; extras 81.6 / 71.9; extras + re-ranked **83.9 / 81.9**; probe 45%
- **Interpretation:** harder examples stay in the batch for longer; best late gain

## EXP-030 – Ensembles (averaged fingerprints)
- **Date:** 2026-11-24
- **Result:** 3 models (ft8, ft12, ft8+cam): extras 78.6 / 68.3, re-ranked 81.1 / 79.6; 4 models: 80.2 / 70.1, 82.4 / 81.1;
  3 P32-era models: extras 82.0 / 73.1, re-ranked 83.8 / 82.7
- **Interpretation:** a little more mAP, no better Rank-1, for 3x the cost; the single model stays the headline

## EXP-031 – V-JEPA pretraining on person cut-outs, version 1 (web videos: 80 Pexels clips + MOT17 + MOT20; 2,999 pieces, 119,156 crops)
- **Date:** 2026-11-27
- **Result:** readout fell from 45.4 / 26.4 to 25.1 / 13.3; after fine-tuning (P32, 525) val 86.0 vs 86.2, test 79.9 / 69.5, extras + re-ranked 82.8 / 81.6
- **Interpretation:** on a flat grey background the outline gives the answer away: a silhouette shortcut

## EXP-032 – Temporal LeJEPA + web cut-outs v1 (ViT-Tiny), then labels
- **Date:** 2026-11-28
- **Result:** pretraining val 29.4 (test 31.5 / 16.5). With labels (525): val 71.8 vs 69.5, test 62.8 / 48.6; P64: val 72.7.
  625: test 63.7 / 50.5, extras + re-ranked 65.9 / 59.8
- **Interpretation:** cut-outs help our small model (+2.3 val) even with the shortcut

## EXP-033 – V-JEPA cut-out pretraining v2 (shortcut closed: two views, same colours, 4 body-part targets, frozen teacher, messy outlines, 40–75% hidden, silhouette adversary)
- **Date:** 2026-11-28
- **Result:** readout up instead of down: 47.2 / 28.0. After fine-tuning (P32, 525): val 86.3 vs 86.2 (tie), test 78.3 / 68.5, extras + re-ranked 81.8 / 80.6
- **Interpretation:** fixed the shortcut, but V-JEPA had already seen millions of videos; a few thousand cut-outs add nothing

## EXP-034 – Temporal LeJEPA + web cut-outs v2 recipe, then labels
- **Date:** 2026-11-28
- **Result:** pretraining val 39.7 (test 29.6 / 18.5, camera-normalised 33.3 / 22.1). Labels (525): P64 val 73.5; **P32 val 74.3**, test 64.1 / 51.2.
  **625 (final Tiny model):** test 65.5 / 53.5; extras 66.0 / 53.8; extras + re-ranked **67.9 / 63.0**; probe 47%
- **Interpretation:** +4.8 val over MARS-only pretraining; our best small model

## EXP-035 – + LUPerson street-walking videos (100 videos from 100 cities, 300 one-minute pieces → 2,404 pieces, 86,667 crops)
- **Date:** 2026-12-04
- **Result:** web clips capped at ½ of each step: val 73.4, test 63.6 / 51.5; capped at ⅓ (as v2): val 74.4, test 63.5 / 50.9 (vs 74.3)
- **Interpretation:** no gain: walking-camera footage keeps people in view briefly, only ~1.8x more people than our pool

## EXP-036 – Single-frame LeJEPA (MARS only) + the same label training, the missing ablation
- **Date:** 2026-12-04
- **Change vs EXP-026:** pretraining task only (same 30 epochs, steps and 768 images per step)
- **Result:** val 74.9 vs temporal 69.5; test 64.8 / 50.6 vs 60.0 / 45.2; extras + re-ranked 66.8 / 61.3
- **Interpretation:** overturned "temporal is better": temporal looks better before labels (31.4 vs 27.7 val) but adapts worse after them;
  single-frame crop agreement is closer to the re-ID problem

## EXP-037 – + MEVID surveillance footage (labels unused; 9,085 pieces, 431,106 crops), two seeds each vs web v2
- **Date:** 2026-12-05
- **Result:** pretraining val 38.5. Labels (525): MEVID seed 0 val 74.4, test 63.0 / 51.4; seed 1 val 75.8, test 64.9 / 53.0.
  Web v2 repeat (seed 1): val 74.3, test 62.2 / 49.4 (seed 0: 64.1 / 51.2). Averages: MEVID 75.1 vs 74.3 val, 64.0 / 52.2 vs 63.2 / 50.3 test
- **Interpretation:** MEVID ahead in every matched pair, but seed-to-seed spread is up to 2 test points (camera probe 48% vs 62% for the same recipe)

## EXP-038 – Triplet loss on per-camera-centred fingerprints (--triplet-center cam)
- **Date:** 2026-12-05
- **Why:** in some runs the triplet loss sat at 0.300 (the margin) for many epochs; it woke when the camera loss ramped up (epoch 17 / 43)
- **Result:** triplet works from epoch 1, but val drops: web v2 72.9 (vs 74.3), MEVID 74.8 (vs 75.1 avg)
- **Interpretation:** the stall was a symptom of pretrained camera offsets, not the problem; dropped

## EXP-039 – MEVID model retrained on all 625 people (seed 1, epoch 52)
- **Date:** 2026-12-05
- **Result:** test 65.3 / 53.7; extras 65.2 / 53.8; extras + re-ranked 66.8 / 63.7 (vs web v2 65.5 / 53.5 and 67.9 / 63.0)
- **Interpretation:** a tie on test, within seed noise; MEVID left out of the website as a marginal result

## EXP-040 – Single-frame LeJEPA + web cut-outs v2 + MEVID (⅓ of each step), then labels
- **Date:** 2026-12-06
- **Result:** pretraining val 38.9. Labels (525): best val 76.6 at epoch 14 (a one-off peak; 74–75 afterwards); test 63.3 / 50.7; extras + re-ranked 62.1 / 58.1
- **Interpretation:** no test gain over single-frame on MARS only (64.8 / 50.6); extra unlabelled data helped temporal, not single-frame.
  Likely limits: the labelled data and the 5.5M model, not the amount of unlabelled footage

## EXP-041 – V-JEPA 2.1 ViT-L (300M) with the full final recipe, one run
- **Date:** 2026-12-06
- **Config:** identical to EXP-029's final ViT-B (last 8 of 24 blocks, 256x128, erasing 0.5, camera loss 0.3, P32 K4, all 625 people, 35 epochs,
  gradient checkpointing), head from vjepa_L_sup_only; 12.3 GB peak, 195 min
- **Result:** test 83.2 / 75.0 (ViT-B 80.9 / 70.7); 2 clips + mirror 83.2 / 76.0 (81.6 / 71.9); re-ranked **84.5 / 83.8** (83.9 / 81.9); probe 44%
- **Interpretation:** +4 mAP before re-ranking, twice the seed noise: once both are fine-tuned, the bigger model wins. Best model of the project

## Improvement experiments (Dec 7-10 plan: one change each, 2 seeds, pass = mean validation mAP >= 74.8)
Baseline: web-cut-out v2 Temporal LeJEPA + full label recipe, validation mAP 74.3 / 74.3 (seeds 0 / 1), test 64.1/51.2 and 62.2/49.4.

## EXP-042 (E5) - Agreement across time in pretraining (--xframe-weight 0.5)
- **Date:** 2026-12-07
- **Change:** pretraining loss = 0.5 x future prediction + 0.5 x every frame agreeing with the mean of the clip's past frames
- **Result (no labels):** best validation mAP 42.7 (epoch 14) vs 39.7; test 31.6 / 19.2 vs 29.6 / 18.5
- **Result (labels, 525):** validation 72.7 / 72.8 (mean 72.75); test 59.2/47.1 and 59.5/47.7; camera probe 58% / 57% (baseline 48% / 62%)
- **Interpretation:** fails. Better label-free features, worse start for labels: all frames of a MARS clip share one camera and
  background, so making them agree rewards exactly the camera information the label stage then has to undo
- Note: power cut during the seed-1 label run; rerun from scratch

## EXP-043 (E6) - Camera-adversarial loss in pretraining (--cam-adv 0.1)
- **Date:** 2026-12-07
- **Result (no labels):** best validation mAP 40.9 (epoch 22) vs 39.7; test 32.2 / 20.0; camera classifier ended at 18% (commonest camera 23%)
- **Result (labels, 525):** validation 74.4 / 74.9 (mean 74.65); test 65.4/52.8 and 64.1/52.2; probe 59% / 56%
- **Third seed (seed 2):** validation 74.2 (epoch 30); test 64.7/52.5, extras+rr 66.4/62.1; probe 60%
- **Interpretation:** fails. Three-seed mean 74.5 (74.4 / 74.9 / 74.2), below 74.8. Pretraining did hide the camera
  (classifier 18%), but the label stage's own camera loss already does that job, so the start gains nothing measurable

## EXP-045 (E4, step 1) - Teacher fingerprints for distillation
- **Date:** 2026-12-07
- 8,298 training tracklets, 2 clips + mirrored, 256-d: ViT-B vjepa_ft8_hr_cam_p32 (trained on 525 people, teacher for 525-people
  runs, no validation leak) and ViT-L vjepa_L_ft8_hr_cam_p32_all (625 people, teacher for the final retrain only)

## EXP-046 (E10) - Does fine-tuned V-JEPA ViT-L use frame order? (test only, no training)
- **Date:** 2026-12-07
- In order 83.2 / 75.0; reversed 82.6 / 74.8; 2-frame pairs shuffled 82.7 / 74.2; all 16 frames shuffled 81.5 / 72.8 (Rank-1 / mAP)
- **Interpretation:** order barely matters (pairs shuffled -0.5 Rank-1): ViT-L recognises people almost entirely by appearance.
  The full shuffle costs a little more because it also breaks the 2-frame tubes V-JEPA embeds together

## Smoke tests (2026-12-07)
- smoke_e1e4: all of E1-E4 on together, 2 epochs, final test with extras + re-ranking ran (val 52.9 after 2 epochs); distillation term about 1.9 at epoch 1 vs ID 6.3
- smoke_resume: 2 short pretraining epochs, then --resume continued at epoch 3 with the saved best score

## EXP-047 (E1) - Attention pooling over frames (--pool attn)
- **Date:** 2026-12-07
- **Result:** validation 74.5 / 75.2 (mean 74.85; epochs 28 / 20); test 62.4/49.9 and 60.9/49.0; extras+rr 62.9/58.2 and 61.6/57.2; probe 53% / 51%
- **Interpretation:** passes the rule by 0.05. Test is below the baseline (64.1/51.2) on both seeds, which the rule ignores but the
  combination stage must re-check with two seeds before it goes into the final recipe
- **Third seed (seed 2, run as a check):** validation 73.5 (epoch 32); test 61.6/49.0, extras+rr 63.2/58.3. Three-seed mean
  74.4 -> E1 no longer passes; the first two seeds were a lucky draw
- Note: second power cut of the day during the E2 seed-1 run; E2 seed 1 rerun from scratch

## EXP-048 (E2) - Triplet positives from other cameras only (--pos-other-cam)
- **Date:** 2026-12-07
- **Result:** validation 74.3 / 74.8 (mean 74.55); test 60.9/49.2 and 62.9/49.9; extras+rr 61.3/57.0 and 64.0/59.0; probe 58% / 56%
- **Third seed (seed 2):** validation 74.5 (epoch 32); test 63.0/49.8, extras+rr 63.5/59.5; probe 54%
- **Interpretation:** fails. Three-seed mean 74.53 (74.3 / 74.8 / 74.5). Insisting on other-camera positives removes the
  easy same-camera pairs, but the camera loss and erasing already push the model across cameras

## EXP-049 (E3) - Memory of 2,048 earlier fingerprints as extra negatives (--neg-memory 2048)
- **Date:** 2026-12-07
- **Result:** validation 73.7 / 73.7; test 62.4/50.3 and 62.6/50.0; extras+rr 64.4/60.0 and 64.5/58.6; probe 61% / 61%
- **Interpretation:** fails. The remembered fingerprints come from older versions of the encoder, so the "hardest" negatives
  in memory are partly stale; the label stage has only 55 steps per epoch, so the encoder changes a lot between them

## EXP-045 (E4, step 2) - Distillation from V-JEPA ViT-B (--distill, weight 10)
- **Date:** 2026-12-07
- **Result:** validation 73.6 / 74.3 (mean 73.95); test 61.4/48.1 and 61.7/48.9; extras+rr 61.7/56.9 and 62.6/57.8; probe 53% / 52%
- **Interpretation:** fails. The student moved towards the teacher's camera-blindness (probe 52-53% vs 48-62%), but copying
  how a 86M-parameter model arranges people did not make the 5.5M model better at telling them apart

## EXP-052 (E8) - Cross-camera pseudo-identities without labels (--pseudo)
- **Date:** 2026-12-07
- **Setup:** start from the web-cut-out v2 Temporal LeJEPA (label-free, validation 39.7). Every 5 epochs: fingerprint all 7,040
  training tracklets, camera-normalise, k-reciprocal (Jaccard) distance, DBSCAN (min 3); the clusters replace person labels for
  the ID loss and triplet; camera loss, erasing and everything else as in the label recipe. True labels only print cluster purity
- **eps 0.6:** 227-317 clusters from 6,542-7,000 tracklets (525 real people), purity 41% -> 54%; best validation 55.1 (epoch 40);
  test 46.0 / 31.2, re-ranked 45.5 / 36.0, extras+rr 45.9 / 36.2
- **eps 0.5:** 395-438 clusters, purity 60-63%; best validation 54.7 (epoch 30); test 45.4 / 30.4, extras+rr 44.7 / 35.0
- **Choice:** eps 0.6 (higher validation mAP; purity is never used to choose)
- **Interpretation:** the best label-free result of the project by far (validation 39.7 -> 55.1; test 29.6/18.5 -> 46.0/31.2; the earlier
  pseudo-pair method, EXP-013, reached Rank-1 36.1 from an older start). Clusters are about half pure, yet training on them still helps: a cluster that merges two
  similar-looking people still teaches the model to ignore camera and background. 
- **Label runs from this start (525):** validation 72.2 / 73.1 (mean 72.65; epochs 14 / 26); test 58.3/45.9 and
  59.8/47.5; extras+rr 59.1/52.8 and 61.1/56.2; probe 54% / 52%
- **Verdict:** fails as a starting point for labels, despite the much better label-free start (66.4 already at label epoch 2).
  Half-pure clusters taught the model to merge similar-looking people, the fine distinctions the label stage needs

## Smoke tests, round 2 (2026-12-07)
- E7 (--part-pred 4): 9.4 GB, 0.26 s/step -> about 3.5 h for 30 epochs
- E9 (--model small --hr): 17.0 GB on a 16 GB card -> Windows spilled into system memory, 30 s/step (14 h per epoch).
  First smoke run of E7 and E9 had crashed on a line-order bug in web_cutout_v2 (fixed). Retest with --grad-ckpt queued
- E9 label stage (--hr): 12.2 GB, 0.34 s/step, works

## EXP-050 (E7) - Predict body parts in pretraining (--part-pred 4, weight 0.5)
- **Date:** 2026-12-07
- **Change:** besides the 4 future frame summaries, the model predicts 4 horizontal bands (head to feet) of patch tokens of every
  future frame, with its own projector, predictor and SIGReg
- **Result (no labels):** best validation 36.7 (epoch 16) vs 39.7; test 26.4 / 16.4 vs 29.6 / 18.5; 2.95 h
- **Result (labels, 525):** validation 75.5 / 75.2 (mean 75.35; epochs 46 / 38); test 65.7/54.3 and 65.4/53.4 (baseline 64.1/51.2,
  62.2/49.4); re-ranked 66.8/62.4 and 66.5/61.9; extras+rr 67.7/62.9 and 66.1/61.6 (baseline 65.4/60.2, 61.5/57.8); probe 53% / 55%
- **Interpretation:** passes, by 0.55 above the mark, and test agrees (+3.1 mAP on average), the first idea of the week where it
  does. Worse without labels, better with them: the opposite of E5, E6 and E8. Predicting body bands makes the patch tokens carry
  local detail (a bag strap, shoe colour); the label-free score reads only the summary token, which loses a little, but the label
  stage can pull that detail into the fingerprint. Supports the view that detail, not the training objective, limits the Tiny model

## EXP-053 - Label-stage stack: E7 pretraining + E1 attention pooling
- **Date:** 2026-12-07
- **Result:** validation 73.8 / 74.5 (mean 74.15) vs E7 alone 75.35; test 64.5/52.4 and 62.9/51.7 vs 65.7/54.3 and 65.4/53.4;
  extras+rr 64.9/60.2 and 64.4/59.8
- **Interpretation:** attention pooling makes E7 worse, consistent with E1's third seed. Label-stage layer: nothing is added;
  E7 with the plain recipe is the candidate final model (unless E9 changes the backbone)

## EXP-051 (E9) - ViT-Small at full resolution (--model small --hr --grad-ckpt)
- **Date:** 2026-12-07/08
- **Change:** ViT-Small (21.6M) on 256x128 frames with 16x16 patches (same 128 tokens as Tiny at 128x64); recipe otherwise the
  web-cut-out v2 one; gradient checkpointing (without it: 17.0 GB on a 16 GB card, 30 s/step). 7.4 h pretraining
- **Result (no labels):** best validation 40.1 (epoch 20) vs 39.7; test 30.9 / 18.8 vs 29.6 / 18.5; NN same camera 84%
- **Result (labels, 525, --hr):** validation 74.1 / 73.8 (mean 73.95; epochs 24 / 18); test 61.9/49.7 and 63.3/50.2;
  extras+rr 64.7/60.0 and 64.3/59.2; camera probe 70% / 69% (Tiny 48-62%)
- **Interpretation:** fails. Four times the parameters and four times the pixels gave the same label-free score and a slightly
  worse label stage. The bigger model learns the camera more strongly (probe 70%), and with 525 people it peaks early and then
  declines (seed 1: 73.8 at epoch 18, 71.3 at epoch 58). Caveat: the label recipe (learning rate, epochs) was tuned for Tiny and
  kept unchanged by the one-change rule. More detail helped when it came from the training task (E7), not from size alone

## EXP-054 - Final Temporal LeJEPA: cut-outs v2 + body-part prediction, all 625 people
- **Date:** 2026-12-08
- **Recipe:** E7 pretraining (mars_temporal_tiny_web_v2_parts) + unchanged label stage, --train-all --stop-epoch 42 (mean of the
  E7 seeds' best epochs, 46 and 38)
- **Result (test):** 67.8 / 55.7; re-ranked 69.2 / 64.5; extras 67.7 / 55.8; **extras + re-ranked 69.4 / 64.5**;
  cross-camera 73.8 / 60.7; camera probe 50%
- **vs previous final (tiny_sup_web_v2_p32_all):** 65.5 / 53.5 plain, 67.9 / 63.0 extras + re-ranked -> replaces it as the headline
