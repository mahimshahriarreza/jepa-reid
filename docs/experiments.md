# Experiment Log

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