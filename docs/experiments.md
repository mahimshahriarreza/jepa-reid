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