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