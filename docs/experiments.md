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
- **Result:** Rank-1 _8.9%_ ± _1.5%_, Rank-5 _24.2%_, mAP _18.0_ (10 splits)
- **Interpretation:**