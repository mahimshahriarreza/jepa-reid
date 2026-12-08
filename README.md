# Finding People Again: Temporal LeJEPA and V-JEPA 2.1 for Video Person Re-ID

Course project, Pattern Recognition & Neural Networks (Mahim Shahriar Reza, December 2026).

Video person re-identification on **MARS**: given a short clip of a person on one camera, rank every clip from the
other cameras by how likely it is to show the same person. We study joint-embedding predictive architectures (JEPAs),
models that learn without labels by predicting the embeddings of hidden or future parts of their input:

* **Temporal LeJEPA** (ours): a 5.5M-parameter ViT-Tiny that predicts the embeddings of 4 future frames from 4 past
  frames, kept from collapsing by LeJEPA's SIGReg, optionally also predicting 4 horizontal body bands of every
  future frame. Pretrained on MARS plus person cut-outs from web video, then given a standard re-ID label stage.
* **V-JEPA 2.1** (Meta): frozen readouts, labelled heads and fine-tuning of the ViT-B and ViT-L encoders.

## Results (MARS test, Rank-1 / mAP in %)

| Model | Params | Without re-ranking | With re-ranking |
|---|---|---|---|
| Raw pixels (16x32 thumbnails) | - | 8.6 / 3.8 | - |
| LeJEPA, no labels | 5.5M | 27.4 / 12.8 | - |
| Temporal LeJEPA, no labels | 5.5M | 33.9 / 17.3 | - |
| Temporal LeJEPA + cut-outs + pseudo-identities, no labels | 5.5M | 46.0 / 31.2 | 45.5 / 36.0 |
| ViT-Tiny from random weights + labels | 5.5M | 56.1 / 42.2 | 58.6 / 52.6 |
| **Temporal LeJEPA + cut-outs + body-part prediction + labels** | 5.5M | **67.7 / 55.8** | **69.4 / 64.5** |
| V-JEPA 2.1 ViT-B, fine-tuned | 87M | 81.6 / 71.9 | 83.9 / 81.9 |
| **V-JEPA 2.1 ViT-L, fine-tuned** | 300M | **83.2 / 76.0** | **84.5 / 83.8** |

Labelled models: trained on all 625 MARS training people, test-time extras on (all 32 stored frames + mirrored for
ViT-Tiny; 2 clips + mirrored for V-JEPA), re-ranking = k-reciprocal (k1 = 20, k2 = 6, lambda = 0.1).
Every choice was made on 100 held-out training people (validation); the test set was only used to report numbers.
The full research log, failures included, is in [`docs/experiments.md`](docs/experiments.md) (EXP-001 to EXP-054).

## Repository layout

```
jepa_reid/            reusable code
  data/               MARS / iLIDS-VID loading and caches, GPU augmentation (crops, colour, background swap), masks
  models/             ViT-Tiny/Small, LeJEPA, Temporal LeJEPA (+ body-part prediction), V-JEPA 2.1 loader and heads
  losses/             SIGReg, contrastive loss
  eval/               Rank-1 / mAP, camera probe, shortcut diagnostics, k-reciprocal re-ranking, pseudo-pairs
scripts/              one entry point per step or experiment (each file explains itself in its docstring)
site/                 source of the results website (static HTML/JS)
docs/                 experiments.md (research log), dataset_notes.md, web_video_sources.txt
requirements.txt      Python packages; environment.yml creates the conda env from it
```

Not in the repository: `data/` (datasets and caches), `outputs/` (runs, checkpoints, logs), `site_data/` and
`site_dist/` (website data with MARS images, never published).

## 1. Setup

Tested on Windows 11 with an RTX 4080 (16 GB), Python 3.11, PyTorch 2.15 + CUDA. All commands below run from the
project root (the folder containing this README).

```
conda env create -f environment.yml          # or: conda create -n jepa-reid python=3.11
conda activate jepa-reid
# install PyTorch with CUDA from https://pytorch.org first if pip picks a CPU-only build
pip install -r requirements.txt
pip install -e .                             # makes `import jepa_reid` work from the scripts
```

Disk: about 80 GB for the MARS caches (128x64 and full 256x128), plus about 12 GB for the web cut-outs.

## 2. Data

| Dataset | Where to get it | Put it in |
|---|---|---|
| MARS | official MARS page (Zheng et al., ECCV 2016): `bbox_train`, `bbox_test` and the `info` files (`tracks_train_info.mat`, `tracks_test_info.mat`, `query_IDX.mat`, `train_name.txt`, `test_name.txt`) | `data/mars/bbox_train`, `data/mars/bbox_test`, `data/mars/info` |
| iLIDS-VID (pilot only) | official iLIDS-VID page | `data/ilids-vid/i-LIDS-VID`, `data/ilids-vid/train-test people splits` |
| Web video for cut-outs | 80 Pexels videos + MOT17/MOT20, listed in `docs/web_video_sources.txt` | `data/web/videos/`, `data/web/mot/` |
| V-JEPA 2.1 weights | downloaded automatically by `torch.hub` on first use | (torch cache) |

MARS and iLIDS-VID are for research use only and are not redistributed here.

Build the caches once:

```
python scripts/build_mars_cache.py           # 128x64 frames + person masks + the fixed 525/100 validation split
python scripts/build_mars_cache_hr.py        # full-resolution 256x128 frames (V-JEPA, test-time extras)
python scripts/build_web_cutouts.py          # person cut-outs from web video -> data/mars/cache_hr/web_cutouts
python scripts/eval_pixel_mars.py            # optional: the raw-pixel floor
```

## 3. Our final model: Temporal LeJEPA with body-part prediction (ViT-Tiny)

```
# label-free pretraining, 30 epochs (about 3 h on an RTX 4080)
python scripts/train_temporal_mars.py --name mars_temporal_tiny_web_v2_parts --web web_cutouts --recipe v2 --part-pred 4 --resume

# label stage on 525 people, chosen on the 100 validation people (about 10 min per run; we ran seeds 0 and 1)
python scripts/train_tiny_supervised.py --name tiny_sup_e7_parts --init outputs/runs/mars_temporal_tiny_web_v2_parts/best_val.pt --P 32 --erase-p 0.5 --cam-adv 0.3 --seed 0

# final model: all 625 people, stopped at the mean of the seeds' best epochs (46 and 38 -> 42)
python scripts/train_tiny_supervised.py --name tiny_sup_e7_parts_all --init outputs/runs/mars_temporal_tiny_web_v2_parts/best_val.pt --P 32 --erase-p 0.5 --cam-adv 0.3 --train-all --stop-epoch 42
```

Each run writes `outputs/runs/<name>/` with `config.json`, `log.csv`, `best_val.pt` and `final.json` (test scores:
plain, re-ranked, test-time extras, extras + re-ranked). `--resume` continues an interrupted pretraining run.

Variants from the paper, all in the same two scripts:

| Variant | Flags |
|---|---|
| Temporal LeJEPA on MARS only | `train_temporal_mars.py --name mars_temporal_tiny` |
| + web cut-outs, recipe v2 (previous best) | `--web web_cutouts --recipe v2` |
| ViT-Tiny from random weights | `train_tiny_supervised.py --init none ...` |
| Pseudo-identities, no labels (E8) | `train_tiny_supervised.py --pseudo --init <pretrained best_val.pt> --P 32 --erase-p 0.5 --cam-adv 0.3` |
| Improvement ideas E1-E6, E9 | `--pool attn`, `--pos-other-cam`, `--neg-memory 2048`, `--distill <npz>`; pretraining `--xframe-weight 0.5`, `--cam-adv 0.1`, `--model small --hr --grad-ckpt` (label stage `--hr`) |

## 4. V-JEPA 2.1

```
# frozen tokens once, then a labelled head on frozen features (minutes)
python scripts/extract_vjepa_tokens.py --size base
python scripts/train_vjepa_supervised.py --name vjepa_sup_only --size base --jepa-weight 0

# fine-tune the last 8 blocks at 256x128 with erasing, camera loss and 32 people per step
python scripts/train_vjepa_finetune.py --name vjepa_ft8_hr_cam_p32_all --size base --init-run vjepa_sup_only --cache cache_hr --train-blocks 8 --erase-p 0.5 --cam-adv 0.3 --P 32 --grad-checkpoint --lr-backbone 4e-5 --lr-head 4e-4 --epochs 35 --train-all

# the same recipe on ViT-L (about 3.3 h, 12.3 GB)
python scripts/extract_vjepa_tokens.py --size large
python scripts/train_vjepa_supervised.py --name vjepa_L_sup_only --size large --jepa-weight 0
python scripts/train_vjepa_finetune.py --name vjepa_L_ft8_hr_cam_p32_all --size large --init-run vjepa_L_sup_only --cache cache_hr --train-blocks 8 --erase-p 0.5 --cam-adv 0.3 --P 32 --grad-checkpoint --lr-backbone 4e-5 --lr-head 4e-4 --epochs 35 --train-all
```

Without `--train-all` the same commands train on 525 people and choose the epoch on validation (we used 40 epochs
there). Frame-order test (E10): `python scripts/eval_frame_shuffle.py --run vjepa_L_ft8_hr_cam_p32_all`.

## 5. Other experiments in the paper

| Paper section | Scripts |
|---|---|
| iLIDS-VID pilot, camera shortcut | `explore_ilidsvid.py`, `check_dataloader.py`, `eval_pixel_baseline.py`, `make_masks.py`, `train_lejepa.py`, `diagnose_shortcut.py`, `show_views.py`, `plot_run.py` |
| LeJEPA vs Temporal LeJEPA on MARS | `explore_mars.py`, `train_mars.py`, `train_temporal_mars.py`, `compare_mars.py`, `analyze_camera.py` |
| Pseudo-pairs, contrastive, who/how split | `check_pseudo_pairs.py`, `train_pseudo_mars.py`, `train_contrastive_mars.py`, `train_split_mars.py` |
| Frozen V-JEPA readouts and heads | `eval_vjepa_frozen.py`, `eval_vjepa_variants.py`, `train_vjepa_head.py`, `train_vjepa_supervised.py`, `eval_rerank.py` |
| V-JEPA side experiments | `adapt_vjepa_temporal.py`, `build_ilids_extra.py`, `pretrain_vjepa_cutouts.py`, `pretrain_vjepa_cutouts_v2.py`, `diagnose_cutout_readout.py`, `ensemble_eval.py` |
| More web video (LUPerson) | `download_luperson.py` (list: `data/web/luperson_vnames.txt` from the LUPerson project), then `build_web_cutouts.py` |
| Distillation teacher (E4) | `extract_teacher_fingerprints.py --run vjepa_ft8_hr_cam_p32` |
| Sanity tests | `test_sigreg.py`, `test_metrics.py`, `check_model.py` |

The exact settings of every run are in `docs/experiments.md`, and each run saves its full `config.json`.

## 6. Results website

`scripts/export_site_data.py` computes everything the site shows (rankings, fingerprints, a browser-sized ONNX model)
into `site_data/`, and `scripts/pack_site.py --password <...>` encrypts it with the site code from `site/` into
`site_dist/`, a static folder for any host. `site_data/` contains MARS images and must not be published unencrypted.

## Acknowledgements

LeJEPA (Balestriero and LeCun, 2025), V-JEPA 2.1 (Meta FAIR, 2026), MARS (Zheng et al., 2016),
iLIDS-VID (Wang et al., 2014), MOT17/MOT20, Pexels. We thank our course instructor for suggesting the person
cut-out experiment.
