# Temporal LeJEPA: A World-Model Approach to Video Person Re-ID

Course project (Deep Learning & Neural Networks).
Extends LeJEPA from single images to video: instead of matching views of one frame,
the model predicts future-frame embeddings from past frames (world-model objective),
with SIGReg preventing collapse. Compared against a standard LeJEPA baseline.

## Structure
- `jepa_reid/` – reusable code (models, data, losses, evaluation)
- `scripts/` – training / evaluation entry points
- `configs/` – one config per experiment
- `notebooks/` – analysis and plots
- `docs/` – experiment log and report notes
- `data/`, `outputs/` – datasets and checkpoints (not tracked by Git)

## Environment
conda env: `jepa-reid` (Python 3.11, PyTorch + CUDA)

## Recreating the environment
conda env create -f environment.yml
If PyTorch installs without GPU support, reinstall it using the CUDA command from pytorch.org.