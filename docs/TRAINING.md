# Training and inference

[Back to README](../README.md)

The public pipeline pretrains one TaxoMFM model from random initialization, then
fits separate frozen-encoder MLPs for `crohn`, `acute_diarrhea`, and `nafld`.
All commands below run from the repository root.

## Installation

Use Python 3.10+ and a PyTorch build matching your CUDA environment. From the
repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,test]'
```

The public exporter uses R 4.5, Bioconductor 3.22, and
curatedMetagenomicData 3.18.0. Run once in R:

```r
install.packages("BiocManager", repos = "https://cloud.r-project.org")
BiocManager::install(version = "3.22")
BiocManager::install("curatedMetagenomicData", ask = FALSE, update = FALSE)
```

## Pretraining inputs and losses

Pretraining masks approximately 10% of detected genera, at least one per sample,
and all species belonging to the selected genera. Training masks change by epoch;
validation masks remain fixed. Visible species abundances are renormalized before
ancestor abundances and log/CLR features are computed. All visible species and
masked subtree leaves are retained.

The objective adds **multiscale CLR reconstruction MSE** and **hierarchical
conditional cross-entropy**, each with weight 1. Hierarchical decoding uses grouped
log-softmax and sums log probabilities along each path. Branches without species
descendants are excluded. Validation accumulates the loss statistics over the
full validation set before normalization.

During downstream training, the encoder stays in `eval()` mode and its features
are computed once without gradients. Only the MLP parameters are optimized, using
cross-entropy and balanced sampling of the training classes. The test split is
evaluated after validation selects the head.

## Hardware

The default pretraining configuration uses CUDA BF16 and four data-loader workers.
Install a PyTorch build compatible with your GPU environment before installing the
project. Choose a GPU with `CUDA_VISIBLE_DEVICES=0`.

For CPU or a GPU without BF16 support, copy `configs/public_pretrain.json`, set
`precision` to `fp32` and `num_workers` to `0`, and pass the new file to `--config`.
Use `--device cpu` for CPU execution. The small CPU fixture in
[examples/README.md](../examples/README.md) checks installation without a full run.
GPU memory requirements depend on the sample's species and ancestor counts;
this release does not specify an unmeasured minimum VRAM or full-run duration.

## Run individual stages

Pretraining:

```bash
python -m taxomfm.pretrain \
  --data data/public_three_tasks/pretrain \
  --config configs/public_pretrain.json \
  --output runs/pretrain --device cuda
```

Train a Crohn's-disease MLP with the public head settings:

```bash
python -m taxomfm.finetune \
  --data data/public_three_tasks/crohn \
  --checkpoint runs/pretrain/best.pt \
  --task classification --output runs/crohn --device cuda \
  --epochs 20 --patience 5 --batch-size 8 --encoder-batch-size 8 \
  --lr 1e-4 --weight-decay 1e-4 --seed 42 \
  --selection-metric auroc --balance-classes
```

Replace `crohn` with `acute_diarrhea` or `nafld` for the other tasks. The generic
entry point also supports multiclass classification and regression. Use
`--task regression` without class balancing or AUROC selection for regression.

## Resume

For the complete pipeline, repeat the original `taxomfm.public_pipeline` command
with `--resume`. Input files and configurations must remain unchanged.

- Pretraining resumes from `last.pt` at an epoch boundary. If interrupted before
  the first completed epoch, it restarts from the same initialization.
- Completed MLP tasks are reused after verifying their completion marker, output
  hashes, and pretrained-checkpoint hash.
- An interrupted MLP starts afresh: first move only its incomplete output folder
  out of the pipeline directory, then rerun with `--resume`.
- Version 0.2.0 training outputs need a fresh output directory because validation
  aggregation and the training-resume format changed in 0.2.1.

For standalone pretraining, append `--resume` to the pretraining command.
Prediction and embedding export require a new output directory.

## Outputs

| Stage | Files |
| :--- | :--- |
| Pipeline | `pipeline.json`, `results.csv` |
| Pretraining | `best.pt`, `last.pt`, `run.json`, `history.json` |
| Each MLP | `best.pt`, `run.json`, `history.json`, `test_metrics.json`, `test_predictions.csv`, `complete.json` |

Checkpoints contain the exact taxonomy, encoder configuration, and abundance
smoothing constant. An incompatible dataset vocabulary is rejected.
`results.csv` contains `task`, `accuracy`, and `auroc` for the three new test runs.

## Export sample representations

```bash
python -m taxomfm.embed \
  --data data/public_three_tasks/pretrain \
  --checkpoint runs/public_three_tasks/pretrain/best.pt \
  --split test --output runs/test_embeddings --device cuda
```

This saves `embeddings.npy` and aligned `sample_ids.txt`. The default full encoder
outputs one 512-dimensional vector per sample.
