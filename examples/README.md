# TaxoMFM examples

[TaxoMFM](../README.md) · [CPU quickstart](#quickstart) · [Training configuration](../configs/public_pretrain.json) · [Prediction heads](../configs/public_heads.json)

## Quickstart

Train on synthetic profiles and export embeddings on CPU with Python 3.10+.

```bash
git clone https://github.com/haochen-MBZUAI/TaxoMFM-reproduction.git
cd TaxoMFM-reproduction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy scipy scikit-learn

python -m taxomfm.demo_data --output examples/synthetic
python -m taxomfm.pretrain --data examples/synthetic \
  --config configs/demo.json --output runs/demo --device cpu
python -m taxomfm.embed --data examples/synthetic \
  --checkpoint runs/demo/best.pt --output runs/vectors --device cpu
```

## Train on public gut microbiome profiles

The [pipeline](../taxomfm/public_pipeline.py) pretrains one encoder from random initialization, freezes it, and fits three binary classifiers. Each compares people with Crohn’s disease, acute diarrhea or NAFLD against healthy controls. The tasks share participant splits with pretraining. This workflow uses its own public-data splits and produces its own scores.

### Prepare your environment

Run all shell commands from the repository root. Start with the Python environment in the [quickstart](#quickstart). For the full workflow, use a CUDA-enabled PyTorch installation on a GPU that supports BF16. Install the extra Python packages and check the implementation.

```bash
python -m pip install pandas pytest
python -m pytest -q
```

The [R exporter](../scripts/download_cmd.R) requires **curatedMetagenomicData 3.18.0**. In a dedicated R 4.5 environment, run the following with Bioconductor 3.22.

```r
install.packages("BiocManager", repos = "https://cloud.r-project.org")
BiocManager::install(version = "3.22", ask = FALSE)
BiocManager::install("curatedMetagenomicData", ask = FALSE, update = FALSE)
stopifnot(as.character(packageVersion("curatedMetagenomicData")) == "3.18.0")
```

### Download and prepare profiles

The Python downloader uses [GMHI](https://github.com/jaeyunsung/GMHI_2020) and [GMWI2](https://github.com/danielchang2002/GMWI2). The R script exports [curatedMetagenomicData](https://bioconductor.org/packages/curatedMetagenomicData/). Check the original data sources for their terms of use. The repository records [input checksums](../taxomfm/resources/source_downloads.json) and [sample IDs](../taxomfm/resources/public_samples.csv).

```bash
python -m taxomfm.download_public --output data/public_raw
Rscript scripts/download_cmd.R data/public_raw
python -m taxomfm.prepare_public \
  --source-root data/public_raw --output data/public_three_tasks --seed 42
```

Inspect `data/public_three_tasks/data_report.json` before training.

### Train and evaluate

```bash
CUDA_VISIBLE_DEVICES=0 python -m taxomfm.public_pipeline \
  --data data/public_three_tasks --output runs/public_three_tasks \
  --config configs/public_pretrain.json \
  --head-config configs/public_heads.json --device cuda
```

Read `runs/public_three_tasks/results.csv` for the three test results. The selected encoder is in `runs/public_three_tasks/pretrain/best.pt`. Use [embed.py](../taxomfm/embed.py) to export representations or [predict.py](../taxomfm/predict.py) to run a trained head.

## Try classification on synthetic data

After the [CPU quickstart](#quickstart), reuse its checkpoint to test a prediction head locally.

```bash
python -m taxomfm.finetune --data examples/synthetic \
  --checkpoint runs/demo/best.pt --task classification \
  --epochs 2 --output runs/smoke_head --device cpu
```
