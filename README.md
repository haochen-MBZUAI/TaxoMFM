# TaxoMFM

**A Taxonomy-Aware Foundation Model for the Human Gut Microbiome**

TaxoMFM combines species abundances and taxonomic relationships to learn
microbiome representations across species, genus, family, and order.

## Three advantages

1. **Multilevel representation.** Capture species-level patterns and broader
   community structure in a single representation.
2. **Consistent hierarchical reconstruction.** Learn abundances across taxonomic
   ranks while preserving parent-child composition.
3. **Reusable encoder.** Reuse a frozen encoder across tasks and train a small
   MLP for each.

<details>
<summary><b>Model framework</b></summary>

[![TaxoMFM framework](docs/assets/taxomfm-framework.png)](docs/assets/taxomfm-framework.pdf)

</details>

## Code overview

The code covers public-data pretraining and classification of **Crohn's disease**,
**acute diarrhea**, and **NAFLD** versus healthy controls.

| File | Purpose |
| :--- | :--- |
| [model.py](taxomfm/model.py) | Encoder, hierarchical decoder, and MLP head |
| [losses.py](taxomfm/losses.py) | Multiscale reconstruction and hierarchical composition losses |
| [data.py](taxomfm/data.py), [taxonomy.py](taxomfm/taxonomy.py) | Input features, masking, and taxonomic relations |
| [download_public.py](taxomfm/download_public.py), [prepare_public.py](taxomfm/prepare_public.py) | Public-data download and preparation |
| [pretrain.py](taxomfm/pretrain.py), [finetune.py](taxomfm/finetune.py) | Pretraining and downstream MLP training |
| [public_pipeline.py](taxomfm/public_pipeline.py) | Run pretraining and all three tasks |
| [embed.py](taxomfm/embed.py), [predict.py](taxomfm/predict.py) | Representation export and prediction |
| [configs/](configs/), [tests/](tests/) | Training configurations and tests |

## Run

Requires Python 3.10+, PyTorch, and R with curatedMetagenomicData.
See [installation](docs/TRAINING.md#installation) for setup.

```bash
python -m pip install -e '.[data,test]'

python -m taxomfm.download_public --output data/public_raw
Rscript scripts/download_cmd.R data/public_raw
python -m taxomfm.prepare_public \
  --source-root data/public_raw --output data/public_three_tasks --seed 42

CUDA_VISIBLE_DEVICES=0 python -m taxomfm.public_pipeline \
  --data data/public_three_tasks --output runs/public_three_tasks \
  --config configs/public_pretrain.json \
  --head-config configs/public_heads.json --device cuda
```

Results are saved to `runs/public_three_tasks/results.csv`.

[Training guide](docs/TRAINING.md) 
