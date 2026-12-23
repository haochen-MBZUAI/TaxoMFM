<p align="center">
  <a href="https://arxiv.org/abs/2610.39316"><img src="assets/taxomfm.png" width="100%" alt="TaxoMFM — A Taxonomy-Aware Foundation Model for the Human Gut Microbiome. TaxoGut-HPP spans 100,806 profiles, 231 source cohorts and 48 tasks."></a>
</p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2610.39316">arXiv 2610.39316</a></strong> &nbsp; · &nbsp;
  <a href="https://arxiv.org/pdf/2610.39316">Paper PDF</a> &nbsp; · &nbsp;
  <a href="#cross-cohort-transfer">Results</a> &nbsp; · &nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp; · &nbsp;
  <a href="examples/README.md">Public data</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <strong><a href="https://github.com/haochen-MBZUAI">Haochen Xue</a><sup>*</sup> &nbsp; Anastasia Godneva<sup>*</sup> &nbsp; Yulong Li<sup>*</sup></strong> &nbsp; Qi Cao &nbsp; Zhaodong Wu<br>
  Kaiyu Liang &nbsp; Jionglong Su &nbsp; Eran Segal &nbsp; Imran Razzak<br>
  <sub>* Equal contribution</sub>
</p>

<p align="center">
  <sub>Xi’an Jiaotong-Liverpool University &nbsp; · &nbsp; Mohamed bin Zayed University of Artificial Intelligence &nbsp; · &nbsp; Weizmann Institute of Science</sub>
</p>

**What can we learn from the relatives of a missing species?** TaxoMFM hides entire branches of the microbial family tree and learns to reconstruct them from the rest of the community. A single embedding captures both the abundance of individual species and the composition of larger groups.

## Cross-cohort transfer

How well does a model trained on one set of cohorts transfer to a new one? In the [paper](https://arxiv.org/abs/2610.39316), we held each target cohort out of both pretraining and downstream training. TaxoMFM achieved the highest AUROC among the models we evaluated on all three cohorts.

| Prediction task | Held-out cohort | Best baseline | TaxoMFM | Δ AUROC |
| :--- | :--- | ---: | ---: | ---: |
| Colorectal cancer | Yang et al. (n = 194) | 0.763 | **0.838** | +0.075 |
| Type 2 diabetes | MetaCardis (n = 783) | 0.697 | **0.736** | +0.039 |
| Inflammatory bowel disease | HMP/IBDMDB (n = 130) | 0.693 | **0.722** | +0.029 |

<details>
<summary>Compare all seven models</summary>

| Model | Colorectal cancer | Type 2 diabetes | Inflammatory bowel disease |
| :--- | ---: | ---: | ---: |
| Random Forest | 0.619 | 0.634 | 0.631 |
| MIOSTONE | 0.643 | 0.562 | 0.693 |
| PhyloGCNE | 0.610 | 0.602 | 0.567 |
| MGM | 0.744 | 0.670 | 0.664 |
| BiomeGPT | 0.763 | 0.683 | 0.679 |
| Species-only | 0.759 | 0.697 | 0.688 |
| **TaxoMFM** | **0.838** | **0.736** | **0.722** |

All entries are AUROC. The best baseline is selected separately for each task.

</details>

The full **TaxoGut-HPP** benchmark covers 40 classification and 8 regression tasks across disease, gut health, host traits and liver ultrasound phenotypes. The [public workflow](examples/README.md) in this repository trains a model from scratch on public data for three separate classification tasks.

## How TaxoMFM works

[![TaxoMFM architecture. The encoder combines taxonomic relationships and abundance. The decoder reconstructs a masked subtree at four ranks.](assets/architecture.png)](assets/architecture.png)

1. **Encode the community.** The [encoder](taxomfm/model.py) uses relationships between species, genera, families and orders to guide attention. Two species in the same genus share information through their common ancestors.
2. **Reconstruct a branch.** During [pretraining](taxomfm/pretrain.py), the model sees a profile with selected genera or families [masked](taxomfm/data.py). The [loss](taxomfm/losses.py) measures both abundance at each rank and how each parent’s abundance is divided among its children.
3. **Reuse the embedding.** [Export vectors](taxomfm/embed.py) for individual samples or freeze the encoder and [train a prediction head](taxomfm/finetune.py) for each task.

## Quickstart

Run the small CPU example with Python 3.10+ and synthetic profiles. It trains for two epochs and exports one embedding per test sample. Run the commands from a fresh checkout on macOS or Linux.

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

The demo writes **16 × 64** embeddings to `runs/vectors/embeddings.npy` and matching sample IDs to `runs/vectors/sample_ids.txt`. Use fresh output directories for a new run.

**Ready for real profiles?** [Run the public-data workflow](examples/README.md) for Crohn’s disease, acute diarrhea and nonalcoholic fatty liver disease (NAFLD), each compared with healthy controls.

## Citation

[Read the preprint](https://arxiv.org/abs/2610.39316) · [Download BibTeX](TaxoMFM.bib) · [Ask a question](https://github.com/haochen-MBZUAI/TaxoMFM-reproduction/issues)

```bibtex
@misc{xue2026taxomfm,
  title         = {{TaxoMFM}: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome},
  author        = {Xue, Haochen and Godneva, Anastasia and Li, Yulong and Cao, Qi
                   and Wu, Zhaodong and Liang, Kaiyu and Su, Jionglong
                   and Segal, Eran and Razzak, Imran},
  year          = {2026},
  eprint        = {2610.39316},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2610.39316}
}
```
