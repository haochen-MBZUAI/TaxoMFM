<p align="center">
  <a href="https://arxiv.org/abs/2610.39316"><img src="assets/taxomfm.png" width="100%" alt="TaxoMFM — A Taxonomy-Aware Foundation Model for the Human Gut Microbiome. Species, genus, family and order."></a>
</p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2610.39316">arXiv 2610.39316</a></strong> &nbsp; · &nbsp;
  <a href="https://arxiv.org/pdf/2610.39316">Paper PDF</a> &nbsp; · &nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp; · &nbsp;
  <a href="examples/README.md">Public data</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <strong><a href="https://github.com/haochen-MBZUAI">Haochen Xue</a><sup>*</sup> &nbsp; Anastasia Godneva<sup>*</sup> &nbsp; Yulong Li<sup>*</sup></strong> &nbsp; Qi Cao &nbsp; Zhaodong Wu<br>
  Kaiyu Liang &nbsp; Jionglong Su &nbsp; Eran Segal &nbsp; Imran Razzak<br>
  <sub>* Equal contribution</sub>
</p>

**TaxoMFM learns from the taxonomic tree of the gut microbiome.** It represents each sample at the species, genus, family and order levels. The [encoder](taxomfm/model.py) uses shared ancestry to guide attention between taxa.

During [pretraining](taxomfm/pretrain.py), TaxoMFM masks entire genera or families. The decoder reconstructs abundance at each rank and learns how a parent’s abundance is distributed among its children.

[![TaxoMFM architecture showing taxonomy-aware attention, subtree masking and hierarchical reconstruction.](assets/architecture.png)](assets/architecture.png)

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

## Citation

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
