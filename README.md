<p align="center">
  <a href="https://arxiv.org/abs/2610.39316"><img src="assets/taxomfm.png" width="100%" alt="TaxoMFM — A Taxonomy-Aware Foundation Model for the Human Gut Microbiome. Species, genus, family and order."></a>
</p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2610.39316">arXiv 2610.39316</a></strong> &nbsp; · &nbsp;
  <a href="https://arxiv.org/pdf/2610.39316">Paper PDF</a> &nbsp; · &nbsp;
  <a href="#matching-samples-across-species-vocabularies">Results</a> &nbsp; · &nbsp;
  <a href="examples/README.md">Examples</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <strong><a href="https://github.com/haochen-MBZUAI">Haochen Xue</a><sup>*</sup> &nbsp; Anastasia Godneva<sup>*</sup> &nbsp; Yulong Li<sup>*</sup></strong> &nbsp; Qi Cao &nbsp; Zhaodong Wu<br>
  Kaiyu Liang &nbsp; Jionglong Su &nbsp; Eran Segal &nbsp; Imran Razzak<br>
  <sub>* Equal contribution</sub>
</p>

**TaxoMFM represents each gut microbiome sample as a taxonomic tree.** The [encoder](taxomfm/model.py) combines taxon identity, rank and abundance at each node. A learned attention bias distinguishes relationships such as two species sharing a genus or two genera sharing a family.

During [pretraining](taxomfm/pretrain.py), TaxoMFM masks entire genera or families. The decoder reconstructs abundance from order down to species by predicting how each parent’s abundance splits among its children.

[![TaxoMFM architecture showing taxonomy-aware attention, subtree masking and hierarchical reconstruction.](assets/architecture.png)](assets/architecture.png)

## Matching samples across species vocabularies

We represented each gut sample using both MetaPhlAn 3 and MetaPhlAn 4 species vocabularies. When a species had no match, TaxoMFM assigned its abundance to the nearest shared genus, family or order.

[![Figure 4. TaxoMFM ranks first in cosine separation, Recall@1 and Recall@5, and ties with randomized taxonomy for retained abundance. Darker cells indicate higher rank within each column.](assets/cross-vocabulary.png)](assets/cross-vocabulary.png)

The true and randomized trees both retained **81.44%** of the original abundance. When matching samples across vocabularies in both directions, TaxoMFM ranked the correct sample first **86.64%** of the time, compared with **1.23%** for the randomized tree ([Figure 4 and Table 8](https://arxiv.org/pdf/2610.39316v2#page=10)).

## Recovering changes in the microbial community

We changed the total abundance of a genus or redistributed abundance among its species while keeping the total fixed. We then masked the same species in each pair of profiles and measured how accurately each model recovered the change.

| Model | Genus abundance error ↓ | Within-genus composition error ↓ | Combined error ↓ |
| :--- | ---: | ---: | ---: |
| Species only | 0.736 | 0.994 | 1.730 |
| Randomized taxonomy | 0.823 | 1.414 | 2.237 |
| Without hierarchical composition learning | 0.722 | 1.228 | 1.950 |
| **TaxoMFM** | **0.642** | **0.956** | **1.598** |

With the true taxonomic tree, TaxoMFM achieved **28.6% lower combined error** than with shuffled parent–child links and **7.6% lower error** than the species-only model ([Table 6](https://arxiv.org/pdf/2610.39316v2#page=9)).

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
