# Manuscript figures and results

[Back to README](../README.md)

**TaxoMFM: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome**

This page collects the manuscript's framework and selected classification results. The assets were synchronized with the manuscript on 2026-09-14.

## Framework

[View Figure 2 as a vector PDF](assets/taxomfm-framework.pdf).
The README PNG was rendered from the current manuscript PDF; the figure content
was not redrawn or modified.

## Selected foundation-model comparison

| Model | Crohn's disease | Acute diarrhea | NAFLD |
| :--- | ---: | ---: | ---: |
| MGM | 0.948 | 0.977 | 0.947 |
| Waypoint-45M | 0.936 | 0.973 | 0.935 |
| Pope et al. | 0.953 | 0.986 | 0.963 |
| BiomeGPT | 0.964 | 0.989 | 0.945 |
| GUT-FORMer | 0.955 | 0.993 | 0.952 |
| MBEmbed | 0.947 | 0.979 | 0.940 |
| **TaxoMFM** | **0.979** | **0.996** | **0.986** |

All entries are AUROC. Values are transcribed from the following manuscript tables:

| Task | Source table | LaTeX label |
| :--- | :--- | :--- |
| Crohn's disease | Additional AUROC results for general and immune-related diseases (part I) | `tab:appendix_general_immune` |
| Acute diarrhea | Additional AUROC results for neurological, infectious, and host-related tasks | `tab:appendix_neuro_infectious` |
| NAFLD | Representative classification performance | `tab:classification-results` |

[Download the table as CSV](paper-results.csv).

The manuscript evaluates models on TaxoGut-HPP. The public example in this
repository uses publicly available profiles, starts pretraining from random
initialization, and uses a separate 70/15/15 train/validation/test split. Its
full-run results will be produced by the training commands in the README.

Original data resources and their source terms are listed in [DATA.md](../DATA.md).
