# Final results for the 10055 experiment

Each [release archive](https://github.com/Event66Horizon/Blackbox-Optimization-for-ML-High-Dimensional-Data/releases/tag/experiment-archives-v1) contains the full five-round history of one method. The CSV files summarize the same runs.

| Method | Round metrics | Final archive | Size |
| --- | --- | --- | ---: |
| SFT-only | [CSV](10055/sft_only/round_metrics.csv) | [sft_only_round05_resume.zip](https://github.com/Event66Horizon/Blackbox-Optimization-for-ML-High-Dimensional-Data/releases/download/experiment-archives-v1/sft_only_round05_resume.zip) | 423.2 MiB |
| Fixed | [CSV](10055/fixed/round_metrics.csv) | [fixed_outer05_complete_resume.zip](https://github.com/Event66Horizon/Blackbox-Optimization-for-ML-High-Dimensional-Data/releases/download/experiment-archives-v1/fixed_outer05_complete_resume.zip) | 452.4 MiB |
| Diag | [CSV](10055/diagonal/round_metrics.csv) | [diagonal_outer05_complete_resume.zip](https://github.com/Event66Horizon/Blackbox-Optimization-for-ML-High-Dimensional-Data/releases/download/experiment-archives-v1/diagonal_outer05_complete_resume.zip) | 452.6 MiB |
| Diag-VR | [CSV](10055/diagonal_vr/round_metrics.csv) | [diagonal_vr_outer05_complete_resume.zip](https://github.com/Event66Horizon/Blackbox-Optimization-for-ML-High-Dimensional-Data/releases/download/experiment-archives-v1/diagonal_vr_outer05_complete_resume.zip) | 452.1 MiB |
| Guided-ES | [CSV](10055/guided_es/round_metrics.csv) | [guided_es_round05_resume.zip](https://github.com/Event66Horizon/Blackbox-Optimization-for-ML-High-Dimensional-Data/releases/download/experiment-archives-v1/guided_es_round05_resume.zip) | 431.5 MiB |

[Five-method comparison](10055/comparison/comparison.csv) · [Per-round results](10055/comparison/five_rounds_detail.csv)

The Guided-ES archive uses the internal directory name `weight_adaptive`. Each `outer_XX` directory contains `round_summary.json` and the cumulative evaluation history in `history_after.jsonl`.
