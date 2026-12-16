# Black-box sequence optimization with a language model

**Columbia University · IEOR E6617 · Project 2 · Fall 2026**

Can learning where to search help a language model find better sequences under a fixed evaluation budget? This project replaces the reinforcement learning step in the inner loop of [LLOME](https://arxiv.org/abs/2410.22296) with Gaussian black-box optimization. It compares three soft-prompt search methods, an approach that perturbs model weights, and a fine-tuning baseline that skips search.

The experiment uses Pythia-70M-deduped and one synthetic Ehrlich objective from Holo. Each sequence has 32 positions and 32 possible symbols per position. A transition rule determines feasibility. Four pattern-matching scores determine the quality of a feasible sequence. The optimization goal is to discover high-scoring feasible sequences under a limited number of calls to this objective, referred to as the **oracle**.

## Experimental design

The initial archive contains 2,165 distinct sequences, including 1,333 feasible sequences. The best initial score is 0.0625. The model learns to rewrite an input into a nearby, higher-scoring target through supervised fine-tuning (SFT). All methods start from the same checkpoint.

In each **outer round**, the model receives 100 distinct, high-scoring inputs. It refines them over five stages. The search methods use 16 updates per stage and 20 proxy evaluations per update. The proxy is the model's average log probability of the proposed output under the original instruction and input. Temporary perturbations are removed before scoring. The inner loop makes no oracle calls.

Each stage produces 20 final proposals per input. The highest-ranked valid proposal for each input advances to the next stage. The outer loop pools the 10,000 proposals, removes duplicates and known sequences, and evaluates up to 1,000 new sequences in proxy rank order. These scores enter the archive used for the next round of fine-tuning. Each method maintains its own archive after initialization.

The directory name **10055** denotes 100 inputs, five refinement stages per round and five outer rounds. Each method follows a single trajectory with base seed 0. Later rounds build on earlier rounds.

| Method | What changes during candidate generation |
| --- | --- |
| [SFT-only](results/10055/sft_only/) | Runs the generation, ranking and fine-tuning loop without inner search. |
| [Fixed](results/10055/fixed/) | Updates the center of a 64-dimensional soft-prompt search distribution with fixed isotropic variance. |
| [Diag](results/10055/diagonal/) | Learns a separate standard deviation for each prompt coordinate along with the center. |
| [Diag-VR](results/10055/diagonal_vr/) | Uses ten mirrored pairs with shared randomness and a leave-one-pair-out baseline for the scale update. |
| [Guided-ES](results/10055/guided_es/) | Searches 32 coefficients in the final attention output projection. A basis from the initial fine-tuning update defines the coordinates. Recent gradient estimates determine which directions receive more sampling variance. |

## Parameter selection

The [population sweep](results/population_sweep/summary.csv) compared 16, 20, 24, 28 and 32 evaluations per update under a cap of 1,600 proxy calls. The [KL sweep](results/kl_sweep/summary.csv) compared four limits on distribution changes with an unconstrained update. The main prompt experiments use 20 evaluations per step. Diag-VR retains bounds on standard deviations with KL backtracking disabled.

## Results

All five methods completed five rounds. The [comparison](results/10055/comparison/comparison.csv) includes the full runs and two ways to match the query budget. The [round-level data](results/10055/comparison/five_rounds_detail.csv) show when improvements occurred. Feasibility is measured over all new queries. The mean score includes only feasible sequences. The high-score threshold of 0.1875 was chosen after inspecting the scores.

| Method | New queries | Feasible | Mean feasible score | Best score | Score ≥ 0.1875 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT-only | 4,805 | 77.17% | 0.094406 | 0.2109375 | 428 |
| Fixed | 5,000 | 82.22% | 0.093271 | 0.25 | 184 |
| Diag | 5,000 | 82.24% | 0.097041 | 0.1875 | 417 |
| Diag-VR | 5,000 | 80.26% | 0.095000 | 0.1875 | 22 |
| Guided-ES | 5,000 | 77.32% | 0.084365 | 0.28125 | 117 |

Guided-ES found the highest individual score, **0.28125**, at query 4,933. It reached that score once. Of its 117 qualifying sequences, 110 appeared in round five. Its mean score among feasible sequences was the lowest of the five methods. Diag achieved the highest feasible mean and found 417 qualifying sequences, all scoring exactly 0.1875.

SFT-only produced 4,805 new queries. Comparing the first 4,805 queries gives SFT-only and Diag 428 and 363 qualifying sequences, respectively. Matching the number of queries **within each round** gives 428 and 416. The difference arises because many qualifying sequences appeared late in the run. For Guided-ES, the first 4,805 queries miss the best sequence and give a maximum of 0.1875. Taking the first 815, 1,000, 1,000, 1,000 and 990 queries from successive rounds retains that sequence. Fixed has the highest maximum under the first comparison and Guided-ES under the second. Both comparisons select from recorded runs without retraining under a smaller budget.

[Guidance diagnostics](results/10055/guided_es/guidance_by_round.csv) cover the 300 updates after warm-up across 25 refinement stages. The ratio of sampling variance inside the historical subspace to variance outside it averaged 1.074 and peaked at 1.507, below the allowed maximum of 4.

The evidence is limited to one synthetic task and one base seed. It does not establish robustness across seeds or transfer to real molecular datasets. Guided-ES also changes the intervention point and dimensionality, so its comparison with prompt search cannot isolate the effect of historical guidance.

## Repository contents

| Location | Contents |
| --- | --- |
| [Initial data](ES_adaptive/outputs/bbo_data/) | Synthetic objective, labeled archive, starting inputs, training pairs and validation pairs. |
| [Prompt search](llome/bbo_baseline/) | Fixed and learned Gaussian optimizers, candidate generation and evaluation. |
| [Guided-ES](ES_adaptive/bbo_baseline/history_es.py) | Weight-space parameterization, direction history and adaptive sampling. |
| [Colab notebooks](notebooks/) | Experiment cells for parameter selection, Diag-VR, SFT-only and Guided-ES. |
| [Main results](results/10055/) | One directory per method with a `round_metrics.csv` file. The `comparison` directory contains the five-method budget analysis. |
| [Evaluation checks](submission_eval/) | Additional diagnostics on the synthetic task and checks of the sampling procedure. |

The [final ZIP archives](https://github.com/Event66Horizon/Blackbox-Optimization-for-ML-High-Dimensional-Data/releases/tag/experiment-archives-v1) contain all five rounds for each method. The [results index](results/) pairs each download with its CSV summary. Other checkpoints and intermediate archives are excluded from version control.

## Contribution

I completed the project individually, including data preparation, model fine-tuning, optimizer implementation, experimental design and evaluation. The implementation builds on [LLOME](https://github.com/prescient-design/llome) and [Holo](https://github.com/prescient-design/holo-bench). The project extensions include the paired variance-reduction estimator in Diag-VR and the combination of a fine-tuning-derived weight basis with adaptive history guidance in Guided-ES.
