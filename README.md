# A convolutional framework for detecting event-driven dynamics in energy price series

This repository contains the code, frozen input data and reported numerical outputs for:

> Caixia Xu and Piotr Fryzlewicz, *A convolutional framework for detecting event-driven dynamics in energy price series*.

The current preprint is available on [arXiv:2609.00402](https://arxiv.org/abs/2609.00402). The repository is organised as a compact reproducibility release rather than as a record of exploratory development.

## Repository contents

- `code/` contains the shared CNN models, simulation and empirical functions, and notebooks.
- `data/` contains the frozen FRED export, its metadata and the curated event catalogue.
- [Simulation CSVs](results/simulation/) and [empirical CSVs](results/application/) contain the numerical results. See the [data dictionary](DATA_DICTIONARY.md) for units and aggregation.

## Revised paper: function entry points

The functions use the two files in `data/` directly. They require no private checkpoints or precomputed splits. [Run the main comparisons](#running-the-revised-comparisons) or use individual functions below.

From the repository root, start Python with `PYTHONPATH=code python`. The following example generates the pooled training sample and the nested training set for the first mixed-scenario replication. Both CNNs use the same fitting subset.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from simulation.paper_scenarios import generate_theorem9_sample, balanced_nested_subset
from models import build_paper_cnn

seed = 1_110_000_000 + 3 * 10_000_000 + 4_000  # mixed, replication 0
n = 200
pool, labels, _ = generate_theorem9_sample(1000, 40, "mixed", seed + 1)
X, y = balanced_nested_subset(pool, labels, n, seed + n)
fit, val = train_test_split(np.arange(n), test_size=.2, stratify=y, random_state=seed + 81)
X_test, y_test, family = generate_theorem9_sample(4000, 40, "mixed", seed + 2)
practical = build_paper_cnn("practical", X[fit], seed=seed + n + 3)
general = build_paper_cnn("general", X[fit], seed=seed + n + 3)
# Each model accepts float32 windows of shape (batch, 1, T) and returns two logits.
```

| Paper use | Function | Inputs and result |
|---|---|---|
| Four simulation scenarios (§4.1) | `simulation.paper_scenarios.generate_theorem9_sample` | Pass sample size, window length, scenario (`slope`, `volatility`, `ar`, or `mixed`) and seed. Returns scenario-scaled, unclipped windows, binary labels and family identifiers. The paper uses length 40. |
| CNNs (§4.2, §5.4) | `models.build_paper_cnn` | Choose `practical` for the single branch or `general` for the shared head and six additional statistical families. Pass **fitting windows only**. The practical path keeps the input scale. |
| Simulation BatchNorm (§4.2) | `models.shared_head.calibrate_simulation_bn(model, X[fit])` | After training, refresh the practical path's running moments on the fitting subset. Returns the model in evaluation mode. |
| Statistical rules and CUSUM (Table 4) | `application.paper_benchmarks.window_scores`, `choose_threshold` | Compute seven score vectors separately for train, validation and test. For each commodity and rule, call `t = choose_threshold(train_score, val_score, y_val)`, then classify by `test_score > t`. |
| Empirical joint affine (Table 4) | `application.paper_benchmarks.fit_joint_affine` | Pass the training and validation score dictionaries and labels. Returns a fitted pipeline and the selected regularisation parameter. For test prediction, stack slope, volatility and AR columns in that order. |
| Raw-window logistic (Table 4) | `application.paper_benchmarks.fit_raw_logistic` | Like the joint affine model, fit on training data. Select C from 0.1, 1 and 10 by validation F1, then validation AUC, then smaller C. |
| Neural comparison (Table 4) | `application.paper_comparison.evaluate_benchmarks()` | Each of eight networks uses one mean and population SD per commodity, estimated on the downsampled training windows only. The same transform applies to validation and test. The default includes the nine non-neural comparisons. |
| Loss ablation (§S.4.2) | `application.paper_benchmarks.weighted_focal_loss` | Use the same training-set class weights. Set `gamma=2` for focal loss or `gamma=0` for weighted cross-entropy. |
| Hierarchy and case (Tables 5–6, §5.6) | `application.paper_analysis.fit_hierarchy`, `predict_hierarchy`, `run_hierarchy` | Each Stage 1 detector uses raw prices. In both the main and supplementary hierarchies, `standardise_event_windows` centres each Stage 2 window and divides by its own population SD (floor 1e-6) during training, validation, testing and deployment. |
| Paired simulation (Table 1, Figure 3) | `simulation.paper_rules.calibrate_rules`, `compare_replication` | Calibrate once per scenario. Each call returns test AUC and error for the two CNNs, three exact statistical rules, oracle and joint affine. Average over replication indices 0–499; Figure 3 uses sample SDs of error. |
| Label sensitivity (§S.4.1) | `application.paper_comparison.evaluate_benchmarks` | At overlap .30 use impact cutoffs 0, .15, .20 and .25. At impact .20 also use overlaps .25 and .35. Rebuild labels and splits, retaining the event-date anchor. Zero disables impact filtering. |
| Hierarchical errors (§S.4.3) | `application.paper_events.hierarchy_errors(confusion)` | Pass the original four-class count matrix (true classes in rows). Returns four disjoint error counts and the three-class matrix after merging geopolitical and supply-financial. |
| Cross-commodity event evaluation (§S.4.4) | `application.paper_events.event_holdout`, `event_detection` | Keep all commodity records of a test episode together. Resample whole groups of events that share price observations. |

For example, to compute one paired simulation comparison from scratch:

```python
from simulation.paper_rules import calibrate_rules, compare_replication
cal = calibrate_rules("mixed")
metrics = compare_replication("mixed", repeat=0, n=200, calibration=cal)
print(metrics["practical"])  # test error and AUC on the same windows as the general CNN
```

Tables S.3 and S.4 use the general CNN on **raw** Stage 1 prices, unlike Table 4. All three use paired training seeds 40–42. For a single setting:

```python
import torch
from application.paper_comparison import evaluate_benchmarks
torch.set_num_threads(4)
print(evaluate_benchmarks(models="general", standardise=False, q_min=0, tau=.30))
print(evaluate_benchmarks(models="general", standardise=False, gamma=0))
```

Rebuild the §S.4.4 allocation from the full baseline data before downsampling:

```python
from application.paper_data import load_windows
from application.paper_events import event_holdout
X, meta, events = load_windows()
split = event_holdout(meta, events)
assert len(split["stage1"]["test"]) == len(split["stage2"]["test"]) == 7157
```

Stage 1 contains 19 training, five validation and seven test events. Both stages share the test windows. For Table S.9 count only true event windows. For Table S.8 pass positive-window predictions (columns `event`, `seed`, `stage1_pred`) and `split["groups"]` to `event_detection`. Use `split["event"]` for the underlying event IDs. To audit individual impact exclusions, call `event_catalogue` in `application.paper_data` with pre-cutoff prices and a cutoff. It returns the score `q` and the decision `excluded` for each candidate.

## Shared model framework

`code/models/general_cnn.py` implements the common architecture: one or more feature branches are evaluated in parallel, their pooled outputs are concatenated, and a common head produces the final score or class logits. The two analyses select different instances of this framework through parameters rather than redefining its structure.

- `code/models/hierarchical_classifiers.py` builds the trainable three-block CNN used at each stage of the hierarchical application.
- `code/models/classical_statistic_classifiers.py` builds the fixed CNN classifiers based on range, drawup, drawdown and slope and the realised-volatility and AR approximations used in the simulations.
- `code/models/benchmark_classifiers.py` contains the ResNet-type CNN, MLP, LSTM and FT-Transformer architectures used only in the empirical comparison.

The empirical and simulation modules contain the fitting and evaluation functions. The empirical notebook illustrates the practical CNN and calls the revised benchmark comparison.

## Environment

The revised scripts use Python 3.12.7 on arm64 macOS. The SciPy version matters for ties in the event allocation. Install the recorded dependencies in a fresh environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch may require a platform-specific installation command on systems with CUDA. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) if the command above is not suitable for the target machine.

## Running the revised comparisons

From the repository root, run either quick check before a full CPU run:

```bash
./run_all.sh empirical-smoke     # one seed and epoch, selected models, both stages and case
./run_all.sh simulation-smoke    # one mixed replication at N=200
./run_all.sh empirical           # Table 4, Tables 5–6, error counts and case; seeds 40–42
./run_all.sh simulation          # four scenarios, three training sizes, 500 paired replications each
./run_all.sh all                 # both full runs
```

Results print to the terminal. For a single empirical task use `PYTHONPATH=code python -m application.paper_analysis --part hierarchy` or `--part comparison`. The case uses seed 40. The sensitivity, loss and event-holdout functions above are separate analyses.

## Results by table

| Paper | CSV files |
|---|---|
| Table 1 and Figure 3 | [Simulation means and SDs](results/simulation/theorem9_oracle/T40_R500_D9/theorem9_results_summary.csv), [paired replications](results/simulation/theorem9_oracle/T40_R500_D9/theorem9_results_raw.csv), calibration and oracle frequencies in the same directory |
| Tables S.1–S.2 | [Representation and approximation checks](results/simulation/representation/) |
| Table 3 | [Stage 1 by commodity](results/application/stage1_binary_metrics.csv) |
| Table 4 | [Means](results/application/paper_baseline_comparison_average_6commodities.csv), [sample SDs](results/application/paper_baseline_comparison_std_6commodities.csv) and [components](results/application/paper_baseline_comparison_components_6commodities.csv) |
| Tables 5–6 | [Hierarchical metrics](results/application/hierarchical_metrics.csv) and [confusion percentages](results/application/multiclass_confusion_percent.csv) |
| Tables S.3–S.4 | [Threshold sensitivity](results/application/threshold_sensitivity.csv) and [loss ablation](results/application/loss_ablation.csv) |
| Tables S.5–S.6 | [Errors by seed](results/application/hierarchical_errors.csv) and [three-class metrics](results/application/three_class_metrics.csv) |
| Tables S.7–S.10 | [Event-holdout metrics and intervals](results/application/event_holdout_metrics.csv), [event recalls](results/application/event_holdout_recall.csv) and [split counts](results/application/event_holdout_composition.csv) |
| Table S.11 | [Original sample composition](results/application/sample_composition.csv) |
| Figures 8, S.2 and S.3 | [Case-study predictions](results/application/case_study_predictions.csv) |

The figures in `figures/` and the separate `theorem9_ar_phi_sensitivity.csv` belong to the [initial release](https://github.com/Xucaixia1211/Event-driven-energy-prices-by-CNN/tree/fa7a97e).

## Reproducibility details

- Empirical windows contain 80 consecutive available prices. Only Stage 1 training negatives are downsampled, using seed 42.
- Simulations use paired samples generated by `compare_replication`. Run the full comparison to obtain Monte Carlo summaries.
- Floating-point differences can arise across PyTorch versions, hardware backends and operating systems.

## Data

The price series are public daily observations downloaded from [Federal Reserve Economic Data (FRED)](https://fred.stlouisfed.org/). The included `data/price.csv` contains only the six series used in the paper so that later source revisions do not alter the reproduction. Details of the series and data terms are provided in `data/README.md` and `data/FRED_README.txt`.

The event table was curated for this study. It records the event intervals, key dates, categories and source information used by the labelling procedure. Different commodities associated with the same historical episode are represented by separate records, in accordance with the paper.

## Licence

The original code and documentation in this repository are released under the MIT License. The FRED data remain subject to the terms of their original providers, and this repository does not relicense third-party data or linked source material. See `data/README.md`.
