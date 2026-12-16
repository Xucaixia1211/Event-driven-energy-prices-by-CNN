"""Stage 1 results for Table 4 and individual settings in Tables S.3 and S.4."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from .paper_benchmarks import (NEURAL_MODELS, choose_threshold, fit_joint_affine,
                               fit_neural, fit_raw_logistic, predict_neural, window_scores)
from .paper_data import binary_indices, load_windows, original_stage1


RULES = ("range", "drawup", "drawdown", "slope", "volatility", "ar", "cusum")
CLASSICAL_MODELS = RULES + ("joint_affine", "raw_logistic")
BENCHMARKS = NEURAL_MODELS + CLASSICAL_MODELS
METRICS = ("accuracy", "precision", "recall", "f1", "auc")


def _metrics(y, prediction, score):
    return (accuracy_score(y, prediction),
            precision_score(y, prediction, zero_division=0),
            recall_score(y, prediction, zero_division=0),
            f1_score(y, prediction, zero_division=0),
            roc_auc_score(y, score))


def evaluate_benchmarks(seeds=(40, 41, 42), epochs=30, *, models=None,
                        q_min=.20, tau=.30, standardise=True, gamma=2):
    """Return percentage means and sample SDs across seeds (Table 4 by default).

    Pass a model name or a sequence of names to run a subset. For S.3 use
    models="general", standardise=False and vary q_min or tau. For S.4 use
    those same raw inputs at the baseline cutoffs and compare gamma=2 and 0.
    Each seed first averages the six commodities equally. Deterministic methods
    run once and, like single-seed runs, have no sample SD.
    """
    names = BENCHMARKS if models is None else ((models,) if isinstance(models, str) else tuple(models))
    seeds = tuple(seeds)
    if not names or len(set(names)) != len(names) or set(names) - set(BENCHMARKS):
        raise ValueError(f"Choose distinct model names from {BENCHMARKS}")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one seed and no repeated seeds")
    x, meta, _ = load_windows(q_min=q_min, tau=tau)
    y = (meta.label.to_numpy() > 0).astype(int)
    split = original_stage1(meta)
    results = {name: [] for name in names}
    for commodity in meta.commodity.unique():
        ids = binary_indices(meta, split, commodity)
        train, valid, test = (ids[s] for s in ("train", "validation", "test"))
        if any(name in RULES or name == "joint_affine" for name in names):
            ft, fv, fe = (window_scores(x[i]) for i in (train, valid, test))
        for name in names:
            if name in NEURAL_MODELS:
                runs = []
                for seed in seeds:
                    model = fit_neural(name, x[train], y[train], seed, epochs=epochs,
                                       standardise=standardise, gamma=gamma)
                    score = predict_neural(model, x[test], margin=True)
                    runs.append(_metrics(y[test], score > 0, score))
            elif name in RULES:
                cutoff = choose_threshold(ft[name], fv[name], y[valid])
                runs = [_metrics(y[test], fe[name] > cutoff, fe[name])]
            else:
                if name == "joint_affine":
                    fitted, _ = fit_joint_affine(ft, y[train], fv, y[valid])
                    features = np.column_stack([fe[k] for k in ("slope", "volatility", "ar")])
                else:
                    fitted, _ = fit_raw_logistic(x[train], y[train], x[valid], y[valid])
                    features = x[test]
                runs = [_metrics(y[test], fitted.predict(features), fitted.predict_proba(features)[:, 1])]
            results[name].append(runs)

    rows = []
    for name, values in results.items():
        per_seed = 100 * np.mean(values, axis=0)
        row = {"model": name}
        for metric, samples in zip(METRICS, per_seed.T):
            row[metric] = samples.mean()
            row[metric + "_sd"] = samples.std(ddof=1) if len(samples) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")
