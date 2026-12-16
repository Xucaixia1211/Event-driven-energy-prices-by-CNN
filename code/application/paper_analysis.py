"""Original split, three practical-CNN fits. Run with python -m application.paper_analysis."""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader, TensorDataset

from models import build_paper_cnn
from .paper_benchmarks import fit_neural, predict_neural, standardise_event_windows
from .paper_data import (binary_indices, case_windows, load_windows, original_stage1,
                         original_stage2)
from .paper_events import hierarchy_errors


def fit_stage2(windows, meta, split, node, seed=40, epochs=30):
    """Fit weather (1) or geopolitical (2) on true events, selecting by validation F1."""
    if node not in (1, 2) or epochs < 1:
        raise ValueError("Use node 1 or 2 and a positive epoch count")
    labels = meta.label.to_numpy()
    tr, va = (ids[labels[ids] >= node] for ids in (split["train"], split["validation"]))
    y = (labels[tr] == node).astype(int)
    # Give commodity–event records equal mass, then balance the two classes.
    records = meta.loc[tr, ["commodity", "event_id"]]
    base = 1 / records.groupby(["commodity", "event_id"]).event_id.transform("size").to_numpy()
    mass = np.array([base[y == c].sum() for c in (0, 1)])
    if not len(va) or not (mass > 0).all():
        raise ValueError("Stage 2 requires both training classes and validation windows")
    weight = base * (mass.sum() / (2 * mass))[y]
    weight /= weight.mean()
    x = standardise_event_windows(windows[tr])
    v = standardise_event_windows(windows[va])
    node_seed = seed + 100 * node
    data = TensorDataset(torch.from_numpy(x[:, None]), torch.from_numpy(y),
                         torch.as_tensor(weight, dtype=torch.float32))
    train = DataLoader(data, batch_size=128, shuffle=True,
                       generator=torch.Generator().manual_seed(node_seed))
    valid = DataLoader(torch.from_numpy(v[:, None]), batch_size=256)
    model = build_paper_cnn("practical", x, seed=node_seed)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    best = -1.
    for _ in range(epochs):
        model.train()
        for xb, yb, wb in train:
            opt.zero_grad()
            lp = model(xb).log_softmax(1)[torch.arange(len(yb)), yb]
            loss = (-(1 - lp.exp()).square() * lp * wb).sum() / wb.sum().clamp_min(1e-8)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(xb) for xb in valid]).argmax(1).numpy()
        score = f1_score(labels[va] == node, pred, zero_division=0)
        if score > best:
            best, state = score, deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval()


def fit_hierarchy(windows, meta, stage1, stage2, seed=40, epochs=30):
    """Table 5 uses raw Stage 1 prices, distinct from the Table 4 comparison."""
    detectors = {}
    for commodity in meta.commodity.unique():
        tr = binary_indices(meta, stage1, commodity)["train"]
        detectors[commodity] = fit_neural(
            "practical", windows[tr], meta.loc[tr, "label"].to_numpy() > 0,
            seed, standardise=False, epochs=epochs)
    nodes = [fit_stage2(windows, meta, stage2, k, seed, epochs) for k in (1, 2)]
    return detectors, nodes


@torch.no_grad()
def predict_hierarchy(fit, windows, meta):
    """Use the same fitted models and transforms on joint tests and post-cutoff cases.

    Margins for all nodes are returned for diagnostics. Only routed nodes decide the class.
    """
    detectors, nodes = fit
    if len(meta) != len(windows):
        raise ValueError("Each window requires a matching commodity")
    event = np.empty(len(meta))
    for commodity, rows in meta.groupby("commodity").indices.items():
        event[rows] = predict_neural(detectors[commodity], windows[rows], margin=True)
    z = torch.from_numpy(standardise_event_windows(windows)[:, None])
    margins = []
    for model in nodes:
        logits = torch.cat([model(batch) for batch in z.split(256)])
        margins.append((logits[:, 1] - logits[:, 0]).numpy())
    weather, geo = margins
    pred = np.where(event <= 0, 0, np.where(weather > 0, 1, np.where(geo > 0, 2, 3)))
    return meta.assign(event=event, weather=weather, geopolitical=geo, prediction=pred)


def hierarchy_tables(frame):
    """Table 5 branch metrics, Table 6 row percentages, and S.5–S.6 counts."""
    y = frame.label.to_numpy()
    pred = frame.prediction.to_numpy()
    routed = frame.event.to_numpy() > 0
    branches = {}
    for name, route, scope, target in (
        ("event", np.ones(len(y), bool), y >= 0, y > 0),
        ("weather", routed, y > 0, y == 1),
        ("geopolitical", routed & (frame.weather.to_numpy() <= 0), y >= 2, y == 2),
    ):
        use = route & scope
        score = frame[name].to_numpy()[use]
        truth, guess = target[use], score > 0
        n = route.sum()
        branches[name] = dict(
            evaluated=int(use.sum()), routed=int(n),
            accuracy=accuracy_score(truth, guess) if use.any() else np.nan,
            precision=precision_score(truth, guess, zero_division=0),
            recall=recall_score(truth, guess, zero_division=0),
            f1=f1_score(truth, guess, zero_division=0),
            auc=roc_auc_score(truth, score) if len(np.unique(truth)) == 2 else np.nan,
            purity=use.sum() / n if n else np.nan,
            effective_accuracy=(truth == guess).sum() / n if n else np.nan)
    cm = confusion_matrix(y, pred, labels=range(4))
    errors, merged = hierarchy_errors(cm)
    return (pd.DataFrame(branches).T, 100 * cm / cm.sum(1, keepdims=True),
            pd.Series(errors), merged)


def run_hierarchy(seeds=(40, 41, 42), epochs=30):
    """Average scores after routing separately for each fit. Use seed 40 for the case."""
    x, meta, _ = load_windows()
    s1 = original_stage1(meta)
    s2, ids = original_stage2(meta, s1)
    tables, cases = [], None
    for seed in seeds:
        fit = fit_hierarchy(x, meta, s1, s2, seed, epochs)
        frame = predict_hierarchy(fit, x[ids], meta.loc[ids])
        tables.append(hierarchy_tables(frame))
        if seed == 40:
            cases = predict_hierarchy(fit, *case_windows())
    branches, confusion, errors, merged = zip(*tables)
    return dict(branches=sum(branches) / len(branches), confusion=np.mean(confusion, axis=0),
                errors=pd.DataFrame(errors, index=seeds), three_class_counts=dict(zip(seeds, merged)),
                case=cases)


def main():
    import argparse
    from .paper_comparison import evaluate_benchmarks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="One epoch, one seed, reduced comparison")
    parser.add_argument("--part", choices=("all", "comparison", "hierarchy"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = dict(seeds=(40,), epochs=1) if args.smoke else {}
    if args.smoke:
        print("Pipeline check only. These are not paper estimates.")
    if args.part != "hierarchy":
        models = ("practical", "general", "raw_logistic") if args.smoke else None
        print("Table 4 (%)")
        print(evaluate_benchmarks(models=models, **settings).round(2).to_string())
    if args.part != "comparison":
        result = run_hierarchy(**settings)
        print("Table 5", result["branches"].round(4).to_string(), sep="\n")
        print("Table 6 (%)", result["confusion"].round(1), sep="\n")
        print("Table S.5", result["errors"], sep="\n")
        print("Case study, seed 40: windows by predicted class")
        print(pd.crosstab(result["case"].commodity, result["case"].prediction))


if __name__ == "__main__":
    main()
