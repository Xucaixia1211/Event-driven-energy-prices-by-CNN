"""Event identities, event-level uncertainty and hierarchical error accounting."""
import re
from itertools import product

import numpy as np
import pandas as pd


def underlying(row):
    """Name-based identity; no use of prices, labels, splits or model outcomes."""
    name = str(row['subcategory']).lower()
    year = int(pd.Timestamp(row['start_date']).year)
    aliases = [
        ('gulf_war_1990', r'gulf war|iraq invades kuwait'),
        ('gfc_2008', r'lehman|global financial crisis'),
        ('iran_embargo_2012', r'eu embargo on iranian'),
        ('oil_crash_2014', r'shale boom and opec'),
        ('iran_sanctions_2018', r'exits iran nuclear'),
        ('covid_2020', r'covid'),
        ('ukraine_invasion_2022', r'russia invades ukraine'),
        ('israel_redsea_2023', r'israel-hamas'),
        ('iraq_war_2003', r'iraq war begins'),
        ('hurricane_harvey_2017', r'hurricane harvey'),
        # The natural-gas record combines Katrina and Rita: keep the whole
        # compound episode with both storms, not on opposite sides of a split.
        ('gulf_hurricanes_2005', r'hurricane katrina|hurricane rita|double-hurricane'),
    ]
    for key, pattern in aliases:
        if re.search(pattern, name):
            return key
    return f'{year}_' + re.sub(r'[^a-z0-9]+', '_', name).strip('_')


def overlapping_groups(spans):
    """Group event IDs across commodities and join overlapping spans within each.

    Supply (commodity, underlying_id, first, last) with inclusive endpoints.
    Each span covers the documented event period and its positive windows.
    """
    parents = {}
    def root(x):
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    by_commodity = {}
    for commodity, event, first, last in spans:
        if last < first:
            raise ValueError("Span ends before it starts")
        parents.setdefault(event, event)
        by_commodity.setdefault(commodity, []).append((first, last, event))
    for records in by_commodity.values():
        for i, (first, last, event) in enumerate(records):
            for other_first, other_last, other in records[i + 1:]:
                if first <= other_last and other_first <= last:
                    parents[root(event)] = root(other)
    return {e: root(e) for e in parents}


def _balanced_assignment(counts, events):
    """Assign indivisible units using only commodity/class and event counts."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    # One binary variable per unit/split, then one absolute deviation per
    # nonempty count/split. Normalising each deviation gives every cell equal weight.
    n = len(counts)
    cells = np.column_stack((counts.reshape(n, -1), events)).T
    cells = cells[cells.sum(1) > 0]
    cost = np.r_[np.zeros(3 * n), np.repeat(1 / cells.sum(1), 3)]
    x = np.arange(3 * n).reshape(n, 3)
    rows, lower, upper = [], [], []

    def add(indices, values, low, high, deviation=None):
        row = np.zeros(len(cost))
        row[indices] = values
        if deviation is not None:
            row[deviation] = -1
        rows.append(row)
        lower.append(low)
        upper.append(high)

    for unit in x:
        add(unit, 1, 1, 1)
    for split, ids in enumerate(x.T):
        for j, minimum in enumerate((2, 2 if split == 0 else 1, 2)):
            add(ids, events[:, j], minimum, np.inf)
            add(ids, counts[:, :, j + 1].sum(1), 100, np.inf)
        for commodity in counts.transpose(1, 0, 2):
            add(ids, commodity[:, 0], 100, np.inf)
            add(ids, commodity[:, 1:].sum(1), 50, np.inf)
    for i, cell in enumerate(cells):
        for split, ratio in enumerate((.60, .20, .20)):
            target = ratio * cell.sum()
            deviation = 3 * (n + i) + split
            add(x[:, split], cell, -np.inf, target, deviation)
            add(x[:, split], -cell, -np.inf, -target, deviation)
    binary = np.arange(len(cost)) < 3 * n
    result = milp(cost, integrality=binary, bounds=Bounds(0, np.where(binary, 1, np.inf)),
                  constraints=LinearConstraint(np.asarray(rows), lower, upper),
                  options={"mip_rel_gap": .01})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[x].argmax(1)


def _stage2_assignment(counts, events, first):
    """Keep the outer test fixed and rebalance the remaining event groups."""
    dev = np.flatnonzero((first != 2) & (events.sum(1) > 0))
    old_val = set(dev[first[dev] == 1])
    positive = counts[dev, :, 1:]
    cells = (positive.sum(1), events[dev], positive.sum(2))
    totals = [c.sum(0) for c in cells]
    best = None
    # The paper has 15 development groups. Enumerate all 2**15 assignments.
    for bits in product((False, True), repeat=len(dev)):
        mask = np.asarray(bits)
        v = [c[mask].sum(0) for c in cells]
        if any((a < low).any() or (t - a < high).any()
               for a, t, low, high in zip(v, totals, (100, [2, 1, 2], 50), (100, 2, 50))):
            continue
        score = sum(np.abs(a / t - .25).mean() for a, t in zip(v, totals))
        chosen = tuple(dev[mask])
        key = (round(score, 12), len(set(chosen) ^ old_val), chosen)
        if best is None or key < best:
            best = key
    if best is None:
        raise ValueError("No feasible Stage 2 allocation")
    second = first.copy()
    second[dev] = np.isin(dev, best[2])
    return second


def event_holdout(meta, events):
    """Rebuild the S.4.4 split from the two data frames returned by load_windows().

    Use the full baseline windows, before any purging or downsampling. Indices
    refer to the original array. Both stages share the complete outer test set.
    Stage 2 training and validation contain true events only. For Table S.9
    restrict the test indices to true events as well. The returned event names
    and ordered test groups feed event_detection(). The allocation in the paper
    used SciPy 1.18.1. Other MILP solvers/versions can select different ties.
    """
    m = meta.reset_index(drop=True).copy()
    catalogue = events.assign(event=events.apply(underlying, axis=1))
    lookup = catalogue.set_index(["commodity", "event_id"]).event.to_dict()
    m["event"] = [lookup.get(k) for k in zip(m.commodity, m.event_id)]
    positive = m.label.to_numpy() > 0
    if not np.array_equal(positive, m.event.notna().to_numpy()):
        raise ValueError("The catalogue and window event identifiers disagree")

    # An episode owns its documented dates and every observation used in a
    # window labelled with that episode. Overlaps bind episodes across series.
    spans = []
    for name, rows in m.groupby("commodity"):
        width = int(rows.series_end_position.iloc[0]) + 1
        if not np.array_equal(rows.series_start_position, np.arange(len(rows))):
            raise ValueError("Expected all rolling windows in chronological order")
        dates = np.r_[rows.window_start.to_numpy()[:width - 1], rows.window_end.to_numpy()]
        for event, records in catalogue[catalogue.commodity == name].groupby("event"):
            a = dates.searchsorted(records.start_date.min().to_datetime64())
            b = dates.searchsorted(records.end_date.max().to_datetime64(), side="right") - 1
            linked = rows[rows.event == event]
            if not linked.empty:
                a = min(a, linked.series_start_position.min())
                b = max(b, linked.series_end_position.max())
            if a <= b:
                spans.append((name, event, a, b))
    roots = overlapping_groups(spans)
    keys = sorted(set(catalogue.event))
    components = sorted({roots.get(k, k) for k in keys})
    units = {k: components.index(roots.get(k, k)) for k in keys}

    # Assign contiguous background blocks, then purge windows crossing any
    # unit boundary. This also protects the negative test windows at Stage 2.
    n = len(components)
    window_unit = np.full(len(m), -1)
    for name, rows in m.groupby("commodity"):
        start = rows.series_start_position.to_numpy()
        end = rows.series_end_position.to_numpy()
        owner = np.full(end[-1] + 1, -1)
        for commodity, event, a, b in spans:
            if commodity == name:
                owner[a:b + 1] = units[event]
        gaps = np.flatnonzero(np.diff(np.r_[False, owner < 0, False]))
        for a, b in gaps.reshape(-1, 2):
            blocks = max(1, round((b - a) / 500))
            edges = np.linspace(a, b, blocks + 1, dtype=int)
            owner[a:b] = np.repeat(np.arange(n, n + blocks), np.diff(edges))
            n += blocks
        runs = np.r_[0, np.cumsum(owner[1:] != owner[:-1])]
        keep = runs[start] == runs[end]
        window_unit[rows.index[keep]] = owner[start[keep]]
    if not np.array_equal(window_unit[positive], m.loc[positive, "event"].map(units)):
        raise ValueError("An event window crossed a unit boundary")

    counts = np.zeros((n, m.commodity.nunique(), 4), dtype=int)
    keep = window_unit >= 0
    series = pd.factorize(m.commodity, sort=True)[0]
    np.add.at(counts, (window_unit[keep], series[keep], m.label.to_numpy()[keep]), 1)
    families = np.zeros((n, 3), dtype=int)
    labels = m.loc[positive].groupby("event").label.first()
    for event, label in labels.items():
        families[units[event], label - 1] += 1
    first = _balanced_assignment(counts, families)
    second = _stage2_assignment(counts, families, first)
    stage1, stage2 = {}, {}
    for i, split in enumerate(("train", "validation", "test")):
        stage1[split] = np.flatnonzero(keep & (first[window_unit] == i))
        stage2[split] = np.flatnonzero(positive & (second[window_unit] == i))
    stage2["test"] = stage1["test"].copy()
    groups = [[e for e in labels.index if units[e] == u]
              for u in range(len(components)) if first[u] == 2 and families[u].sum()]
    return dict(stage1=stage1, stage2=stage2, groups=groups, event=m.event.to_numpy())


def event_detection(predictions, groups, *, draws=2000, seed=20261110):
    """Use positive test windows only. Rows: seed, event, stage1_pred (0/1).

    groups is an ordered list of lists of episode IDs, in allocation order.
    Returns per-event metrics, their equal-event means, and group bootstrap bounds.
    """
    r = predictions.groupby(['event', 'seed']).stage1_pred.mean().unstack()
    if r.empty or r.isna().any().any():
        raise ValueError("Each test event must have predictions for every seed")
    by_event = pd.DataFrame({'window_recall': r.mean(axis=1),
                             'majority_detection': (r > .5).mean(axis=1)})
    units = [[e for e in g if e in r.index] for g in groups]
    units = [g for g in units if g]
    if sorted(e for g in units for e in g) != sorted(r.index):
        raise ValueError("Every observed test event must appear in exactly one group")
    sample = np.random.default_rng(seed).integers(len(units), size=(draws, len(units)))
    sums = np.array([by_event.loc[g].sum() for g in units])
    sizes = np.array([len(g) for g in units])
    boot = sums[sample].sum(1) / sizes[sample].sum(1)[:, None]
    bounds = pd.DataFrame(np.quantile(boot, [.025, .975], axis=0),
                          index=['lower', 'upper'], columns=by_event.columns)
    return by_event, by_event.mean(), bounds


def hierarchy_errors(confusion):
    """Rows=true, columns=predicted: non-event, weather, geopolitical, supply-financial.

    Return mutually exclusive error counts and the same predictions collapsed to
    three classes. No refitting or test-window selection.
    """
    c = np.asarray(confusion)
    if c.shape != (4, 4) or (c < 0).any():
        raise ValueError("Expected a nonnegative four-class confusion matrix")
    errors = dict(false_alarm=c[0, 1:].sum(), missed_event=c[1:, 0].sum(),
                  weather_vs_other=c[1, 2:].sum() + c[2:, 1].sum(),
                  geopolitical_vs_supply=c[2, 3] + c[3, 2])
    mapping = np.eye(3, dtype=int)[[0, 1, 2, 2]]
    return errors, mapping.T @ c @ mapping
