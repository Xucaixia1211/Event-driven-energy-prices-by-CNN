"""Rebuild the paper's labelled windows and original split from the frozen inputs."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
CUTOFF = pd.Timestamp("2026-02-20")
FAMILIES = {"weather_natural_hazard": 1, "geopolitical_security": 2,
            "supply_policy_macro_financial": 3}
SPLITS = ("train", "validation", "test")


def prices():
    return pd.read_csv(DATA / "price.csv", parse_dates=["observation_date"],
                       index_col="observation_date").sort_index()


def event_catalogue(history, q_min=.20):
    """Retain inclusion decisions for audit. Missing price spans have no q score."""
    events = pd.read_excel(DATA / "events.xlsx", parse_dates=["start_date", "end_date", "event_date"])
    events = events.loc[events.start_date < CUTOFF].copy()
    def impact(row):
        x = history.loc[row.start_date:row.end_date, row.commodity].dropna()
        return (x.max() - x.min()) / max(abs(x.mean()), 1e-8) if len(x) else np.nan
    events["q"] = [impact(r) for r in events.itertuples()]
    events["excluded"] = events.q.lt(q_min)
    return events


def load_windows(q_min=.20, tau=.30, length=80):
    """Return raw windows, row-aligned metadata (labels 0–3) and eligible events."""
    history = prices().loc[lambda p: p.index < CUTOFF]
    events = event_catalogue(history, q_min).query("not excluded").copy()
    arrays, frames = [], []
    for name in history:
        series = history[name].dropna()
        arrays.append(np.lib.stride_tricks.sliding_window_view(series.to_numpy(float), length))
        dates = series.index.to_numpy(dtype="datetime64[D]")
        start, end = dates[:len(arrays[-1])], dates[length - 1:]
        frame = pd.DataFrame(dict(commodity=name, window_start=start, window_end=end,
                                  series_start_position=np.arange(len(start)),
                                  series_end_position=np.arange(length - 1, len(series))))
        frame["label"] = 0
        frame["event_id"] = None
        # Maximise intensity, overlap, then start date. Exact ties keep catalogue order.
        best = np.zeros(len(frame))
        intensity = {"low": 1, "medium": 2, "high": 3}
        level = np.full(len(frame), -1)
        records = events[events.commodity == name].sort_values("start_date", ascending=False, kind="stable")
        for r in records.itertuples():
            a, b = np.datetime64(r.start_date, "D"), np.datetime64(r.end_date, "D")
            shared = (np.minimum(end, b) - np.maximum(start, a)).astype(int) + 1
            span = np.minimum(end - start, b - a).astype(int) + 1
            overlap = shared.clip(min=0) / span
            match = overlap >= tau
            if pd.notna(r.event_date):
                key = np.datetime64(r.event_date, "D")
                match |= (start <= key) & (key <= end)
            rank = intensity.get(str(r.intensity).lower(), 0)
            use = match & ((rank > level) | ((rank == level) & (overlap > best)))
            frame.loc[use, "label"] = FAMILIES[r.category]
            frame.loc[use, "event_id"] = r.event_id
            best[use], level[use] = overlap[use], rank
        frames.append(frame)
    return np.concatenate(arrays), pd.concat(frames, ignore_index=True), events


def _touches(starts, other, width):
    """Does each window share a raw price with any window in other?"""
    ref = np.sort(other)
    return (np.searchsorted(ref, starts + width) >
            np.searchsorted(ref, starts - width, side="right"))


def original_stage1(meta):
    """Chronological split, then keep event records together and purge boundaries."""
    overrides = {("DGASNYH", "EVT24846"): 0,
                 ("DRGASLA", "EVT_DRGASLA_2014_PRICE_CRASH"): 1,
                 ("DCOILBRENTEU", "EVT24886"): 2,
                 ("DDFUELUSGULF", "EVT_DDFUELUSGULF_RUSSIA_UKRAINE_2022"): 2}
    split = np.full(len(meta), -1)
    for name, rows in meta.groupby("commodity", sort=False):
        cut = int(.8 * len(rows))
        starts = rows.series_start_position.to_numpy()
        owner = np.where(starts >= cut, 2, (starts >= cut - int(.3 * cut)).astype(int))
        moved = np.zeros(len(rows), bool)
        for event, indices in rows.groupby("event_id", sort=False).indices.items():
            if (name, event) in overrides or np.ptp(owner[indices]):
                owner[indices] = overrides.get((name, event), owner[indices].max())
                moved[indices] = True
        # At each raw price, a reassigned event takes precedence, then train, val, test.
        width = int(rows.series_end_position.iloc[0]) + 1
        used = np.lib.stride_tricks.sliding_window_view(
            np.arange(len(rows) + width - 1), width)
        priority = owner - 3 * moved.astype(int)
        winner = np.full(len(rows) + width - 1, 3)
        np.minimum.at(winner, used, priority[:, None])
        keep = ((winner[used] % 3) == owner[:, None]).all(axis=1)
        if not keep[moved].all():
            raise ValueError(f"Overlapping reassigned events in {name}")
        split[rows.index[keep]] = owner[keep]
    return {key: np.flatnonzero(split == i) for i, key in enumerate(SPLITS)}


def binary_indices(meta, parts, commodity):
    """Subset by commodity and downsample only training negatives (seed 42)."""
    mask = meta.commodity.eq(commodity).to_numpy()
    out = {s: ids[mask[ids]] for s, ids in parts.items()}
    train = out["train"]
    event = meta.label.to_numpy()[train] > 0
    n = int(1.5 * event.sum())
    if 0 < n < (~event).sum():
        neg = np.random.default_rng(42).choice(train[~event], n, replace=False)
        out["train"] = np.sort(np.r_[train[event], neg])
    return out


def original_stage2(meta, stage1):
    """Stratify commodity–event records, then purge overlaps and form the joint test."""
    kept = meta.loc[np.sort(np.concatenate(list(stage1.values())))].query("label > 0").copy()
    kept["record"] = kept.commodity + "::" + kept.event_id.astype(str)
    kept["eligible"] = kept.index.isin(stage1["test"])
    records = kept.groupby("record").agg(label=("label", "first"),
                                         eligible=("eligible", "first"), n=("label", "size"))
    owner = pd.Series("train", index=records.index)
    for _, group in records.groupby("label"):
        size = max(1, round(.2 * len(group)))
        target = .2 * group.n.sum()
        counts = group.n.to_dict()
        # Closest to 20% of windows in this class; ties use sorted record IDs.
        for split in ("test", "validation"):
            pool = group.index[group.eligible == (split == "test")]
            if split == "validation" and len(pool) < size:
                pool = group.index[owner.loc[group.index] == "train"]
            chosen = min(combinations(pool, size),
                         key=lambda ids: (abs(sum(counts[i] for i in ids) - target), ids))
            owner.loc[list(chosen)] = split
    assignment = kept.record.map(owner)
    # Test windows take precedence over validation, and validation over training.
    width = int(meta.series_end_position.iloc[0]) + 1
    test = stage1["test"]
    joint = np.zeros(len(meta), dtype=bool)
    for name, rows in kept.groupby("commodity", sort=False):
        for split in ("test", "validation"):
            ids = rows.index[assignment.loc[rows.index].notna()].to_numpy()
            protected = ids[assignment.loc[ids].to_numpy() == split]
            lower = ids[assignment.loc[ids].isin(SPLITS[:SPLITS.index(split)]).to_numpy()]
            # Consecutive window indices are consecutive price positions within a commodity.
            assignment.loc[lower[_touches(lower, protected, width)]] = None
        neg = test[(meta.commodity.to_numpy()[test] == name) & (meta.label.to_numpy()[test] == 0)]
        dev = rows.index[assignment.loc[rows.index].isin(("train", "validation"))].to_numpy()
        joint[neg[~_touches(neg, dev, width)]] = True
    parts = {s: assignment.index[assignment == s].to_numpy() for s in SPLITS}
    joint[parts["test"]] = True
    return parts, np.flatnonzero(joint)


def case_windows(length=80):
    """Fixed-model deployment. Include the preceding length-1 prices as context."""
    arrays, frames = [], []
    history = prices()
    for name in history:
        series = history[name].dropna()
        end = series.index[length - 1:]
        mask = end >= CUTOFF
        arrays.append(np.lib.stride_tricks.sliding_window_view(series.to_numpy(float), length)[mask])
        frames.append(pd.DataFrame(dict(commodity=name, window_end=end[mask])))
    return np.concatenate(arrays), pd.concat(frames, ignore_index=True)
