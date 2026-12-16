"""Revised Section 4.1 generators. Windows are scenario-scaled, but not clipped."""
import math
import numpy as np

# Theorem 9 model-aligned and heterogeneous data-generating processes
COMPARATOR_NAMES = ['slope', 'volatility', 'ar']

SLOPE_SIGMA = 0.01
SLOPE_KAPPA = 0.03
SLOPE_BASELINE_MAX = 0.008

THEOREM9_SCENARIOS = (*COMPARATOR_NAMES, 'mixed')

AR_PHI_NULL = 1.0
AR_C = 0.6
AR_A = 0.5
AR_TAIL_DELTA = 0.01

def ar_phi(T):
    return 1.0 + AR_C * T ** (-AR_A)
AR_SIGMA = 0.03

MIXED_SIGMA = 0.01
MIXED_SLOPE_KAPPA = 0.02
MIXED_VOLATILITY_JUMP = 0.04
MIXED_VOLATILITY_ACTIVE_PROB = 0.40

def _generate_slope_family(labels, T, rng):
    n = len(labels)
    time_index = np.arange(1, T + 1, dtype=np.float64)
    intercept = rng.uniform(-0.05, 0.05, size=n)
    baseline_slope = rng.uniform(
        -SLOPE_BASELINE_MAX, SLOPE_BASELINE_MAX, size=n
    )
    paths = (
        intercept[:, None]
        + baseline_slope[:, None] * time_index[None, :]
        + rng.normal(0.0, SLOPE_SIGMA, size=(n, T))
    )

    event_indices = np.flatnonzero(labels == 1)
    if len(event_indices):
        split_counts = rng.integers(
            T // 2 - 2, T // 2 + 3, size=len(event_indices)
        )
        directions = rng.choice([-1.0, 1.0], size=len(event_indices))
        for row_index, split_count, direction in zip(
            event_indices, split_counts, directions
        ):
            # A continuous peak/valley has slopes +kappa/2 and -kappa/2.
            # It preserves the required slope separation without introducing
            # a large one-sided terminal level that would favour the AR score.
            centered_time = time_index - split_count
            paths[row_index] += (
                -0.5 * direction * SLOPE_KAPPA * np.abs(centered_time)
            )
    return paths


def _burst_profile(T):
    if T - 1 < 12:
        raise ValueError("The volatility burst requires at least 12 increments")
    profile = np.full(T - 1, 0.45)
    start = (T - 1 - 12) // 2
    profile[start:start + 12] = 1.25
    return profile


def _generate_volatility_family(labels, T, rng):
    scale = np.where(labels[:, None] == 1, _burst_profile(T)[None, :], 0.70)
    h = 1 / (2 * (T - 1) * np.sqrt(3) * 1.25)
    steps = h * scale * rng.uniform(-np.sqrt(3), np.sqrt(3), (len(labels), T - 1))
    return np.column_stack([np.zeros(len(labels)), np.cumsum(steps, axis=1)])


def common_input_scale(T, scenario):
    # Gaussian union-bound radius for the unscaled AR path.
    v = sum(ar_phi(T) ** (2*j) for j in range(T))
    radius = math.sqrt(2*v*math.log(2*T/AR_TAIL_DELTA))
    if scenario == 'ar':
        return AR_SIGMA * radius
    if scenario == 'mixed':
        # One deterministic bound covers every latent family and both labels.
        return max(MIXED_SIGMA * radius,
                   MIXED_SIGMA * math.sqrt(2*T*math.log(2*T/AR_TAIL_DELTA))
                   + max(0.5*MIXED_SLOPE_KAPPA*T, MIXED_VOLATILITY_JUMP*(T-1)))
    return 1.0


def _generate_ar_family(labels, T, rng):
    n = len(labels)
    phi = np.where(labels == 1, ar_phi(T), AR_PHI_NULL)
    innovations = rng.normal(0.0, AR_SIGMA, size=(n, T))
    paths = np.zeros((n, T), dtype=np.float64)
    paths[:, 0] = innovations[:, 0]
    for t in range(1, T):
        paths[:, t] = phi * paths[:, t - 1] + innovations[:, t]
    return paths


def _generate_mixed_family(labels, T, rng):
    """Common null process with three heterogeneous event mechanisms."""
    n = len(labels)
    time_index = np.arange(1, T + 1, dtype=np.float64)
    innovations = rng.normal(0.0, MIXED_SIGMA, size=(n, T))
    paths = np.cumsum(innovations, axis=1)
    family_codes = rng.integers(0, len(COMPARATOR_NAMES), size=n)
    families = np.asarray(COMPARATOR_NAMES, dtype=object)[family_codes]

    slope_indices = np.flatnonzero((labels == 1) & (families == 'slope'))
    if len(slope_indices):
        split_counts = rng.integers(
            T // 2 - 2, T // 2 + 3, size=len(slope_indices)
        )
        directions = rng.choice([-1.0, 1.0], size=len(slope_indices))
        for row_index, split_count, direction in zip(
            slope_indices, split_counts, directions
        ):
            paths[row_index] += (
                -0.5 * direction * MIXED_SLOPE_KAPPA
                * np.abs(time_index - split_count)
            )

    volatility_indices = np.flatnonzero(
        (labels == 1) & (families == 'volatility')
    )
    if len(volatility_indices):
        active = (
            rng.random((len(volatility_indices), T - 1))
            < MIXED_VOLATILITY_ACTIVE_PROB
        )
        signs = rng.choice(
            [-1.0, 1.0], size=(len(volatility_indices), T - 1)
        )
        jumps = MIXED_VOLATILITY_JUMP * active * signs
        paths[volatility_indices, 1:] += np.cumsum(jumps, axis=1)

    ar_indices = np.flatnonzero((labels == 1) & (families == 'ar'))
    if len(ar_indices):
        ar_paths = np.zeros((len(ar_indices), T), dtype=np.float64)
        ar_innovations = innovations[ar_indices]
        ar_paths[:, 0] = ar_innovations[:, 0]
        for t in range(1, T):
            ar_paths[:, t] = (
                ar_phi(T) * ar_paths[:, t - 1] + ar_innovations[:, t]
            )
        paths[ar_indices] = ar_paths

    # Keep the preceding draws to preserve pairing with the published runs.
    if len(volatility_indices):
        increments = rng.normal(0, MIXED_SIGMA, (len(volatility_indices), T))
        increments[:, 1:] *= _burst_profile(T)[None, :] / 0.70
        paths[volatility_indices] = np.cumsum(increments, axis=1)
    return paths, families


def generate_theorem9_sample(n_samples, T, scenario, seed, force_label=None):
    if scenario not in THEOREM9_SCENARIOS:
        raise ValueError(f'Unknown scenario: {scenario}')
    rng = np.random.default_rng(seed)

    if force_label is None:
        n_event = n_samples // 2
        labels = np.concatenate([
            np.zeros(n_samples - n_event, dtype=np.int64),
            np.ones(n_event, dtype=np.int64),
        ])
        rng.shuffle(labels)
    else:
        labels = np.full(n_samples, int(force_label), dtype=np.int64)

    if scenario == 'mixed':
        paths, families = _generate_mixed_family(labels, T, rng)
    else:
        families = np.full(n_samples, scenario, dtype=object)
        generator = {
            'slope': _generate_slope_family,
            'volatility': _generate_volatility_family,
            'ar': _generate_ar_family,
        }[scenario]
        paths = generator(labels, T, rng)

    return (paths / common_input_scale(T, scenario)).astype(np.float64), labels, families


def balanced_nested_subset(x_pool, y_pool, n_samples, seed):
    if n_samples % 2:
        raise ValueError('Training sample sizes must be even.')
    half = n_samples // 2
    selected = np.concatenate([
        np.flatnonzero(y_pool == 0)[:half],
        np.flatnonzero(y_pool == 1)[:half],
    ])
    rng = np.random.default_rng(seed)
    rng.shuffle(selected)
    return x_pool[selected], y_pool[selected]
