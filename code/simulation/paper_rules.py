"""Paired simulations for Table 1 and Figure 3 of the revised paper."""
import argparse
import sys
import warnings
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from .paper_scenarios import THEOREM9_SCENARIOS, balanced_nested_subset, generate_theorem9_sample

GLOBAL_SEED = 40
TRAIN_SIZES = (200, 500, 1000)
THEOREM9_LOGISTIC_C = 1e4
THEOREM9_CLIP_M = 1.
THEOREM9_APPROXIMATION_DEPTH = 9


def realized_volatility(x):
    returns = x[:, 1:] - x[:, :-1]
    return returns.square().sum(dim=1)


def ar_statistic(x):
    return (x[:, :-1] * (x[:, 1:] - x[:, :-1])).sum(dim=1)


def slope_contrast_coefficients(T, tau):
    # tau is the number of observations in the left segment.
    time = torch.arange(1, T + 1, dtype=torch.float64)
    left_t = time[:tau]
    right_t = time[tau:]
    left_centered = left_t - left_t.mean()
    right_centered = right_t - right_t.mean()
    coeff = torch.zeros(T, dtype=torch.float64)
    coeff[:tau] = left_centered / left_centered.square().sum()
    coeff[tau:] = -right_centered / right_centered.square().sum()
    return coeff


def slope_change_statistic(x):
    T = x.shape[1]
    contrasts = []
    for tau in range(3, T - 1):  # tau=3,...,T-2
        coeff = slope_contrast_coefficients(T, tau).to(x.device, x.dtype)
        contrasts.append(x @ coeff)
    return torch.stack(contrasts, dim=1).abs().max(dim=1).values


def tent_map(u):
    # Exact ReLU representation of the triangular map on [0,1].
    return 2.0 * F.relu(u) - 4.0 * F.relu(u - 0.5) + 2.0 * F.relu(u - 1.0)


def square_relu_approximation(z, bound, depth):
    # f_m(u)=u-sum_{s=1}^m 4^{-s}g_s(u) approximates u^2 on [0,1].
    if bound <= 0:
        raise ValueError('bound must be positive.')
    u = torch.abs(z) / bound
    g = u
    approximation = u.clone()
    for level in range(1, depth + 1):
        g = tent_map(g)
        approximation = approximation - g / (4.0 ** level)
    return (bound ** 2) * approximation


class TheoreticalRVApproximator(nn.Module):
    def __init__(self, R, depth):
        super().__init__()
        self.R = float(R)
        self.depth = int(depth)

    def forward(self, x):
        returns = x[:, 1:] - x[:, :-1]
        return square_relu_approximation(returns, 2.0 * self.R, self.depth).sum(dim=1)

    @property
    def uniform_error_bound(self):
        return None


class TheoreticalARApproximator(nn.Module):
    def __init__(self, R, depth):
        super().__init__()
        self.R = float(R)
        self.depth = int(depth)

    def forward(self, x):
        left = x[:, :-1]
        right = x[:, 1:]
        product = 0.25 * (
            square_relu_approximation(left + right, 2.0 * self.R, self.depth)
            - square_relu_approximation(left - right, 2.0 * self.R, self.depth)
        )
        left_square = square_relu_approximation(left, self.R, self.depth)
        return (product - left_square).sum(dim=1)


def score_theorem9_branches(x):
    x_tensor = torch.as_tensor(x, dtype=torch.float32)
    clipped = torch.clamp(
        x_tensor, min=-THEOREM9_CLIP_M, max=THEOREM9_CLIP_M
    )
    with torch.no_grad():
        slope_exact = slope_change_statistic(clipped).cpu().numpy()
        volatility_exact = realized_volatility(clipped).cpu().numpy()
        ar_exact = ar_statistic(clipped).cpu().numpy()
        volatility_approx = TheoreticalRVApproximator(
            THEOREM9_CLIP_M, THEOREM9_APPROXIMATION_DEPTH
        )(clipped).cpu().numpy()
        ar_approx = TheoreticalARApproximator(
            THEOREM9_CLIP_M, THEOREM9_APPROXIMATION_DEPTH
        )(clipped).cpu().numpy()

    return {
        'slope_exact': slope_exact,
        'volatility_exact': volatility_exact,
        'ar_exact': ar_exact,
        'volatility_approx': volatility_approx,
        'ar_approx': ar_approx,
        'outside_clip': np.max(np.abs(x), axis=1) > THEOREM9_CLIP_M,
    }


def theorem9_features_and_predictions(x, calibration):
    scores = score_theorem9_branches(x)
    thresholds = calibration['thresholds']
    raw_margins = np.column_stack([
        scores['slope_exact'] - thresholds['slope'],
        scores['volatility_approx']
        - (thresholds['volatility'] + calibration['epsilon_v']),
        scores['ar_approx'] - (thresholds['ar'] + calibration['epsilon_ar']),
    ])
    normalized_features = raw_margins / calibration['feature_scales'][None, :]
    comparator_predictions = (raw_margins > 0.0).astype(np.int64)
    return normalized_features, comparator_predictions


def fit_common_head(x_train, y_train):
    model = LogisticRegression(
        C=THEOREM9_LOGISTIC_C,
        solver='lbfgs',
        max_iter=2000,
        random_state=GLOBAL_SEED,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x_train, y_train)
    return model


def calibrate_rules(scenario):
    """Independent null calibration for the three rules. Reuse across replications."""
    from models.classical_statistic_classifiers import rv_uniform_error_bound, ar_uniform_error_bound
    seed = 1_110_100_000 + 10_000 * THEOREM9_SCENARIOS.index(scenario)
    x, _, _ = generate_theorem9_sample(20000, 40, scenario, seed, force_label=0)
    z = score_theorem9_branches(x)
    thresholds = {k: np.quantile(z[k + '_exact'], .95, method='higher').item()
                  for k in ('slope', 'volatility', 'ar')}
    ev = rv_uniform_error_bound(40, 1., 9)
    ea = ar_uniform_error_bound(40, 1., 9)
    margins = np.column_stack((z['slope_exact'] - thresholds['slope'],
                               z['volatility_approx'] - (thresholds['volatility'] + ev),
                               z['ar_approx'] - (thresholds['ar'] + ea)))
    return dict(thresholds=thresholds, epsilon_v=ev, epsilon_ar=ea,
                feature_scales=np.maximum(margins.std(0, ddof=1), 1e-8))


def compare_replication(scenario, repeat, n, calibration=None):
    """Table 1 / Figure 3. Return test error and AUC for seven paired procedures."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from models import build_paper_cnn
    from models.shared_head import calibrate_simulation_bn
    from application.paper_benchmarks import weighted_focal_loss

    if n not in TRAIN_SIZES or repeat not in range(500):
        raise ValueError("Use n=200, 500 or 1000 and a replication index from 0 to 499.")
    torch.set_num_threads(1)
    seed = 1_110_004_000 + 10_000_000 * THEOREM9_SCENARIOS.index(scenario) + 10_000 * repeat
    cal = calibrate_rules(scenario) if calibration is None else calibration
    pool, labels, _ = generate_theorem9_sample(1000, 40, scenario, seed+1)
    xt, yt, _ = generate_theorem9_sample(4000, 40, scenario, seed+2)
    x, y = balanced_nested_subset(pool, labels, n, seed+n)
    fi, _ = train_test_split(np.arange(n), test_size=.2, stratify=y, random_state=seed+81)
    result = {}
    def record(name, pred, score):
        result[name] = dict(error=float(np.mean(yt != pred)), auc=float(roc_auc_score(yt, score)))
    scores = score_theorem9_branches(xt)
    for k, cutoff in cal['thresholds'].items():
        z = scores[k+'_exact']
        record(k, z > cutoff, z)
    f, _ = theorem9_features_and_predictions(x, cal)
    ft, pt = theorem9_features_and_predictions(xt, cal)
    j = (pt != yt[:, None]).mean(0).argmin()
    record('oracle', pt[:, j], ft[:, j])
    head = fit_common_head(f[fi], y[fi])
    record('joint_affine', head.predict(ft), head.decision_function(ft))
    tx = torch.as_tensor(x[fi, None, :], dtype=torch.float32)
    ty = torch.as_tensor(y[fi], dtype=torch.long)
    weights = len(fi) / (2 * np.bincount(y[fi]))
    for kind in ('general', 'practical'):
        model = build_paper_cnn(kind, x[fi], seed=seed+n+3)
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        batches = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tx, ty),
                                               batch_size=128, shuffle=True)
        for _ in range(30):
            model.train()
            for xb, yb in batches:
                opt.zero_grad(set_to_none=True)
                weighted_focal_loss(model(xb), yb, weights).backward()
                opt.step()
        calibrate_simulation_bn(model, x[fi])
        with torch.no_grad():
            logits = torch.cat([model(a[:, None]) for a in
                                torch.as_tensor(xt, dtype=torch.float32).split(256)]).numpy()
        record(kind, logits.argmax(1), logits[:, 1] - logits[:, 0])
    return result


def summarise_simulation(repeats, scenarios=THEOREM9_SCENARIOS, sizes=TRAIN_SIZES):
    """Aggregate paired test scores by (scenario, N). Errors are proportions."""
    if repeats not in range(1, 501):
        raise ValueError("Use 1 to 500 replications.")
    rows = {}
    torch.set_num_threads(1)
    for scenario in scenarios:
        calibration = calibrate_rules(scenario)
        for n in sizes:
            runs = [compare_replication(scenario, i, n, calibration) for i in range(repeats)]
            row = rows[scenario, n] = {}
            for method in runs[0]:
                auc = np.array([run[method]['auc'] for run in runs])
                error = np.array([run[method]['error'] for run in runs])
                row[method] = dict(auc=auc.mean(), error=error.mean(),
                                   auc_se=auc.std(ddof=1) / np.sqrt(repeats) if repeats > 1 else None,
                                   error_sd=error.std(ddof=1) if repeats > 1 else None)
            print(f"Completed {scenario}, N={n}, repeats={repeats}", file=sys.stderr)
    return rows


def print_report(rows, repeats):
    """Print the two paper summaries as Markdown, with one SD for each error bar."""
    print("# Revised simulation results\n")
    print(f"Paired replications per setting: {repeats}. Each test sample contains 4,000 windows of length 40.")
    print("\n## Table 1. Mean test AUC\n")
    print("The oracle selects the fixed comparator with the lowest test error in each replication.")
    auc_methods = ('oracle', 'joint_affine', 'practical', 'general')
    if repeats > 1:
        maximum = max(row[m]['auc_se'] for row in rows.values() for m in auc_methods)
        print(f"The largest Monte Carlo standard error in the table is {maximum:.5f}.")
    else:
        print("This single-replication check omits standard errors and standard deviations.")
    print("\n| Scenario | N | Oracle-selected rule | Joint affine | Practical CNN | General CNN |")
    print("|---|---:|---:|---:|---:|---:|")
    for (scenario, n), row in rows.items():
        values = ' | '.join(f"{row[m]['auc']:.3f}" for m in auc_methods)
        print(f"| {scenario} | {n} | {values} |")

    print("\n## Figure 3. Test error (%)\n")
    if repeats > 1:
        print("Entries give the mean ± sample SD across replications.")
    print("A dash marks a rule omitted from that panel.")
    print("\n| Scenario | N | Joint affine | Practical CNN | General CNN | Slope | Realised volatility | AR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for (scenario, n), row in rows.items():
        cells = []
        for method in ('joint_affine', 'practical', 'general', 'slope', 'volatility', 'ar'):
            if method in ('slope', 'volatility', 'ar') and scenario not in (method, 'mixed'):
                cells.append('—')
                continue
            metrics = row[method]
            cell = f"{100 * metrics['error']:.4f}"
            if repeats > 1:
                cell += f" ± {100 * metrics['error_sd']:.4f}"
            cells.append(cell)
        print(f"| {scenario} | {n} | {' | '.join(cells)} |")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=1, choices=range(1, 501),
                        metavar='1..500', help='Use 500 for the paper. Default: 1.')
    parser.add_argument('--scenario', choices=THEOREM9_SCENARIOS, help='Default: all scenarios.')
    parser.add_argument('--n', type=int, choices=TRAIN_SIZES, help='Default: all training sizes.')
    args = parser.parse_args()
    summaries = summarise_simulation(args.repeats,
                                     (args.scenario,) if args.scenario else THEOREM9_SCENARIOS,
                                     (args.n,) if args.n else TRAIN_SIZES)
    print_report(summaries, args.repeats)
