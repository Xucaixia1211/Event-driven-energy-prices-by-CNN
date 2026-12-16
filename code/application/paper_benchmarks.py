"""Window-level benchmarks for Section 5.4 and the supplementary analyses."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import benchmark_classifiers as baselines, build_paper_cnn
from models._statistic_filters import exact_statistics


NEURAL_MODELS = ("general", "practical", "resnet", "mlp1", "mlp2",
                 "block_sparse_mlp", "lstm", "ft_transformer")


def window_scores(windows):
    """Return seven named score vectors, one value per raw price window."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 2 or not len(x) or x.shape[1] < 5 or not np.isfinite(x).all():
        raise ValueError("Expected finite (n_windows, T) prices, T >= 5")
    chunks = [exact_statistics(batch) for batch in torch.from_numpy(x).split(128)]
    scores = {name: np.concatenate([c[name].numpy() for c in chunks]) for name in chunks[0]}
    T = x.shape[1]
    k = np.arange(1, T)
    sums = np.cumsum(x - x.mean(axis=1, keepdims=True), axis=1)[:, :-1]
    scores["cusum"] = (np.abs(sums) * np.sqrt(T / (k * (T - k)))).max(axis=1)
    return scores


def choose_threshold(train_scores, valid_scores, valid_labels):
    """Validation F1, then accuracy, then smaller cutoff. Predict score > cutoff."""
    v, y = np.asarray(valid_scores), np.asarray(valid_labels)
    limit = np.finfo(float).max
    grid = np.unique(np.r_[-limit, np.quantile(train_scores, np.linspace(0, 1, 201)), limit])
    def key(t):
        pred = v > t
        tp = np.count_nonzero(pred & (y == 1))
        return 2 * tp / max(1, int(pred.sum() + y.sum())), np.mean(pred == y), -t
    return max(grid, key=key)


def fit_joint_affine(train_scores, train_labels, valid_scores, valid_labels, seed=40):
    """Fit the empirical slope/RV/AR logistic benchmark. Return the pipeline and C.

    For predict or predict_proba pass columns slope, volatility, ar in that order.
    This uses empirical training-set standardisation, not simulation null calibration.
    """
    columns = ("slope", "volatility", "ar")
    X, V = [np.column_stack([s[k] for k in columns]) for s in (train_scores, valid_scores)]
    return _fit_logistic(X, train_labels, V, valid_labels, seed)


def fit_raw_logistic(train_windows, train_labels, valid_windows, valid_labels, seed=40):
    """Fit logistic regression on all T price coordinates. Return the pipeline and C."""
    return _fit_logistic(train_windows, train_labels, valid_windows, valid_labels, seed)


def _fit_logistic(X, train_labels, V, valid_labels, seed):
    """Fit on training data only. Select by validation F1, then AUC, then smaller C."""
    candidates = []
    for C in (0.1, 1.0, 10.0):
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=C, max_iter=5000, class_weight="balanced", random_state=seed))
        model.fit(X, train_labels)
        candidates.append(((f1_score(valid_labels, model.predict(V), zero_division=0),
                            roc_auc_score(valid_labels, model.predict_proba(V)[:, 1]), -C),
                           model, C))
    _, model, C = max(candidates, key=lambda item: item[0])
    return model, C


def weighted_focal_loss(logits, labels, class_weights, gamma=2):
    """Mean per-example weighted loss. Set gamma=0 for the paired CE ablation."""
    labels = labels.to(device=logits.device, dtype=torch.long)
    weights = torch.as_tensor(class_weights, device=logits.device, dtype=logits.dtype)
    ce = F.cross_entropy(logits, labels, reduction="none")
    pt = logits.softmax(1).gather(1, labels[:, None]).squeeze(1)
    return (weights[labels] * (1 - pt).pow(gamma) * ce).mean()


class _CommodityScale(torch.nn.Module):
    """One pair of constants per commodity, shared by all windows and time points."""
    def __init__(self, x, standardise):
        super().__init__()
        self.register_buffer("mean", torch.tensor(x.mean() if standardise else 0., dtype=torch.float64))
        self.register_buffer("sd", torch.tensor(x.std() if standardise else 1., dtype=torch.float64))
        if self.sd <= 0:
            raise ValueError("Training prices must have positive standard deviation")

    def forward(self, x):
        return ((x.double() - self.mean) / self.sd).float()


def _neural_model(name, x, seed):
    if name in ("general", "practical"):
        return build_paper_cnn(name, x, seed)
    T = x.shape[1]
    builders = {
        "resnet": lambda: baselines.ResNetTypeCNNBinaryClassifier(T),
        "mlp1": lambda: baselines.MLPBinaryClassifier(T, hidden_layers=1),
        "mlp2": lambda: baselines.MLPBinaryClassifier(T, hidden_layers=2),
        "block_sparse_mlp": lambda: baselines.BlockSparseMLPBinaryClassifier(T),
        "lstm": baselines.LSTMBinaryClassifier,
        "ft_transformer": lambda: baselines.FTTransformerBinaryClassifier(T),
    }
    return builders[name]()


def fit_neural(name, train_windows, train_labels, seed=40, *, standardise=True,
               gamma=2, epochs=30):
    """Fit one Table 4 model on one commodity's downsampled training windows.

    Pass raw prices (n, T) and binary labels. The fitted CPU model includes the
    training-set transform and accepts raw prices (n, 1, T) at prediction time.
    For Tables S.3 and S.4 use standardise=False. In S.4 use gamma=0 for the
    weighted cross-entropy arm, keeping the same data, seed and class weights.
    """
    x = np.asarray(train_windows, dtype=np.float64)
    y = np.asarray(train_labels)
    if name not in NEURAL_MODELS or epochs < 1:
        raise ValueError("Choose a model in NEURAL_MODELS and a positive epoch count")
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite (n_windows, T) training prices")
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Training labels must include both classes 0 and 1")

    scale = _CommodityScale(x, standardise)
    inputs = scale(torch.as_tensor(x))
    targets = torch.as_tensor(y, dtype=torch.long)
    weights = torch.tensor(len(y) / (2 * np.bincount(targets.numpy())), dtype=torch.float32)
    loader = DataLoader(TensorDataset(inputs[:, None, :], targets), batch_size=128, shuffle=True)
    torch.manual_seed(seed)
    net = _neural_model(name, inputs.numpy(), seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    for _ in range(epochs):
        net.train()
        for batch, labels in loader:
            optimizer.zero_grad()
            loss = weighted_focal_loss(net(batch), labels, weights, gamma)
            loss.backward()
            optimizer.step()
        # The original validation DataLoader drew one base seed per epoch.
        # Preserve the shuffle/dropout stream without selecting a checkpoint.
        torch.empty((), dtype=torch.int64).random_()
    return torch.nn.Sequential(scale, net).eval()


@torch.no_grad()
def predict_neural(model, windows, *, margin=False):
    """Return event probabilities or, for Table 4, logit differences (cutoff zero)."""
    x = torch.as_tensor(windows, dtype=torch.float64)
    if x.ndim != 2 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("Expected finite (n_windows, T) prices")
    model.eval()
    logits = torch.cat([model(batch[:, None, :]) for batch in x.split(256)])
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite neural predictions")
    scores = logits[:, 1] - logits[:, 0] if margin else logits.softmax(1)[:, 1]
    return scores.numpy()


def standardise_event_windows(windows):
    """Pooled Stage 2, both main and supplementary. Scale each window separately."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite (n_windows, T) prices")
    return ((x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)).astype(np.float32)
