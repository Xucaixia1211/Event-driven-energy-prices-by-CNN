"""Trainable witness architecture for the six statistical classifiers.

All nonlinear feature calculations use Conv1d, ReLU and temporal pooling.
Constructive initialisation demonstrates inclusion, not optimisation recovery.
No data files, checkpoints or directories are created by this module.
"""
import torch
from torch import nn


def conv(weight, bias=None):
    w = torch.as_tensor(weight, dtype=torch.float64)
    layer = nn.Conv1d(w.shape[1], w.shape[0], w.shape[2], dtype=w.dtype)
    with torch.no_grad():
        layer.weight.copy_(w)
        layer.bias.zero_() if bias is None else layer.bias.copy_(torch.as_tensor(bias, dtype=w.dtype))
    return layer


def point(matrix, bias=None):
    return conv(torch.as_tensor(matrix, dtype=torch.float64).unsqueeze(-1), bias)


def square_branch(coefficients, bound, level):
    """Approximate (coefficients * local window)^2 on [-bound, bound].

    u=abs(z)/bound, g_0=u, a_0=u. Each pair of layers implements
    g_j=2 relu(g)-4 relu(g-.5)+2 relu(g-1), a_j=a_{j-1}-4^-j g_j.
    a_j is the nonnegative piecewise-linear interpolant of u^2.
    Uniform error is bound^2 * 4^(-level-1).
    """
    c = torch.as_tensor(coefficients, dtype=torch.float64) / bound
    layers = [conv(torch.stack([c, -c]).unsqueeze(1)), nn.ReLU(),
              point([[1, 1], [1, 1], [1, 1]]), nn.ReLU()]
    for j in range(1, level + 1):
        layers += [point([[1, 0, 0], [0, 1, 0], [0, 1, 0],
                          [0, 1, 0], [0, 0, 1]], [0, 0, -.5, -1, 0]),
                   nn.ReLU(),
                   point([[1, 0, 0, 0, 0], [0, 2, -4, 2, 0],
                          [0, -2/4**j, 4/4**j, -2/4**j, 1]]), nn.ReLU()]
    layers += [point([[0, 0, bound**2]])]
    return nn.Sequential(*layers)


class SixStatisticCNN(nn.Module):
    """Internal six-family filter bank used by the shared classifier head."""
    names = ('range', 'drawup', 'drawdown', 'slope', 'volatility', 'ar')

    def __init__(self, T=20, M=1., level=6, hidden=(16,), classes=2):
        super().__init__()
        if T < 5 or M <= 0 or level < 0 or any(w < 2 for w in hidden) or classes < 2:
            raise ValueError('Require T>=5, M>0, level>=0, head widths>=2, classes>=2.')
        self.T, self.M, self.level, self.classes = T, M, level, classes
        self.branches = nn.ModuleList()
        self.group = {name: [] for name in self.names}
        self.offsets = []
        self.feature_dim = 0

        def add(name, branch, channels=1):
            self.group[name].append(len(self.branches))
            self.offsets.append((self.feature_dim, channels))
            self.feature_dim += 2 * channels
            self.branches.append(branch)

        add('range', nn.Sequential(conv([[[1]], [[-1]]]), nn.ReLU(),
                                   point([[1, -1], [-1, 1]])), 2)
        for name, sign in [('drawup', 1), ('drawdown', -1)]:
            for lag in range(1, T):
                w = torch.zeros(1, 1, lag + 1, dtype=torch.float64)
                w[0, 0, 0], w[0, 0, -1] = -sign, sign
                add(name, nn.Sequential(conv(w), nn.ReLU(), point([[1]])))
        for split in range(3, T - 1):
            left = torch.arange(1, split + 1, dtype=torch.float64)
            right = torch.arange(split + 1, T + 1, dtype=torch.float64)
            left, right = left - left.mean(), right - right.mean()
            c = torch.cat([left/left.square().sum(), -right/right.square().sum()])
            for sign in [1, -1]:
                add('slope', nn.Sequential(conv((sign*c)[None, None, :]),
                                          nn.ReLU(), point([[1]])))
        add('volatility', square_branch([-1, 1], 2*M, level))
        # Three square terms implement xy-x^2. Every branch has temporal length T-1.
        for c, bound in [([1, 1], 2*M), ([1, -1], 2*M), ([1, 0], M)]:
            add('ar', square_branch(c, bound, level))
        self.head = nn.ModuleList()
        dims = [self.feature_dim, *hidden, classes]
        for din, dout in zip(dims[:-1], dims[1:]):
            self.head.append(nn.Linear(din, dout, dtype=torch.float64))
        self.register_buffer('feature_center', torch.zeros(self.feature_dim, dtype=torch.float64))
        self.register_buffer('feature_scale', torch.ones(self.feature_dim, dtype=torch.float64))
        self._constructive = {k: v.detach().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def random_initialise(self):
        """Data-driven initialisation without statistical-rule weights.

        Zero biases avoid input-independent offsets in narrow ReLU branches.
        Deep pointwise blocks start near rectangular identity maps with random
        perturbations, preserving a signal path through the 20-block subnets.
        Every weight and bias remains free during optimisation.
        """
        self.feature_center.zero_()
        self.feature_scale.fill_(1)
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                module.bias.zero_()
        for name in ('volatility', 'ar'):
            for index in self.group[name]:
                for module in list(self.branches[index])[2:-1]:
                    if isinstance(module, nn.Conv1d):
                        module.weight.normal_(0, .02)
                        diagonal = torch.arange(min(module.in_channels, module.out_channels),
                                                device=module.weight.device)
                        module.weight[diagonal, diagonal, 0] += 1
        nn.init.xavier_normal_(self.head[-1].weight)
        return self

    @torch.no_grad()
    def contrast_initialise(self):
        """Default learning-experiment initialisation favouring local contrasts.

        This is an explicit inductive bias, not an optimisation guarantee.
        Random kernels longer than one start with zero temporal mean. Narrow
        deep branches start with opposite first-layer filters to retain both
        polarities. Subsequent training is unconstrained, so the function
        class and its statistical witnesses are unchanged. The original
        random_initialise method remains available for comparison.
        """
        self.random_initialise()
        for name in ('volatility', 'ar'):
            for index in self.group[name]:
                first = self.branches[index][0]
                first.weight[1].copy_(-first.weight[0])
        for branch in self.branches:
            first = branch[0]
            if first.kernel_size[0] > 1:
                first.weight.sub_(first.weight.mean(-1, keepdim=True))
        return self


def exact_statistics(x):
    """Independent reference functions used only in validation, not CNN forward."""
    T = x.shape[1]
    differences = x[:, None, :] - x[:, :, None]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
    pair = differences[:, mask]
    contrasts = []
    time = torch.arange(1, T+1, dtype=x.dtype, device=x.device)
    for split in range(3, T-1):
        l, r = time[:split], time[split:]
        l, r = l-l.mean(), r-r.mean()
        contrasts.append((x[:, :split]@l/l.square().sum()
                          -x[:, split:]@r/r.square().sum()).abs())
    increments = x[:, 1:]-x[:, :-1]
    return dict(range=x.amax(1)-x.amin(1), drawup=pair.amax(1).clamp_min(0),
                drawdown=(-pair).amax(1).clamp_min(0),
                slope=torch.stack(contrasts, 1).amax(1),
                volatility=increments.square().sum(1),
                ar=(x[:, :-1]*increments).sum(1))
