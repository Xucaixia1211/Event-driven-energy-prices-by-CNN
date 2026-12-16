"""The two fitted CNNs in Section 4.2. Input shape is (batch, 1, T)."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ._statistic_filters import SixStatisticCNN
from .hierarchical_classifiers import build_hierarchical_cnn


class _PracticalCNN(nn.Module):
    def __init__(self, T):
        super().__init__()
        network = build_hierarchical_cnn(T)
        self.features = network.branches[0].layers
        self.classifier = nn.Sequential(nn.Flatten(), *network.head.layers)

    def forward(self, x):
        return self.classifier(self.features(x))


class GeometricSix(nn.Module):
    """Max and mean coordinates, implemented as a fixed diagonal map of max/sum.

    No BN, estimated feature variances, per-window scaling or exact-statistic
    calculation occurs in forward. The input scale is a fitting-data constant.
    Multiplying sum coordinates by reciprocal temporal lengths is invertible
    and absorbable into the first affine head. All core weights are learned.
    """
    def __init__(self, T, scale, hidden=16):
        super().__init__()
        self.core = SixStatisticCNN(T=T, M=1., level=9, hidden=(hidden,)).contrast_initialise().float()
        self.register_buffer('input_scale', torch.tensor(float(scale)))
        divisor = torch.ones(self.core.feature_dim)
        for branch, (offset, channels) in zip(self.core.branches, self.core.offsets):
            length = T
            for layer in branch:
                if isinstance(layer, nn.Conv1d):
                    length -= layer.kernel_size[0]-1
            divisor[offset+channels:offset+2*channels] = length
        self.register_buffer('divisor', divisor)
        nn.init.zeros_(self.core.head[-1].weight)
        nn.init.zeros_(self.core.head[-1].bias)



def grouped_features(core,x):
    """Batch identical branch operations without changing their parameters.

    Full-window contrasts run as output channels of one convolution. Matching
    directional kernels and the four quadratic subnets use grouped convolutions.
    This only changes execution, not the represented branch layout.
    """
    parts=[None]*len(core.branches)
    z=x[:,None,:]
    idx=core.group['range'][0];g=core.branches[idx](z)
    parts[idx]=torch.cat([g.amax(-1),g.sum(-1)],1)
    bundles=[core.group['slope']]
    bundles += [list(pair) for pair in zip(core.group['drawup'],core.group['drawdown'])]
    for ids in bundles:
        first=[core.branches[i][0] for i in ids]
        g=F.relu(F.conv1d(z,torch.cat([m.weight for m in first]),torch.cat([m.bias for m in first])))
        last=[core.branches[i][2] for i in ids]
        g=F.conv1d(g,torch.cat([m.weight for m in last]),torch.cat([m.bias for m in last]),groups=len(ids))
        maximum,total=g.amax(-1),g.sum(-1)
        for j,i in enumerate(ids):parts[i]=torch.stack([maximum[:,j],total[:,j]],1)
    ids=core.group['volatility']+core.group['ar']
    g=z.repeat(1,len(ids),1)
    for layer in range(len(core.branches[ids[0]])):
        modules=[core.branches[i][layer] for i in ids]
        if isinstance(modules[0],nn.ReLU):g=F.relu(g)
        else:g=F.conv1d(g,torch.cat([m.weight for m in modules]),torch.cat([m.bias for m in modules]),groups=len(ids))
    maximum,total=g.amax(-1),g.sum(-1)
    for j,i in enumerate(ids):parts[i]=torch.stack([maximum[:,j],total[:,j]],1)
    return torch.cat(parts,1)


class FastSix(GeometricSix):
    def features(self,x):
        return grouped_features(self.core,x/self.input_scale)/self.divisor


class SharedHeadCNN(nn.Module):
    """One 64-unit classifier jointly reads practical and six-family features.

    Additional feature weights start at zero, while branch filters are random
    and trainable. The original initialization and dropout stream are retained.
    No separate loss, teacher, frozen path or prediction constraint is used.
    """
    def __init__(self, practical, T, scale, gain=1.):
        super().__init__()
        self.practical=practical
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(40)
            self.six=FastSix(T,scale)
            # Retain only the feature extractor. There is one shared head.
            del self.six.core.head
            self.projection=nn.Linear(self.six.core.feature_dim,64,bias=False)
            nn.init.zeros_(self.projection.weight)
        divisor=torch.ones(self.six.core.feature_dim)
        for ids in self.six.core.group.values():
            count=sum(2*self.six.core.offsets[i][1] for i in ids)
            for i in ids:
                start,channels=self.six.core.offsets[i]
                divisor[start:start+2*channels]=count**.5
        self.register_buffer('family_divisor',divisor)
        self.register_buffer('gain',torch.tensor(float(gain)))

    @torch.no_grad()
    def set_witness(self,name,threshold):
        core=self.six.core
        branch_state={k[len('branches.'):]:v for k,v in core._constructive.items()
                      if k.startswith('branches.')}
        core.branches.load_state_dict(branch_state)
        factor=float(self.six.input_scale)**(2 if name in ('volatility','ar') else 1)
        threshold=threshold/factor
        w=self.projection.weight.new_zeros(core.feature_dim)
        bias=-threshold
        ids=core.group[name]
        if name=='range':
            offset,_=core.offsets[ids[0]];w[offset:offset+2]=1
        elif name in ('drawup','drawdown','slope'):
            assert threshold>0
            bias=0.
            for i in ids:
                core.branches[i][0].bias.fill_(-threshold)
                offset,_=core.offsets[i];w[offset]=1
        else:
            coefficients=[1.] if name=='volatility' else [.25,-.25,-1.]
            for i,coefficient in zip(ids,coefficients):
                offset,channels=core.offsets[i];w[offset+channels]=coefficient
        first,last=self.practical.classifier[1],self.practical.classifier[-1]
        first.weight.zero_();first.bias.zero_()
        first.bias[:2].copy_(first.bias.new_tensor([bias,-bias]))
        self.projection.weight.zero_()
        w=w*self.six.divisor*self.family_divisor/self.gain
        self.projection.weight[0].copy_(w);self.projection.weight[1].copy_(-w)
        last.weight.zero_();last.bias.zero_()
        last.weight[1,0]=factor;last.weight[1,1]=-factor
        return self


class GatedSharedCNN(SharedHeadCNN):
    """Six learned feature-group scales with zero-start residual connections.

    Scales are unconstrained trainable parameters, not prescribed final mixing
    weights. They are absorbed in the shared affine head at inference.
    """
    def __init__(self,practical,T,scale,gain=1.):
        super().__init__(practical,T,scale,gain)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            nn.init.kaiming_uniform_(self.projection.weight,a=5**.5)
        self.group_scales=nn.Parameter(torch.zeros(len(self.six.core.group)))
        group_index=torch.empty(self.six.core.feature_dim,dtype=torch.long)
        for j,ids in enumerate(self.six.core.group.values()):
            for i in ids:
                start,n=self.six.core.offsets[i];group_index[start:start+2*n]=j
        self.register_buffer('group_index',group_index)

    def forward(self,x):
        h=self.practical.classifier[1](self.practical.features(x).flatten(1))
        q=self.six.features(x[:,0,:])/self.family_divisor
        h=h+self.gain*self.projection(q*self.group_scales[self.group_index])
        for layer in self.practical.classifier[2:]:h=layer(h)
        return h

    @torch.no_grad()
    def set_witness(self,name,threshold):
        self.group_scales.fill_(1.)
        return super().set_witness(name,threshold)


def build_paper_cnn(kind, fit_windows, seed=40):
    """Build a binary practical or general CNN on CPU; pass fitting prices only.

    fit_windows is (n_fit, T) in the analysis input units. Returns an untrained
    model producing two logits. The general model learns six family weights;
    only its statistical path divides by max(1, max(abs(fit_windows))).
    """
    x = np.asarray(fit_windows)
    if kind not in ("practical", "general"):
        raise ValueError("kind must be 'practical' or 'general'")
    if x.ndim != 2 or not x.size or x.shape[1] < 5 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite fitting windows with T >= 5")
    torch.manual_seed(seed)
    practical = _PracticalCNN(x.shape[1])
    if kind == "practical":
        return practical
    scale = max(1., float(np.abs(x).max()))
    model = GatedSharedCNN(practical, x.shape[1], scale)
    if seed != 40:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model.six = FastSix(x.shape[1], scale)
            del model.six.core.head
            torch.manual_seed(seed + 1)
            nn.init.kaiming_uniform_(model.projection.weight, a=5**.5)
    return model


@torch.no_grad()
def calibrate_simulation_bn(model, fit_windows):
    """Refresh practical-path BatchNorm moments on fitting windows only, after training."""
    model.eval()
    backbone = getattr(model, "practical", model)
    reference = next(backbone.parameters())
    z = torch.as_tensor(fit_windows, dtype=reference.dtype, device=reference.device)[:, None, :]
    for layer in backbone.features:
        if isinstance(layer, nn.BatchNorm1d):
            layer.running_mean.copy_(z.mean((0, 2)))
            layer.running_var.copy_(z.var((0, 2), unbiased=True))
            layer.num_batches_tracked.fill_(1)
        z = layer(z)
    return model
