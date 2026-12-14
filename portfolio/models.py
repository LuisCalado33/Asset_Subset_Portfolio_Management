"""
Portfolio networks: (B, N, F) features of a group of N assets -> (B, N) long-only weights
(non-negative, summing to 1).

Two architectures with the same width, depth and activation, so that the only
difference between them is permutation equivariance. Parameters with F = 15 and N = 20:

    deep_sets   2,113   permutation-equivariant (Deep Sets): the network of the method
    mlp        20,564   flat MLP, not equivariant: the architecture ablation of Experiment 1
"""
import torch
import torch.nn as nn

from . import config

ARCHITECTURES = ("deep_sets", "mlp")
AGGREGATOR_NAMES = ("self", "mean", "max", "std")


class EquivariantSetLayer(nn.Module):
    """
    Permutation-equivariant linear layer (Deep Sets, Zaheer et al. 2017, eq. 22) with
    one matrix per active aggregator:

        y_i = Λ·x_i + Γ_mean·mean_j(x_j) + Γ_max·max_j(x_j) + Γ_std·std_j(x_j) + b

    (B, N, d_in) -> (B, N, d_out). In an output layer (d_out = 1) every aggregate is a
    scalar shared by the whole group, which the final softmax cancels.
    """

    def __init__(self, d_in, d_out, aggregators=config.AGGREGATORS):
        super().__init__()
        unknown = set(aggregators) - set(AGGREGATOR_NAMES)
        if not aggregators or unknown:
            raise ValueError(f"Aggregators must be a non-empty subset of {AGGREGATOR_NAMES}.")
        self.aggregators = tuple(a for a in AGGREGATOR_NAMES if a in aggregators)
        self.weights = nn.ParameterDict()
        for name in self.aggregators:
            w = nn.Parameter(torch.empty(d_in, d_out))
            nn.init.xavier_uniform_(w)
            self.weights[name] = w
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        out = self.bias
        for name in self.aggregators:
            if name == "self":
                pooled = x
            elif name == "mean":
                pooled = x.mean(dim=1, keepdim=True)
            elif name == "max":
                pooled = x.max(dim=1, keepdim=True).values
            else:
                pooled = x.std(dim=1, keepdim=True)
            out = out + pooled @ self.weights[name]
        return out


class EquivariantAllocator(nn.Module):
    """
    Stack of EquivariantSetLayer with GELU between layers and a softmax over the assets:

        EquivariantSetLayer(F, width) → GELU
        [EquivariantSetLayer(width, width) → GELU] × (hidden_layers − 1)
        EquivariantSetLayer(width, 1) → softmax

    The number of parameters does not depend on N, so the network accepts groups of any
    size.
    """

    def __init__(self, n_features, width, hidden_layers, aggregators):
        super().__init__()
        dims = [n_features] + [width] * hidden_layers + [1]
        self.layers = nn.ModuleList(
            EquivariantSetLayer(dims[i], dims[i + 1], aggregators) for i in range(len(dims) - 1))
        self.act = nn.GELU()

    def forward(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = self.act(h)
        return torch.softmax(h.squeeze(-1), dim=-1)


class FlatAllocator(nn.Module):
    """
    Non-equivariant counterpart: flattens the group to N·F inputs and outputs the N
    weights at once, with the width, depth and activation of EquivariantAllocator. Each
    asset enters through its position, and N is fixed.

        Linear(N·F, width) → GELU
        [Linear(width, width) → GELU] × (hidden_layers − 1)
        Linear(width, N) → softmax
    """

    def __init__(self, n_assets, n_features, width, hidden_layers):
        super().__init__()
        dims = [n_assets * n_features] + [width] * hidden_layers + [n_assets]
        layers = [nn.Flatten(start_dim=1)]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
        layers.append(nn.Softmax(dim=-1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(arch):
    """One of ARCHITECTURES with the configuration of config.py."""
    if arch == "deep_sets":
        return EquivariantAllocator(config.N_FEATURES, config.WIDTH, config.HIDDEN_LAYERS,
                                    config.AGGREGATORS)
    if arch == "mlp":
        return FlatAllocator(config.GROUP_SIZE, config.N_FEATURES, config.WIDTH,
                             config.HIDDEN_LAYERS)
    raise ValueError(f"Unknown architecture {arch!r}. Options: {ARCHITECTURES}.")


def is_equivariant(arch):
    return arch == "deep_sets"


def n_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
