"""The manuscript's affine/ReLU construction, including every routing weight.

SparseAffine stores only active coefficients. Its forward pass is exactly an
ordinary affine map; sparse topology is an implementation/storage choice, not
an extra computational primitive. There are no comparisons, products of input
coordinates, graph queries, or hard threshold operations inside either MLP.
"""
from __future__ import annotations

import math
from itertools import combinations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SparseAffine(nn.Module):
    def __init__(self, inputs, outputs, rows, cols, values, bias_rows=(), bias_values=(), *, trainable=False):
        super().__init__()
        self.in_features, self.out_features = int(inputs), int(outputs)
        self.register_buffer("rows", torch.as_tensor(rows, dtype=torch.long))
        self.register_buffer("cols", torch.as_tensor(cols, dtype=torch.long))
        self.register_buffer("bias_rows", torch.as_tensor(bias_rows, dtype=torch.long))
        self.weight = nn.Parameter(torch.as_tensor(values, dtype=torch.float32), requires_grad=trainable)
        self.bias = nn.Parameter(torch.as_tensor(bias_values, dtype=torch.float32), requires_grad=trainable)

    def forward(self, x):
        # Materializing small dense matrices makes this CPU reference efficient.
        # The *stored and optimized* coefficient count remains sparse.
        weight = self.weight.new_zeros((self.out_features, self.in_features))
        weight = weight.index_put((self.rows, self.cols), self.weight)
        bias = self.bias.new_zeros(self.out_features).index_put((self.bias_rows,), self.bias)
        return F.linear(x, weight, bias)

    def dense(self):
        layer = nn.Linear(self.in_features, self.out_features, device=self.weight.device, dtype=self.weight.dtype)
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[self.rows, self.cols] = self.weight
            layer.bias[self.bias_rows] = self.bias
        layer.requires_grad_(self.weight.requires_grad)
        return layer


def _affine(inputs, outputs, edges, biases=()):
    # Omit exact zeros, including the first threshold bias when q=1.
    edges = [(r, c, v) for r, c, v in edges if v != 0]
    biases = [(r, v) for r, v in biases if v != 0]
    return SparseAffine(inputs, outputs, [e[0] for e in edges], [e[1] for e in edges],
                        [e[2] for e in edges], [b[0] for b in biases], [b[1] for b in biases])


class ReLUMlp(nn.Module):
    def forward(self, x):
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} edges, got {x.shape[-1]}")
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x).squeeze(-1)

    @property
    def parameter_count(self):
        """Stored scalar coefficients (zero structural entries are not stored)."""
        return sum(p.numel() for p in self.parameters())

    @property
    def nonzero_count(self):
        return sum(int(torch.count_nonzero(p).item()) for p in self.parameters())

    @property
    def hidden_widths(self):
        return [layer.out_features for layer in self.layers[:-1]]

    def to_dense(self):
        """Export nn.Sequential of nn.Linear/ReLU (output shape [..., 1]).

        The dense export stores structural zeros too. Its nonzero count, rather
        than sum(p.numel()), is the manuscript's complexity measure.
        """
        layers = []
        for i, layer in enumerate(self.layers):
            layers.append(layer.dense())
            if i < len(self.layers) - 1:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)


class ExactTriangleMLP(ReLUMlp):
    """Exact on x in {0, 2^-q, ..., 1}^{binom(k,2)}.

    task='detect': the corollary's two-AND and balanced-OR construction.
    task='count': the same triangle indicators with a summation readout.

    The counting extension uses ordinary real arithmetic: the output need not
    belong to the bounded number system R_q. Float32 evaluation is used in the
    benchmark, with q=4. The constructor bounds q to 1..20 for a conservative
    float32 exact-dyadic range; the mathematical construction has no such limit.
    """
    def __init__(self, k: int, q: int = 4, task: str = "detect"):
        super().__init__()
        if not isinstance(k, int) or k < 3:
            raise ValueError("k must be an integer >= 3")
        if not isinstance(q, int) or not 1 <= q <= 20:
            raise ValueError("This float32 implementation supports integer q in [1, 20]")
        if task not in {"detect", "count"}:
            raise ValueError("task must be 'detect' or 'count'")
        self.k, self.q, self.task = k, q, task
        edges = list(combinations(range(k), 2))
        lookup = {e: n for n, e in enumerate(edges)}
        triples = [(lookup[i, j], lookup[i, l], lookup[j, l]) for i, j, l in combinations(range(k), 3)]
        d, t = len(edges), len(triples)
        self.input_dim, self.triangle_slots = d, t
        self.r = (t - 1).bit_length()
        self.padded_triangle_slots = 1 << self.r
        s = 2 ** q
        layers = []
        layers.append(_affine(d, 2*d,
            [(2*i+j, i, s) for i in range(d) for j in (0, 1)],
            [(2*i+j, 1-s/2 if j == 0 else -s/2) for i in range(d) for j in (0, 1)]))
        layers.append(_affine(2*d, d, [(i, 2*i+j, 1 if j == 0 else -1) for i in range(d) for j in (0, 1)]))
        # rho(a_ij+a_il-1), and the identity carry a_jl.
        layers.append(_affine(d, 2*t,
            [(2*n, a, 1) for n, (a,b,c) in enumerate(triples)] +
            [(2*n, b, 1) for n, (a,b,c) in enumerate(triples)] +
            [(2*n+1, c, 1) for n, (a,b,c) in enumerate(triples)],
            [(2*n, -1) for n in range(t)]))
        layers.append(_affine(2*t, t,
            [(n, 2*n+j, 1) for n in range(t) for j in (0,1)], [(n,-1) for n in range(t)]))
        if task == "count":
            layers.append(_affine(t, 1, [(0,n,1) for n in range(t)]))
        else:
            previous = t
            for level in range(self.r):
                outputs = self.padded_triangle_slots >> (level+1)
                # Zero padding is absorbed into the affine matrix: no input-
                # dependent padding or uncounted identity routes are needed.
                layers.append(_affine(previous, outputs,
                    [(n,2*n+j,-1) for n in range(outputs) for j in (0,1) if 2*n+j < previous],
                    [(n,1) for n in range(outputs)]))
                layers.append(_affine(outputs, outputs, [(n,n,-1) for n in range(outputs)],
                                      [(n,1) for n in range(outputs)]))
                previous = outputs
            layers.append(_affine(1, 1, [(0,0,1)]))
        self.layers = nn.ModuleList(layers)
        if task == "detect":
            assert len(self.hidden_widths) == 4 + 2*self.r
            assert self.parameter_count <= 6*d + 17*t
        else:
            assert self.parameter_count <= 6*d + 8*t
        assert max(self.hidden_widths) <= 2*max(d,t)

    def architecture(self):
        return {"k": self.k, "q": self.q, "task": self.task, "input_dim": self.input_dim,
                "triangle_slots": self.triangle_slots, "hidden_layers": len(self.hidden_widths),
                "hidden_widths": self.hidden_widths, "parameters": self.parameter_count,
                "nonzero_parameters": self.nonzero_count,
                "theorem_bound": 6*self.input_dim + (17 if self.task == "detect" else 8)*self.triangle_slots}


class BudgetMatchedMLP(ReLUMlp):
    """Randomly initialized sparse ReLU MLP with EXACT matching hidden shapes.

    At 1x, use the exact network's support with newly initialized coefficients.
    At 5x, add uniformly sampled distinct zero coefficient positions (including
    biases) until the requested budget is attained. Original scaffold support
    is retained, which gives the learned baseline the circuit's connectivity
    prior. No constructed coefficient values are copied. Learned coefficients
    are unconstrained real float32 numbers, not quantized.
    """
    def __init__(self, exact: ExactTriangleMLP, multiplier: float = 5, seed: int = 0):
        super().__init__()
        if multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        self.input_dim = exact.input_dim
        self.multiplier, self.seed = multiplier, seed
        target = round(multiplier * exact.parameter_count)
        rng = np.random.default_rng(seed)
        supports, candidates = [], []
        for li, layer in enumerate(exact.layers):
            active = set((layer.rows.cpu().numpy()*layer.in_features + layer.cols.cpu().numpy()).tolist())
            offset = layer.in_features*layer.out_features
            active.update((offset + layer.bias_rows.cpu().numpy()).tolist())
            supports.append(active)
            candidates.extend((li, idx) for idx in range(offset + layer.out_features) if idx not in active)
        extra = target - exact.parameter_count
        if extra > len(candidates):
            raise ValueError(f"{multiplier}x budget cannot fit these widths; use a larger k or smaller multiplier")
        if extra:
            for index in rng.choice(len(candidates), size=extra, replace=False):
                li, idx = candidates[int(index)]
                supports[li].add(idx)
        layers = []
        for template, active in zip(exact.layers, supports):
            ni, no = template.in_features, template.out_features
            wi = np.array(sorted(i for i in active if i < ni*no), dtype=np.int64)
            bi = np.array(sorted(i-ni*no for i in active if i >= ni*no), dtype=np.int64)
            rows, cols = wi//ni, wi%ni
            # Kaiming normal, adapted to each sparse row's actual fan-in.
            fan_in = np.maximum(np.bincount(rows, minlength=no), 1)
            values = rng.normal(size=len(wi)) * np.sqrt(2/fan_in[rows])
            # Small positive hidden biases reduce globally dead initializations.
            biases = np.full(len(bi), 0.1 if len(layers) < len(exact.layers)-1 else 0.0)
            layers.append(SparseAffine(ni,no,rows,cols,values,bi,biases,trainable=True))
        self.layers = nn.ModuleList(layers)
        assert self.parameter_count == target
        assert self.hidden_widths == exact.hidden_widths
