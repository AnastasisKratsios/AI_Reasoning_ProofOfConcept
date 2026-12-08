# Triangle detection and counting in PyTorch

This package implements the **actual layered construction** in Corollary “ReLU MLPs detect triangles with cubic complexity” and its proof in the supplied manuscript. It also trains independent Adam baselines with **1× and 5×** the constructed model's nonzero coefficient count, using exactly the same hidden widths and depth.

There are two different targets:

1. **Detection**, the corollary's target: output 1 if the thresholded graph contains at least one triangle, otherwise 0.
2. **Counting**, a separate extension: output the number of triangles. Replace the OR tree by a sum readout. Do not compare the detector's 0/1 output directly against counts.

`relative_results/triangle_relative_comparison.pdf` contains the requested plots and tables on **30 unique graphs per k**, for k=6,8,10,12,14,16. NAR is dark green, MLP 1× dark orange, and MLP 5× dark purple. Every model sees the same inputs. Relative count error is `sum(abs(prediction-truth))/sum(truth)`; the requested relative-accuracy score is `100*(1-relative_error)`, distinct from exact-count accuracy. The samples contain 15 triangle-free graphs and 15 graphs with triangles. Curves show mean ± SD across three trained seeds, not prediction ensembling.

`calibrated_results/RESULTS.md` and `calibrated_results/triangle_results.pdf` contain the larger 2,048-input test comparison. `results/` retains the original Kaiming-initialization pilot on k=6,8,10. The pilot revealed inactive bottlenecks in the deep detectors; the second run adds training-input-only activation calibration. Both runs are exploratory; neither establishes a limit on what Adam can learn.

## Use the constructed network

```python
import torch
from triangle_nn import ExactTriangleMLP, triangle_counts

k, q = 6, 4
detector = ExactTriangleMLP(k, q, task="detect")
counter = ExactTriangleMLP(k, q, task="count")

# Lexicographic upper-triangle order:
# (0,1),(0,2),...,(0,k-1),(1,2),...,(k-2,k-1).
# Each row is a different graph's real-valued edge scores.
x = torch.randint(0, 2**q + 1, (100, k*(k-1)//2)).float() / 2**q
with torch.no_grad():
    predicted_present = detector(x)   # shape [100], exactly 0 or 1
    predicted_count = counter(x)      # shape [100], exact counts
truth = torch.from_numpy(triangle_counts(x.numpy(), k))
assert torch.equal(predicted_count, truth.float())
assert torch.equal(predicted_present, (truth > 0).float())

print(detector.architecture())
# A conventional dense PyTorch representation of the identical function:
dense = detector.to_dense()          # nn.Sequential; output [batch, 1]
assert torch.equal(dense(x).squeeze(-1), detector(x))
```

For a symmetric score matrix `scores` of shape `[k,k]`, use
`x = scores[torch.triu_indices(k,k,offset=1).unbind()]` and then `detector(x)`.
Graphs are undirected, simple and labeled. A separate fixed-size network is built for each k; batches may contain many graphs of that size.

## Construction and complexity

For `rho(t)=max(t,0)` and grid spacing `h=2^-q`, use

```text
Hq(t) = rho(2^q*t - 2^(q-1) + 1) - rho(2^q*t - 2^(q-1)).
```

The first two hidden layers compute the two terms and their nonnegative difference. On the grid this equals `1{t >= 1/2}`, including equality.

The next hidden layer computes `rho(a_ij+a_il-1)` and carries `a_jl`; the fourth computes their AND, `rho(u+v-1)`. Every triple has its own explicitly counted neurons and routing weights. The OR tree uses two hidden layers per level: `z=rho(1-u-v)`, then `rho(1-z)`. Zero-padded leaves are absorbed into affine matrices. The output is an identity readout.

Let `d=C(k,2)`, `T=C(k,3)`, `r=ceil(log2(T))`, and `R=2^r`. The implemented detection network has:

- `4+2r` hidden layers;
- maximum hidden width `2*max(d,T)`;
- `6d+8T+4R-4` nonzero coefficients for q>=2, bounded by `6d+17T`;
- `d` fewer coefficients when q=1, because one threshold bias vanishes;
- all weights and biases in `R_q intersect [-2^q,2^q]`.

The counting extension has four hidden layers and `6d+8T` nonzero coefficients for q>=2 (again `d` fewer at q=1). Its count output can exceed the bounded set `R_q`; it is an ordinary real-arithmetic extension, not an additional bounded-grid-output assertion of the corollary.

`SparseAffine` stores each active scalar once as an `nn.Parameter`; exact-model parameters have `requires_grad=False`. Its forward is an affine matrix operation. There are **no Boolean comparisons, multiplication of input coordinates, graph calls, or triangle counting routines inside either network's forward pass**. Ground-truth comparisons occur only in data generation/evaluation.

For speed at these modest sizes, the forward pass materializes dense matrices. This does not change the function or the sparse coefficient count, but it does mean runtime/memory are not claimed to have sparse complexity. A `to_dense()` export allocates structural zero entries too; `sum(p.numel())` on that export is not the paper's complexity measure. Integer connection-index buffers are architecture metadata, not trainable scalar parameters.

## Train and reproduce

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --out rerun_calibrated
python make_report.py --results rerun_calibrated
python relative_comparison.py --results rerun_calibrated --out rerun_relative

# Reproduce the original initialization control:
python benchmark.py --ks 6 8 10 --initialization kaiming --out rerun_kaiming
python make_report.py --results rerun_kaiming
```

The defaults are k=6,8,10,12,14,16; q=4; seeds 17,29,43; 4,096/1,024/2,048 train/validation/test inputs per k; both tasks; both budgets; Adam lr=0.001, batch size 256, at most 80 epochs, patience 15, and gradient clipping at norm 5. The requested 30-graph evaluation is sampled separately after training. All run settings and installed versions are recorded in `config.json`. Existing output directories containing a run are protected against accidental overwrite. The package was executed on CPU with one PyTorch thread.

Both learned model classes contain the exact solution. At 1× they retain its connectivity, with newly initialized weights and biases. At 5×, random distinct coefficient positions are added until the trainable scalar count is exactly five times as large; those extra values could be zero to recover the exact solution. No exact coefficient values are copied. Learned weights remain unquantized float32 values. Both tasks minimize MSE against their actual scalar target; detection decisions threshold the raw model output at 1/2, with **no sigmoid appended to the MLP**. Counting MSE is divided by a training-only variance scale, and evaluation uses the original count units.

The default calibration uses only the first 256 training inputs, without labels. It centers biases that already exist in the budget, flips fully inactive hidden rows, and rescales hidden activation variation. The final readout starts with random positive weights because both targets are nonnegative. All coefficients are then independently optimized. The complete initialization seed, retries, calibration statistics, and selected epoch are saved. Checkpoint selection uses validation MSE.

To change sizes or precision:

```bash
python benchmark.py --ks 8 12 16 --q 8 --train-size 20000 --epochs 200 --out larger_run
```

The dense CPU reference can become expensive for large k. Exact models support k>=3; the benchmark restricts k>=6 because a 5× budget may not fit the complete affine coefficient capacity of the smallest prescribed architectures.

## Load a trained model

```python
from triangle_nn import load_trained

learned, metadata = load_trained(
    "calibrated_results/checkpoints/k6_count_5x_seed17.pt"
)
with torch.no_grad():
    estimate = learned(x)
print(metadata["parameter_count"], metadata["best_epoch"])
```

`triangle_demo.ipynb` shows this end to end, including named graph families and comparison plots. No training is required to use the saved results.

## Data, evaluation, and limits

The benchmark samples an Erdős–Rényi density mixture around the triangle-appearance transition and balances triangle-free/triangle-containing labels. It then assigns scores uniformly within the appropriate side of the finite grid. This avoids the nearly-all-positive detection task that dense random graphs would create. Counts themselves are not balanced.

A deterministic hash partitions **labeled graph topologies** before sampling scores. The same adjacency vector never appears across training, validation and test; this is verified and recorded. Multiple scores for a topology can occur within one split. This is not an isomorphism-class split. All training seeds use the same data split, so reported seed standard deviations are not uncertainty intervals over graph distributions.

Ground truth uses the independent integer formula `tr(A^3)/6`. Detection is evaluated against `count > 0`; counting against `count`. Metrics include classification error, balanced accuracy, raw scalar MAE/RMSE, maximum error, and rounded-count accuracy. Training metrics are retained. The same held-out graph topologies are also tested using Boolean scores and threshold-boundary scores; broader-density and named-graph diagnostics are clearly separated from held-out estimates.

The exactness statement applies to finite-grid inputs. Between grid points, the constructed network is continuous and can differ from the discontinuous target. The implementation limits q to 1..20 to preserve a conservative float32 dyadic range, although the mathematical construction works for every q>=1. Counts must also fit the chosen dtype's exact-integer precision. None of these empirical comparisons proves lower bounds for Adam, optimality of the trained baselines, or generalization to every graph distribution.

## Files

- `triangle_nn/models.py`: constructed and learned ReLU MLPs.
- `triangle_nn/data.py`: graph generators, independent ground truth, split logic.
- `triangle_nn/inference.py`: safe state-dict checkpoint loading.
- `benchmark.py`: reproducible training/evaluation CLI.
- `make_report.py`: tables, plots, and five-page PDF from saved metrics.
- `relative_comparison.py`: the requested 30-graph plots, CSV tables and LaTeX table.
- `tests/test_exact.py`: exhaustive and randomized correctness tests.
- `triangle_demo.ipynb`: runnable examples and saved-model inspection.
- `calibrated_results/`: main calibrated runs, full data, checkpoints and predictions.
- `relative_results/`: 30 actual graph inputs per k, every prediction, relative errors/accuracy, and publication-ready PDF/SVG/PNG figures in the requested colors.
- `results/`: retained original Kaiming-initialization pilot.

PyTorch API reference: [Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).
