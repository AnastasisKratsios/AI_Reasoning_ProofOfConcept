# Triangle networks: implemented experiment

**Initialization: calibrated.** This is the second, exploratory run, using label-free activation calibration after the original Kaiming pilot exposed inactive detector bottlenecks. The original results are retained in `results/`.

The constructed detector and counter had **zero error on every evaluated finite-grid input**. The tables below report the actually executed Adam runs; they do not imply an impossibility result for Adam.

## Test results

q=4; 4,096 training, 1,024 validation, and 2,048 held-out test inputs per graph size. Training seeds: 17, 29, 43. Values after ± are sample standard deviations across seeds.

| k | Exact detection error | Adam 1× detection error | Adam 5× detection error | Exact count MAE | Adam 1× count MAE | Adam 5× count MAE |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0% | 42.17 ± 8.12% | 36.04 ± 12.52% | 0 | 0.94 ± 0.13 | 0.77 ± 0.01 |
| 8 | 0% | 46.04 ± 4.69% | 37.79 ± 2.42% | 0 | 1.08 ± 0.06 | 0.93 ± 0.03 |
| 10 | 0% | 48.62 ± 3.51% | 45.46 ± 2.83% | 0 | 1.24 ± 0.02 | 1.10 ± 0.02 |
| 12 | 0% | 44.81 ± 4.57% | 41.02 ± 6.21% | 0 | 1.29 ± 0.02 | 1.23 ± 0.02 |
| 14 | 0% | 48.58 ± 2.22% | 40.19 ± 6.60% | 0 | 1.30 ± 0.02 | 1.29 ± 0.05 |
| 16 | 0% | 49.20 ± 0.69% | 46.18 ± 3.16% | 0 | 1.33 ± 0.02 | 1.30 ± 0.04 |

## Architecture and coefficient audit

Each learned network has exactly the same hidden widths and depth as its corresponding constructed network. A detector is compared against learned detectors; the four-layer counting extension is compared against learned counters.

| k | Target | Hidden layers | Maximum width | Exact nonzero coefficients | Learned 1× scalars | Learned 5× scalars |
|---:|---|---:|---:|---:|---:|---:|
| 6 | detect | 14 | 40 | 374 | 374 | 1870 |
| 6 | count | 4 | 40 | 250 | 250 | 1250 |
| 8 | detect | 16 | 112 | 868 | 868 | 4340 |
| 8 | count | 4 | 112 | 616 | 616 | 3080 |
| 10 | detect | 18 | 240 | 1738 | 1738 | 8690 |
| 10 | count | 4 | 240 | 1230 | 1230 | 6150 |
| 12 | detect | 20 | 440 | 3176 | 3176 | 15880 |
| 12 | count | 4 | 440 | 2156 | 2156 | 10780 |
| 14 | detect | 22 | 728 | 5502 | 5502 | 27510 |
| 14 | count | 4 | 728 | 3458 | 3458 | 17290 |
| 16 | detect | 24 | 1120 | 9292 | 9292 | 46460 |
| 16 | count | 4 | 1120 | 5200 | 5200 | 26000 |

## What is being compared

The manuscript's corollary computes the indicator of at least one triangle, not the number of triangles. The count model is an explicitly labeled extension: replace the balanced OR tree with an affine sum of the triangle indicators. Its bound is 6d+8T nonzero coefficients and four hidden layers. Its ordinary real-valued output may exceed the bounded grid R_q.

The exact models store all nonzero weights and biases as frozen PyTorch parameters; identity routing is counted. At 1× the baseline retains this sparsity pattern but newly initializes every coefficient. At 5× it adds random distinct connections or bias positions. Thus the learned baseline receives the circuit's connectivity prior and has a model class containing the exact solution. Trainable scalars include biases initialized at zero; structural zeros and integer mask metadata are excluded. The training parameter budget is unrestricted real float32, while the constructed coefficients satisfy the paper's grid and magnitude restrictions.

The implementation evaluates only affine layers and ReLUs. It can export each model as an ordinary nn.Sequential of nn.Linear and nn.ReLU. A dense export stores extra zero entries; those are not the manuscript's nonzero-parameter count. Dense matrices are materialized during the CPU reference forward pass, so this experiment makes no sparse-runtime claim.

## Training protocol

Adam with learning rate 0.001, default betas (0.9, 0.999), no weight decay, batch size 256, at most 80 epochs, patience 15, and gradient-norm clipping at 5. Both tasks minimize MSE on the actual scalar target; counting MSE is divided by a training-only variance scale. There is no sigmoid, graph oracle, or fixed threshold operation inside a learned network. Detection uses output ≥1/2. Raw count predictions are used for MAE/RMSE; rounded count accuracy is additionally recorded without clipping negatives.

Sparse weights start with row-wise Kaiming-normal initialization and small positive hidden biases where bias coefficients exist. The calibrated run then centers available biases, flips fully inactive hidden rows, and scales each hidden neuron's variation on the first 256 training inputs. It initializes the readout with random positive weights for the nonnegative targets and normalizes its scale. No labels are used in calibration. Initializations with output standard deviation ≤10⁻⁶ on the first 256 training inputs are retried before training, using no labels or validation/test inputs. Every actual initialization seed and retry count is saved. Checkpoint selection uses minimum validation loss only. No learning-rate or architecture search was performed. Training error is also recorded to separate fitting failures from test error.

## Graph sampling and ground truth

For each labeled graph, draw its Erdős–Rényi edge probability from a log-uniform mixture around T^(-1/3), then reject to balance triangle-free and triangle-containing examples. Assign absent-edge scores uniformly from {0,1/16,…,7/16} and present-edge scores from {8/16,…,1} for the executed q=4 experiment. Counts are not balanced. A deterministic topology hash assigns each labeled adjacency vector to one of train, validation, or test. All pairwise topology overlaps are verified to be zero. Repeated topologies within a split may have different scores. The split is by labeled topology, not graph isomorphism class; seeds vary initialization and optimization on fixed data splits.

Ground truth uses the independent integer matrix formula tr(A³)/6, where A_ij=1{x_ij≥1/2}. Additional suites reuse held-out graphs with Boolean and near-threshold score encodings. Named graph families and the broader density sweep are diagnostics and may share topologies with training; their errors are separately labeled.

## Verification and scope

Seven automated tests passed, covering all 33,864 labeled Boolean graphs with 3–6 vertices, 22,148 exhaustive small real-grid inputs, 7,168 randomized/threshold-boundary precision-sweep inputs, parameter/grid bounds, dense-export equivalence, gradient flow, and disjoint splits. The maximum observed exact-model absolute error across all executed benchmark suites was 0.

Grid exactness does not extend to arbitrary continuous scores between grid points. This is checked explicitly. The float32 implementation conservatively supports q=1,…,20; the paper's mathematical result allows every positive integer q. Exactness of very large counts would additionally require adequate floating-point integer precision. These are small synthetic experiments, not evidence of a lower bound on Adam, universal out-of-distribution accuracy, or an optimal trained baseline.

## Reproduction and outputs

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --out rerun
python make_report.py --results rerun
```

Executed with Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.3.5, device cpu, and 1 CPU thread. Benchmark runtime recorded by this environment: 695.3 seconds.

The package includes all data splits, model checkpoints, per-input predictions, learning curves, architecture counts, initialization records, and named-graph predictions. See triangle_demo.ipynb for loading an existing trained model and evaluating a new graph.

Implementation reference: [official PyTorch Adam documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).
