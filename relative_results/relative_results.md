# Comparison on 30 graphs per graph size

The constructed NAR detector and counter are exact on every sampled finite-grid input. MLP 1× and MLP 5× are independently trained with Adam; the reported curves average three seeds, not an ensemble of predictions.

For triangle counts, the relative error and the requested relative-accuracy score are

$$E_{\mathrm{rel}}=\frac{\sum_{i=1}^{30}|\widehat C(G_i)-C(G_i)|}{\sum_{i=1}^{30}C(G_i)},\qquad A_{\mathrm{rel}}=100(1-E_{\mathrm{rel}})\%. $$

The denominator is positive because each sample has 15 graphs containing triangles and 15 without. Individual zero-count graphs still contribute their prediction error to the numerator. This is a batch-normalized error, not the mean of undefined per-graph relative errors at zero. The accuracy score is not the proportion of exactly correct counts and is not clipped if negative.

## Relative triangle-count accuracy (%)

| k | Graphs | NAR | MLP 1× | MLP 5× |
|---:|---:|---:|---:|---:|
| 6 | 30 | 100.0 | 46.3 ± 6.0 | 52.0 ± 4.1 |
| 8 | 30 | 100.0 | 42.7 ± 4.4 | 41.2 ± 4.0 |
| 10 | 30 | 100.0 | 43.8 ± 4.7 | 54.3 ± 6.0 |
| 12 | 30 | 100.0 | 28.3 ± 1.4 | 25.1 ± 7.1 |
| 14 | 30 | 100.0 | 21.8 ± 6.2 | 23.4 ± 9.3 |
| 16 | 30 | 100.0 | 11.1 ± 1.1 | 23.2 ± 1.4 |

Values are mean ± sample SD across the three training seeds. These error bars do not describe uncertainty from sampling only 30 graphs.

## Relative triangle-count error (%)

| k | NAR | MLP 1× | MLP 5× |
|---:|---:|---:|---:|
| 6 | 0.0 | 53.7 ± 6.0 | 48.0 ± 4.1 |
| 8 | 0.0 | 57.3 ± 4.4 | 58.8 ± 4.0 |
| 10 | 0.0 | 56.2 ± 4.7 | 45.7 ± 6.0 |
| 12 | 0.0 | 71.7 ± 1.4 | 74.9 ± 7.1 |
| 14 | 0.0 | 78.2 ± 6.2 | 76.6 ± 9.3 |
| 16 | 0.0 | 88.9 ± 1.1 | 76.8 ± 1.4 |

## Detection accuracy (%)

Detection is the original corollary's target. Here accuracy means the ordinary fraction of correct 0/1 decisions, using output ≥1/2.

| k | NAR | MLP 1× | MLP 5× |
|---:|---:|---:|---:|
| 6 | 100.0 | 51.1 ± 5.1 | 67.8 ± 18.4 |
| 8 | 100.0 | 57.8 ± 8.4 | 61.1 ± 3.8 |
| 10 | 100.0 | 52.2 ± 16.8 | 55.6 ± 16.8 |
| 12 | 100.0 | 40.0 ± 5.8 | 57.8 ± 6.9 |
| 14 | 100.0 | 50.0 ± 8.8 | 48.9 ± 10.7 |
| 16 | 100.0 | 50.0 ± 3.3 | 47.8 ± 9.6 |

## Protocol

Graph sizes: [6, 8, 10, 12, 14, 16]; precision q=4; training seeds [17, 29, 43]. Each size uses 30 distinct labeled graph topologies, drawn with a fixed recorded seed and excluded from training and validation by topology. All three model types and seeds receive identical score vectors. Score assignment and balanced density-mixture sampling match the main benchmark.

Counting uses the four-hidden-layer sum-readout extension of the construction. Detector/counter baselines match their respective constructed model's hidden shapes, with exactly 1× or 5× as many trainable scalars. The calibrated initialization uses training inputs only; no models are selected using these 30-graph results. The original Kaiming pilot is retained separately.

Colors: NAR dark green (#006400), MLP 1× dark orange (#C65D00), MLP 5× dark purple (#4B0082).

See per_graph_predictions.csv for every target and prediction, sampled_graphs.csv/graphs_k*.npz for the actual inputs, metrics_by_seed.csv for each fitted model, and protocol.json for the sampling and split audit.

```bash
python relative_comparison.py --results calibrated_results --out relative_rerun
```

The samples are small and synthetic; this is an exploratory comparison, not a lower bound for Adam or a claim of an optimal baseline.
