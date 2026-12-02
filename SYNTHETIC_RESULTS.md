# Grine1 Task 2: synthetic screening results

**Historical result:** these figures are from the earlier independent-PCA, sampled-OT solver. The current solver uses a shared pooled expression basis and deterministic soft-coupling barycenters by default; one-to-one assignment is retained only as an ablation, and a separate copy-last-anchored residual candidate is available. These historical figures must not be presented as evaluation of the current code.

Run in the saved Colab notebook `Grine1 Task2 Synthetic Benchmark.ipynb` using 4 seeds, 180 cells, and 32 genes. The run compared the GitHub Grine1 predictor with `copy_last` on a stationary null and a smooth synthetic transition.

The three reported proxy losses are cell-state distribution (MMD/CSS proxy), shape/scale (pair-distance Wasserstein plus scale error), and local spatial organization (neighborhood-profile MMD). They are not the complete official Task 2 metric suite; expression-change DES/DCS was not evaluated here.

| Scenario | Method | Cell-state proxy | Shape/scale proxy | Local proxy |
|---|---|---:|---:|---:|
| Stationary null | Grine1 | 0.00030967 | 0.04444096 | 0.05649449 |
| Stationary null | `copy_last` | approximately 0 | 0.01616239 | approximately 0 |
| Smooth development | Grine1 | 0.01165222 | 0.06449387 | 0.10458848 |
| Smooth development | `copy_last` | approximately 0 | 0.17868132 | approximately 0 |

Grine1 improves the shape/scale proxy in smooth development, but regresses on the stationary null and has larger absolute cell-state and local-proxy losses in both cases. `copy_last` is near-perfect on those latter proxies for this fixture, so loss ratios there are undefined and must not be used to claim an aggregate win.

## Decision

This run does **not** show Grine1 beating `copy_last`. Arena and Gemini independently recommended fixing the fixture/evaluator before changing the model: the current synthetic data gives `copy_last` essentially zero loss on some groups, and a ratio against zero is unstable. The harness now marks those ratios undefined and blocks the aggregate comparison when a required group is undefined.

This is a screening proxy only. It is not `veckit`, it omits DES/DCS and official score calibration, and it does not establish a validation or leaderboard win. The official challenge page currently says submissions are closed. A real local Task 2 validation run still needs the registered E7.25 and E8.0 input stages plus the official scorer; the locally present answer files alone are insufficient to predict E7.5.
