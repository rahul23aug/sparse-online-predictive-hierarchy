# Theory and Assumptions

## Inspiration vs Faithfulness
- Inspired by sparse predictive coding and HTM-like transition memory.
- Not a faithful SPH or HTM implementation: no exact cell/segment dendritic model, no formal SPH theorem compliance.

## Core Assumptions
- Online sparse states preserve enough temporal signal for next-state forecasting.
- Transition frequencies with decay provide useful short-horizon predictions.
- Surprise can be interpreted from activation mismatch + normalized prediction error + rolling baseline deviation.

## Approximations
- Sparse encoding uses top-k and bucketized feature hashing (heuristic).
- Multi-layer hierarchy uses compressed summaries instead of biologically grounded mechanisms.
- Regime detection uses persistence thresholding over surprise z-score.
