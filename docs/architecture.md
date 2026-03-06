# Architecture

## Flow
1. `data.*` yields streaming `Observation` objects.
2. `encoding.normalization` updates online moments and normalizes dense feature vectors.
3. `encoding.sparse_encoder` converts normalized vectors into sparse states.
4. `temporal.transition_memory` stores weighted sparse-state transitions online.
5. `temporal.predictor` emits next-state prediction and confidence.
6. `signals.surprise` computes interpretable composite surprise.
7. `signals.anomaly` and `signals.regime` emit flags.
8. `hierarchy.manager` optionally stacks layers where upper layers ingest lower summaries.
9. `runtime.engine/loop` coordinate updates, metrics, checkpoints.
10. `api.service` and `dashboard.*` expose runtime state.

## Module Responsibilities
- Pure logic: `encoding`, `temporal`, `signals`, `hierarchy`, most of `runtime`.
- IO/entrypoints: `scripts`, `dashboard`, `api`, checkpoint file persistence.
- Replaceable interfaces: streams (`data.base`), feature adapters (`data.adapters`), predictor memory (`temporal.transition_memory`).
