# Sparse Predictive Hierarchy Research Prototype

Goal: build an online next-state prediction system over streaming data using sparse representations, temporal learning, hierarchical layers, and surprise/anomaly scoring.

## What this is
An engineering prototype inspired by predictive coding / SPH / HTM-style ideas.

## What this is not
- Not a classifier-first system
- Not a deep learning stack
- Not a claim of trading profitability
- Not a faithful academic reproduction unless explicitly validated

## Priority order
1. Synthetic streaming demo
2. Sparse encoding
3. Online temporal prediction
4. Multi-layer hierarchy
5. Surprise scoring
6. Persistence
7. Terminal dashboard
8. FastAPI service
9. Benchmarks for Pi-safe vs full mode

## Design constraints
- Must run on constrained hardware
- Must keep dependencies minimal
- Must separate pure logic from IO
- Must be strongly typed and testable
- Must log predictions, actuals, errors, and surprise
- Must make engineering approximations explicit

## Initial success criteria
- Local demo runs
- Tests pass
- Surprise spikes appear on synthetic anomalies/regime shifts
- Checkpoints save and reload
- API returns live model state
