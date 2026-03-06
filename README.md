# SPH System (Research Prototype)

Online next-state prediction over streaming data using sparse representations, lightweight temporal transition learning, optional hierarchical layering, and interpretable surprise/anomaly scoring.

## Scope and Honesty
- This is an inspectable engineering baseline inspired by sparse predictive hierarchy (SPH), HTM-like temporal transition ideas, and predictive coding concepts.
- This is **not** a faithful SPH or HTM reproduction.
- This is **not** an offline deep-learning training pipeline or classifier.

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## Run
```bash
python scripts/run_demo.py --config configs/default.yaml --steps 600
python scripts/run_dashboard.py --config configs/default.yaml --steps 300
python scripts/benchmark_pi.py --config configs/pi_safe.yaml --steps 1500
python scripts/benchmark_full.py --config configs/full.yaml --steps 2000
python scripts/inspect_checkpoint.py --path outputs/checkpoints/demo_checkpoint.pkl
```

## API
```bash
uvicorn sph_system.api.service:app --reload --port 8010
```
Endpoints:
- `/health`
- `/latest_prediction`
- `/latest_actual`
- `/latest_surprise`
- `/recent_metrics`
- `/config_summary`

## Configs
- `configs/default.yaml`: balanced defaults
- `configs/pi_safe.yaml`: reduced dimensions and memory for constrained hardware
- `configs/full.yaml`: richer settings for stronger hosts
- `configs/synthetic_market.yaml`: synthetic market-style feature stream

## Limitations
- Temporal predictor is heuristic transition counting with decay and sparse overlap matching.
- Hierarchical feed-up compression is intentionally simple.
- Regime detection is persistence-threshold heuristic.
- No live broker/exchange adapter in this baseline.
