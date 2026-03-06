# Failure Modes

- Drift under-adaptation if normalizer decay is too low.
- Sparse collapse if top-k too small or features saturate.
- Scale instability if feature extraction emits heavy-tailed bursts.
- Cold-start uncertainty due to empty transition memory.
- False anomalies during abrupt but benign operating changes.
- Regime confusion when periodic structure resembles anomalies.
- Memory saturation if transition graph max edge cap is too low/high for workload.
