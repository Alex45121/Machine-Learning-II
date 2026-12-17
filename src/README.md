# src/

Shared code that every method uses.

- `data.py`: loads FordA, ElectricDevices, StarLightCurves and FaceDetection with a fixed validation split (Nick).
- `models.py`: the unpruned patch Transformer and MLP, plus `prunable_linears()`, the list of layers every method prunes (Airidas).
- `train.py`: trains a baseline and saves the checkpoint and a results JSON (Airidas).

How the models are built, how they are trained, and why: [docs/baseline_models.md](../docs/baseline_models.md).
