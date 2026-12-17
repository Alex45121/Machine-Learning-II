# src/

Shared code that every method uses.

- `data.py`: loads FordA, ElectricDevices, StarLightCurves and FaceDetection with a fixed validation split (Nick).
- `models.py`: the unpruned patch Transformer and MLP, plus `prunable_linears()`, the list of layers every method prunes (Airidas).
- `train.py`: trains a baseline and saves the checkpoint and a results JSON (Airidas).
- `interface.py`: what every pruning method takes and returns, and the results CSV format (Nick).
- `methods/`: one file per pruning method; `no_pruning.py` is the example to copy (Nick).

How the models are built, how they are trained, and why: [docs/baseline_models.md](../docs/baseline_models.md).
