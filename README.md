# Predictive maintenance on turbofan engines

Predicting how many cycles a jet engine has left before failure (remaining useful life, RUL) from its sensor readings, on NASA's C-MAPSS run-to-failure data. Work in progress.

## Plan

1. **ML core:** baselines, gradient boosting with leakage-free (per-engine) validation, RMSE and NASA score on the official test set, compared with published results. SHAP shows which sensors drive each prediction.
2. **Agent:** a LangGraph agent that reads the model's prediction and sensor contributions, searches a maintenance manual, and drafts a maintenance ticket that a human approves.
3. **Shipping:** evaluation, Docker Compose, CI, live demo.

## Data: what the sensors show (FD001)

100 training engines run until failure, after 128 to 362 cycles (mean 206). Each cycle records 3 operational settings and 21 sensors.

![Seven of 21 sensors never change; Ps30, T50 and phi track remaining life most strongly](docs/figures/sensor_usefulness.png)

- **7 of 21 sensors carry no information** in FD001 (six are constant, P15 takes two values) and are dropped.
- **Ps30, T50 and phi** follow wear most closely (rank correlation about 0.7 with remaining life).

![Sensor readings stay flat for most of the engine's life and drift in the last 50 to 100 cycles](docs/figures/degradation_curves.png)

- Readings stay **nearly flat for most of the life** and drift in the last 50 to 100 cycles. An engine 300 cycles from failure looks the same as one 150 cycles away. This is why the target is capped at 125 cycles, as in most published work.
- **Nc rises in some engines and falls in others**, so its overall correlation is weak even though it changes a lot near failure.

Full sensor table: [docs/sensors.md](docs/sensors.md).

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
./scripts/download_data.sh      # NASA C-MAPSS, about 12 MB, checksum verified
python -m pdm.explore           # sensor table and figures
pytest -q                       # tests use small synthetic data, no download needed
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

## Data source

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008. Data: [NASA Open Data Portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The data is not stored in this repository.
