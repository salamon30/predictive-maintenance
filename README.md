# Predictive maintenance on turbofan engines

Predicting how many cycles a jet engine has left before failure (remaining useful life, RUL) from its sensor readings, on NASA's C-MAPSS run-to-failure data. Work in progress.

## Plan

1. **ML core:** baselines, gradient boosting with leakage-free (per-engine) validation, RMSE and NASA score on the official test set, compared with published results. SHAP shows which sensors drive each prediction.
2. **Agent:** a LangGraph agent that reads the model's prediction and sensor contributions, searches a maintenance manual, and drafts a maintenance ticket that a human approves.
3. **Shipping:** evaluation, Docker Compose, CI, live demo.

## Results so far (FD001)

One prediction per test engine at its last recorded cycle, against NASA's true remaining life (capped at 125 cycles, as in most published work). RMSE in cycles; NASA score is the PHM08 challenge metric, which punishes late predictions harder than early ones. Lower is better for both.

| Model | Features | CV RMSE (by engine) | Test RMSE | Test NASA score |
|---|---|---|---|---|
| Predict the average | none | 41.67 | 41.94 | 33,355 |
| Linear regression | current readings (14 sensors) | 21.70 | 20.82 | 1,251 |
| LightGBM | current readings (14 sensors) | 18.80 | 17.18 | 810 |
| **LightGBM** | **+ rolling mean and slope per sensor (71)** | **13.90** | **14.22** | **349** |

- **Most of the gain comes from the features, not the model.** On the same current-cycle readings LightGBM beats linear regression by 3.6 cycles; adding each sensor's recent level and trend gains another 3.0.
- Hyperparameters were set once and **not tuned on the test set**. Uncapped test RMSE of the best model: 15.47. Full numbers: [results/fd001.json](results/fd001.json).

![LightGBM with rolling features stays close to the true remaining life, especially for engines near failure](docs/figures/test_predictions.png)

### Why validation must be split by engine

Each engine contributes about 200 consecutive, nearly identical rows. Shuffling rows into folds puts cycle 50 of an engine in training and cycle 51 in validation, so the model can recognise the engine instead of learning wear.

| Same LightGBM, same features | RMSE |
|---|---|
| Cross-validation, rows shuffled | 8.81 |
| Cross-validation, grouped by engine (`GroupKFold`) | 13.90 |
| Official test set (engines never seen) | 14.22 |

Shuffled validation looks 37% better than reality. Grouped validation predicts the test score within 0.3 cycles.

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
python -m pdm.train             # baselines vs LightGBM, leakage check (about 1 min)
pytest -q                       # tests use small synthetic data, no download needed
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

## Data source

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008. Data: [NASA Open Data Portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The data is not stored in this repository.
