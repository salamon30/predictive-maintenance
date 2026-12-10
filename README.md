# Predictive maintenance on turbofan engines

Predicting how many cycles a jet engine has left before failure (remaining useful life, RUL) from its sensor readings, on NASA's C-MAPSS run-to-failure data. Stage 1 (ML core) is done; stage 2 (agent) is in progress.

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

### Compared with published results

FD001 rows from Table 7 of the survey by [Serradilla, Zugasti and Zurutuza (arXiv:2010.03207)](https://arxiv.org/abs/2010.03207), which collects results from 2014 to 2019. R<sub>max</sub> is the cap on the RUL target each paper used; a different cap changes RMSE, so the comparison is approximate.

| Method (paper, year) | R<sub>max</sub> | FD001 RMSE | FD001 score |
|---|---|---|---|
| CNN + FFNN (Li et al., 2018) | 125 | 12.6 | 273 |
| RBM + LSTM (Ellefsen et al., 2019) | 115-135 | 12.6 | 231 |
| RULCLIPPER (Ramasso, 2014) | 135 | 13.3 | 216 |
| LSTM + attention (Da Costa et al., 2019) | 125 | 14.0 | 320 |
| **LightGBM + rolling features (this repo)** | **125** | **14.2** | **349** |
| MODBNE (Zhang et al., 2017) | 130 | 15.0 | 334 |
| LSTM + FFNN (Zheng et al., 2017) | 130 | 16.1 | 338 |
| Deep CNN (Babu et al., 2016) | 130 | 18.4 | 1,287 |

A gradient-boosted model on hand-made features lands among the deep-learning results of those years, about 1.6 cycles behind the best. Later papers report lower RMSE on FD001; the target here is an honest, explainable model to build an agent on, not a new record.

### Why validation must be split by engine

Each engine contributes about 200 consecutive, nearly identical rows. Shuffling rows into folds puts cycle 50 of an engine in training and cycle 51 in validation, so the model can recognise the engine instead of learning wear.

| Same LightGBM, same features | RMSE |
|---|---|
| Cross-validation, rows shuffled | 8.81 |
| Cross-validation, grouped by engine (`GroupKFold`) | 13.90 |
| Official test set (engines never seen) | 14.22 |

Shuffled validation looks 37% better than reality. Grouped validation predicts the test score within 0.3 cycles.

### What drives each prediction (SHAP)

`pdm/explain.py` splits every prediction into a contribution per sensor (its current value, rolling mean and slope summed), with SHAP. `explain_sensor_anomaly()` returns, for one engine, the predicted RUL, the sensors pulling it down most, how far each has drifted from its healthy range and its recent trend. This is the tool the agent (stage 2) calls, so it reports the model's evidence instead of guessing.

![T50 and engine age matter most to the model, then Ps30 and BPR](docs/figures/shap_sensors.png)

- **T50** (LPT outlet temperature) matters most, then **engine age** (cycles run), **Ps30** and **BPR**.
- **phi correlates strongly with wear but gets little credit.** phi is fuel flow divided by Ps30, so once the model uses Ps30, phi adds little. Correlation and importance are different questions.
- **SHAP explains the model, not the engine.** "T50 lowers the predicted RUL by 22 cycles" means the model relies on T50's drift, not that T50 caused the fault. Every explanation carries this caveat, and the agent must keep it.

Example, test engine 34 after 203 cycles: predicted RUL 4.0 cycles; T50 is 4.1 healthy standard deviations above normal and lowers the prediction by 22.6 cycles, Ps30 by 13.0, BPR by 8.4.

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
python -m pdm.model             # train and save the final model to models/
python -m pdm.explain           # SHAP sensor importance figure
pytest -q                       # tests use small synthetic data, no download needed
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

## Data source

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008. Data: [NASA Open Data Portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The data is not stored in this repository.
