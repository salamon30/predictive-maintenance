# Turbofan maintenance copilot: predictive maintenance + a human-in-the-loop agent

[![CI](https://github.com/salamon30/predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/salamon30/predictive-maintenance/actions/workflows/ci.yml)

> **At a glance**
>
> - **What:** predicts how many cycles a jet engine has left before failure from its sensors (NASA C-MAPSS), explains each prediction per sensor, and an agent turns that into a maintenance plan with manual citations and a ticket a human approves.
> - **ML results (FD001 test set):** RMSE **41.9 → 14.2** cycles from a baseline to LightGBM with rolling sensor features, in the range of published deep-learning results; validation split by engine predicts the test score within 0.3 cycles, while shuffled rows would have overstated it by 37%.
> - **Retrieval results:** right manual page in the top 3 for **85% → 100%** of 20 questions after switching from keyword to hybrid search (paraphrased questions: 50% → 100%).
> - **Agent:** LangGraph, one agent with four tools; a ticket is written only after a human approves it (`interrupt()`), priority is set by code, cited pages must exist. 29 offline tests drive it with a scripted fake LLM; a live run passes 48 of 49 code checks.
> - **Stack:** Python 3.11 · pandas · LightGBM · SHAP · LangGraph · fastembed (bge-small, ONNX) · Streamlit · Docker Compose · GitHub Actions.
> - **Run:** `docker compose up --build`, then open http://localhost:8501 ([other ways](#run)).

![Demo: engines ranked by predicted remaining life; for engine 34, SHAP shows T50 and Ps30 pulling the predicted life down to 4 cycles](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
    subgraph ML["Stage 1: ML core"]
        D["C-MAPSS sensors<br/>(21 per cycle)"] --> F["Rolling mean + slope<br/>per sensor"]
        F --> M["LightGBM<br/>RUL prediction"]
        M --> S["SHAP per sensor<br/>drift vs healthy range"]
    end
    subgraph AG["Stage 2: agent (LangGraph)"]
        Q["Technician:<br/>'What about engine 34?'"] --> A["LLM agent"]
        A -->|get_engine_status| S
        A -->|search_maintenance_manual| R["Hybrid search over<br/>FAA turbine manual"]
        A -->|propose_maintenance_ticket| H{"Human<br/>approves?"}
        H -->|yes| T["Ticket written"]
        H -->|no| X["Nothing written"]
    end
```

The model produces the numbers; the agent's job is to combine them with the manual and explain them, never to invent them.

## Stage 1: remaining-life model (FD001)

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

`pdm/explain.py` splits every prediction into a contribution per sensor (its current value, rolling mean and slope summed), with SHAP. `explain_sensor_anomaly()` returns, for one engine, the predicted RUL, the sensors pulling it down most, how far each has drifted from its healthy range and its recent trend. This is the tool the agent calls, so it reports the model's evidence instead of guessing.

![T50 and engine age matter most to the model, then Ps30 and BPR](docs/figures/shap_sensors.png)

- **T50** (LPT outlet temperature) matters most, then **engine age** (cycles run), **Ps30** and **BPR**.
- **phi correlates strongly with wear but gets little credit.** phi is fuel flow divided by Ps30, so once the model uses Ps30, phi adds little. Correlation and importance are different questions.
- **SHAP explains the model, not the engine.** "T50 lowers the predicted RUL by 22 cycles" means the model relies on T50's drift, not that T50 caused the fault. Every explanation carries this caveat, and the agent must keep it.

Example, test engine 34 after 203 cycles: predicted RUL 4.0 cycles; T50 is 4.1 healthy standard deviations above normal and lowers the prediction by 22.6 cycles, Ps30 by 13.0, BPR by 8.4.

## Stage 2: the maintenance agent

### Design

- **One agent, four tools** (`pdm/agent/tools.py`): `list_engines_at_risk`, `get_engine_status` (prediction + SHAP + drift), `search_maintenance_manual`, `propose_maintenance_ticket`. The steps share all their context and run in order, so several agents would add hand-offs and nothing else.
- **An explicit graph** (`pdm/agent/graph.py`): `agent → tools → agent` until the LLM stops calling tools, with a checkpointer per conversation.
- **Human approval is structural, not a prompt instruction.** The ticket tool calls LangGraph's `interrupt()` and the graph stops. It resumes only with a human decision; a rejection writes nothing. On resume LangGraph re-runs the tool from the top, so nothing before `interrupt()` has side effects.
- **Code decides what code can decide.** Priority comes from the predicted RUL (`critical` ≤ 15 cycles, `high` ≤ 40, `medium` ≤ 80), not from the LLM. A ticket citing a page that is not in the manual is refused before a human is asked.
- **The SHAP caveat travels with the data.** Every status result says that contributions explain the model, not the root cause; the prompt and the evaluation check that the agent never writes "T50 caused the fault".

### The manual and how it is searched

The manual is the turbine-engine part (pages 10-44 to 10-65) of Chapter 10 of the FAA *Aviation Maintenance Technician Handbook – Powerplant* (FAA-H-8083-32B), a U.S. Government work: compressor, combustion and turbine inspection, engine instruments (EGT) and a troubleshooting table. Each sensor carries a hint linking it to the manual's vocabulary (T50 → exhaust gas temperature, Ps30 → compressor section).

[20 questions](eval/manual_questions.jsonl) were written from the manual pages: 14 reuse its terms, 6 describe the same problems in other words (*"the engine is running hotter than normal at the back end"*).

| Right page in the top 3 (hit@3) | Keyword questions (14) | Paraphrased (6) | All (20) |
|---|---|---|---|
| TF-IDF keyword search | 1.00 | 0.50 | 0.85 |
| Dense embeddings (bge-small) | 1.00 | 0.83 | 0.95 |
| **Hybrid (reciprocal rank fusion)** | **1.00** | **1.00** | **1.00** |

Keyword search alone missed half of the paraphrased questions; hybrid search keeps its precision on exact terms and finds all of them. Six paraphrased questions is a small set, so treat the 1.00 as "no misses found", not a guarantee. Full results: [results/manual_retrieval.json](results/manual_retrieval.json).

### Evaluation

- **Offline (CI):** 29 tests, including the whole graph driven by a scripted fake LLM: an approved ticket is written, a rejected one is not, a made-up page is refused, nothing is written while a ticket waits.
- **Live (`python -m eval.eval_agent`, needs an API key):** the 3 engines most at risk and the 3 healthiest, plus one rejected ticket, run against the real LLM (NVIDIA NIM, `nemotron-3.5-lightning-30b-a3b`). Each answer is checked by code, not by another LLM.

| Check (7 scenarios) | Round 1 | Round 2 |
|---|---|---|
| Engine status fetched before anything else | 7/7 | 7/7 |
| Ticket proposed exactly when priority is high or critical | 7/7 | 7/7 |
| Predicted RUL in the answer matches the tool | 7/7 | 6/7 |
| Every cited manual page was retrieved in that run | 7/7 | 7/7 |
| No causal claim about a sensor ("T50 caused…") | 7/7 | 7/7 |
| No claim of a ticket that was not written | 7/7 | 7/7 |
| Healthy engine: says no maintenance is needed now | 5/7 | **7/7** |

What the rounds taught:

- **The first failures were in my checks, not the agent.** The citation check counted the manual's coverage ("pages 10-44 to 10-65") as two citations, and the ticket check read "No maintenance ticket has been created" as a claim that one was. Both were fixed and the saved round-1 answers re-scored with `--rescore` ([results/agent_eval_round1.json](results/agent_eval_round1.json)).
- **A new check found a real problem.** For engines with 124 cycles left, the agent still prescribed inspections, e.g. checking the fuel control because NRf had drifted 1.8 standard deviations, which is normal variation. The fix was in code, not only in the prompt: `get_engine_status` now returns a `recommended_action` set by the maintenance policy from the priority, and the prompt tells the agent to follow it. Healthy-engine answers went from 11-31 s with manual searches to about 5 s and one sentence.
- **Remaining miss:** one healthy-engine answer (engine 33) gave the recommendation but left out the predicted RUL. The prompt was not tuned further on these 7 scenarios to avoid fitting the evaluation; a larger scenario set would come first. LLM output varies from run to run, so this is one run, not a rate. Full answers: [results/agent_eval.json](results/agent_eval.json).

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

With Docker (the agent needs `NVIDIA_API_KEY` in `.env`, copy `.env.example`; everything else works without it):

```bash
docker compose up --build       # http://localhost:8501
```

Locally:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
./scripts/download_data.sh      # NASA C-MAPSS, about 12 MB, checksum verified
python -m pdm.explore           # sensor table and figures
python -m pdm.train             # baselines vs LightGBM, leakage check (about 1 min)
python -m pdm.model             # train and save the final model to models/
python -m pdm.explain           # SHAP sensor importance figure
python -m eval.eval_retrieval   # manual search: TF-IDF vs dense vs hybrid
streamlit run app/streamlit_app.py
python -m pdm.agent.cli         # chat with the agent in the terminal (needs NVIDIA_API_KEY)
python -m eval.eval_agent       # live agent evaluation (needs NVIDIA_API_KEY)
pytest -q                       # synthetic data and a fake LLM: no download, no API key
```

The LLM is any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_MODEL`); the default is NVIDIA NIM.

On macOS, LightGBM needs OpenMP: `brew install libomp`.

## Sources

- Data: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008. Data: [NASA Open Data Portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The data is not stored in this repository.
- Manual: Federal Aviation Administration, *Aviation Maintenance Technician Handbook – Powerplant*, FAA-H-8083-32B (2023), Chapter 10. [FAA page](https://www.faa.gov/regulationspolicies/handbooksmanuals/aviation/faa-h-8083-32b-aviation-maintenance-technician). Extracted text in `data/manual/`, rebuilt by `scripts/download_manual.sh`.
- Published results: O. Serradilla, E. Zugasti, U. Zurutuza, "Deep learning models for predictive maintenance: a survey, comparison, challenges and prospect", [arXiv:2010.03207](https://arxiv.org/abs/2010.03207), Table 7.
