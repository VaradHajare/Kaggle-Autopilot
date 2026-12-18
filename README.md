# Kaggle Autopilot

[![CI](https://github.com/VaradHajare/Kaggle-Autopilot/actions/workflows/ci.yml/badge.svg)](https://github.com/VaradHajare/Kaggle-Autopilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E8B57)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?logoColor=black)
![Optuna](https://img.shields.io/badge/Optuna-2E5FA3?logo=optuna&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white)
![Typer](https://img.shields.io/badge/Typer-009688?logo=typer&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?logo=googlegemini&logoColor=white)
![Anthropic](https://img.shields.io/badge/Anthropic-D97757?logo=anthropic&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)

An autonomous, LLM-driven agent that takes a Kaggle competition URL and runs the
full modeling loop end to end: **download → EDA → feature engineering → model
selection → Optuna-tuned cross-validation → ensembling → submission → leaderboard
tracking → conditional iteration.**

The design splits responsibilities deliberately. LLM decisions are made only at
the genuinely ambiguous steps (EDA interpretation, feature strategy, model
ranking, ensemble choice), while the deterministic mechanics (cross-validation,
encoding, validation, post-processing) are plain, tested code. The LLM provider is
pluggable (`LLM_PROVIDER`): Google Gemini by default, Anthropic Claude optional.

> **Philosophy:** Squeeze the most leaderboard score out of a fixed compute and
> submission budget. Reach for proven methods before clever ones. And guard the
> validation signal above all else: an inflated CV score from a leaky pipeline is
> worth less than an honest, lower one.

---

## Table of Contents

- [Why this exists](#why-this-exists)
- [Results](#results)
- [Quick start](#quick-start)
- [Usage](#usage)
- [System Architecture](#system-architecture)
- [The Nine-Phase Pipeline](#the-nine-phase-pipeline)
- [RunState: the single source of truth](#runstate-the-single-source-of-truth)
- [Leakage prevention: in-fold encoding](#leakage-prevention-in-fold-encoding)
- [Stacking: the corrected two-level CV scheme](#stacking-the-corrected-two-level-cv-scheme)
- [The iteration loop (Phase 9)](#the-iteration-loop-phase-9)
- [LLM integration](#llm-integration)
- [Module map](#module-map)
- [Configuration reference](#configuration-reference)
- [Run directory layout](#run-directory-layout)
- [Error handling model](#error-handling-model)
- [Known limitations and roadmap](#known-limitations-and-roadmap)
- [Research references](#research-references)
- [Development](#development)
- [License](#license)

---

## Why this exists

Competitive tabular ML is mostly a fixed recipe (clean validation, strong
gradient-boosted trees, careful feature engineering, and a blend) punctuated by
a handful of *judgement calls* that depend on the specific dataset. This project
automates the recipe and delegates only the judgement calls to an LLM, keeping
every numerically-sensitive step (the parts where a subtle bug silently inflates
your CV score) as auditable, deterministic Python.

---

## Results

The agent is only useful if it beats what a person would do in the same amount of
time. This section reports how it performs on finished competitions, against
simple baselines, under a fixed compute budget.

**Method.** Each competition is run end to end with `--submit`, using the default
config (`cv_folds: 5`, `max_iterations: 3`, `optuna_n_trials: 50`). Scores are the
public and private leaderboard scores from Kaggle's late-submission feature, and
"percentile" is the position among final private leaderboard entries. The table
is still empty: it needs real end-to-end runs against Kaggle, which take
credentials and compute time. Each row is two commands on the same competition:

```bash
python -m agent run <url> --submit --no-llm   # "heuristics only" column
python -m agent run <url> --submit            # "LLM decisions" column
```

The "Baseline LightGBM" column is recorded automatically: every run scores
default-parameter LightGBM on its CV folds before tuning (`baseline_default_lgbm`
in `run_log.md`, `baseline_score` in `state.json`).

| Competition | Task | Metric | Baseline LightGBM (defaults) | AutoGluon (best quality, same time) | Autopilot (heuristics only, no LLM) | Autopilot (LLM decisions) | Private LB percentile |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

The two Autopilot columns are an ablation. "Heuristics only" runs the same
pipeline with every LLM call replaced by its deterministic default, so the
difference between the two columns is the measured contribution of the LLM
decisions on that dataset.

Every run also reports CV score, public LB score, and their gap, so you can see
how honest the validation signal was, not just how high the final score is.

---

## Quick start

```bash
uv sync
cp .env.example .env
```

Required credentials in `.env`:

- An LLM key: `GEMINI_API_KEY` by default (free key at
  [aistudio.google.com/apikey](https://aistudio.google.com/apikey)), **or** set
  `LLM_PROVIDER=anthropic` and provide `ANTHROPIC_API_KEY`.
- `KAGGLE_USERNAME` and `KAGGLE_KEY`.

Never commit `.env`. You also need to accept the competition's rules on Kaggle
once, in the browser, before the agent can download its data.

---

## Usage

```bash
# Full pipeline (does not submit)
python -m agent run "https://www.kaggle.com/competitions/<slug>"

# Enable automatic submission to Kaggle
python -m agent run <url> --submit

# Resume from the last checkpoint/discard state
python -m agent resume <slug>
python -m agent run <url> --force-restart

# Limit number of iterations
python -m agent run <url> --submit --max-iterations 1 --log-level DEBUG

# Wall-clock budget for the whole run (all phases and iterations)
python -m agent run <url> --max-run-hours 6

# Heuristics only: every LLM decision replaced by its deterministic default.
# No LLM key needed; this is the ablation column in Results.
python -m agent run <url> --no-llm
```

**Docker.** The image pins the locked dependencies; credentials come from your
`.env` at run time and nothing secret is baked in:

```bash
docker build -t kaggle-autopilot .
docker run --rm --env-file .env -v "$PWD/runs:/app/runs" \
    kaggle-autopilot run "https://www.kaggle.com/competitions/<slug>"
```

By default the agent **does not submit**. Pass `--submit` (or set
`auto_submit: true` in `configs/agent.yaml`) to upload. The effective daily
submission cap is always `min(SUBMISSION_DAILY_LIMIT, the competition's own limit)`.

The bootstrap phase includes a high-stakes guard. Check each competition's rules
on automated participation before pointing the agent at a live, prize-bearing
competition. Finished competitions and Playground Series are the intended
targets.

---

## System Architecture

The system is a strict, one-directional dependency stack. The orchestrator owns
control flow and all side effects (file writes, logging, network); the `tools/`
modules are pure functions; `RunState` carries all cross-phase data. Tools never
import the orchestrator, a hard repository rule that keeps the layering acyclic.

![Architecture of the Kaggle Autopilot agent: the command line drives the orchestrator, which runs the eight tool modules, owns and saves RunState, passes a run-state snapshot to the LLM layer, and writes config and the run log. Tools import shared types from RunState.](architecture.png)

**Dependency direction (never violated):** `orchestrator → tools → memory`.
Shared types live in `memory.py`. There are no module-level mutable globals and
no singletons holding run data.

---

## The Nine-Phase Pipeline

Nine phases run in order. After **every** phase, `RunState` is serialized to
`runs/<slug>/state.json` and a structured entry is appended to `run_log.md`.
This is what makes the run resumable and auditable.

```mermaid
flowchart TD
    P0["Bootstrap<br/>(check credentials, accepted rules, and disk space)"]
    P1["Ingestion<br/>(download and unzip the competition data)"]
    P2["EDA<br/>(profile the data, find the target, detect time-series and leakage)"]
    P3["Feature engineering<br/>(plan features, build immediate ops, defer in-fold encodings)"]
    P4["Model selection<br/>(rank candidate models, always keep a GBM, gate neural nets)"]
    P5a["Importance probe<br/>(drop the weakest features)"]
    P5b["Training and CV<br/>(tune each model, fit deferred encodings in-fold)"]
    P6["Ensembling<br/>(blend the models: weighted, rank, stacking, or none)"]
    P7["Submission<br/>(map to the sample format, post-process, validate)"]
    P8["Leaderboard<br/>(submit the best file and read the score)"]
    P9{"Iteration<br/>(any trigger fired and budget left?)"}
    DONE(["Done<br/>(report the best submission)"])

    P0 --> P1 --> P2 --> P3 --> P4 --> P5a --> P5b --> P6 --> P7 --> P8 --> P9
    P9 -- "no" --> DONE
    P9 -- "yes, revisit an earlier phase" --> P3

    classDef boot fill:#fce4ec,stroke:#c2185b,color:#000;
    classDef llm fill:#ede7f6,stroke:#5e35b1,color:#000;
    classDef train fill:#e8f5e9,stroke:#2e7d32,color:#000;
    classDef sub fill:#fff3e0,stroke:#e65100,color:#000;
    class P0 boot;
    class P2,P3,P4,P6 llm;
    class P5a,P5b train;
    class P7,P8 sub;
```

> Phases shaded **purple** make an LLM call; **green** are the compute-heavy
> training phases; **orange** touch Kaggle's submission API.

| Phase | What it does | LLM? |
|------|--------------|:---:|
| Bootstrap | Validate URL, credentials, rules acceptance, disk space, high-stakes guard | no |
| Ingestion | Download, unzip, detect train/test/sample_submission | no |
| EDA | Typing, target/id column ID (incl. per-class probability layouts), time-series, leakage and duplicate-row detection, LLM analysis (incl. a suggested group column) | yes |
| Feature Engineering | 15-op registry; immediate ops now, deferred encodings stored for in-fold use; adversarial validation of train vs test | yes |
| Model Selection | LLM-ranked models, filtered plus GBM hard rule, neural gate | yes |
| Pruning | Importance probe, prune to `max_features` | no |
| Training | Default-LightGBM baseline, then Optuna search per model and target on grouped CV folds; deferred encodings fit **in-fold**; final refits averaged over seeds; optional holdout; optional parallel models | no |
| Ensembling | Hill-climbed weighted avg / rank avg (AUC only) / stacking; binary-label threshold tuning; per-fold and holdout scores | yes |
| Submission | Keep/discard gate on later iterations; map predictions to sample format (labels, top-k labels, per-class probabilities, multiple targets, inverse log for RMSLE); validate | no |
| Leaderboard | Submit best file (never re-submits an already-scored file), poll for public score | no |
| Iteration | Re-enter a specific earlier phase if a trigger fires (thresholds scaled by fold noise); stops at the run budget | no |

---

## RunState: the single source of truth

`RunState` (a Pydantic model in [agent/memory.py](agent/memory.py)) is the only
channel through which data crosses a phase boundary. Phase outputs are **never**
passed through side channels, module-level caches, or return values that skip
serialization. Each phase reads what it needs from `RunState`, does its work, and
writes its results back; the orchestrator then persists the whole object.

The object groups its fields by phase: competition metadata (written at
bootstrap), the ingested file paths, the EDA summary and analysis, the feature
plan (`feature_engineering_ops`, `deferred_fe_ops`, `active_features`), the model
results (`selected_models`, `cv_results`, `ensemble_strategy`), the generated
submissions and leaderboard history, and the loop bookkeeping (`iteration`,
`last_completed_phase`, `total_tokens_used`, `errors`).

On resume, `RunState.load()` checks `state_version` (currently `"1.1"`) **first**.
A mismatch raises `StateVersionMismatchError`: there is no silent migration, so
you must `--force-restart`. This guarantees you never resume into a schema the
code no longer understands.

---

## Leakage prevention: in-fold encoding

This is the single most important correctness property in the system. Target- and
group-based encodings (`target_encode`, `group_mean_encode`, `group_std_encode`)
must *never* be fit on the full training set, because every row would then carry
information from its own label, inflating CV and collapsing on the leaderboard.

These three operations are classified as **deferred ops**. In Phase 3 they are
validated and stored in `RunState.deferred_fe_ops` but *not executed*. They are
fit **inside the CV fold loop** in Phase 5b, on each fold's training rows only,
then applied to that fold's validation rows. Attempting to run a deferred op
through the immediate executor raises `DeferredOpError`.

```mermaid
flowchart TD
    START["Start the cross-validation loop"] --> SPLIT{"Take the next fold<br/>(training rows / held-out rows)"}

    SPLIT --> FIT["Learn the encoding<br/>(from this fold's training rows only)"]
    FIT --> APPLY_TR["Apply it to the training rows"]
    FIT --> APPLY_VA["Apply it to the held-out rows<br/>(fallback for unseen values)"]
    APPLY_TR --> TRAINM["Train the model on the encoded training rows"]
    APPLY_VA --> PREDICT["Predict the held-out rows<br/>(write into the OOF vector)"]
    TRAINM --> PREDICT
    PREDICT --> NEXT{"Any folds left?"}
    NEXT -- yes --> SPLIT
    NEXT -- no --> OOF["Out-of-fold predictions<br/>(leakage-free with respect to encodings)"]

    style FIT fill:#ffebee,stroke:#c62828,color:#000
    style OOF fill:#e8f5e9,stroke:#2e7d32,color:#000
```

**Contrast with immediate ops** (`log_transform`, `interaction_multiply`,
`datetime_parts`, `tfidf_svd`, and so on): these are deterministic or fit only on
feature statistics, so they run once in Phase 3, fit on train and applied to test,
with no fold dependence. The full 15-operation registry lives in
[agent/tools/feature_engineering.py](agent/tools/feature_engineering.py).

> Tests assert this directly: `target_encode` / `group_mean_encode` /
> `group_std_encode` **must** raise `DeferredOpError` if invoked outside the CV
> fold context. See [tests/test_feature_engineering.py](tests/test_feature_engineering.py).

In-fold encoding removes the largest source of leakage, but it is not the only
one. See [Known limitations and roadmap](#known-limitations-and-roadmap) for the
remaining ways the reported CV score can be optimistic.

---

## Stacking: the corrected two-level CV scheme

Naive stacking leaks in a subtle way: if the meta-learner's test features come
from models retrained on the *full* training set, while its train features come
from out-of-fold predictions, the two feature distributions are inconsistent and
the meta-model is mis-calibrated. This implementation uses the corrected scheme,
enforced in [agent/tools/ensembler.py](agent/tools/ensembler.py):

- Meta-learner **train** features are the OOF prediction matrix from the per-fold
  models, so no row ever sees a prediction from a model that trained on it.
- Meta-learner **test** features are each base model's *fold-averaged* test
  predictions (`<model>_foldtest.npy`), keeping train/test feature distributions
  consistent.
- The blended OOF score itself is computed via `cross_val_predict` on the OOF
  stack, so the reported blend score does not reuse rows the meta-learner was
  fit on.
- The full-train models are never used for stacking inference.

The other blending strategies are simpler and serve as robust fallbacks when
stacking inputs are unusable or there are too few models:

- `weighted_average`: weights come from greedy forward ensemble selection with
  replacement (Caruana et al., 2004), scored with the competition metric on the
  OOF predictions. It starts from the best single model and keeps adding
  whichever model (repeats allowed) most improves the blend. Unlike a softmax
  over raw CV scores, this does not depend on the metric's scale (RMSE in the
  tens of thousands behaves like AUC near 0.8), a useless model gets zero
  weight, and a weaker but *diverse* model still earns some.
- `rank_average`: the mean of percentile ranks. Ranks are not probabilities, so
  this is only allowed when the metric scores ordering (AUC). For any other
  metric it falls back to `weighted_average`.
- `none`: picks the single best model.

For binary **accuracy / F1** metrics, Phase 6 also tunes the probability
cut-off on the blended OOF predictions (grid 0.05 to 0.95; ties keep 0.5) and
Phase 7 applies it when converting probabilities to labels. The run log records
the tuned threshold and the blend score at 0.5 next to it.

---

## The iteration loop (Phase 9)

After a full pass, Phase 9 inspects the run and decides whether to re-enter an
earlier phase. Each trigger maps to a re-entry point, and the **lowest-numbered**
phase wins so the most upstream fix is applied first. The loop stops when no
trigger fires or the iteration budget (`max_iterations`) is exhausted.

The triggers:

- The leaderboard disagreed with CV by more than `gap_std_mult` (2) fold standard
  deviations: retune the models (Phase 5b).
- The blend beat the best single model by less than `ensemble_gain_std_mult`
  (0.25) fold standard deviations: rebuild the ensemble (Phase 6).
- The LLM suggested feature follow-ups: add new features (Phase 3).

The yardstick is the spread of the blend's score across CV folds, so "a big gap"
means the same thing for AUC near 0.8 and RMSE near 30,000. When per-fold scores
are unavailable, the old absolute thresholds (0.01 and 0.002) apply.

**Keep/discard gate.** Re-running a phase does not guarantee a better result. From
the second iteration on, Phase 7 compares the new blend with the best submission
so far on the *same* CV folds: the mean per-fold gain must be positive and larger
than `gate_min_t` (1.0) standard errors of the paired differences. Otherwise the
iteration is recorded as discarded (`state.discarded_iterations`), no new file
is written, and the best submission stands. Phase 8 never re-uploads it.

**Budget.** `max_run_hours` (or `--max-run-hours`) caps the whole run. Training
stops starting new models when it runs out (the first model always trains, so a
submission is still produced), and no new iteration starts after it.

---

## LLM integration

The LLM is invoked at exactly four decision points (EDA analysis, FE strategy,
model ranking, ensemble method). Every call goes through one shared path in
[agent/llm.py](agent/llm.py) that makes LLM output safe to consume. The
orchestrator asks for a decision with a run-state snapshot, a default, and a
Pydantic schema (`LLMEDAAnalysis`, `FEPlan`, `ModelPlan`, `EnsembleChoice`). The
client requests **native structured output** for that schema (Gemini
`response_json_schema`, Anthropic forced tool use) and validates the reply
against it; if the reply will not parse or validate, it retries once more
strictly; if that still fails, it returns the caller-supplied default. If a
provider rejects the schema itself, the call falls back to prompt-level JSON with
the same local validation.

Design choices that follow from "minimize LLM calls" and "fail loudly, recover
gracefully":

- **RunState is passed as compact JSON in the system prompt** so the model
  reasons with current run context, but only a small, hand-picked subset
  (`_state_context`) to keep prompts cheap.
- **JSON-only output is enforced**, parse failure retries once, then falls back
  to a caller-supplied deterministic default. A bad LLM response can never crash a
  phase; it degrades to a sensible heuristic. Because every decision point has a
  deterministic default, the whole pipeline can also run with the LLM disabled,
  which is what the "heuristics only" column in [Results](#results) measures.
- **Token usage is accumulated** and written into `RunState.total_tokens_used`
  and the run log.
- **Provider is pluggable** via `build_llm(settings)`: `GeminiLLM` (default) and
  `LLMClient` (Anthropic, `claude-sonnet-4-6`). Both share `call_json`; only the
  raw transport differs, and the SDK client is injectable so tests need no key.
  `HeuristicLLM` (`--no-llm`) returns every caller default without a model.

Dataset-derived text (column names, competition descriptions) reaches the prompt,
so treat it as untrusted input.

---

## Module map

| Module | Role |
|---|---|
| [agent/orchestrator.py](agent/orchestrator.py) | Top-level phase sequencer; drives the 9-phase loop, owns `RunState` and side effects |
| [agent/memory.py](agent/memory.py) | `RunState` Pydantic model + serialization to `state.json` |
| [agent/llm.py](agent/llm.py) | `BaseLLM.call_json` (structured output + validation), `GeminiLLM`, `LLMClient` (Anthropic), `HeuristicLLM`, response schemas, `build_llm` factory |
| [agent/metrics.py](agent/metrics.py) | Metric resolution from Kaggle's metric name, scoring (incl. RMSLE, MAP@k, QWK, MCC), threshold tuning |
| [agent/config.py](agent/config.py) | Typed `Settings` (env) + `AgentConfig` (yaml) + model search spaces |
| [agent/run_log.py](agent/run_log.py) | Structured `run_log.md` writer (one entry per phase) |
| [agent/tools/kaggle_api.py](agent/tools/kaggle_api.py) | Download, submit, leaderboard poll, metadata fetch |
| [agent/tools/ingest.py](agent/tools/ingest.py) | Unzip, detect canonical train/test/sample files |
| [agent/tools/eda.py](agent/tools/eda.py) | Profiling, leakage, time-series and duplicate-row detection, target/submission column layout |
| [agent/tools/adversarial.py](agent/tools/adversarial.py) | Adversarial validation (train-vs-test AUC, drifting features) |
| [agent/tools/feature_engineering.py](agent/tools/feature_engineering.py) | 15-operation FE registry; immediate + deferred in-fold ops |
| [agent/tools/model_selector.py](agent/tools/model_selector.py) | Task inference, catalog filtering, GBM hard rule, neural gate |
| [agent/tools/trainer.py](agent/tools/trainer.py) | Optuna-driven CV loop; grouped CV, holdout split, multi-seed refits, baseline; k-fold + full-train model output |
| [agent/tools/ensembler.py](agent/tools/ensembler.py) | Weighted avg, rank avg, stacking (corrected CV scheme) |
| [agent/tools/submitter.py](agent/tools/submitter.py) | Format validation, post-processing, submission record |
| [configs/agent.yaml](configs/agent.yaml) | Behaviour flags (auto_submit, max_iterations, Optuna timeouts) |
| [configs/models.yaml](configs/models.yaml) | Hyperparameter search spaces per model |

---

## Configuration reference

All tunables live in `configs/agent.yaml`, `configs/models.yaml`, or a documented
env var. There is no hidden configuration and no magic numbers buried in code.
Config is loaded into typed objects once at bootstrap and passed down; it is never
re-read mid-run.

**Environment** (`.env`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` \| `anthropic` |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | required | LLM key (for the active provider) |
| `KAGGLE_USERNAME` + `KAGGLE_KEY` | required | Kaggle API credentials |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model id |
| `AGENT_MODEL` | `claude-sonnet-4-6` | Anthropic model id |
| `AGENT_MAX_TOKENS` | `8192` | Max output tokens per LLM call |
| `OPTUNA_N_TRIALS` | `50` | Overrides `agent.yaml` when set |
| `SUBMISSION_DAILY_LIMIT` | `5` | Personal cap; Kaggle's API limit is always authoritative |
| `LOG_LEVEL` | `INFO` | Log verbosity |

**Behaviour** ([configs/agent.yaml](configs/agent.yaml)): `auto_submit` (false),
`max_iterations` (3), `max_training_hours` (4), `allow_neural` (false), `cv_folds`
(5), `cv_seed` (42), `optuna_n_trials` (50), `optuna_timeout` (3600s per model),
`max_features` (2000), `min_models_for_ensemble` (2), `ensemble_fallback`
(`weighted_average`), `lb_poll_timeout_minutes` (10).

**Validation and iteration** ([configs/agent.yaml](configs/agent.yaml)):
`max_run_hours` (none), `group_column` (none), `group_duplicates` (true),
`holdout_fraction` (0.0), `n_seeds` (3), `parallel_models` (1), `run_baseline`
(true), `adversarial_validation` (true), `drift_auc_warn` (0.7),
`iteration_gate` (true), `gate_min_t` (1.0), `gap_std_mult` (2.0),
`ensemble_gain_std_mult` (0.25).

Everything is **deterministic by default**: all randomness uses `cv_seed`.

---

## Run directory layout

Everything an execution produces lives under `runs/<slug>/`. The agent never
writes outside this directory at runtime.

```
runs/<slug>/
├── state.json              # serialized RunState (written after every phase)
├── run_log.md              # human-readable structured log, one entry per phase
├── eda_analysis.json       # LLM EDA output
├── eda_report.html         # optional profiling report (save_plots)
├── leaderboard.json        # leaderboard history
├── raw/                    # downloaded + unzipped competition data
├── processed/              # train_fe_base.parquet, test_fe_base.parquet
├── models/                 # <model>_oof.npy, _test.npy, _foldtest.npy,
│                           # _holdout.npy, _foldholdout.npy (holdout_fraction > 0),
│                           # _fold<k>.joblib, _fulltrain.joblib (_s<seed> for extra
│                           # seeds), ensemble_test.npy; one subfolder per target
│                           # in multi-target competitions
└── submissions/            # generated submission CSVs (timestamped, CV-scored)
```

---

## Error handling model

The principle is **fail loud at boundaries, recover gracefully within**:

- **Recoverable** (one model or feature op fails): skip it, log it to
  `RunState.errors`, and keep going.
- **Fatal** (missing auth, unaccepted rules, full disk, target not found): raise
  `AgentFatalError`, print a remediation, and exit 1.
- **Network calls**: retry three times with exponential backoff (2s, 4s, 8s)
  before escalating to fatal.

A partial run that completes with logged errors is strictly better than a silent
crash or a silently-wrong result.

---

## Known limitations and roadmap

The philosophy is to guard the validation signal, so this section is explicit
about where the reported CV score can still be optimistic, and about what the
system does not do yet.

### Validation caveats

- **Tuning and scoring share folds.** Optuna optimizes the same CV folds that
  produce the reported CV score, which biases that score upward. Set
  `holdout_fraction` (for example 0.15) to hold rows out of tuning, CV and
  blending entirely; their score (`holdout` in the run log) is unbiased. It is
  off by default because those rows then never train the final models.
- **Feature pruning sees the whole training set.** The importance probe (Phase 5a)
  uses the target on all training rows before the CV loop starts. The effect is
  usually small, but it is selection leakage.
- **Blend selection reuses OOF predictions.** Hill-climbed weights, the
  stacking meta-learner, and the binary decision threshold are chosen on the
  same OOF predictions the blend is scored on.
- **The iteration loop uses public leaderboard feedback.** The "LB disagrees with
  CV" trigger feeds public LB information back into modeling, which invites
  public-LB overfitting. The small `max_iterations` default limits this but does
  not remove it.
- **Grouped and duplicated rows.** Exact duplicate feature rows are kept in one
  fold automatically, and `group_column` (or an LLM-suggested entity column with
  enough distinct values) groups folds by entity. *Near*-duplicates (rows that
  differ only slightly) are not detected.
- **Distribution shift is reported, not corrected.** Adversarial validation flags
  drifting features in the run log; the agent does not drop or reweight them.

### Roadmap

- [ ] Benchmark table in [Results](#results), including the LLM-vs-heuristics
  ablation (the tooling is in place: `--no-llm` and the automatic baseline; it
  needs real Kaggle runs)
- [x] Keep/discard gate for iterations: accept a change only if CV improves by
  more than fold-to-fold noise (paired comparison across folds)
- [x] Express iteration thresholds relative to fold standard deviation
- [x] Final holdout check for an unbiased score (`holdout_fraction`)
- [ ] Nested or repeated CV for the reported score
- [x] Fast baseline up front (default LightGBM), so every later result is
  measured against a floor
- [x] Adversarial validation to detect train/test distribution shift
- [x] Grouped CV (`GroupKFold` / `StratifiedGroupKFold`) and duplicate-row
  detection in EDA
- [x] Tune decision thresholds for binary label metrics (accuracy, F1, MCC, ...)
- [x] Metric-driven blend weights (Caruana ensemble selection) instead of a
  scale-dependent softmax over CV scores
- [x] Optimize the competition's actual metric: RMSLE/MSLE (log-target
  training), MAPE, MSE, MAP@k (top-k submissions), QWK, MCC, balanced accuracy,
  normalized Gini
- [x] Multi-target competitions and per-class probability submissions
- [x] Multi-seed averaging for the final models
- [x] Native structured output (JSON schema or tool calling) with Pydantic
  validation of LLM decisions
- [x] Parallel model training and a wall-clock budget that spans all phases
- [x] CI workflow that runs the test suite and coverage gate
  ([.github/workflows/ci.yml](.github/workflows/ci.yml))
- [x] Docker image ([Dockerfile](Dockerfile)), built and smoke-tested in CI

Scope is currently tabular competitions (classification and regression). Image,
text-only, and sequence competitions are out of scope.

---

## Research references

<details>
<summary>Papers and sources behind each technique (click to expand)</summary>

The pipeline is an engineering synthesis of well-established, peer-reviewed
methods rather than novel research. Each major design decision traces back to a
specific paper or canonical source; the table below maps the technique used in
this repo to the work it is based on.

| Technique in this repo | Where | Reference |
|---|---|---|
| **Gradient-boosted trees as the default tabular learner** | `model_selector` GBM hard rule, `trainer` | Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754) |
| **Leaf-wise histogram boosting (LightGBM)** | primary GBM in `trainer` | Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017. [paper](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) |
| **Ordered boosting & categorical handling (CatBoost)** | optional GBM in `trainer` | Prokhorenko et al., *CatBoost: unbiased boosting with categorical features*, NeurIPS 2018. [arXiv:1706.09516](https://arxiv.org/abs/1706.09516) |
| **Stacked generalization (meta-learning on OOF preds)** | `ensembler.stacking` | Wolpert, *Stacked Generalization*, Neural Networks, 1992. [doi:10.1016/S0893-6080(05)80023-1](https://doi.org/10.1016/S0893-6080(05)80023-1) |
| **Out-of-fold stacking with leakage-safe meta features** | corrected two-level CV scheme | Töscher, Jahrer & Bell, *The BigChaos Solution to the Netflix Grand Prize*, 2009. [pdf](https://www.netflixprize.com/assets/GrandPrize2009_BPC_BigChaos.pdf) |
| **Bagging / Random Forests as a diversity model** | `RandomForest*` in catalog | Breiman, *Random Forests*, Machine Learning, 2001. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324) |
| **Target / mean encoding of high-cardinality categoricals** | `target_encode` (in-fold, smoothed) | Micci-Barreca, *A Preprocessing Scheme for High-Cardinality Categorical Attributes*, SIGKDD Explorations, 2001. [doi:10.1145/507533.507538](https://doi.org/10.1145/507533.507538) |
| **In-fold encoding to avoid target leakage** | deferred ops in `feature_engineering` + `trainer` | Kaufman, Rosset & Perlich, *Leakage in Data Mining*, KDD 2011 / TKDD 2012. [doi:10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579) |
| **Bayesian/TPE hyperparameter optimization** | Optuna search in `trainer` | Bergstra et al., *Algorithms for Hyper-Parameter Optimization*, NeurIPS 2011. [paper](https://papers.nips.cc/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html) |
| **Optuna framework & pruning** | study-level `optimize` + early-stop callback | Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902) |
| **K-fold / stratified cross-validation as the validation signal** | `make_cv` | Kohavi, *A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection*, IJCAI 1995. [pdf](https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf) |
| **Forward-chaining CV for temporal data** | `TimeSeriesSplit` when `is_time_series` | Bergmeir & Benítez, *On the use of cross-validation for time series predictor evaluation*, Information Sciences, 2012. [doi:10.1016/j.ins.2011.12.028](https://doi.org/10.1016/j.ins.2011.12.028) |
| **Permutation feature importance for pruning** | `probe_feature_importance` fallback | Breiman (2001, above); Altmann et al., *Permutation importance: a corrected feature importance measure*, Bioinformatics 2010. [doi:10.1093/bioinformatics/btq134](https://doi.org/10.1093/bioinformatics/btq134) |
| **TF-IDF + truncated SVD (LSA) for text features** | `tfidf_svd` immediate op | Deerwester et al., *Indexing by Latent Semantic Analysis*, JASIS 1990. DOI: `10.1002/(SICI)1097-4571(199009)41:6<391::AID-ASI1>3.0.CO;2-9` |
| **Ensemble selection (hill climbing) and rank averaging** | `ensembler.hill_climb_weights`, `ensembler.rank_average` | Caruana et al., *Ensemble Selection from Libraries of Models*, ICML 2004. [doi:10.1145/1015330.1015432](https://doi.org/10.1145/1015330.1015432) |
| **LLM-as-orchestrator / tool-using agent loop** | `orchestrator` + `llm.call_json` | Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) |
| **Autonomous ML pipeline construction (AutoML lineage)** | overall agent design | Feurer et al., *Efficient and Robust Automated Machine Learning (auto-sklearn)*, NeurIPS 2015. [paper](https://papers.nips.cc/paper/2015/hash/11d0e6287202fced83f79975ec59a3a6-Abstract.html) |

> These are *reference implementations of established ideas*, adapted to a single
> auditable agent. The contribution here is the integration (leakage-safe wiring,
> resumable state, and LLM-gated judgement calls), not the underlying algorithms.

</details>

---

## Development

```bash
pytest tests/ --cov=agent --cov-report=term-missing   # 80% coverage gate
pytest tests/test_trainer.py -v                        # one module
pytest tests/test_eda.py::test_timeseries_detection -v # one test
```

Tests run entirely against mocked Kaggle/LLM APIs and bundled scikit-learn
datasets, with no credentials or network needed. CI
([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the suite on Python
3.11 and 3.13 with `uv sync --locked`, so a `uv.lock` that has drifted from
`pyproject.toml` fails the build. After changing dependencies, run `uv lock` and
commit the result. The testing rule is contractual: no phase logic, tool module, or
`RunState` schema change merges without a corresponding test, and leakage is
tested directly (deferred ops must raise `DeferredOpError` outside the fold
context). Any change to phase ordering updates
[tests/test_orchestrator.py](tests/test_orchestrator.py) in the same change.

---

## License

See [LICENSE](LICENSE).
