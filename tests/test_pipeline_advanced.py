"""End-to-end pipeline behaviour for competition metrics, multi-target and
class-probability layouts, holdout, grouped CV, adversarial validation,
parallel training, the iteration gate, noise-relative thresholds, the run
budget, and heuristics-only mode. All APIs are mocked; no network."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from agent import cli
from agent.config import Settings
from agent.llm import HeuristicLLM, LLMClient
from agent.memory import CVResult, EnsembleStrategy, LeaderboardEntry, ModelCandidate
from agent.orchestrator import Orchestrator
from agent.tools.kaggle_api import KaggleClient
from tests.conftest import FakeAnthropic, FakeKaggleApi

PRE_TRAIN = ("ingest", "eda", "feature_engineering", "model_selection", "feature_pruning")
POST_TRAIN = ("train", "ensemble", "generate_submission")


def _orch(tmp_path, settings, config, *, metric="AUC", llm_text="{}", llm=None, **cfg):
    config.save_plots = False
    config.optuna_n_trials = 1
    config.cv_folds = 3
    config.n_seeds = 1
    for k, v in cfg.items():
        setattr(config, k, v)
    kaggle = KaggleClient(api=FakeKaggleApi(eval_metric=metric))
    return Orchestrator(settings=settings, config=config, kaggle=kaggle,
                        llm=llm or LLMClient(api_key="t", client=FakeAnthropic(llm_text)),
                        runs_root=tmp_path / "runs")


def _write(state, train, test, sample):
    raw = state.run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    train.to_csv(raw / "train.csv", index=False)
    test.to_csv(raw / "test.csv", index=False)
    sample.to_csv(raw / "sample_submission.csv", index=False)


def _features(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"id": range(n), "f1": rng.normal(size=n), "f2": rng.normal(size=n)})


def _run(o, state, models=None, steps=PRE_TRAIN + POST_TRAIN):
    for name in steps:
        if name == "train" and models:
            state.selected_models = [ModelCandidate(model=m, priority=i + 1)
                                     for i, m in enumerate(models)]
        getattr(o, name)(state)
    return state


def _submission(state):
    return pd.read_csv(state.best_submission.path)


# ----------------------------------------------------------------- metrics
def test_rmsle_trains_in_log_space_and_submits_original_scale(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, metric="RMSLE")
    state = o.bootstrap("demo-comp")
    df = _features(150)
    df["price"] = np.exp(2 + df["f1"] + 0.1 * df["f2"]) * 10  # skewed, positive
    _write(state, df, df.drop(columns=["price"]).head(20), df[["id", "price"]].head(20))
    _run(o, state, models=["LGBMRegressor", "Ridge"])

    assert o._metric(state).name == "rmsle"
    sub = _submission(state)
    assert (sub["price"] >= 0).all()
    # Predictions are back on the price scale, not log1p(price) (~4-6).
    assert sub["price"].median() > 20
    assert state.ensemble_strategy.blended_oof_score < 1.0  # an RMSLE, not an RMSE


def test_map_at_3_writes_top3_label_strings(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, metric="MAP@3")
    state = o.bootstrap("demo-comp")
    df = _features(200)
    df["cls"] = np.select([df["f1"] < -0.5, df["f1"] < 0.3, df["f2"] < 0], ["a", "b", "c"], "d")
    _write(state, df, df.drop(columns=["cls"]).head(15), df[["id", "cls"]].head(15))
    _run(o, state, models=["LGBMClassifier"])

    sub = _submission(state)
    for row in sub["cls"]:
        labels = row.split()
        assert len(labels) == 3 and set(labels) <= {"a", "b", "c", "d"}
        assert len(set(labels)) == 3
    assert 0 < state.ensemble_strategy.blended_oof_score <= 1


def test_qwk_submits_ordinal_labels(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, metric="Quadratic Weighted Kappa")
    state = o.bootstrap("demo-comp")
    df = _features(200)
    df["rating"] = np.digitize(df["f1"], [-0.7, 0, 0.7]) + 1  # 1..4
    _write(state, df, df.drop(columns=["rating"]).head(12), df[["id", "rating"]].head(12))
    _run(o, state, models=["LGBMClassifier"])
    assert set(_submission(state)["rating"]) <= {1, 2, 3, 4}
    assert state.ensemble_strategy.blended_oof_score > 0.5


# ----------------------------------------------------------------- layouts
def test_multi_target_trains_each_target(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, metric="AUC")
    state = o.bootstrap("demo-comp")
    df = _features(150)
    df["a"] = (df["f1"] > 0).astype(int)
    df["b"] = (df["f2"] > 0).astype(int)
    _write(state, df, df.drop(columns=["a", "b"]).head(10), df[["id", "a", "b"]].head(10))
    _run(o, state, models=["LGBMClassifier", "LogisticRegression"])

    assert state.target_columns == ["a", "b"]
    assert {r.target for r in state.cv_results} == {"a", "b"}
    for t in ("a", "b"):
        assert (state.run_dir / "models" / t / "ensemble_test.npy").exists()
    assert set(state.ensemble_strategy.per_target_scores) == {"a", "b"}
    sub = _submission(state)
    assert list(sub.columns) == ["id", "a", "b"]
    assert sub[["a", "b"]].apply(lambda c: c.between(0, 1).all()).all()


def test_class_probability_columns_from_single_label(tmp_path, settings, config):
    """Otto layout: train has one `target` column, the submission wants one
    probability column per class."""
    o = _orch(tmp_path, settings, config, metric="Multi-class LogLoss")
    state = o.bootstrap("demo-comp")
    df = _features(180)
    df["target"] = np.select([df["f1"] < -0.4, df["f1"] < 0.4], ["Class_1", "Class_2"], "Class_3")
    test = df.drop(columns=["target"]).head(10)
    sample = pd.DataFrame({"id": test["id"], "Class_1": 0.33, "Class_2": 0.33, "Class_3": 0.34})
    _write(state, df, test, sample)
    _run(o, state, models=["LGBMClassifier"])

    assert state.target_columns == ["target"]
    assert state.submission_columns == ["Class_1", "Class_2", "Class_3"]
    sub = _submission(state)
    probs = sub[["Class_1", "Class_2", "Class_3"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    # Column order follows class names: low f1 rows should favour Class_1.
    low = test["f1"].to_numpy() < -0.8
    if low.any():
        assert (probs[low, 0] > probs[low, 2]).all()


# ----------------------------------------------------------------- validation
def test_holdout_score_and_baseline(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, holdout_fraction=0.25)
    state = o.bootstrap("demo-comp")
    df = _features(160)
    df["y"] = (df["f1"] + df["f2"] > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    _run(o, state, models=["LGBMClassifier", "LogisticRegression"])

    es = state.ensemble_strategy
    assert es.holdout_score is not None and 0.5 < es.holdout_score <= 1
    assert state.baseline_score is not None
    assert len(es.fold_scores) == 3
    log = (state.run_dir / "run_log.md").read_text(encoding="utf-8")
    assert "holdout_rows" in log and "baseline_default_lgbm" in log


def test_configured_group_column_groups_folds(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, group_column="customer")
    state = o.bootstrap("demo-comp")
    df = _features(150)
    df["customer"] = np.repeat(np.arange(30), 5)
    df["y"] = (df["f1"] > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    _run(o, state, models=["LGBMClassifier"])
    assert state.cv_grouping == "column:customer"


def test_duplicate_rows_are_grouped(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config)
    state = o.bootstrap("demo-comp")
    base = _features(60)
    df = pd.concat([base, base.assign(id=base["id"] + 60)], ignore_index=True)
    df["y"] = (df["f1"] > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    _run(o, state, models=["LGBMClassifier"])
    assert state.eda_summary.duplicate_feature_rows == 60
    assert state.cv_grouping == "duplicates"


def test_untrusted_llm_group_column_needs_enough_groups(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config,
              llm_text='{"confirmed_problem_type": "binary", "group_column": "flag"}')
    state = o.bootstrap("demo-comp")
    df = _features(120)
    df["flag"] = np.arange(120) % 4  # only 4 values: not an entity id
    df["y"] = (df["f1"] > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    _run(o, state, models=["LGBMClassifier"])
    assert state.eda_analysis.group_column == "flag"
    assert state.cv_grouping is None


def test_adversarial_validation_flags_shift(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config)
    state = o.bootstrap("demo-comp")
    df = _features(300)
    df["y"] = (df["f2"] > 0).astype(int)
    test = _features(300, seed=1)
    test["f1"] += 4.0
    _write(state, df, test, test[["id"]].assign(y=0))
    for name in ("ingest", "eda", "feature_engineering"):
        getattr(o, name)(state)
    assert state.adversarial_auc > 0.9
    assert state.drift_features[0] == "f1"
    assert "DISTRIBUTION SHIFT" in (state.run_dir / "run_log.md").read_text(encoding="utf-8")


def test_parallel_model_training(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, parallel_models=2)
    state = o.bootstrap("demo-comp")
    df = _features(120)
    df["y"] = (df["f1"] > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    _run(o, state, models=["LGBMClassifier", "LogisticRegression"])
    assert [r.status for r in state.cv_results] == ["COMPLETE", "COMPLETE"]


# ----------------------------------------------------------------- iteration gate
def _single_pass(tmp_path, settings, config, **cfg):
    o = _orch(tmp_path, settings, config, **cfg)
    state = o.bootstrap("demo-comp")
    df = _features(120)
    # Label noise keeps fold AUCs below 1, leaving room to "improve".
    noise = np.random.default_rng(5).normal(0, 1.0, len(df))
    df["y"] = (df["f1"] + noise > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    _run(o, state, models=["LGBMClassifier"])
    return o, state


def test_gate_discards_iteration_within_fold_noise(tmp_path, settings, config):
    o, state = _single_pass(tmp_path, settings, config)
    first = state.best_submission
    state.iteration = 1
    base = np.asarray(first.fold_scores)
    # Mean gain is positive but tiny next to the fold-to-fold spread.
    state.ensemble_strategy.fold_scores = list(base + np.array([0.02, -0.019, 0.0]))
    state.ensemble_strategy.blended_oof_score = first.cv_score + 0.0003
    o.generate_submission(state)
    assert state.discarded_iterations == [1]
    assert len(state.submission_paths) == 1
    assert "DISCARDED" in (state.run_dir / "run_log.md").read_text(encoding="utf-8")


def test_gate_keeps_consistent_improvement(tmp_path, settings, config):
    o, state = _single_pass(tmp_path, settings, config)
    first = state.best_submission
    state.iteration = 1
    base = np.asarray(first.fold_scores)
    assert (base < 0.98).all()
    state.ensemble_strategy.fold_scores = list(base + [0.01, 0.0101, 0.0102])
    state.ensemble_strategy.blended_oof_score = first.cv_score + 0.01
    o.generate_submission(state)
    assert state.discarded_iterations == []
    assert len(state.submission_paths) == 2


def test_gate_can_be_disabled(tmp_path, settings, config):
    o, state = _single_pass(tmp_path, settings, config, iteration_gate=False)
    state.iteration = 1
    o.generate_submission(state)
    assert len(state.submission_paths) == 2


# ----------------------------------------------------------------- Phase 9 thresholds
def _bare_state(tmp_path, o, metric="AUC"):
    from agent.memory import CompetitionMeta, RunState
    return RunState(slug="d", run_dir=tmp_path / "d", target_columns=["y"],
                    competition_meta=CompetitionMeta(slug="d", eval_metric=metric,
                                                     problem_type="binary"))


def test_noise_thresholds_scale_with_fold_std(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, max_iterations=3)
    state = _bare_state(tmp_path, o)
    assert o._noise_thresholds(state) == (0.01, 0.002)  # no fold scores yet
    state.ensemble_strategy = EnsembleStrategy(method="none", blended_oof_score=0.9,
                                               fold_scores=[0.899, 0.900, 0.901])
    gap, gain = o._noise_thresholds(state)
    assert gap == pytest.approx(2 * 0.001) and gain == pytest.approx(0.25 * 0.001)

    # A 0.005 CV-LB gap is noise under the old fixed 0.01 rule, but 5 fold
    # standard deviations here -> retune.
    state.cv_results = [CVResult(model="LGBMClassifier", oof_score=0.85)]
    state.leaderboard_entries = [LeaderboardEntry(
        timestamp=datetime.now(), submission_file="x", cv_score=0.9,
        public_lb_score=0.895, delta=-0.005)]
    assert o.plan_iteration(state) == "5b"


def test_noisy_folds_suppress_gap_trigger(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, max_iterations=3)
    state = _bare_state(tmp_path, o)
    state.ensemble_strategy = EnsembleStrategy(method="none", blended_oof_score=0.9,
                                               fold_scores=[0.86, 0.90, 0.94])
    state.cv_results = [CVResult(model="LGBMClassifier", oof_score=0.85)]
    state.leaderboard_entries = [LeaderboardEntry(
        timestamp=datetime.now(), submission_file="x", cv_score=0.9,
        public_lb_score=0.88, delta=-0.02)]
    assert o.plan_iteration(state) is None  # 0.02 is within 2 x std (0.04)


# ----------------------------------------------------------------- budget
def test_run_budget_stops_iterations_but_still_submits(tmp_path, settings, config):
    o = _orch(tmp_path, settings, config, max_iterations=3, max_run_hours=1e-9,
              llm_text='{"confirmed_problem_type": "binary", "fe_followups": ["more"]}')
    state = o.bootstrap("demo-comp")
    df = _features(90)
    df["y"] = (df["f1"] > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    state = o.run_pipeline("demo-comp", resume=True)
    assert state.iteration == 0
    assert state.best_submission is not None  # the first model always trains
    assert "RUN BUDGET" in (state.run_dir / "run_log.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------- heuristics only
def test_heuristic_mode_needs_no_llm_key(tmp_path, config):
    settings = Settings(llm_provider="gemini", gemini_api_key=None,
                        kaggle_username="u", kaggle_key="k")
    o = _orch(tmp_path, settings, config, llm=HeuristicLLM())
    state = o.bootstrap("demo-comp")
    df = _features(90)
    df["y"] = (df["f1"] > 0).astype(int)
    _write(state, df, df.drop(columns=["y"]).head(10), df[["id", "y"]].head(10))
    _run(o, state)
    assert state.best_submission is not None
    assert state.total_tokens_used == 0
    assert "heuristics only" in (state.run_dir / "run_log.md").read_text(encoding="utf-8")


def test_cli_no_llm_flag_builds_heuristic_orchestrator(monkeypatch):
    seen = {}

    class FakeOrch:
        def __init__(self, *, settings, config, llm=None):
            seen["llm"] = llm
            self.config = config

        def run_pipeline(self, *a, **k):
            from types import SimpleNamespace
            return SimpleNamespace(slug="demo-comp", last_completed_phase="8",
                                   iteration=0, best_submission=None)

    monkeypatch.setattr(cli, "Orchestrator", FakeOrch)
    result = CliRunner().invoke(cli.app, ["run", "demo-comp", "--no-llm",
                                          "--max-run-hours", "2"])
    assert result.exit_code == 0, result.output
    assert isinstance(seen["llm"], HeuristicLLM)
