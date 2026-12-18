"""Top-level agent loop — drives phase sequencing.

Dependency direction: orchestrator -> tools -> memory. The orchestrator owns
RunState, persists it after each phase, and decides recoverable vs fatal failures.

Phases 0-8 run in sequence; Phase 9 (`plan_iteration`) picks a re-entry point.
"""

from __future__ import annotations

import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from agent.config import AgentConfig, Settings, load_model_search_spaces
from agent.errors import AgentFatalError, BootstrapError
from agent.llm import BaseLLM, EnsembleChoice, FEPlan, ModelPlan, build_llm
from agent.memory import (
    AgentErrorRecord,
    CompetitionMeta,
    CVResult,
    EnsembleStrategy,
    FEOperation,
    LeaderboardEntry,
    LLMEDAAnalysis,
    ModelCandidate,
    RunState,
    SubmissionRecord,
)
from agent.run_log import RunLog
from agent.tools import adversarial as adv_tools
from agent.tools import eda as eda_tools
from agent.tools import ensembler as ens_tools
from agent.tools import feature_engineering as fe_tools
from agent.tools import model_selector as ms_tools
from agent.tools import submitter as sub_tools
from agent.tools import trainer as train_tools
from agent.tools.ingest import detect_files, unzip_all
from agent.tools.kaggle_api import KaggleClient, parse_competition_slug

# Require 1.5x the competition's total file size in free disk before download.
DISK_HEADROOM_FACTOR = 1.5
SUBDIRS = ("raw", "processed", "models", "submissions")
# Phase 9 fallbacks when per-fold scores are unavailable (absolute units).
DEFAULT_GAP_THRESHOLD = 0.01
DEFAULT_GAIN_THRESHOLD = 0.002
# An LLM-suggested group column is only trusted with enough distinct groups.
MIN_GROUPS_PER_FOLD = 4


def _safe_name(name: str) -> str:
    """A target column name made safe for a directory name."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)) or "target"


def _safe_train(kwargs: dict):
    """train_model wrapped for parallel workers: failures come back as values,
    so one model's exception can't abort its siblings."""
    try:
        return ("ok", train_tools.train_model(**kwargs))
    except Exception as exc:  # noqa: BLE001 — reported per model by the caller
        return ("error", f"{type(exc).__name__}: {exc}")


def _state_context(state: RunState) -> str:
    """Compact RunState JSON for LLM system prompts (kept small on purpose)."""
    return state.model_dump_json(
        include={
            "slug", "competition_meta", "is_time_series",
            "target_columns", "id_column", "iteration",
        }
    )


def _rel(path: Path | None, base: Path) -> str:
    """Render a path relative to the run dir for logging, falling back to name."""
    if path is None:
        return "<none>"
    try:
        return str(path.relative_to(base))
    except ValueError:
        return path.name


class Orchestrator:
    def __init__(
        self,
        *,
        settings: Settings,
        config: AgentConfig,
        kaggle: KaggleClient | None = None,
        llm: BaseLLM | None = None,
        runs_root: Path | str = "runs",
    ) -> None:
        self.settings = settings
        self.config = config
        # Documented env override: OPTUNA_N_TRIALS wins over agent.yaml when set.
        # Resolved here, once, at bootstrap — config is not re-read mid-run.
        if settings.optuna_n_trials is not None:
            self.config.optuna_n_trials = settings.optuna_n_trials
        self.kaggle = kaggle or KaggleClient()
        self.llm = llm or build_llm(settings)
        self.runs_root = Path(runs_root)
        # Wall-clock deadline for the current run_pipeline call (max_run_hours).
        self._run_deadline: float | None = None

    def _validate_runtime_credentials(self) -> None:
        """Kaggle + active-LLM auth checks. Run on both fresh start and resume so
        a missing/invalid key fails loud at bootstrap, not mid-pipeline."""
        if not (self.settings.kaggle_username and self.settings.kaggle_key):
            raise AgentFatalError(
                "Kaggle credentials missing.",
                remediation="Set KAGGLE_USERNAME and KAGGLE_KEY in .env.",
            )
        if not self.kaggle.check_credentials():
            raise AgentFatalError(
                "Kaggle API authentication failed.",
                remediation="Verify KAGGLE_USERNAME / KAGGLE_KEY are correct.",
            )

        if not getattr(self.llm, "requires_api_key", True):
            return  # heuristics-only mode (--no-llm): no LLM credentials needed
        provider = self.settings.llm_provider
        if not self.settings.llm_api_key:
            raise AgentFatalError(
                f"{provider} API key missing.",
                remediation=f"Set {self.settings.llm_key_env} in .env.",
            )
        if not self.llm.check_credentials():
            raise AgentFatalError(
                f"{provider} API authentication failed.",
                remediation=f"Verify {self.settings.llm_key_env} is valid.",
            )

    # ------------------------------------------------------------------ Phase 0
    def bootstrap(
        self,
        url_or_slug: str,
        *,
        resume: bool = False,
        force_restart: bool = False,
        confirm_high_stakes: bool = False,
    ) -> RunState:
        """Phase 0 — validate everything before any data operation."""
        t0 = time.time()

        # 1. Parse + validate URL.
        try:
            slug = parse_competition_slug(url_or_slug)
        except ValueError as exc:
            raise BootstrapError(str(exc), remediation="Pass a valid competition URL or slug.")

        run_dir = self.runs_root / slug
        state_file = run_dir / "state.json"

        # 2. Resume / force-restart / ambiguous-state handling.
        if state_file.exists():
            if force_restart:
                logger.warning("Force-restart: clearing existing run dir {}", run_dir)
                shutil.rmtree(run_dir)
            elif resume:
                state = RunState.load(run_dir)  # raises on version mismatch
                # Validate credentials on resume too — otherwise a bad/expired
                # LLM or Kaggle key only surfaces deep in a later phase.
                self._validate_runtime_credentials()
                logger.info("Resuming {} from phase {}", slug, state.last_completed_phase)
                return state
            else:
                raise BootstrapError(
                    f"Existing run state found at {state_file}. "
                    "Choose --resume to continue or --force-restart to discard.",
                    remediation="Re-run with --resume or --force-restart.",
                )

        # 3 + 4. Kaggle + LLM credentials (shared with the resume path).
        self._validate_runtime_credentials()

        # 5. Rules acceptance — mandatory before any data operation.
        if not self.kaggle.check_rules_accepted(slug):
            rules_url = f"https://www.kaggle.com/competitions/{slug}/rules"
            raise AgentFatalError(
                f"Competition rules for {slug!r} have not been accepted.",
                remediation=f"Accept the rules at {rules_url} then re-run.",
            )

        # 6. Disk space check before download.
        total_bytes = self.kaggle.get_total_file_size(slug)
        required = int(total_bytes * DISK_HEADROOM_FACTOR)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.runs_root).free
        if free < required:
            shortfall = required - free
            raise AgentFatalError(
                f"Insufficient disk space for {slug}: need {required:,} bytes "
                f"(1.5x data), have {free:,} free — short by {shortfall:,} bytes.",
                remediation=f"Free at least {shortfall:,} bytes near {self.runs_root.resolve()}.",
            )

        # 7. Create run dir tree.
        for sub in SUBDIRS:
            (run_dir / sub).mkdir(parents=True, exist_ok=True)

        # 8. Metadata + high-stakes guard.
        meta = self.kaggle.get_competition_metadata(slug)
        self._guard_high_stakes(meta, confirm_high_stakes)

        # 9. Build RunState, write run_log header, persist.
        state = RunState(slug=slug, run_dir=run_dir, competition_meta=meta)
        run_log = RunLog(run_dir)
        run_log.write_header(slug, self._env_fingerprint())
        run_log.phase(
            "0", "Bootstrap & Validation",
            status="COMPLETE",
            duration_s=time.time() - t0,
            summary=[
                f"slug={slug}",
                f"eval_metric={meta.eval_metric}",
                f"daily_submission_limit={meta.daily_submission_limit}",
                f"data_size_bytes={total_bytes:,}",
            ],
        )
        state.last_completed_phase = "0"
        state.save()
        return state

    # ------------------------------------------------------------- full pipeline
    def _sequence(self) -> list[tuple[str, object]]:
        return [
            ("1", self.ingest),
            ("2", self.eda),
            ("3", self.feature_engineering),
            ("4", self.model_selection),
            ("5a", self.feature_pruning),
            ("5b", self.train),
            ("6", self.ensemble),
            ("7", self.generate_submission),
            ("8", self.leaderboard),
        ]

    def run_pipeline(
        self,
        url_or_slug: str,
        *,
        resume: bool = False,
        force_restart: bool = False,
        confirm_high_stakes: bool = False,
    ) -> RunState:
        """Bootstrap then drive phases 1->8, looping per the Phase 9 mapping."""
        state = self.bootstrap(
            url_or_slug, resume=resume, force_restart=force_restart,
            confirm_high_stakes=confirm_high_stakes,
        )
        sequence = self._sequence()
        start = self._resume_index(sequence, state) if resume else 0
        self._run_deadline = (
            time.time() + self.config.max_run_hours * 3600
            if self.config.max_run_hours else None
        )

        while True:
            for _id, fn in sequence[start:]:
                try:
                    fn(state)
                except AgentFatalError as exc:
                    self._record_fatal(state, _id, exc)
                    raise
            reentry = self.plan_iteration(state)
            if reentry is None:
                break
            if self._remaining_seconds() <= 0:
                RunLog(state.run_dir).section(
                    "RUN BUDGET",
                    f"max_run_hours reached; not starting iteration {state.iteration + 1} "
                    f"(would re-enter at phase {reentry}).")
                break
            state.iteration += 1
            # Consume the FE-followup trigger once acted on. Re-entering Phase 3 is
            # deterministic (temperature-0 FE), so leaving the flag set would re-run
            # identical work every iteration and permanently starve the higher-
            # numbered CV-LB (5b) and ensemble (6) re-entry triggers.
            if reentry == "3" and state.eda_analysis is not None:
                state.eda_analysis.fe_followups = []
            logger.info("Iteration {} — re-entering at phase {}", state.iteration, reentry)
            start = next(i for i, (pid, _) in enumerate(sequence) if pid == reentry)
        return state

    @staticmethod
    def _resume_index(sequence: list[tuple[str, object]], state: RunState) -> int:
        """Index of the first phase to run after the last completed one."""
        order = ["0", "1", "2", "3", "4", "5a", "5b", "6", "7", "8"]
        last = state.last_completed_phase or "0"
        try:
            next_pos = order.index(last) + 1
        except ValueError:
            return 0
        for i, (pid, _) in enumerate(sequence):
            if order.index(pid) >= next_pos:
                return i
        return len(sequence)  # everything done

    def _record_fatal(self, state: RunState, phase_id: str, exc: AgentFatalError) -> None:
        """Append a fatal phase failure to RunState.errors, persist, and log it
        before the exception propagates to the CLI. Keeps fatal runs auditable
        from state.json / run_log.md instead of a bare traceback."""
        state.errors.append(
            AgentErrorRecord(
                timestamp=datetime.now(timezone.utc),
                phase=phase_id,
                error_type=type(exc).__name__,
                message=str(exc),
                recovery_action=exc.remediation or "",
            )
        )
        try:
            state.save()
        except Exception:  # noqa: BLE001 — never mask the original failure
            logger.error("Failed to persist state after fatal error in phase {}", phase_id)
        entry = [str(exc)]
        if exc.remediation:
            entry.append(f"remediation: {exc.remediation}")
        RunLog(state.run_dir).phase(
            phase_id, f"Phase {phase_id}", status="FATAL", errors=entry,
        )

    def _record_recoverable(
        self, state: RunState, phase_id: str, exc: Exception, *, recovery: str
    ) -> None:
        """Append a recoverable (skipped-operation) failure to RunState.errors and
        the run log, then let the phase continue. Unlike _record_fatal this never
        re-raises — the pipeline proceeds with the remaining work."""
        state.errors.append(
            AgentErrorRecord(
                timestamp=datetime.now(timezone.utc),
                phase=phase_id,
                error_type=type(exc).__name__,
                message=str(exc),
                recovery_action=recovery,
            )
        )
        logger.warning("Recoverable error in phase {}: {} — {}", phase_id, exc, recovery)

    # ------------------------------------------------------------------ Phase 1
    def ingest(self, state: RunState) -> RunState:
        """Phase 1 — download competition data, unzip, detect canonical files."""
        t0 = time.time()
        raw_dir = state.run_dir / "raw"
        run_log = RunLog(state.run_dir)

        # Download only if raw/ has no data yet (idempotent on resume).
        if not any(raw_dir.rglob("*")):
            self.kaggle.download(state.slug, raw_dir)
        unzip_all(raw_dir)

        files = detect_files(raw_dir)
        state.train_path = files["train"]
        state.test_path = files["test"]
        state.sample_submission_path = files["sample_submission"]

        run_log.phase(
            "1", "Competition Ingestion",
            status="COMPLETE",
            duration_s=time.time() - t0,
            summary=[
                f"train={_rel(state.train_path, state.run_dir)}",
                f"test={_rel(state.test_path, state.run_dir)}",
                f"sample_submission={_rel(state.sample_submission_path, state.run_dir)}",
            ],
            metrics={
                "eval_metric": state.competition_meta.eval_metric,
                "problem_type": state.competition_meta.problem_type,
            },
        )
        state.last_completed_phase = "1"
        state.save()
        return state

    # ------------------------------------------------------------------ Phase 2
    def eda(self, state: RunState) -> RunState:
        """Phase 2 — EDA: typing, target ID, time-series + leakage detection,
        LLM analysis."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)

        train = eda_tools.load_table(state.train_path)
        sample_cols = eda_tools.read_header(state.sample_submission_path)
        test_cols = (
            eda_tools.read_header(state.test_path) if state.test_path else []
        )

        id_col, targets = eda_tools.identify_target_columns(sample_cols, test_cols)
        if not targets:
            run_log.section("WARNING", "No target columns identified from sample_submission.")
        targets, submission_cols = eda_tools.resolve_label_columns(
            targets, list(train.columns), test_cols, id_col)
        missing = [t for t in targets if t not in train.columns]
        if missing:
            raise AgentFatalError(
                f"Target column(s) {missing} from sample_submission are not in train.",
                remediation="Check the competition's file layout; the agent expects "
                            "the submission's target columns (or one label column) in train.",
            )
        state.id_column = id_col
        state.target_columns = targets
        state.submission_columns = submission_cols

        state.is_time_series = eda_tools.detect_time_series(
            train, state.competition_meta.problem_type
        )
        summary = eda_tools.build_eda_summary(train, targets, id_column=id_col)
        state.eda_summary = summary

        if self.config.save_plots:
            eda_tools.maybe_profile_report(train, state.run_dir / "eda_report.html")

        if summary.leakage_flags:
            run_log.section(
                "LEAKAGE FLAGS",
                "\n".join(f"- `{c}` excluded from feature engineering"
                          for c in summary.leakage_flags),
            )

        # LLM analysis (falls back to heuristic defaults on failure).
        analysis = self._llm_eda_analysis(state, summary)
        state.eda_analysis = analysis
        (state.run_dir / "eda_analysis.json").write_text(
            analysis.model_dump_json(indent=2), encoding="utf-8"
        )

        run_log.phase(
            "2", "Exploratory Data Analysis",
            status="COMPLETE",
            duration_s=time.time() - t0,
            tokens_in=self.llm.total_tokens_in,
            tokens_out=self.llm.total_tokens_out,
            summary=[
                f"shape={summary.n_rows}x{summary.n_cols}",
                f"targets={targets}",
                f"id_column={id_col}",
                f"is_time_series={state.is_time_series}",
            ],
            decisions=[f"confirmed_problem_type={analysis.confirmed_problem_type}"],
            metrics={
                "high_missing_cols": len(summary.high_missing_cols),
                "leakage_flags": len(summary.leakage_flags),
                "duplicate_rows": summary.duplicate_rows,
                "duplicate_feature_rows": summary.duplicate_feature_rows,
            },
        )
        state.total_tokens_used = self.llm.total_tokens_in + self.llm.total_tokens_out
        state.last_completed_phase = "2"
        state.save()
        return state

    def _llm_eda_analysis(self, state: RunState, summary) -> LLMEDAAnalysis:
        default = LLMEDAAnalysis(
            confirmed_problem_type=state.competition_meta.problem_type,
            high_risk_columns=summary.leakage_flags,
        )
        system = (
            "You are a Kaggle EDA analyst. Given an EDA summary, return JSON with keys: "
            "confirmed_problem_type (str), high_risk_columns (list[str]), "
            "imputation_strategies (obj col->strategy), anomaly_flags (list[str]), "
            "fe_directions (list[str]), fe_followups (list[str]), and group_column "
            "(str or null): a column identifying an entity with several rows "
            "(customer, patient, store) whose rows must share a CV fold, or null."
        )
        res = self.llm.call_json(
            system=system,
            user=f"EDA summary:\n{summary.model_dump_json()}",
            run_state_json=_state_context(state),
            default=default.model_dump(),
            schema=LLMEDAAnalysis,
        )
        try:
            return LLMEDAAnalysis.model_validate(res.data)
        except Exception:  # noqa: BLE001
            return default

    # ------------------------------------------------------------------ Phase 3
    def feature_engineering(self, state: RunState) -> RunState:
        """Phase 3 — LLM-guided FE. Immediate ops run now (fit on train);
        deferred target/group encodings are stored for the in-fold CV path."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)

        train = eda_tools.load_table(state.train_path)
        test = eda_tools.load_table(state.test_path) if state.test_path else None

        drop = (
            set(state.target_columns)
            | ({state.id_column} if state.id_column else set())
            | set(state.eda_summary.leakage_flags)
        )
        base_feature_cols = [c for c in train.columns if c not in drop]

        ops = self._llm_feature_strategy(state, base_feature_cols)

        immediate_created: list[str] = []
        executed: list[FEOperation] = []
        deferred: list[FEOperation] = []
        errors: list[str] = []
        identity_cols = set(state.eda_summary.high_cardinality_cols)

        for op in ops:
            try:
                fe_tools.validate_operation(op, is_time_series=state.is_time_series)
            except fe_tools.FEValidationError as exc:
                errors.append(f"{op.operation}: {exc}")
                continue
            if fe_tools.is_identity_unsafe(op, identity_cols):
                errors.append(
                    f"{op.operation}: skipped on identity-like column(s) {op.columns} "
                    "— overfits, does not generalize"
                )
                continue
            if op.operation in fe_tools.DEFERRED_OPS:
                deferred.append(op)
                continue
            try:
                created = fe_tools.execute_immediate(train, test, op)
                immediate_created.extend(created)
                executed.append(op)
            except Exception as exc:  # noqa: BLE001 — skip and continue
                errors.append(f"{op.operation}: {exc}")

        # Build the model-ready base matrix: raw features minus text/datetime and
        # identity-like high-cardinality columns (kept out so they aren't label-
        # encoded into per-row identifiers), plus immediate-created columns.
        # Deferred ops are applied in Phase 5b.
        exclude_raw = (
            set(state.eda_summary.text_cols)
            | set(state.eda_summary.datetime_cols)
            | identity_cols
        )
        model_cols = [c for c in base_feature_cols if c not in exclude_raw]
        model_cols += [c for c in immediate_created if c not in model_cols]
        model_cols = list(dict.fromkeys(model_cols))

        tr_base, te_base = fe_tools.standard_preprocess(
            train, test, feature_columns=model_cols
        )
        proc = state.run_dir / "processed"
        proc.mkdir(parents=True, exist_ok=True)
        tr_base.to_parquet(proc / "train_fe_base.parquet")
        if te_base is not None:
            te_base.to_parquet(proc / "test_fe_base.parquet")

        state.feature_engineering_ops = executed
        state.deferred_fe_ops = deferred
        state.active_features = list(tr_base.columns)

        adv_metrics = self._adversarial_validation(state, tr_base, te_base, run_log)

        run_log.phase(
            "3", "Feature Engineering",
            status="COMPLETE",
            duration_s=time.time() - t0,
            tokens_in=self.llm.total_tokens_in,
            tokens_out=self.llm.total_tokens_out,
            summary=[
                f"features_before={len(base_feature_cols)}",
                f"features_after={len(state.active_features)}",
                f"immediate_ops={len(executed)}",
                f"deferred_ops={len(deferred)}",
            ],
            metrics={"skipped_ops": len(errors), **adv_metrics},
            errors=errors or None,
        )
        state.total_tokens_used = self.llm.total_tokens_in + self.llm.total_tokens_out
        state.last_completed_phase = "3"
        state.save()
        return state

    def _adversarial_validation(
        self, state: RunState, tr_base: pd.DataFrame, te_base: pd.DataFrame | None,
        run_log: RunLog,
    ) -> dict:
        """Train-vs-test classifier on the model-ready features; record the AUC and
        the drifting features, and warn when the sets are easy to tell apart."""
        state.adversarial_auc = None
        state.drift_features = []
        if not self.config.adversarial_validation or te_base is None:
            return {}
        try:
            res = adv_tools.adversarial_validation(tr_base, te_base, seed=self.config.cv_seed)
        except Exception as exc:  # noqa: BLE001 — diagnostics must never stop the run
            self._record_recoverable(state, "3", exc,
                                     recovery="Skipped adversarial validation.")
            return {}
        if res is None:
            return {}
        state.adversarial_auc = res.auc
        state.drift_features = [c for c, _ in res.top_features[:5]]
        if res.auc >= self.config.drift_auc_warn:
            run_log.section(
                "DISTRIBUTION SHIFT",
                f"Adversarial validation AUC {res.auc:.3f} >= {self.config.drift_auc_warn}: "
                "train and test are easy to tell apart, so CV may be optimistic.\n"
                "Features driving the split: "
                + ", ".join(f"`{c}`" for c in state.drift_features),
            )
        return {"adversarial_auc": round(res.auc, 4)}

    def _llm_feature_strategy(
        self, state: RunState, feature_cols: list[str]
    ) -> list[FEOperation]:
        system = (
            "You are a Kaggle feature engineer. Given the column schema and the "
            "allowed operation registry, return a JSON array of operations. Each "
            "operation has keys: operation, columns (list), output_name, rationale, "
            "and optional params. Only use operations from the registry.\n"
            "IMPORTANT — identity-like high-cardinality columns (names, ticket ids, "
            "cabin/serial codes; listed under identity_columns) have near-unique "
            "values that DO NOT generalize to the disjoint test set. Never apply "
            "tfidf_svd to them (it is rejected). Instead extract generalizing signal: "
            "extract_title for a name column; family_size and is_alone from "
            "sibling/spouse + parent/child counts; cabin_deck for a cabin code; "
            "count_encoding to turn a shared id into a group size."
        )
        schema = {
            "columns": feature_cols,
            "identity_columns": state.eda_summary.high_cardinality_cols
            if state.eda_summary else [],
            "registry": list(fe_tools.REGISTRY.keys()),
            "is_time_series": state.is_time_series,
            "eda_directions": state.eda_analysis.fe_directions if state.eda_analysis else [],
        }
        res = self.llm.call_json(
            system=system,
            user=f"Schema:\n{schema}",
            run_state_json=_state_context(state),
            default=[],
            max_tokens=8192,
            schema=FEPlan,
        )
        data = res.data
        if isinstance(data, dict):
            data = data.get("operations", [])
        out: list[FEOperation] = []
        for item in data or []:
            try:
                out.append(FEOperation.model_validate(item))
            except Exception:  # noqa: BLE001 — malformed entries are skipped
                continue
        return out

    # ------------------------------------------------------------------ Phase 4
    def model_selection(self, state: RunState) -> RunState:
        """Phase 4 — LLM-ranked model list, filtered + hard-rule-enforced."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)
        spaces = load_model_search_spaces()

        task_kind = ms_tools.infer_task_kind(
            state.eda_analysis.confirmed_problem_type if state.eda_analysis else "",
            state.competition_meta.eval_metric,
        )
        candidates = self._llm_model_selection(state, task_kind)
        n_rows = state.eda_summary.n_rows if state.eda_summary else 0
        selected = ms_tools.select_models(
            candidates,
            task_kind=task_kind,
            search_spaces=spaces,
            allow_neural=self.config.allow_neural,
            n_rows=n_rows,
        )
        state.selected_models = selected

        effective_limit = min(
            self.settings.submission_daily_limit,
            state.competition_meta.daily_submission_limit,
        )
        remaining = ms_tools.remaining_submission_budget(
            effective_limit, state.competition_meta.submissions_today
        )
        warnings = []
        if remaining <= 1:
            warnings.append(f"Only {remaining} submission slot(s) left today.")

        run_log.phase(
            "4", "Model Selection",
            status="COMPLETE",
            duration_s=time.time() - t0,
            tokens_in=self.llm.total_tokens_in,
            tokens_out=self.llm.total_tokens_out,
            summary=[f"task_kind={task_kind}"]
            + [f"#{m.priority} {m.model}" for m in selected],
            metrics={"effective_daily_limit": effective_limit, "remaining_today": remaining},
            errors=warnings or None,
        )
        state.total_tokens_used = self.llm.total_tokens_in + self.llm.total_tokens_out
        state.last_completed_phase = "4"
        state.save()
        return state

    def _llm_model_selection(self, state: RunState, task_kind: str) -> list[ModelCandidate]:
        default = [
            {"model": ms_tools._default_gbm(task_kind), "priority": 1,
             "rationale": "Default GBM baseline."}
        ]
        system = (
            "You are a Kaggle model selector. Given the task kind, eval metric, "
            "dataset size and feature count, return a JSON array of models ranked by "
            "priority (1=best). Each: {model, priority, rationale}. Choose from common "
            "sklearn/boosting estimator class names."
        )
        ctx = {
            "task_kind": task_kind,
            "eval_metric": state.competition_meta.eval_metric,
            "n_rows": state.eda_summary.n_rows if state.eda_summary else 0,
            "n_features": len(state.active_features),
            "catalog": list(ms_tools.MODEL_CATALOG.keys()),
        }
        res = self.llm.call_json(
            system=system, user=f"Context:\n{ctx}",
            run_state_json=_state_context(state), default=default,
            schema=ModelPlan,
        )
        data = res.data
        if isinstance(data, dict):
            data = data.get("models", [])
        out: list[ModelCandidate] = []
        for item in data or []:
            try:
                out.append(ModelCandidate.model_validate(item))
            except Exception:  # noqa: BLE001
                continue
        return out or [ModelCandidate.model_validate(default[0])]

    # ----------------------------------------------------------------- Phase 5a
    def feature_pruning(self, state: RunState) -> RunState:
        """Phase 5a — probe importances and prune to max_features (if needed)."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)
        proc = state.run_dir / "processed"
        X = pd.read_parquet(proc / "train_fe_base.parquet")

        if len(state.active_features) <= self.config.max_features:
            run_log.phase("5a", "Feature Importance Probe & Pruning", status="SKIPPED",
                          duration_s=time.time() - t0,
                          summary=["Feature count within limit — pruning skipped."])
            state.last_completed_phase = "5a"
            state.save()
            return state

        y = self._load_target(state)
        task_kind = self._task_kind(state)
        probe_model = state.selected_models[0].model
        importances = train_tools.probe_feature_importance(
            probe_model, X, y, task_kind=task_kind, seed=self.config.cv_seed
        )
        keep = list(importances.head(self.config.max_features).index)
        dropped = [c for c in state.active_features if c not in set(keep)]

        X[keep].to_parquet(proc / "train_fe_base.parquet")
        test_path = proc / "test_fe_base.parquet"
        if test_path.exists():
            te = pd.read_parquet(test_path)
            te[[c for c in keep if c in te.columns]].to_parquet(test_path)
        state.active_features = keep

        run_log.phase("5a", "Feature Importance Probe & Pruning", status="COMPLETE",
                      duration_s=time.time() - t0,
                      summary=[f"kept={len(keep)}", f"dropped={len(dropped)}"],
                      metrics={"probe_model": probe_model})
        state.last_completed_phase = "5a"
        state.save()
        return state

    # ----------------------------------------------------------------- Phase 5b
    def train(self, state: RunState) -> RunState:
        """Phase 5b — baseline floor, then an Optuna search per model and target
        with in-fold deferred encoding, on the development rows (all rows unless
        holdout_fraction > 0)."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)
        proc = state.run_dir / "processed"

        X_all = pd.read_parquet(proc / "train_fe_base.parquet")[state.active_features]
        test_path = proc / "test_fe_base.parquet"
        X_test = pd.read_parquet(test_path) if test_path.exists() else None
        if X_test is not None:
            X_test = X_test[[c for c in state.active_features if c in X_test.columns]]

        raw_train = eda_tools.load_table(state.train_path)
        raw_test = eda_tools.load_table(state.test_path) if state.test_path else None

        task_kind = self._task_kind(state)
        metric = self._metric(state)
        # Metric direction is a competition constant — record it so RunState can
        # pick the best submission correctly for minimize metrics (e.g. RMSE).
        state.metric_higher_is_better = metric.higher_is_better

        split = self._splits(state, raw_train, task_kind)
        dev, hold, cv = split["dev"], split["hold"], split["cv"]
        X, raw_dev = X_all[dev], raw_train[dev]
        X_hold = X_all[hold] if hold.any() else None
        raw_hold = raw_train[hold] if hold.any() else None
        spaces = load_model_search_spaces()

        deadline = t0 + self.config.max_training_hours * 3600
        if self._run_deadline is not None:
            deadline = min(deadline, self._run_deadline)

        results: list[CVResult] = []
        baselines: list[float] = []
        multi = len(state.target_columns) > 1
        for target in state.target_columns:
            y = self._load_target(state, target)[dev]
            best_prior: float | None = None
            if self.config.run_baseline:
                try:
                    b = train_tools.baseline_score(
                        X=X, y=y, raw_train=raw_dev, deferred_ops=state.deferred_fe_ops,
                        task_kind=task_kind, metric=metric, cv=cv)
                    baselines.append(b)
                    best_prior = b
                except Exception as exc:  # noqa: BLE001 — the floor is diagnostic
                    self._record_recoverable(state, "5b", exc,
                                             recovery="Skipped baseline score.")
            common = dict(
                X=X, y=y, raw_train=raw_dev, X_test=X_test, raw_test=raw_test,
                X_holdout=X_hold, raw_holdout=raw_hold,
                deferred_ops=state.deferred_fe_ops, task_kind=task_kind, metric=metric,
                cv=cv, models_dir=self._target_dir(state, target),
                n_trials=self.config.optuna_n_trials, n_seeds=self.config.n_seeds,
                target=target if multi else None,
                sampler_seed=self.config.cv_seed + state.iteration,
            )
            if self.config.parallel_models > 1 and len(state.selected_models) > 1:
                results += self._train_parallel(state, common, spaces, best_prior,
                                                deadline, run_log)
            else:
                results += self._train_sequential(state, common, spaces, best_prior,
                                                  deadline, run_log, metric)

        state.baseline_score = float(np.mean(baselines)) if baselines else None
        state.cv_results = results
        ok = [r for r in results if r.status != "ERROR"]
        ordered = sorted(ok, key=lambda r: r.oof_score, reverse=metric.higher_is_better)
        errored = [r for r in results if r.status == "ERROR"]

        def label(r: CVResult) -> str:
            return f"{r.target}/{r.model}" if r.target else r.model

        metrics = {"eval_metric": metric.name, "trained": len(ok), "errored": len(errored),
                   "best": label(ordered[0]) if ordered else "none",
                   "cv_grouping": state.cv_grouping or "none",
                   "holdout_rows": int(hold.sum())}
        if state.baseline_score is not None:
            metrics["baseline_default_lgbm"] = round(state.baseline_score, 6)
        run_log.phase("5b", "Training & Cross-Validation", status="COMPLETE",
                      duration_s=time.time() - t0,
                      summary=[f"{label(r)}: {r.oof_score:.5f} ({r.status})" for r in ordered]
                      + [f"{label(r)}: FAILED (ERROR)" for r in errored],
                      metrics=metrics)
        state.last_completed_phase = "5b"
        state.save()
        return state

    def _train_sequential(
        self, state: RunState, common: dict, spaces: dict, best_prior: float | None,
        deadline: float, run_log: RunLog, metric,
    ) -> list[CVResult]:
        results: list[CVResult] = []
        for cand in state.selected_models:
            remaining = deadline - time.time()
            trained_any = any(r.status != "ERROR" for r in results)
            if remaining <= 0 and trained_any:
                run_log.section("TRAINING BUDGET",
                                f"Time budget reached; skipping {cand.model} and lower.")
                break
            # The first model always trains (at least one Optuna trial), so a
            # tight budget still yields a submission.
            timeout = int(max(1, min(self.config.optuna_timeout, remaining)))
            # A single model failing (bad hyperparameter combo, estimator-specific
            # label requirement, OOM, ...) is recoverable: record an ERROR result,
            # log it, and continue with the other candidates rather than aborting
            # the whole run.
            try:
                artifacts = train_tools.train_model(
                    name=cand.model, space=spaces.get(cand.model, {}),
                    timeout=timeout, best_prior_score=best_prior, **common)
            except Exception as exc:  # noqa: BLE001 — recoverable per-model failure
                self._record_recoverable(
                    state, "5b", exc, recovery=f"Skipped model {cand.model}.")
                results.append(CVResult(model=cand.model, oof_score=0.0, status="ERROR",
                                        target=common["target"]))
                continue
            results.append(artifacts.cv_result)
            score = artifacts.cv_result.oof_score
            if best_prior is None or (
                (score > best_prior) if metric.higher_is_better else (score < best_prior)
            ):
                best_prior = score
        return results

    def _train_parallel(
        self, state: RunState, common: dict, spaces: dict, best_prior: float | None,
        deadline: float, run_log: RunLog,
    ) -> list[CVResult]:
        """Train candidates concurrently (joblib processes). Early stopping uses
        the baseline as the prior, since sibling results aren't known yet."""
        from joblib import Parallel, delayed  # noqa: PLC0415

        timeout = int(max(1, min(self.config.optuna_timeout, deadline - time.time())))
        jobs = [dict(common, name=c.model, space=spaces.get(c.model, {}),
                     timeout=timeout, best_prior_score=best_prior)
                for c in state.selected_models]
        outcomes = Parallel(n_jobs=self.config.parallel_models)(
            delayed(_safe_train)(kw) for kw in jobs)
        results: list[CVResult] = []
        for cand, (status, value) in zip(state.selected_models, outcomes):
            if status == "ok":
                results.append(value.cv_result)
            else:
                self._record_recoverable(state, "5b", RuntimeError(value),
                                         recovery=f"Skipped model {cand.model}.")
                results.append(CVResult(model=cand.model, oof_score=0.0, status="ERROR",
                                        target=common["target"]))
        return results

    # ----------------------------------------------------------------- Phase 6
    def ensemble(self, state: RunState) -> RunState:
        """Phase 6 — blend models per target via weighted avg / rank avg /
        stacking / none; tune binary thresholds; score folds and the holdout."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)

        completed_all = [r for r in state.cv_results if r.status != "ERROR"]
        if not completed_all:
            raise AgentFatalError("No trained models available to ensemble.")

        task_kind = self._task_kind(state)
        metric = self._metric(state)
        raw_train = eda_tools.load_table(state.train_path)
        split = self._splits(state, raw_train, task_kind)
        dev, hold, cv = split["dev"], split["hold"], split["cv"]
        # The meta-learner's own CV must respect groups too; TimeSeriesSplit is
        # not a partition, so stacking keeps plain k-fold there.
        stack_cv = cv if isinstance(cv, train_tools.GroupedCV) else self.config.cv_folds

        first = state.target_columns[0]
        first_done = [r for r in completed_all if (r.target or first) == first]
        method = self._llm_ensemble_method(
            state, [r.model for r in first_done], [r.oof_score for r in first_done])

        per_target: dict[str, float] = {}
        thresholds: dict[str, float] = {}
        fold_lists: list[list[float]] = []
        holdout_scores: list[float] = []
        used_methods: list[str] = []
        best_solos: list[float] = []
        for target in state.target_columns:
            completed = [r for r in completed_all if (r.target or first) == target]
            if not completed:
                raise AgentFatalError(f"No trained models for target {target!r}.")
            tdir = self._target_dir(state, target)
            y_all = self._load_target(state, target).to_numpy()
            y = y_all[dev]
            names = [r.model for r in completed]
            scores = [r.oof_score for r in completed]
            oof_list = [np.load(tdir / f"{n}_oof.npy") for n in names]

            def optional(n: str, suffix: str):
                path = tdir / f"{n}_{suffix}.npy"
                return np.load(path) if path.exists() else None

            test_list = [optional(n, "test") for n in names]
            foldtest_list = [optional(n, "foldtest") for n in names]
            hold_list = [optional(n, "holdout") for n in names]
            foldhold_list = [optional(n, "foldholdout") for n in names]

            # OOF stacks feed the meta-learner as TRAIN features. For
            # TimeSeriesSplit the initial rows were never validated (their OOF
            # entries are undefined), so restrict the blend to validated rows —
            # the same mask used to score the base models. All-True for k-fold.
            covered = train_tools.covered_mask(cv, y)
            y_cov = y[covered]
            oof_cov = [o[covered] for o in oof_list]

            best_idx = ens_tools._best_index(scores, metric.higher_is_better)
            best_solos.append(scores[best_idx])
            # Single dominant model -> skip ensembling.
            meth = method if len(completed) >= self.config.min_models_for_ensemble else "none"
            blend_kw = dict(
                oof_list=oof_cov, scores=scores, y=y_cov, task_kind=task_kind,
                higher_is_better=metric.higher_is_better, seed=self.config.cv_seed,
                n_splits=stack_cv if covered.all() else self.config.cv_folds,
                score_fn=metric.score,
                # Percentile ranks are only meaningful when the metric scores ordering.
                rank_safe=metric.name == "auc",
            )
            used, blended_oof, test_pred = ens_tools.run_ensemble(
                meth, test_list=test_list, foldtest_list=foldtest_list, **blend_kw)
            used_methods.append(used)
            if test_pred is None:
                test_pred = test_list[best_idx]
            if test_pred is not None:
                np.save(tdir / "ensemble_test.npy", np.asarray(test_pred))

            # Binary label metrics: tune the probability cut-off on the blended
            # OOF (a no-op returning 0.5 for every other metric).
            threshold, score = train_tools.tune_threshold(metric, y_cov, np.asarray(blended_oof))
            thresholds[target] = threshold
            per_target[target] = score
            full = np.zeros_like(oof_list[0], dtype=float)
            full[covered] = blended_oof
            fold_lists.append(train_tools.fold_scores(metric, cv, y, full,
                                                      threshold=threshold))

            # Holdout: apply the SAME blend (weights/meta-learner fit on dev OOF)
            # to rows nothing was tuned or selected on.
            if hold.any() and all(h is not None for h in hold_list):
                _, _, hold_pred = ens_tools.run_ensemble(
                    used, test_list=hold_list, foldtest_list=foldhold_list, **blend_kw)
                holdout_scores.append(metric.score(y_all[hold], np.asarray(hold_pred),
                                                   threshold=threshold))

        n_folds = min(len(f) for f in fold_lists) if fold_lists else 0
        fold_mean = [float(np.mean([f[i] for f in fold_lists])) for i in range(n_folds)]
        blended_score = float(np.mean(list(per_target.values())))
        holdout = float(np.mean(holdout_scores)) if holdout_scores else None
        best_solo = float(np.mean(best_solos))
        used = used_methods[0] if len(set(used_methods)) == 1 else ",".join(used_methods)

        state.ensemble_strategy = EnsembleStrategy(
            method=used, blended_oof_score=blended_score,
            decision_threshold=thresholds[first],
            decision_thresholds=thresholds if len(thresholds) > 1 else {},
            fold_scores=fold_mean,
            per_target_scores=per_target if len(per_target) > 1 else {},
            holdout_score=holdout,
            rationale=f"best_solo={best_solo:.5f}",
        )
        metrics = {"blended_oof": round(blended_score, 6), "best_solo": round(best_solo, 6)}
        if len(fold_mean) > 1:
            metrics["fold_std"] = round(float(np.std(fold_mean, ddof=1)), 6)
        if holdout is not None:
            metrics["holdout"] = round(holdout, 6)
        if state.baseline_score is not None:
            metrics["baseline_default_lgbm"] = round(state.baseline_score, 6)
        if any(t != 0.5 for t in thresholds.values()):
            metrics["decision_threshold"] = (
                thresholds[first] if len(thresholds) == 1 else str(thresholds))
        warnings = []
        if state.baseline_score is not None and not self._better(
                metric, blended_score, state.baseline_score):
            warnings.append(
                f"Blend ({blended_score:.5f}) does not beat the default-LightGBM "
                f"baseline ({state.baseline_score:.5f}).")
        run_log.phase("6", "Ensembling", status="COMPLETE",
                      duration_s=time.time() - t0,
                      summary=[f"method={used}",
                               f"models={[r.model for r in first_done]}"],
                      metrics=metrics, errors=warnings or None)
        state.last_completed_phase = "6"
        state.save()
        return state

    def _llm_ensemble_method(self, state: RunState, names: list[str], scores: list[float]) -> str:
        system = (
            "You are a Kaggle ensembler. Given model OOF scores, choose a blending "
            'method. Return JSON: {"method": one of '
            '"weighted_average"|"rank_average"|"stacking"|"none", "rationale": str}.'
        )
        res = self.llm.call_json(
            system=system, user=f"models={names}\nscores={scores}",
            run_state_json=_state_context(state),
            default={"method": self.config.ensemble_fallback},
            schema=EnsembleChoice,
        )
        method = (res.data or {}).get("method", self.config.ensemble_fallback)
        valid = {"weighted_average", "rank_average", "stacking", "none"}
        return method if method in valid else self.config.ensemble_fallback

    # ----------------------------------------------------------------- Phase 7
    def generate_submission(self, state: RunState) -> RunState:
        """Phase 7 — map ensemble predictions into sample_submission format.

        From the second iteration on, the keep/discard gate only writes a new
        submission when its per-fold CV beats the best so far by more than fold
        noise; otherwise the iteration is discarded and the best file stands."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)
        es = state.ensemble_strategy
        cv_score = (es.blended_oof_score if es else 0.0) or 0.0
        fold_scores = list(es.fold_scores) if es else []

        gate = self._gate(state, cv_score, fold_scores)
        if gate is not None:
            state.discarded_iterations.append(state.iteration)
            run_log.phase("7", "Submission Generation", status="DISCARDED",
                          duration_s=time.time() - t0,
                          summary=[gate, f"Keeping best: {state.best_submission.path.name}"],
                          metrics={"cv_score": round(cv_score, 6)})
            state.last_completed_phase = "7"
            state.save()
            return state

        sample = eda_tools.load_table(state.sample_submission_path)
        task_kind = self._task_kind(state)
        metric = self._metric(state)
        columns = state.submission_columns or state.target_columns

        processed_cols = []
        for target in state.target_columns:
            preds = np.load(self._target_dir(state, target) / "ensemble_test.npy")
            classes = train_tools.encode_target(self._load_raw_target(state, target),
                                                task_kind)[1]
            if state.submission_columns:
                # One probability column per class, in the sample's column order.
                processed_cols.append(self._class_columns(preds, classes, columns))
                continue
            label_domain = classes if metric.kind in ("label", "topk") else None
            threshold = (es.decision_thresholds.get(target, es.decision_threshold)
                         if es else 0.5)
            processed_cols.append(sub_tools.postprocess(
                preds, metric_kind=metric.kind, label_domain=label_domain,
                threshold=threshold, k=metric.k, inverse_log=metric.log_target))
        if state.submission_columns:
            processed = processed_cols[0]
        elif len(processed_cols) == 1:
            processed = processed_cols[0]
        else:
            processed = np.column_stack(processed_cols)

        submission = sub_tools.build_submission(
            sample, id_column=state.id_column or sample.columns[0],
            target_columns=columns, preds=processed,
        )
        sub_tools.validate_submission(submission, sample)

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        fname = sub_tools.submission_filename(ts, cv_score)
        path = state.run_dir / "submissions" / fname
        submission.to_csv(path, index=False)

        state.submission_paths.append(SubmissionRecord(
            path=path, cv_score=cv_score, timestamp=datetime.now(timezone.utc),
            fold_scores=fold_scores, iteration=state.iteration))

        run_log.phase("7", "Submission Generation", status="COMPLETE",
                      duration_s=time.time() - t0,
                      summary=[f"file={fname}", f"rows={len(submission)}"],
                      metrics={"cv_score": round(cv_score, 6)})
        state.last_completed_phase = "7"
        state.save()
        return state

    def _class_columns(self, preds: np.ndarray, classes: list, columns: list[str]) -> np.ndarray:
        """(n, len(columns)) class probabilities ordered to match `columns`."""
        from agent.metrics import as_class_matrix  # noqa: PLC0415

        proba = np.clip(as_class_matrix(preds), *sub_tools.PROBA_CLIP)
        order = eda_tools.class_column_order(classes, columns)
        if order is None:
            if proba.shape[1] != len(columns):
                raise AgentFatalError(
                    f"Model predicts {proba.shape[1]} classes but the submission has "
                    f"{len(columns)} probability columns.")
            order = list(range(len(columns)))  # sorted class order
        return proba[:, order]

    def _gate(self, state: RunState, cv_score: float, fold_scores: list[float]) -> str | None:
        """None to keep this iteration's result, else the reason to discard it.

        Paired comparison across the same CV folds: the mean per-fold gain over
        the best submission so far must exceed gate_min_t standard errors of the
        fold differences (and be positive). The first submission always passes."""
        best = state.best_submission
        if not self.config.iteration_gate or state.iteration == 0 or best is None:
            return None
        sign = 1.0 if (state.metric_higher_is_better is not False) else -1.0
        if fold_scores and len(best.fold_scores) == len(fold_scores) and len(fold_scores) > 1:
            diffs = sign * (np.asarray(fold_scores) - np.asarray(best.fold_scores))
            mean = float(diffs.mean())
            se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
            if mean > 0 and (se == 0 or mean > self.config.gate_min_t * se):
                return None
            return (f"Iteration {state.iteration} discarded: mean fold gain "
                    f"{mean:+.5f} vs standard error {se:.5f} "
                    f"(needs > {self.config.gate_min_t:g} SE over the best submission).")
        if sign * (cv_score - best.cv_score) > 0:
            return None
        return (f"Iteration {state.iteration} discarded: CV {cv_score:.5f} does not "
                f"beat the best submission ({best.cv_score:.5f}).")

    # ----------------------------------------------------------------- Phase 8
    def leaderboard(self, state: RunState, *, sleep=time.sleep) -> RunState:
        """Phase 8 — submit the best file (if auto_submit) and poll for LB score."""
        t0 = time.time()
        run_log = RunLog(state.run_dir)
        best = state.best_submission
        if best is None:
            raise AgentFatalError("No submission available for leaderboard tracking.")

        effective_limit = min(self.settings.submission_daily_limit,
                              state.competition_meta.daily_submission_limit)
        remaining = ms_tools.remaining_submission_budget(
            effective_limit, state.competition_meta.submissions_today)

        if not self.config.auto_submit:
            run_log.phase("8", "Leaderboard Tracking", status="SKIPPED",
                          duration_s=time.time() - t0,
                          summary=[f"auto_submit disabled — best: {best.path}",
                                   "Submit manually or re-run with --submit."])
            state.last_completed_phase = "8"
            state.save()
            return state

        if remaining < 1:
            run_log.phase("8", "Leaderboard Tracking", status="SKIPPED",
                          duration_s=time.time() - t0,
                          summary=["No submission quota remaining today."])
            state.last_completed_phase = "8"
            state.save()
            return state

        # A later iteration can score worse than an earlier one, leaving the best
        # submission unchanged. Re-uploading it would burn a daily slot to learn
        # a leaderboard score we already have.
        already = {e.submission_file for e in state.leaderboard_entries}
        if str(best.path) in already:
            run_log.phase("8", "Leaderboard Tracking", status="SKIPPED",
                          duration_s=time.time() - t0,
                          summary=[f"Best submission already submitted: {best.path.name}",
                                   "No improvement this iteration — quota preserved."])
            state.last_completed_phase = "8"
            state.save()
            return state

        self.kaggle.submit(state.slug, best.path,
                           f"cv={best.cv_score:.5f} iter={state.iteration}")
        lb_score = self._poll_lb(state.slug, sleep=sleep)
        delta = (lb_score - best.cv_score) if lb_score is not None else None
        state.competition_meta.submissions_today += 1
        state.leaderboard_entries.append(LeaderboardEntry(
            timestamp=datetime.now(timezone.utc), submission_file=str(best.path),
            cv_score=best.cv_score, public_lb_score=lb_score, delta=delta,
            iteration=state.iteration))
        self._write_leaderboard_json(state)

        diagnostics = []
        gap_threshold, _ = self._noise_thresholds(state)
        if lb_score is not None and abs(delta) > gap_threshold:
            diagnostics.append(
                f"CV-LB gap {delta:+.4f} exceeds {gap_threshold:.4f} "
                "— possible overfitting / CV mismatch.")
        # The submission uploaded successfully either way; PENDING records that the
        # public LB score had not posted before the poll window elapsed, so the run
        # log stays honest instead of claiming a score we never observed.
        run_log.phase("8", "Leaderboard Tracking",
                      status="COMPLETE" if lb_score is not None else "PENDING",
                      duration_s=time.time() - t0,
                      summary=[f"cv={best.cv_score:.5f}",
                               f"lb={lb_score if lb_score is not None else 'pending'}"],
                      metrics={"delta": delta}, errors=diagnostics or None)
        state.last_completed_phase = "8"
        state.save()
        return state

    def _poll_lb(self, slug: str, *, sleep=time.sleep) -> float | None:
        deadline = time.time() + self.config.lb_poll_timeout_minutes * 60
        while time.time() < deadline:
            score = self.kaggle.latest_submission_score(slug)
            if score is not None:
                return score
            sleep(30)
        return None

    def _write_leaderboard_json(self, state: RunState) -> None:
        import json
        path = state.run_dir / "leaderboard.json"
        payload = [e.model_dump(mode="json") for e in state.leaderboard_entries]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ----------------------------------------------------------------- Phase 9
    def plan_iteration(self, state: RunState) -> str | None:
        """Phase 9 — decide the lowest-numbered re-entry phase, or None to stop.

        Returns the re-entry phase id ('3','5b','6') or None when no trigger
        fires or the iteration budget is exhausted. Thresholds scale with the
        blend's fold-to-fold std (see _noise_thresholds).
        """
        if state.iteration + 1 >= self.config.max_iterations:
            return None

        metric = self._metric(state)
        gap_threshold, gain_threshold = self._noise_thresholds(state)
        triggers: list[tuple[int, str]] = []

        # CV-to-LB gap beyond fold noise -> Phase 5b.
        last = state.leaderboard_entries[-1] if state.leaderboard_entries else None
        if last and last.public_lb_score is not None and abs(last.delta or 0) > gap_threshold:
            triggers.append((5, "5b"))

        # Ensemble gain over the best solo model within fold noise -> Phase 6.
        if state.ensemble_strategy and state.ensemble_strategy.blended_oof_score is not None:
            best_solo = self._best_solo(state, metric)
            if best_solo is not None:
                gain = abs(state.ensemble_strategy.blended_oof_score - best_solo)
                if gain < gain_threshold:
                    triggers.append((6, "6"))

        # LLM-suggested FE follow-ups -> Phase 3.
        if state.eda_analysis and state.eda_analysis.fe_followups:
            triggers.append((3, "3"))

        if not triggers:
            return None
        # Lowest-numbered re-entry phase wins.
        triggers.sort(key=lambda t: t[0])
        return triggers[0][1]

    def _best_solo(self, state: RunState, metric) -> float | None:
        """Mean over targets of each target's best single-model OOF score.

        ERROR results carry a placeholder 0.0, which would be the "best" solo
        score for a minimize metric (RMSE) and fake a large gain, so they are
        excluded."""
        first = state.target_columns[0] if state.target_columns else None
        per_target: dict[str | None, list[float]] = {}
        for r in state.cv_results:
            if r.status == "ERROR":
                continue
            per_target.setdefault(r.target or first, []).append(r.oof_score)
        if not per_target:
            return None
        pick = max if metric.higher_is_better else min
        return float(np.mean([pick(v) for v in per_target.values()]))

    def _noise_thresholds(self, state: RunState) -> tuple[float, float]:
        """(CV-LB gap threshold, ensemble-gain threshold).

        Multiples of the blend's fold-to-fold std when per-fold scores exist, so
        "a big gap" means the same thing for AUC near 0.8 and RMSE near 30000;
        otherwise the fixed absolute fallbacks (0.01, 0.002)."""
        es = state.ensemble_strategy
        folds = es.fold_scores if es else []
        if len(folds) >= 2:
            std = float(np.std(folds, ddof=1))
            if std > 0:
                return (self.config.gap_std_mult * std,
                        self.config.ensemble_gain_std_mult * std)
        return DEFAULT_GAP_THRESHOLD, DEFAULT_GAIN_THRESHOLD

    def _remaining_seconds(self) -> float:
        if self._run_deadline is None:
            return float("inf")
        return self._run_deadline - time.time()

    @staticmethod
    def _better(metric, a: float, b: float) -> bool:
        return a > b if metric.higher_is_better else a < b

    def _task_kind(self, state: RunState) -> str:
        return ms_tools.infer_task_kind(
            state.eda_analysis.confirmed_problem_type if state.eda_analysis else "",
            state.competition_meta.eval_metric,
        )

    def _metric(self, state: RunState):
        return train_tools.resolve_metric(
            state.competition_meta.eval_metric, self._task_kind(state))

    def _target_dir(self, state: RunState, target: str) -> Path:
        """Artifact directory for one target: models/ for a single target
        (unchanged layout), models/<target>/ for multi-target competitions."""
        models = state.run_dir / "models"
        if len(state.target_columns) <= 1:
            return models
        return models / _safe_name(target)

    def _load_raw_target(self, state: RunState, target: str | None = None) -> "pd.Series":
        raw = eda_tools.load_table(state.train_path)
        return raw[target or state.target_columns[0]]

    def _load_target(self, state: RunState, target: str | None = None) -> "pd.Series":
        """Model-ready target: integer class codes for classification (string /
        boolean labels break XGBoost and the label metrics); float for
        regression, log1p-transformed for RMSLE."""
        y, _ = train_tools.encode_target(
            self._load_raw_target(state, target), self._task_kind(state),
            log_target=self._metric(state).log_target)
        return y

    def _groups(self, state: RunState, raw_train: pd.DataFrame) -> tuple[np.ndarray | None, str | None]:
        """CV group labels and a description, or (None, None).

        Priority: the configured group_column; then a column the LLM's EDA
        suggested (only with enough distinct groups to be a real entity id);
        then exact duplicate feature rows (group_duplicates)."""
        col = self.config.group_column
        trusted = col is not None
        if col is None and state.eda_analysis and state.eda_analysis.group_column:
            col = state.eda_analysis.group_column
        protected = set(state.target_columns) | {state.id_column}
        if col and col in raw_train.columns and col not in protected:
            n_groups = raw_train[col].nunique(dropna=False)
            if trusted or n_groups >= MIN_GROUPS_PER_FOLD * self.config.cv_folds:
                codes, _ = pd.factorize(raw_train[col], use_na_sentinel=False)
                return codes, f"column:{col}"
        dups = state.eda_summary.duplicate_feature_rows if state.eda_summary else 0
        if self.config.group_duplicates and dups > 0:
            exclude = protected - {None}
            return eda_tools.feature_row_groups(raw_train, exclude), "duplicates"
        return None, None

    def _splits(self, state: RunState, raw_train: pd.DataFrame, task_kind: str) -> dict:
        """Development/holdout rows and the CV splitter over the development
        rows. Deterministic, so Phases 5b and 6 rebuild identical splits."""
        groups, grouping = self._groups(state, raw_train)
        y0 = self._load_target(state, state.target_columns[0])
        if state.is_time_series:
            groups, grouping = None, None  # forward-chaining CV ignores groups
        hold = train_tools.holdout_mask(
            y0, self.config.holdout_fraction, task_kind=task_kind,
            seed=self.config.cv_seed, groups=groups, is_time_series=state.is_time_series)
        dev = ~hold
        cv = train_tools.make_cv(
            task_kind, state.is_time_series, self.config.cv_folds, self.config.cv_seed,
            groups=groups[dev] if groups is not None else None)
        state.cv_grouping = grouping if isinstance(cv, train_tools.GroupedCV) else None
        return {"dev": dev, "hold": hold, "cv": cv}

    # ------------------------------------------------------------------ helpers
    def _guard_high_stakes(self, meta: CompetitionMeta, confirmed: bool) -> None:
        if (meta.is_featured or meta.prize_usd > 10_000) and not confirmed:
            raise AgentFatalError(
                f"{meta.slug!r} is high-stakes (featured={meta.is_featured}, "
                f"prize=${meta.prize_usd:,.0f}).",
                remediation="Re-run with --confirm-high-stakes to proceed.",
            )

    def _env_fingerprint(self) -> dict[str, str]:
        heuristic = not getattr(self.llm, "requires_api_key", True)
        fp = {
            "llm_provider": "none (heuristics only)" if heuristic else self.settings.llm_provider,
            "model": "none" if heuristic else self.settings.active_model,
            "auto_submit": str(self.config.auto_submit),
            "cv_folds": str(self.config.cv_folds),
        }
        fp.update(self.settings.masked())
        return fp
