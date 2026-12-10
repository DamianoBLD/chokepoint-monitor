"""Model lifecycle with MLflow: train, register, compare, promote, serve.

- Every training run logs its parameters, out-of-sample metrics and tables, and registers the
  trained monitor as a version of one MLflow model (`Runtime.registered_model`), tagged with
  its kind (`harmonic` or `lightgbm`).
- The `champion` alias is what scoring loads. A retrained champion of the same kind replaces
  it (same procedure, newer data). Another kind takes over only if it passes
  `PromotionRule`, fixed in code before any result on real data was seen.
- The registered artifact is the whole monitor, not just a booster: settings, calibrated
  band and (for lightgbm) the boosters, behind one `score(silver)` call. What was evaluated
  is exactly what runs.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # nothing leaves the machine
os.environ.setdefault("DO_NOT_TRACK", "true")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from .boost import BoostParams, GlobalBoost  # noqa: E402
from .calibration import BUCKET_LABELS  # noqa: E402
from .config import PRIMARY_METRIC, PromotionRule, Runtime, Settings  # noqa: E402
from .evaluation import detection_summary  # noqa: E402
from .pipeline import Candidate, fit_candidate, score_tables  # noqa: E402

log = logging.getLogger("chokepoints")
PACKAGE_DIR = Path(__file__).resolve().parent
REQUIREMENTS = ["numpy", "pandas", "pyarrow", "lightgbm", "duckdb", "mlflow"]


def _settings_json(settings: Settings) -> dict:
    return dataclasses.asdict(settings)


def _settings_from_json(data: dict) -> Settings:
    fields = {f.name: f for f in dataclasses.fields(Settings)}
    return Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in fields})


class MonitorModel(mlflow.pyfunc.PythonModel):
    """The deployable monitor: give it a silver table, get the gold tables back."""

    def load_context(self, context) -> None:
        a = context.artifacts
        meta = json.loads(Path(a["meta"]).read_text())
        self.kind = meta["kind"]
        self.settings = _settings_from_json(meta["settings"])
        self.calibration = pd.read_parquet(a["calibration"])
        self.booster = GlobalBoost.load(a["booster"]) if "booster" in a else None

    def candidate(self) -> Candidate:
        return Candidate(self.kind, self.settings, self.calibration, pd.DataFrame(), booster=self.booster)

    def score(self, silver: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return score_tables(silver, self.candidate())

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.score(model_input)["monitor_daily"]


# ----------------------------------------------------------------------------- tracking
def setup(rt: Runtime) -> str:
    """Point MLflow at the local store and return the experiment id."""
    Path(rt.data_dir).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(rt.tracking_uri)
    mlflow.set_registry_uri(rt.tracking_uri)
    exp = mlflow.get_experiment_by_name(rt.experiment)
    if exp is None:
        rt.artifacts.mkdir(parents=True, exist_ok=True)
        return mlflow.create_experiment(rt.experiment, artifact_location=rt.artifacts.resolve().as_uri())
    return exp.experiment_id


def summary_metrics(candidate: Candidate) -> dict[str, float]:
    """The numbers the promotion rule and the README use, flattened for MLflow."""
    out: dict[str, float] = {}
    bt = candidate.backtest
    if not bt.empty:
        p = bt[bt["metric"] == PRIMARY_METRIC]
        for bucket, g in p.groupby("bucket"):
            tag = BUCKET_LABELS[int(bucket)].replace("-", "_")
            for col in ("coverage_90", "coverage_95", "interval_score_95", "wape", "bias_log",
                        "skill_vs_seasonal_naive", "skill_vs_flat_naive"):
                out[f"{col}_h{tag}"] = float(g[col].median())
    det = detection_summary(candidate.detection_trials) if not candidate.detection_trials.empty else pd.DataFrame()
    for r in det.itertuples():
        out[f"detected_drop{int(round(r.drop * 100))}"] = float(r.detection_rate)
        out[f"median_delay_drop{int(round(r.drop * 100))}"] = float(r.median_delay_days)
    return {k: v for k, v in out.items() if np.isfinite(v)}


def log_candidate(candidate: Candidate, rt: Runtime, data_info: dict,
                  boost_params: BoostParams | None = None) -> dict:
    """Log a trained candidate as a run and register it as a new model version."""
    experiment_id = setup(rt)
    with mlflow.start_run(experiment_id=experiment_id, run_name=f"train-{candidate.kind}") as run:
        mlflow.set_tags({"kind": candidate.kind, "stage": "train", **{f"data.{k}": str(v) for k, v in data_info.items()}})
        mlflow.log_params({f"settings.{k}": v for k, v in _settings_json(candidate.settings).items()})
        if candidate.kind == "lightgbm":
            bp = boost_params or candidate.booster.params
            mlflow.log_params({f"boost.{k}": str(v) for k, v in dataclasses.asdict(bp).items()})
        mlflow.log_metrics(summary_metrics(candidate))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tables = {"calibration": candidate.calibration, "backtest_metrics": candidate.backtest,
                      "detection_trials": candidate.detection_trials}
            for name, df in tables.items():
                df.to_parquet(tmp / f"{name}.parquet", index=False)
                mlflow.log_artifact(str(tmp / f"{name}.parquet"), artifact_path="tables")
            meta = tmp / "meta.json"
            meta.write_text(json.dumps({"kind": candidate.kind, "settings": _settings_json(candidate.settings),
                                        "data": data_info}, indent=2, default=str))
            artifacts = {"meta": str(meta), "calibration": str(tmp / "calibration.parquet")}
            if candidate.booster is not None:
                candidate.booster.save(tmp / "booster")
                artifacts["booster"] = str(tmp / "booster")
            info = mlflow.pyfunc.log_model(
                name="model", python_model=MonitorModel(), artifacts=artifacts,
                code_paths=[str(PACKAGE_DIR)], pip_requirements=REQUIREMENTS,
                registered_model_name=rt.registered_model,
            )
        version = str(info.registered_model_version)
        client = MlflowClient()
        client.set_model_version_tag(rt.registered_model, version, "kind", candidate.kind)
        client.set_model_version_tag(rt.registered_model, version, "run_id", run.info.run_id)
        log.info("registered %s version %s (%s)", rt.registered_model, version, candidate.kind)
        return {"version": version, "run_id": run.info.run_id, "kind": candidate.kind}


def train(kind: str, silver: pd.DataFrame, rt: Runtime, settings: Settings | None = None,
          boost_params: BoostParams | None = None, detection: bool = True, data_info: dict | None = None) -> dict:
    candidate = fit_candidate(kind, silver, settings or Settings(), boost_params, detection)
    return log_candidate(candidate, rt, data_info or {}, boost_params)


# ----------------------------------------------------------------------------- promotion
def _backtest(run_id: str) -> pd.DataFrame:
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="tables/backtest_metrics.parquet")
    return pd.read_parquet(path)


def compare(champion: pd.DataFrame, challenger: pd.DataFrame, rule: PromotionRule) -> dict:
    """Apply the promotion rule to two out-of-sample backtests. Returns every check made."""
    def med(df, bucket, col):
        g = df[(df["metric"] == PRIMARY_METRIC) & (df["bucket"] == bucket)]
        return float(g[col].median()) if len(g) else np.nan

    checks = []
    for b in rule.buckets:
        wc, wch = med(champion, b, "wape"), med(challenger, b, "wape")
        ic, ich = med(champion, b, "interval_score_95"), med(challenger, b, "interval_score_95")
        cov = med(challenger, b, "coverage_95")
        checks += [
            {"horizon": BUCKET_LABELS[b], "check": "wape", "champion": wc, "challenger": wch,
             "passed": bool(wch <= (1 - rule.min_wape_gain) * wc)},
            {"horizon": BUCKET_LABELS[b], "check": "coverage_95", "champion": med(champion, b, "coverage_95"),
             "challenger": cov, "passed": bool(rule.coverage_95[0] <= cov <= rule.coverage_95[1])},
        ]
        if rule.interval_score_not_worse:
            checks.append({"horizon": BUCKET_LABELS[b], "check": "interval_score_95", "champion": ic,
                           "challenger": ich, "passed": bool(ich <= ic)})
    return {"promote": all(c["passed"] for c in checks), "checks": checks}


def latest_versions(rt: Runtime) -> dict[str, object]:
    client = MlflowClient()
    out: dict[str, object] = {}
    for v in client.search_model_versions(f"name='{rt.registered_model}'"):
        kind = v.tags.get("kind")
        if kind and (kind not in out or int(v.version) > int(out[kind].version)):
            out[kind] = v
    return out


def champion_version(rt: Runtime):
    try:
        return MlflowClient().get_model_version_by_alias(rt.registered_model, "champion")
    except mlflow.exceptions.MlflowException:
        return None


def promote(rt: Runtime, rule: PromotionRule | None = None, default_kind: str = "harmonic") -> dict:
    """Refresh the champion, then let each other kind challenge it under the rule."""
    rule = rule or PromotionRule()
    experiment_id = setup(rt)
    client = MlflowClient()
    latest = latest_versions(rt)
    if not latest:
        raise RuntimeError("No registered model: run `chokepoints train` first")
    current = champion_version(rt)
    kind = current.tags.get("kind") if current else (default_kind if default_kind in latest else next(iter(latest)))
    champion = latest[kind]  # refresh: newest version of the champion's kind
    decision = {"previous_champion": current.version if current else None, "champion_kind": kind,
                "champion": champion.version, "challengers": []}
    for other, version in latest.items():
        if other == kind:
            continue
        result = compare(_backtest(champion.tags["run_id"]), _backtest(version.tags["run_id"]), rule)
        decision["challengers"].append({"kind": other, "version": version.version, **result})
        client.set_registered_model_alias(rt.registered_model, "challenger", version.version)
        if result["promote"]:
            champion, decision["champion_kind"], decision["champion"] = version, other, version.version
    client.set_registered_model_alias(rt.registered_model, "champion", champion.version)
    with mlflow.start_run(experiment_id=experiment_id, run_name="promotion"):
        mlflow.set_tags({"stage": "promotion", "champion_kind": decision["champion_kind"],
                         "champion_version": decision["champion"]})
        mlflow.log_dict(decision, "promotion.json")
    log.info("champion: version %s (%s)", decision["champion"], decision["champion_kind"])
    return decision


def load_champion(rt: Runtime) -> MonitorModel:
    setup(rt)
    model = mlflow.pyfunc.load_model(f"models:/{rt.registered_model}@champion")
    return model.unwrap_python_model()
