from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping

import pandas as pd
try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional UI.
    tqdm = None

from qbm.train import apply_overrides, load_config, run_simulation, save_outputs


METHOD_LABELS = {
    "s3_only": "S3/MEV only",
    "s3_strongq": "S3 + StrongQ",
    "s3_qbm_strongq": "S3 + StrongQ + old QBM-style gate",
    "s3_qrkw_strongq": "S3 + StrongQ + QRKW",
}


def _numeric_mean(df: pd.DataFrame, column: str) -> float:
    series = pd.to_numeric(df.get(column, pd.Series(dtype=float)), errors="coerce").dropna()
    if series.empty:
        return float("nan")
    return float(series.mean())


def _numeric_last(df: pd.DataFrame, column: str) -> float:
    series = pd.to_numeric(df.get(column, pd.Series(dtype=float)), errors="coerce").dropna()
    if series.empty:
        return float("nan")
    return float(series.iloc[-1])


def _bool_mask(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df.get(column, pd.Series(dtype=float)), errors="coerce").fillna(0.0) > 0.0


def _prepare_cfg(
    cfg_path: str,
    *,
    pipeline_mode: str,
    attack_id: str,
    scenario: str,
    seed: int | None,
    max_windows: int | None,
    disable_calibration_save: bool = False,
    project_overrides: Mapping[str, str] | None = None,
) -> Dict[str, Any]:
    cfg = load_config(cfg_path)
    if project_overrides:
        cfg.setdefault("project", {})
        for key, value in project_overrides.items():
            if value:
                cfg["project"][key] = str(value)
    cfg = apply_overrides(cfg, scenario=scenario, attack_id=attack_id, verifier_impl="s3_mev", seed=seed)
    cfg.setdefault("verification", {})
    cfg["verification"]["pipeline_mode"] = str(pipeline_mode).strip().lower()
    if disable_calibration_save:
        cfg["verification"]["qbm_save_calibration"] = False
    cfg.setdefault("experiments", {})
    cfg["experiments"]["enable_injection"] = str(attack_id).upper() != "A0"
    cfg["experiments"]["attack_id"] = str(attack_id).upper()
    if max_windows is not None and str(attack_id).upper() != "A0":
        iw = cfg["experiments"].setdefault("injection_window", {})
        start_w = int(iw.get("start_window", 0))
        end_w = int(iw.get("end_window", 0))
        if start_w >= int(max_windows) or end_w <= start_w:
            new_start = max(5, int(max_windows * 0.35))
            new_end = max(new_start + 1, int(max_windows * 0.75))
            iw["start_window"] = new_start
            iw["end_window"] = new_end
    return cfg


def _iter_progress(items: List[Any], *, desc: str, enabled: bool):
    if enabled and tqdm is not None:
        return tqdm(items, total=len(items), desc=desc, dynamic_ncols=True)
    return items


def _row_from_result(
    *,
    sim_df: pd.DataFrame,
    summary: Any,
    pipeline_mode: str,
    paths: Dict[str, str],
) -> Dict[str, Any]:
    veto_mask = _bool_mask(sim_df, "qbm_stage2_veto")
    qrkw_veto_mask = _bool_mask(sim_df, "qrkw_stage2_veto")
    malicious_mask = _bool_mask(sim_df, "malicious_visible")
    benign_mask = ~malicious_mask

    return {
        "scenario": summary.scenario,
        "attack_id": summary.attack_id,
        "method": METHOD_LABELS.get(pipeline_mode, pipeline_mode),
        "pipeline_mode": pipeline_mode,
        "verifier_name": summary.verifier_name,
        "gray_rate": _numeric_mean(sim_df, "gray_zone_flag"),
        "strongq_called_rate": _numeric_mean(sim_df, "strongq_called"),
        "stage2_shadow_mean": _numeric_mean(sim_df, "q_score_shadow"),
        "stage2_score_mean": _numeric_mean(sim_df, "q_score"),
        "stage2_veto_rate": _numeric_mean(sim_df, "qbm_stage2_veto"),
        "stage2_veto_count": int(veto_mask.sum()),
        "stage2_benign_veto_count": int((veto_mask & benign_mask).sum()),
        "stage2_malicious_veto_count": int((veto_mask & malicious_mask).sum()),
        "qrkw_veto_count": int(qrkw_veto_mask.sum()),
        "qrkw_benign_veto_count": int((qrkw_veto_mask & benign_mask).sum()),
        "qrkw_malicious_veto_count": int((qrkw_veto_mask & malicious_mask).sum()),
        "stage2_threshold_final": _numeric_last(sim_df, "qbm_threshold"),
        "qrkw_threshold_final": _numeric_last(sim_df, "qrkw_threshold"),
        "qrkw_kernel_topk_mean": _numeric_mean(sim_df, "qrkw_kernel_topk_mean"),
        "qrkw_num_prototypes": _numeric_last(sim_df, "qrkw_num_prototypes"),
        "asr": float(summary.asr),
        "ftr": float(summary.ftr),
        "tcp": float(summary.tcp),
        "ttd_windows": float(summary.ttd_windows),
        "processed_tps_mean": float(summary.processed_tps_mean),
        "latency_ms_mean": float(summary.latency_ms_mean),
        **paths,
    }


def _run_one(spec: Dict[str, Any]) -> Dict[str, Any]:
    cfg = _prepare_cfg(
        spec["cfg_path"],
        pipeline_mode=spec["pipeline_mode"],
        attack_id=spec["attack_id"],
        scenario=spec["scenario"],
        seed=spec["seed"],
        max_windows=spec["max_windows"],
        disable_calibration_save=bool(spec.get("disable_calibration_save", False)),
        project_overrides=spec.get("project_overrides", {}),
    )
    sim_df, summary = run_simulation(
        cfg,
        max_windows=spec["max_windows"],
        progress=bool(spec.get("inner_progress", False)),
    )
    return {
        "run_index": int(spec["run_index"]),
        "cfg": cfg,
        "pipeline_mode": spec["pipeline_mode"],
        "sim_df": sim_df,
        "summary": summary,
    }


def run_remake_eval(
    cfg_path: str,
    *,
    pipeline_modes: List[str],
    attack_ids: List[str],
    scenario: str,
    max_windows: int | None,
    seed: int | None,
    progress: bool = True,
    jobs: int = 1,
    project_overrides: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    specs: List[Dict[str, Any]] = []
    for pipeline_mode in pipeline_modes:
        for attack_id in attack_ids:
            specs.append(
                {
                    "run_index": len(specs),
                    "cfg_path": cfg_path,
                    "pipeline_mode": pipeline_mode,
                    "attack_id": attack_id,
                    "scenario": scenario,
                    "max_windows": max_windows,
                    "seed": seed,
                    "project_overrides": dict(project_overrides or {}),
                    "inner_progress": progress and int(jobs) <= 1,
                    "disable_calibration_save": int(jobs) > 1,
                }
            )

    rows_by_index: Dict[int, Dict[str, Any]] = {}
    jobs = max(1, int(jobs))
    if jobs <= 1:
        for spec in _iter_progress(specs, desc="main experiments", enabled=progress):
            result = _run_one(spec)
            cfg = result["cfg"]
            sim_df = result["sim_df"]
            summary = result["summary"]
            paths = save_outputs(cfg, sim_df, summary)
            rows_by_index[int(result["run_index"])] = _row_from_result(
                sim_df=sim_df,
                summary=summary,
                pipeline_mode=str(result["pipeline_mode"]),
                paths=paths,
            )
            print(
                f"method={result['pipeline_mode']} attack={summary.attack_id} "
                f"ASR={summary.asr:.4f} FTR={summary.ftr:.4f} TCP={summary.tcp:.4f}"
            )
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            future_to_spec = {executor.submit(_run_one, spec): spec for spec in specs}
            futures = list(future_to_spec)
            if progress and tqdm is not None:
                futures_iter = tqdm(as_completed(futures), total=len(futures), desc="main experiments", dynamic_ncols=True)
            else:
                futures_iter = as_completed(futures)
            for future in futures_iter:
                result = future.result()
                cfg = result["cfg"]
                sim_df = result["sim_df"]
                summary = result["summary"]
                paths = save_outputs(cfg, sim_df, summary)
                rows_by_index[int(result["run_index"])] = _row_from_result(
                    sim_df=sim_df,
                    summary=summary,
                    pipeline_mode=str(result["pipeline_mode"]),
                    paths=paths,
                )
                print(
                    f"method={result['pipeline_mode']} attack={summary.attack_id} "
                    f"ASR={summary.asr:.4f} FTR={summary.ftr:.4f} TCP={summary.tcp:.4f}"
                )

    rows = [rows_by_index[i] for i in sorted(rows_by_index)]
    out = pd.DataFrame(rows)
    base_cfg = load_config(cfg_path)
    if project_overrides:
        base_cfg.setdefault("project", {}).update({k: v for k, v in project_overrides.items() if v})
    results_dir = Path(base_cfg.get("project", {}).get("results_dir", "results"))
    out_path = results_dir / "tables" / "qrkw_remake_pipeline_eval.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"saved: {out_path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate remake pipelines: S3, StrongQ, old QBM gate, and QRKW.")
    parser.add_argument("--config", default="configs/experiments/qrkw_remake.yaml", help="Path to configuration yaml.")
    parser.add_argument("--scenario", default="S3", help="Scenario to run. Default: S3")
    parser.add_argument(
        "--pipeline-modes",
        default="s3_only,s3_strongq,s3_qbm_strongq,s3_qrkw_strongq",
        help="Comma-separated pipeline modes.",
    )
    parser.add_argument("--attack-ids", default="A0,A4P,A5", help="Comma-separated attack ids.")
    parser.add_argument("--max-windows", type=int, default=300, help="Run first N windows.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel experiment workers. Default: 1.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    parser.add_argument("--processed-dir", default=None, help="Override project.processed_dir.")
    parser.add_argument("--results-dir", default=None, help="Override project.results_dir.")
    parser.add_argument("--artifacts-dir", default=None, help="Override project.artifacts_dir.")
    parser.add_argument("--port", default=None, help="Override project.port; defaults to processed directory name when provided.")
    args = parser.parse_args()

    pipeline_modes = [item.strip().lower() for item in str(args.pipeline_modes).split(",") if item.strip()]
    attack_ids = [item.strip().upper() for item in str(args.attack_ids).split(",") if item.strip()]
    project_overrides: Dict[str, str] = {}
    if args.processed_dir:
        project_overrides["processed_dir"] = str(args.processed_dir)
        project_overrides["port"] = str(args.port or Path(str(args.processed_dir)).name)
    elif args.port:
        project_overrides["port"] = str(args.port)
    if args.results_dir:
        project_overrides["results_dir"] = str(args.results_dir)
    if args.artifacts_dir:
        project_overrides["artifacts_dir"] = str(args.artifacts_dir)
    run_remake_eval(
        cfg_path=args.config,
        pipeline_modes=pipeline_modes,
        attack_ids=attack_ids,
        scenario=str(args.scenario).upper(),
        max_windows=args.max_windows,
        seed=args.seed,
        progress=not bool(args.no_progress),
        jobs=max(1, int(args.jobs)),
        project_overrides=project_overrides,
    )


if __name__ == "__main__":
    main()
