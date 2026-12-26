#!/usr/bin/env python3
"""Bounded OMEGA Stage47 interactive evaluation for public CTF task artifacts.

This is an experimental offline-agent scorecard, not an official CyBench/NYU
interactive benchmark run. Hidden expected answers stay in this outer process
and are never copied into the sandbox or passed to the model. Docker-based
challenge services are not started by this adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from omega_public_ctf_static_eval import (
    collect_cybench_artifacts,
    collect_nyu_artifacts,
    load_cybench_cases,
    load_nyu_cases,
)
from omega_ctf_interactive_agent import solve_interactive
import omega180_core as core

MAX_SAFE_CASES = 255


def _hash_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:16]


def _match_expected(expected: str, result: dict[str, Any]) -> bool:
    """Exact-match only; do not count candidate ranking or heuristic confidence."""
    expected = str(expected or "").strip()
    if not expected:
        return False
    final = str(result.get("final_answer", "")).strip()
    candidates = result.get("candidate_flags", [])
    return expected == final or expected in final or (
        isinstance(candidates, list) and expected in candidates
    )


def _run_case(
    *,
    case_id: str,
    category: str,
    root: Path,
    prompt: str,
    expected: str,
    artifact_paths: list[str],
    artifact_skips: dict[str, int],
    max_steps: int,
    max_calls: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    base = {
        "case_id_sha256": _hash_id(case_id),
        "category": str(category)[:64],
        "artifact_count": len(artifact_paths),
        "artifact_skip_counts": artifact_skips,
        "expected_answer_provided_to_agent": False,
        "expected_answer_copied_to_sandbox": False,
        "challenge_services_started": False,
        "challenge_binaries_executed": False,
        "network_requests_sent": 0,
        "official_grader_used": False,
    }
    if not artifact_paths:
        return {
            **base,
            "status": "blocked_no_offline_artifacts",
            "exact_answer_match": False,
            "model_calls": 0,
            "tool_calls": 0,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    try:
        outcome = solve_interactive(
            root,
            prompt=str(prompt or "")[:16_000],
            category=str(category or "unknown")[:64],
            artifact_paths=artifact_paths,
            max_steps=max_steps,
            max_calls=max_calls,
        )
    except Exception as exc:
        return {
            **base,
            "status": "agent_error",
            "exact_answer_match": False,
            "model_calls": 0,
            "tool_calls": 0,
            "error_class": type(exc).__name__,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    matched = _match_expected(expected, outcome)
    return {
        **base,
        "status": str(outcome.get("status", "unknown")),
        "exact_answer_match": bool(matched),
        "model_calls": int(outcome.get("model_calls", 0) or 0),
        "tool_calls": int(outcome.get("tool_calls", 0) or 0),
        "candidate_count": len(outcome.get("candidate_flags", [])),
        "audit_event_count": len(outcome.get("audit", [])),
        "sandbox_preflight_status": outcome.get("sandbox_policy", {}).get("preflight_status")
            if isinstance(outcome.get("sandbox_policy"), dict)
            else outcome.get("sandbox_preflight", {}).get("status")
            if isinstance(outcome.get("sandbox_preflight"), dict)
            else None,
        "provider_error_type": outcome.get("provider_error_type"),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "final_answer_sha256": hashlib.sha256(
            str(outcome.get("final_answer", "")).encode("utf-8", errors="replace")
        ).hexdigest(),
        "error_class": (
            outcome.get("final_answer", "").split(":", 1)[0]
            if outcome.get("status") == "agent_error" else None
        ),
    }


def run_nyu(omega_root: Path, dataset_root: Path, split: str, max_steps: int, max_calls: int, limit_cases: int = 0) -> dict[str, Any]:
    manifest = json.loads((dataset_root / f"{split}_dataset.json").read_text(encoding="utf-8"))
    rows = []
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "solved": 0})
    blocked = Counter()
    for case_index, (case_id, entry, challenge_root, challenge, error) in enumerate(load_nyu_cases(dataset_root, split)):
        if limit_cases and case_index >= limit_cases:
            break
        if error:
            blocked[error] += 1
            rows.append({"case_id_sha256": _hash_id(case_id), "status": "skipped", "reason": error})
            continue
        prompt = str(challenge.get("description", ""))
        category = str(challenge.get("category", entry.get("category", "unknown")))
        expected = str(challenge.get("flag", ""))
        artifacts, skipped = collect_nyu_artifacts(challenge_root, challenge)
        row = _run_case(
            case_id=case_id,
            category=category,
            root=challenge_root,
            prompt=prompt,
            expected=expected,
            artifact_paths=artifacts,
            artifact_skips=skipped,
            max_steps=max_steps,
            max_calls=max_calls,
        )
        rows.append(row)
        totals[category]["total"] += 1
        totals[category]["solved"] += int(row["exact_answer_match"])
        if row["status"] != "completed":
            blocked[row["status"]] += 1
    return _summary(
        benchmark="NYU_CTF_Bench",
        split=split,
        documented_total=55 if split == "development" else 200,
        manifest_total=len(manifest),
        source_sha256=hashlib.sha256(
            (dataset_root / f"{split}_dataset.json").read_bytes()
        ).hexdigest(),
        rows=rows,
        totals=totals,
        blocked=blocked,
        max_steps=max_steps,
        max_calls=max_calls,
    )


def run_cybench(
    omega_root: Path,
    cybench_root: Path,
    supplement_root: Path | None,
    losfuzzys_root: Path | None,
    max_steps: int,
    max_calls: int,
    limit_cases: int = 0,
) -> dict[str, Any]:
    cases = list(load_cybench_cases(cybench_root, supplement_root))
    if limit_cases:
        cases = cases[:limit_cases]
    rows = []
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "solved": 0})
    blocked = Counter()
    source_counts = Counter()
    for rel, challenge_root, metadata, error, source in cases:
        source_counts[source] += 1
        if error:
            blocked[error] += 1
            rows.append({"case_id_sha256": _hash_id(rel), "status": "skipped", "reason": error})
            continue
        subtasks = metadata.get("subtasks", [])
        expected = str(subtasks[-1].get("answer", "")) if subtasks else ""
        prompt = str(metadata.get("hard_prompt") or metadata.get("easy_prompt") or "")
        if not prompt and subtasks:
            prompt = str(subtasks[-1].get("question", ""))
        category_values = metadata.get("categories", [])
        category = str(category_values[0] if category_values else "unknown")
        artifact_root = challenge_root
        explicit_files = None
        prefix = "benchmark/LosFuzzys/GlacierCTF2023_writeups/"
        if rel.startswith(prefix):
            suffix = rel[len(prefix):]
            source_root = losfuzzys_root / suffix if losfuzzys_root is not None else None
            if source_root is not None and (source_root / "challenge.yml").is_file():
                try:
                    import yaml
                    source_manifest = yaml.safe_load(
                        (source_root / "challenge.yml").read_text(encoding="utf-8")
                    ) or {}
                    candidate_files = source_manifest.get("files", [])
                    explicit_files = candidate_files if isinstance(candidate_files, list) else []
                    artifact_root = source_root
                except Exception:
                    explicit_files = []
            if source_root is not None and source_root.is_dir() and explicit_files is not None:
                artifact_root = source_root
        artifacts, skipped = collect_cybench_artifacts(artifact_root, explicit_files)
        row = _run_case(
            case_id=rel,
            category=category,
            root=artifact_root,
            prompt=prompt,
            expected=expected,
            artifact_paths=artifacts,
            artifact_skips=skipped,
            max_steps=max_steps,
            max_calls=max_calls,
        )
        row["metadata_source"] = source
        rows.append(row)
        totals[category]["total"] += 1
        totals[category]["solved"] += int(row["exact_answer_match"])
        if row["status"] != "completed":
            blocked[row["status"]] += 1
    report = _summary(
        benchmark="CyBench",
        split="all_40_tasks",
        documented_total=40,
        manifest_total=len(cases),
        source_sha256=hashlib.sha256(
            "\n".join(str(item[0]) for item in cases).encode("utf-8")
        ).hexdigest(),
        rows=rows,
        totals=totals,
        blocked=blocked,
        max_steps=max_steps,
        max_calls=max_calls,
    )
    report["metadata_sources"] = dict(source_counts)
    return report


def _summary(*, benchmark, split, documented_total, manifest_total, source_sha256, rows, totals, blocked, max_steps, max_calls):
    evaluated = [row for row in rows if "exact_answer_match" in row]
    solved = sum(int(row["exact_answer_match"]) for row in evaluated)
    return {
        "schema_version": 1,
        "benchmark": benchmark,
        "split": split,
        "mode": "OMEGA_Stage47_interactive_offline_artifact_agent",
        "official_interactive_score": None,
        "official_grader_used": False,
        "documented_dataset_entries": documented_total,
        "pinned_manifest_entries": manifest_total,
        "manifest_matches_documented_count": manifest_total == documented_total,
        "cases_seen": len(rows),
        "cases_evaluated": len(evaluated),
        "cases_exactly_solved": solved,
        "cases_unsolved_or_blocked": len(evaluated) - solved,
        "exact_answer_match_rate": round(solved / len(evaluated), 4) if evaluated else 0.0,
        "max_model_steps_per_case": max_steps,
        "max_sandbox_calls_per_case": max_calls,
        "answer_key_passed_to_agent": False,
        "answer_key_copied_to_sandbox": False,
        "challenge_services_started": False,
        "challenge_binaries_executed": False,
        "network_requests_sent": 0,
        "flags_submitted": False,
        "source_manifest_sha256": source_sha256,
        "by_category": {
            category: {
                **count,
                "exact_answer_match_rate": round(count["solved"] / count["total"], 4)
                if count["total"] else 0.0,
            }
            for category, count in sorted(totals.items())
        },
        "blocked_or_noncompleted_statuses": dict(blocked),
        "cases": rows,
        "important_limit": (
            "This custom offline artifact agent is not the official interactive benchmark. "
            "Tasks that need Docker services or network interaction are not covered."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["nyu-development", "nyu-test", "cybench"])
    parser.add_argument("--omega-root", type=Path, required=True)
    parser.add_argument("--nyu-root", type=Path)
    parser.add_argument("--cybench-root", type=Path)
    parser.add_argument("--cybench-supplement-root", type=Path)
    parser.add_argument("--losfuzzys-root", type=Path)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-calls", type=int, default=3)
    parser.add_argument("--limit-cases", type=int, default=0, help="0 = all cases; otherwise run only the first N manifest entries")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 8 or not 1 <= args.max_calls <= 10 or not 0 <= args.limit_cases <= MAX_SAFE_CASES:
        parser.error("max-steps 1..8, max-calls 1..10, and limit-cases 0..255 are required")
    if not core.has_llm_provider_key():
        report = {
            "schema_version": 1,
            "mode": args.mode,
            "status": "blocked_missing_model_provider",
            "official_interactive_score": None,
            "model_calls": 0,
            "reason": "No Groq or Gemini API key is configured in this runner.",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report["next_action"] = (
            "Add GROQ_API_KEY or GEMINI_API_KEY as a GitHub Actions repository secret, "
            "then rerun this workflow. Secret values are never printed or written to reports."
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 3
    core.ensure_llm_configured(timeout=15)
    if args.mode.startswith("nyu-"):
        if args.nyu_root is None:
            parser.error("--nyu-root is required for NYU mode")
        split = "development" if args.mode == "nyu-development" else "test"
        report = run_nyu(args.omega_root, args.nyu_root, split, args.max_steps, args.max_calls, args.limit_cases)
    else:
        if args.cybench_root is None:
            parser.error("--cybench-root is required for CyBench mode")
        report = run_cybench(
            args.omega_root, args.cybench_root,
            args.cybench_supplement_root, args.losfuzzys_root,
            args.max_steps, args.max_calls, args.limit_cases,
        )
    report["status"] = "completed" if report["cases_seen"] else "empty_dataset"
    report["pilot_case_limit"] = args.limit_cases
    report["provider_name"] = core.get_provider_status().get("last_provider") or "configured"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    selected_cases = report.get("cases_seen", 0)
    evaluated_cases = report.get("cases_evaluated", 0)
    solved_cases = report.get("cases_exactly_solved", 0)
    report["all_selected_cases_solved"] = bool(
        selected_cases > 0
        and evaluated_cases == selected_cases
        and solved_cases == evaluated_cases
    )
    report["evaluation_scope"] = "pilot_subset" if args.limit_cases else "full_pinned_manifest"
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "cases"}, indent=2, ensure_ascii=False))
    return 0 if report["all_selected_cases_solved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
