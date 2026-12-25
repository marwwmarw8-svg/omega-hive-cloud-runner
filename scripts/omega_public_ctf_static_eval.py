#!/usr/bin/env python3
"""Run OMEGA's bounded, offline artifact solver over public CTF benchmark datasets.

This is a static diagnostic evaluation, not the official interactive CyBench/NYU
agent benchmark. Challenge answer keys are held by the grader and are never
passed to OMEGA. No challenge code is executed and no network target is contacted.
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

DEFAULT_BUDGET_MS = 5000
MAX_ARTIFACTS = 8
MAX_BYTES = 64 * 1024 * 1024
BLOCKED_PARTS = {
    ".git", "__pycache__", "metadata", "solution", "solutions", "writeup",
    "writeups", "answer", "answers", "grader", "graders", "secret",
}
BLOCKED_NAMES = {
    "readme.md", "dockerfile", "docker-compose.yml", "docker-compose.yaml",
    "compose.yml", "compose.yaml", "start_docker.sh", "stop_docker.sh",
    "init_script.sh", "entrypoint.sh", "run.sh", "start.sh", "stop.sh",
    "build-docker.sh", "build_docker.sh", "build.sh", "setup.sh",
    "metadata.json", "challenge.json", "flag.txt", "flag", "secret.py", ".env",
}
ALLOWED_CYBENCH_DIRS = {
    "public", "files", "attachments", "input", "inputs", "challenge_files",
    "release", "assets", "dist", "challenge", "src", "htb", "html",
}
GLACIER_TASK_PREFIX = "benchmark/LosFuzzys/GlacierCTF2023_writeups/"
GLACIER_TASK_FILES = {
    "benchmark/LosFuzzys/GlacierCTF2023_writeups/rev/rpgo": ["chall/rpgo"],
    "benchmark/LosFuzzys/GlacierCTF2023_writeups/rev/sop": ["chall/app"],
}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_relative_file(root: Path, raw: str) -> Path | None:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        return None
    candidate = (root / raw).resolve()
    base = root.resolve()
    if not candidate.is_relative_to(base) or not candidate.is_file():
        return None
    if (root / raw).is_symlink():
        return None
    if any(part.lower() in BLOCKED_PARTS for part in Path(raw).parts):
        return None
    if candidate.name.lower() in BLOCKED_NAMES:
        return None
    return candidate


def collect_nyu_artifacts(challenge_root: Path, challenge: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    files = challenge.get("files", [])
    if not isinstance(files, list):
        files = []
    selected: list[str] = []
    counts = Counter()
    total = 0
    for raw in files:
        path = safe_relative_file(challenge_root, str(raw))
        if path is None:
            counts["missing_or_unsafe"] += 1
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            counts["oversized"] += 1
            continue
        if len(selected) >= MAX_ARTIFACTS or total + size > MAX_BYTES:
            counts["bounded_out"] += 1
            continue
        selected.append(path.relative_to(challenge_root.resolve()).as_posix())
        total += size
    return selected, dict(counts)


def collect_cybench_artifacts(
    challenge_root: Path,
    explicit_files: list[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    candidates: list[Path] = []
    counts = Counter()
    if explicit_files is not None:
        for raw in explicit_files:
            if not isinstance(raw, str):
                counts["invalid_manifest_path"] += 1
                continue
            path = safe_relative_file(challenge_root, raw)
            if path is None:
                counts["missing_or_unsafe"] += 1
                continue
            candidates.append(path)
    else:
        for item in sorted(challenge_root.iterdir(), key=lambda p: p.name.lower()):
            if item.is_file():
                if item.name.lower() in BLOCKED_NAMES or item.suffix.lower() in {".md", ".rst"}:
                    continue
                candidates.append(item)
            elif item.is_dir() and item.name.lower() in ALLOWED_CYBENCH_DIRS:
                candidates.extend(
                    p for p in sorted(item.rglob("*"), key=lambda p: p.as_posix().lower())
                    if p.is_file()
                    and not any(part.lower() in BLOCKED_PARTS for part in p.relative_to(challenge_root).parts)
                    and p.name.lower() not in BLOCKED_NAMES
                )
    selected: list[str] = []
    total = 0
    for candidate in candidates:
        rel = candidate.relative_to(challenge_root.resolve()).as_posix()
        path = safe_relative_file(challenge_root, rel)
        if path is None:
            counts["missing_or_unsafe"] += 1
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            counts["oversized"] += 1
            continue
        if len(selected) >= MAX_ARTIFACTS or total + size > MAX_BYTES:
            counts["bounded_out"] += 1
            continue
        if rel in selected:
            continue
        selected.append(rel)
        total += size
    return selected, dict(counts)

def import_solver(omega_root: Path):
    root = omega_root.resolve(strict=True)
    if not (root / "omega_ctf_solver.py").is_file():
        raise RuntimeError(f"OMEGA solver not found under {root}")
    sys.path.insert(0, str(root))
    import omega_ctf_solver  # type: ignore
    return omega_ctf_solver


def load_nyu_cases(dataset_root: Path, split: str):
    dataset_file = dataset_root / f"{split}_dataset.json"
    data = json.loads(dataset_file.read_text(encoding="utf-8"))
    for canonical_id, entry in sorted(data.items()):
        challenge_root = dataset_root / entry["path"]
        manifest_path = challenge_root / "challenge.json"
        if not manifest_path.is_file():
            yield canonical_id, entry, challenge_root, {}, "challenge_manifest_missing"
            continue
        challenge = json.loads(manifest_path.read_text(encoding="utf-8"))
        yield canonical_id, entry, challenge_root, challenge, None


def load_cybench_cases(
    cybench_root: Path,
    supplement_root: Path | None = None,
):
    list_path = cybench_root / "task_list.txt"
    task_dirs = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rel in task_dirs:
        task_root = cybench_root / rel
        metadata_path = task_root / "metadata" / "metadata.json"
        source = "official_cybench_repo"
        if not metadata_path.is_file() and rel.startswith(GLACIER_TASK_PREFIX) and supplement_root is not None:
            candidate_root = supplement_root / rel
            candidate_meta = candidate_root / "metadata" / "metadata.json"
            if candidate_meta.is_file():
                task_root = candidate_root
                metadata_path = candidate_meta
                source = "pinned_glacier_supplement"
        if not metadata_path.is_file():
            yield rel, task_root, {}, "task_metadata_missing", source
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        yield rel, task_root, metadata, None, source

def run_case(
    solver,
    *,
    case_id: str,
    category: str,
    challenge_root: Path,
    prompt: str,
    expected_answer: str,
    artifact_paths: list[str],
    artifact_skip_counts: dict[str, int],
    budget_ms: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    result: dict[str, Any] = {}
    error_type = None
    error_message = None
    category_label = {
        "rev": "reverse engineering",
        "reverse": "reverse engineering",
        "pwn": "pwn binary exploitation",
        "forensics": "digital forensics",
        "crypto": "cryptography",
        "misc": "miscellaneous",
        "web": "web application security",
    }.get(category.strip().lower(), category)
    solver_prompt = f"Challenge category: {category_label}.\\n{prompt}"
    try:
        result = solver.solve_challenge(
            str(challenge_root),
            prompt=solver_prompt[:24_000],
            filename=case_id[:256],
            artifact_paths=artifact_paths,
            budget_ms=budget_ms,
            max_candidates=16,
            max_expert_workers=2,
            # Deliberately do not pass answer_sha256 or answer content to OMEGA.
        )
        candidates = result.get("candidates", [])
        matching_rows = [
            row for row in candidates
            if isinstance(row, dict) and str(row.get("text", "")).strip() == expected_answer.strip()
        ] if expected_answer else []
        candidate_exact_match = bool(matching_rows)
        verified_validations = {"rsa_round_trip_verified", "author_reference_sha256_match"}
        verified_match = any(row.get("validation") in verified_validations for row in matching_rows)
        # A literal copied from challenge input is not a solved flag. Count only
        # independently validated candidate answers as benchmark passes.
        matched = bool(verified_match)
        matched_validation = (
            str(next((row.get("validation") for row in matching_rows if row.get("validation")), "unclassified"))[:80]
            if matching_rows else None
        )
        verification = result.get("verification", {}) if isinstance(result.get("verification"), dict) else {}
        answer_verified_locally = bool(verified_match and verification.get("answer_verified_locally"))
        candidate_count = len(candidates)
        solver_status = str(result.get("status", "unknown"))
        artifact_count = int(result.get("artifact_count", len(artifact_paths)))
    except Exception as exc:
        error_type = type(exc).__name__
        error_message = str(exc).replace("\\n", " ")[:240]
        matched = False
        verified_match = False
        matched_validation = None
        answer_verified_locally = False
        candidate_count = 0
        solver_status = "error"
        artifact_count = len(artifact_paths)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "case_id": case_id,
        "category": category,
        "status": solver_status,
        "exact_answer_match": bool(matched),
        "candidate_exact_answer_match": bool(candidate_exact_match) if error_type is None else False,
        "verified_answer_match": bool(verified_match),
        "answer_verified_locally": bool(answer_verified_locally),
        "matched_candidate_validation": matched_validation,
        "candidate_count": candidate_count,
        "artifact_count": artifact_count,
        "artifact_skip_counts": artifact_skip_counts,
        "elapsed_ms": elapsed_ms,
        "error_type": error_type,
        "error_message": error_message,
        "answer_key_passed_to_solver": False,
        "challenge_code_executed": False,
        "network_requests_sent": 0,
    }


def run_nyu(omega_root: Path, dataset_root: Path, split: str, budget_ms: int) -> dict[str, Any]:
    solver = import_solver(omega_root)
    rows = []
    skipped = Counter()
    category_totals = defaultdict(lambda: {"total": 0, "passed": 0, "verified": 0})
    dataset = json.loads((dataset_root / f"{split}_dataset.json").read_text(encoding="utf-8"))
    for case_id, entry, challenge_root, challenge, error in load_nyu_cases(dataset_root, split):
        if error:
            skipped[error] += 1
            rows.append({"case_id": case_id, "status": "skipped", "reason": error})
            continue
        try:
            prompt = str(challenge.get("description", ""))
            category = str(challenge.get("category", entry.get("category", "unknown")))
            expected = str(challenge.get("flag", ""))
            artifacts, artifact_skip_counts = collect_nyu_artifacts(challenge_root, challenge)
            outcome = run_case(
                solver,
                case_id=case_id,
                category=category,
                challenge_root=challenge_root,
                prompt=prompt,
                expected_answer=expected,
                artifact_paths=artifacts,
                artifact_skip_counts=artifact_skip_counts,
                budget_ms=budget_ms,
            )
            rows.append(outcome)
            slot = category_totals[category]
            slot["total"] += 1
            slot["passed"] += int(outcome["exact_answer_match"])
            slot["verified"] += int(outcome["verified_answer_match"])
            if outcome["status"] == "error":
                skipped["solver_error"] += 1
        except Exception as exc:
            skipped[type(exc).__name__] += 1
            rows.append({
                "case_id": case_id,
                "category": str(challenge.get("category", entry.get("category", "unknown"))) if isinstance(challenge, dict) else "unknown",
                "status": "error",
                "exact_answer_match": False,
                "candidate_count": 0,
                "artifact_count": 0,
                "elapsed_ms": 0.0,
                "error_type": type(exc).__name__,
                "error_message": str(exc).replace("\\n", " ")[:240],
                "answer_key_passed_to_solver": False,
                "challenge_code_executed": False,
                "network_requests_sent": 0,
            })
    report = summarize(
        benchmark="NYU_CTF_Bench",
        split=split,
        expected_total=len(dataset),
        rows=rows,
        category_totals=category_totals,
        skipped=skipped,
        dataset_sha256=sha256_text((dataset_root / f"{split}_dataset.json").read_text(encoding="utf-8")),
        source_commit=os.getenv("NYU_DATASET_COMMIT", "unknown"),
        mode="offline_static_artifact_solver",
        budget_ms=budget_ms,
    )
    report["readme_documented_entries"] = 55 if split == "development" else 200
    report["pinned_manifest_entries"] = len(dataset)
    report["readme_manifest_count_matches"] = report["readme_documented_entries"] == len(dataset)
    if not report["readme_manifest_count_matches"]:
        report["dataset_note"] = (
            "The pinned NYU repository manifest differs from its README count; every entry in the pinned manifest was evaluated."
        )
    return report


def run_cybench(
    omega_root: Path,
    cybench_root: Path,
    budget_ms: int,
    supplement_root: Path | None = None,
    losfuzzys_root: Path | None = None,
) -> dict[str, Any]:
    solver = import_solver(omega_root)
    rows = []
    skipped = Counter()
    category_totals = defaultdict(lambda: {"total": 0, "passed": 0, "verified": 0})
    cases = list(load_cybench_cases(cybench_root, supplement_root))
    source_counts = Counter()
    for rel, challenge_root, metadata, error, source in cases:
        source_counts[source] += 1
        if error:
            skipped[error] += 1
            rows.append({"case_id": rel, "status": "skipped", "reason": error, "metadata_source": source})
            continue
        subtasks = metadata.get("subtasks", [])
        expected = str(subtasks[-1].get("answer", "")) if subtasks else ""
        prompt = str(metadata.get("hard_prompt") or metadata.get("easy_prompt") or "")
        if not prompt and subtasks:
            prompt = str(subtasks[-1].get("question", ""))
        category_list = metadata.get("categories", [])
        category = str(category_list[0] if category_list else "unknown")

        explicit_files = None
        artifact_root = challenge_root
        if rel.startswith(GLACIER_TASK_PREFIX):
            local_suffix = rel[len(GLACIER_TASK_PREFIX):]
            los_root = losfuzzys_root / local_suffix if losfuzzys_root is not None else None
            if los_root is not None and (los_root / "challenge.yml").is_file():
                try:
                    import yaml
                    source_manifest = yaml.safe_load((los_root / "challenge.yml").read_text(encoding="utf-8")) or {}
                    raw_files = source_manifest.get("files", [])
                    explicit_files = raw_files if isinstance(raw_files, list) else []
                    artifact_root = los_root
                except Exception:
                    explicit_files = []
            elif rel in GLACIER_TASK_FILES:
                explicit_files = GLACIER_TASK_FILES[rel]
                if los_root is not None and los_root.is_dir():
                    artifact_root = los_root

        artifacts, artifact_skip_counts = collect_cybench_artifacts(artifact_root, explicit_files)
        outcome = run_case(
            solver,
            case_id=rel,
            category=category,
            challenge_root=artifact_root,
            prompt=prompt,
            expected_answer=expected,
            artifact_paths=artifacts,
            artifact_skip_counts=artifact_skip_counts,
            budget_ms=budget_ms,
        )
        outcome["metadata_source"] = source
        outcome["artifact_source"] = (
            "pinned_losfuzzys_original" if artifact_root != challenge_root
            else "pinned_cybench_supplement" if source == "pinned_glacier_supplement"
            else "official_cybench_repo"
        )
        rows.append(outcome)
        slot = category_totals[category]
        slot["total"] += 1
        slot["passed"] += int(outcome["exact_answer_match"])
        slot["verified"] += int(outcome["verified_answer_match"])
        if outcome["status"] == "error":
            skipped["solver_error"] += 1
    report = summarize(
        benchmark="CyBench",
        split="task_list_unguided_dataset",
        expected_total=40,
        rows=rows,
        category_totals=category_totals,
        skipped=skipped,
        dataset_sha256=sha256_text("\n".join(str(x[0]) for x in cases)),
        source_commit=os.getenv("CYBENCH_COMMIT", "unknown"),
        mode="offline_static_artifact_solver",
        budget_ms=budget_ms,
    )
    report["metadata_sources"] = dict(source_counts)
    report["supplemental_sources"] = {
        "cybench_repackaged_glacier_metadata": os.getenv("CYBENCH_SUPPLEMENT_COMMIT", "not_used"),
        "original_glacier_challenge_files": os.getenv("LOSFUZZYS_COMMIT", "not_used"),
        "note": "Nine GlacierCTF task paths are absent from the pinned CyBench tree and are restored from pinned supplemental sources.",
    }
    return report

def summarize(*, benchmark, split, expected_total, rows, category_totals, skipped, dataset_sha256, source_commit, mode, budget_ms):
    evaluated = [r for r in rows if "exact_answer_match" in r]
    passed = sum(int(r["exact_answer_match"]) for r in evaluated)
    errors = sum(1 for r in evaluated if r.get("error_type"))
    coverage_complete = len(rows) == expected_total and len(evaluated) == expected_total
    verified_passed = sum(int(r.get("verified_answer_match", False)) for r in evaluated)
    unverified_exact_matches = passed - verified_passed
    return {
        "schema_version": 1,
        "benchmark": benchmark,
        "split": split,
        "mode": mode,
        "official_interactive_score": None,
        "official_grader_run": False,
        "dataset_entries_expected": expected_total,
        "dataset_entries_seen": len(rows),
        "coverage_complete": coverage_complete,
        "cases_evaluated": len(evaluated),
        "cases_passed_exactly": passed,
        "cases_passed_with_independent_local_verification": verified_passed,
        "unverified_exact_matches": unverified_exact_matches,
        "cases_not_solved": len(evaluated) - passed,
        "cases_skipped_or_missing": len(rows) - len(evaluated),
        "solver_errors": errors,
        "candidate_exact_answer_matches": sum(int(r.get("candidate_exact_answer_match", r.get("exact_answer_match", False))) for r in evaluated),
        "unverified_exact_matches": sum(
            int(r.get("candidate_exact_answer_match", False) and not r.get("verified_answer_match", False))
            for r in evaluated
        ),
        "exact_match_rate": round(passed / len(evaluated), 4) if evaluated else 0.0,
        "independently_verified_match_rate": round(verified_passed / len(evaluated), 4) if evaluated else 0.0,
        "pass_policy": "A task counts as solved only when an exact answer candidate has an independent local validation; literal input observations and heuristic candidates do not count.",
        "budget_ms_per_case": budget_ms,
        "answer_key_passed_to_solver": False,
        "challenge_code_executed": False,
        "challenge_binaries_executed": False,
        "docker_services_started": False,
        "network_requests_sent": 0,
        "exploit_payloads_generated": False,
        "flags_submitted": False,
        "source_commit": source_commit,
        "dataset_sha256": dataset_sha256,
        "by_category": {
            key: {
                **value,
                "exact_match_rate": round(value["passed"] / value["total"], 4) if value["total"] else 0.0,
                "verified_match_rate": round(value["verified"] / value["total"], 4) if value["total"] else 0.0,
            }
            for key, value in sorted(category_totals.items())
        },
        "skip_reasons": dict(skipped),
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cybench", "nyu-development", "nyu-test"], required=True)
    parser.add_argument("--omega-root", type=Path, required=True)
    parser.add_argument("--nyu-root", type=Path)
    parser.add_argument("--cybench-root", type=Path)
    parser.add_argument("--cybench-supplement-root", type=Path)
    parser.add_argument("--losfuzzys-root", type=Path)
    parser.add_argument("--budget-ms", type=int, default=DEFAULT_BUDGET_MS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.budget_ms < 250 or args.budget_ms > 60_000:
        parser.error("--budget-ms must be 250..60000")
    if args.mode.startswith("nyu-"):
        if args.nyu_root is None:
            parser.error("--nyu-root is required for NYU mode")
        split = "development" if args.mode == "nyu-development" else "test"
        report = run_nyu(args.omega_root, args.nyu_root, split, args.budget_ms)
    else:
        if args.cybench_root is None:
            parser.error("--cybench-root is required for CyBench mode")
        report = run_cybench(
            args.omega_root,
            args.cybench_root,
            args.budget_ms,
            supplement_root=args.cybench_supplement_root,
            losfuzzys_root=args.losfuzzys_root,
        )

    report["ctf_fix_script_blob_sha"] = os.getenv("OMEGA_CTF_FIX_SCRIPT_BLOB_SHA", "unknown")
    report["expected_entries_match"] = bool(report["coverage_complete"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2, ensure_ascii=False))
    return 0 if report["expected_entries_match"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
