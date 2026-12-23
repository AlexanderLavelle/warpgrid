"""Unified quality evaluation harness for ``gbench`` and ``tool-eval-bench`` Hard Mode."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from bench.eval_spec import (
    DEFAULT_EVALS_ROOT,
    DEFAULT_GBENCH_EVALS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEB_SEED,
    EVAL_SCHEMA,
    EvalError,
    eval_path,
    merge_eval_data,
    write_eval,
)
from bench.spec import SpecError, load_suite
from bench.store import DEFAULT_SUITE, ResultError, version_key

REPO_ROOT = Path(__file__).resolve().parent.parent
TEB_INSTALL_CMD = "uv tool install git+https://github.com/SeraphimSerapis/tool-eval-bench.git"
GBENCH_INSTALL_HINT = (
    "Install gbench in your environment (or pass --gbench-bin /path/to/gbench), "
    "or ingest an existing remote summary.json with --import-gbench-summary <path>."
)
EVAL_NAME_ALIASES = {
    "livecodebench": "lcb",
    "lcb": "lcb",
    "cruxeval": "cruxeval",
    "ifeval": "ifeval",
    "mmlu-pro": "mmlu_pro",
    "mmlu_pro": "mmlu_pro",
}


class QualityRunError(RuntimeError):
    """Raised when a quality evaluation run or import cannot be completed."""


def _normalize_openai_endpoint(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    return cleaned if cleaned.endswith("/v1") else f"{cleaned}/v1"


def _normalize_eval_name(name: str) -> str:
    key = name.strip().lower()
    return EVAL_NAME_ALIASES.get(key, key)


def _to_pct(value: float, *, already_pct: bool = False) -> float:
    val = float(value)
    if already_pct:
        return round(val, 4)
    if 0.0 <= val <= 1.0:
        return round(val * 100.0, 4)
    return round(val, 4)


def parse_gbench_summary(
    raw: dict,
    *,
    lcb_self_repair: bool = False,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    thinking: bool = True,
    eval_limit: int | None = None,
    raw_source: str | None = None,
) -> dict:
    """Normalize a ``gbench`` ``summary.json`` payload into the ``bench/evals/`` ``gbench`` block."""
    if not isinstance(raw, dict):
        raise QualityRunError("gbench summary.json must be a JSON object")
    container = raw.get("evals") or raw.get("results") or raw
    if not isinstance(container, dict):
        raise QualityRunError("gbench summary.json evals/results section must be an object")

    evals: dict[str, dict] = {}
    for raw_name, entry in container.items():
        if raw_name in ("model", "metadata", "config", "timestamp", "scaffold_id"):
            continue
        if isinstance(entry, (int, float)) and not isinstance(entry, bool):
            evals[_normalize_eval_name(raw_name)] = {"score_pct": _to_pct(entry)}
            continue
        if not isinstance(entry, dict):
            continue
        score_pct: float | None = None
        for pct_key in ("score_pct", "accuracy_pct", "pass_at_1_pct", "overall_pct"):
            if isinstance(entry.get(pct_key), (int, float)) and not isinstance(entry.get(pct_key), bool):
                score_pct = _to_pct(entry[pct_key], already_pct=True)
                break
        if score_pct is None:
            for frac_key in ("score", "accuracy", "pass@1", "pass_at_1", "overall", "mean"):
                if isinstance(entry.get(frac_key), (int, float)) and not isinstance(entry.get(frac_key), bool):
                    score_pct = _to_pct(entry[frac_key])
                    break
        passed = entry.get("passed", entry.get("correct"))
        total = entry.get("total", entry.get("count", entry.get("n")))
        if score_pct is None and isinstance(passed, int) and isinstance(total, int) and total > 0:
            score_pct = round((passed / total) * 100.0, 4)
        if score_pct is None:
            continue
        normalized_entry: dict = {"score_pct": score_pct}
        if isinstance(passed, int) and not isinstance(passed, bool):
            normalized_entry["passed"] = passed
        if isinstance(total, int) and not isinstance(total, bool):
            normalized_entry["total"] = total
        sub_raw = entry.get("submetrics") or entry.get("metrics") or {}
        if isinstance(sub_raw, dict) and sub_raw:
            submetrics = {
                str(k): _to_pct(v)
                for k, v in sub_raw.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if submetrics:
                normalized_entry["submetrics"] = submetrics
        evals[_normalize_eval_name(raw_name)] = normalized_entry

    if not evals:
        raise QualityRunError("no recognized benchmark scores found in gbench summary.json")

    result: dict = {
        "lcb_self_repair": bool(lcb_self_repair),
        "max_output_tokens": int(max_output_tokens),
        "thinking": bool(thinking),
        "evals": evals,
    }
    if eval_limit is not None:
        result["eval_limit"] = int(eval_limit)
    if raw_source:
        result["raw_source"] = raw_source
    return result


def parse_teb_json(
    raw: dict,
    *,
    seed: int = DEFAULT_TEB_SEED,
    tool_format: str = "openai",
    hardmode: bool = True,
) -> dict:
    """Normalize a ``tool-eval-bench --json-file`` output document into the ``teb_hardmode`` block."""
    if not isinstance(raw, dict):
        raise QualityRunError("tool-eval-bench output must be a JSON object")
    if raw.get("error"):
        raise QualityRunError(f"tool-eval-bench run failed: {raw['error']}")

    scores = raw.get("scores") if isinstance(raw.get("scores"), dict) else raw
    final_score = scores.get("final_score", raw.get("final_score"))
    total_points = scores.get("total_points")
    max_points = scores.get("max_points")

    if isinstance(total_points, int) and isinstance(max_points, int) and max_points > 0:
        overall_pct = round((total_points / max_points) * 100.0, 2)
    elif isinstance(final_score, (int, float)) and not isinstance(final_score, bool):
        overall_pct = round(float(final_score), 2)
    else:
        raise QualityRunError("tool-eval-bench output has no gradable final_score or total_points/max_points")

    categories: dict[str, dict] = {}
    cat_source = scores.get("category_scores") or raw.get("category_scores") or []
    if isinstance(cat_source, list):
        for entry in cat_source:
            if not isinstance(entry, dict):
                continue
            code = str(entry.get("category", "")).strip()
            if not code:
                continue
            earned = entry.get("earned", entry.get("points"))
            cat_max = entry.get("max_points")
            percent = entry.get("percent")
            if percent is None and isinstance(earned, int) and isinstance(cat_max, int) and cat_max > 0:
                percent = round((earned / cat_max) * 100.0, 2)
            if percent is None:
                continue
            cat_record: dict = {
                "category": code,
                "label": str(entry.get("label") or code),
                "percent": round(float(percent), 2),
            }
            if isinstance(earned, int) and not isinstance(earned, bool):
                cat_record["earned"] = earned
            if isinstance(cat_max, int) and not isinstance(cat_max, bool):
                cat_record["max_points"] = cat_max
            for count_key in ("pass_count", "partial_count", "fail_count"):
                val = entry.get(count_key)
                if isinstance(val, int) and not isinstance(val, bool):
                    cat_record[count_key] = val
            categories[code] = cat_record
    elif isinstance(cat_source, dict):
        for code, entry in cat_source.items():
            if not isinstance(entry, dict) or entry.get("percent") is None:
                continue
            categories[str(code)] = {
                "category": str(code),
                "label": str(entry.get("label") or code),
                "percent": round(float(entry["percent"]), 2),
            }

    hardmode_pct: float | None = None
    if "P" in categories:
        hardmode_pct = categories["P"]["percent"]
    elif isinstance(raw.get("hardmode_pct"), (int, float)) and not isinstance(raw.get("hardmode_pct"), bool):
        hardmode_pct = round(float(raw["hardmode_pct"]), 2)

    result: dict = {
        "overall_pct": overall_pct,
        "hardmode_pct": hardmode_pct,
        "seed": int(seed),
        "tool_format": tool_format,
        "hardmode": bool(hardmode),
        "safety_warnings": list(scores.get("safety_warnings") or raw.get("safety_warnings") or []),
    }
    if isinstance(final_score, int) and not isinstance(final_score, bool):
        result["final_score"] = final_score
    if isinstance(total_points, int) and not isinstance(total_points, bool):
        result["total_points"] = total_points
    if isinstance(max_points, int) and not isinstance(max_points, bool):
        result["max_points"] = max_points
    total_scenarios = raw.get("total_scenarios")
    if isinstance(total_scenarios, int) and not isinstance(total_scenarios, bool):
        result["total_scenarios"] = total_scenarios
    median_turn_ms = scores.get("median_turn_ms")
    if isinstance(median_turn_ms, (int, float)) and not isinstance(median_turn_ms, bool):
        result["median_turn_ms"] = round(float(median_turn_ms), 2)
    teb_version = raw.get("tool_eval_bench_version")
    if isinstance(teb_version, str) and teb_version:
        result["teb_version"] = teb_version
    if categories:
        result["categories"] = categories
    return result


def build_gbench_command(
    *,
    base_url: str,
    model: str,
    evals: tuple[str, ...],
    output_dir: Path,
    thinking: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    lcb_self_repair: bool = False,
    eval_limit: int | None = None,
    tokenizer: str | None = None,
    gbench_bin: str = "gbench",
) -> tuple[list[str], dict[str, str]]:
    """Construct the ``gbench`` command line and environment with pinned reproducible defaults."""
    cmd = [
        gbench_bin,
        "--evals-only",
        "--remote-endpoint",
        _normalize_openai_endpoint(base_url),
        "--model",
        model,
        "--output-dir",
        str(output_dir),
        "--max-output-tokens",
        str(max_output_tokens),
        "--evals",
        *evals,
    ]
    if tokenizer:
        cmd.extend(["--tokenizer", tokenizer])
    if thinking:
        cmd.append("--eval-thinking")
    if eval_limit is not None:
        cmd.extend(["--eval-limit", str(eval_limit)])
    env = {"GBENCH_LCB_INCLUDE_SELF_REPAIR": "1" if lcb_self_repair else "0"}
    return cmd, env


def _build_teb_base_command(
    *,
    base_url: str,
    model: str,
    json_file: Path,
    seed: int = DEFAULT_TEB_SEED,
    hardmode: bool = True,
    tool_format: str = "openai",
    thinking: bool = True,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    parallel: int | None = None,
    teb_bin: str = "tool-eval-bench",
) -> list[str]:
    cmd = [
        teb_bin,
        "run",
        "--base-url",
        base_url.rstrip("/"),
        "--model",
        model,
        "--seed",
        str(seed),
        "--format",
        tool_format,
        "--json-file",
        str(json_file),
    ]
    if hardmode:
        cmd.append("--hardmode")
    if not thinking:
        cmd.append("--no-think")
    if max_output_tokens is not None:
        cmd.extend(["--backend-kwargs", json.dumps({"max_tokens": max_output_tokens})])
    if temperature is not None:
        cmd.extend(["--temperature", str(temperature)])
    if parallel is not None:
        cmd.extend(["--parallel", str(parallel)])
    return cmd


def build_teb_command(
    *,
    base_url: str,
    model: str,
    json_file: Path,
    seed: int = DEFAULT_TEB_SEED,
    hardmode: bool = True,
    tool_format: str = "openai",
    thinking: bool = True,
    max_output_tokens: int | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    parallel: int | None = None,
    teb_bin: str = "tool-eval-bench",
) -> list[str]:
    """Construct the ``tool-eval-bench run`` command line with pinned Hard Mode defaults."""
    cmd = _build_teb_base_command(
        base_url=base_url,
        model=model,
        json_file=json_file,
        seed=seed,
        hardmode=hardmode,
        tool_format=tool_format,
        thinking=thinking,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        parallel=parallel,
        teb_bin=teb_bin,
    )
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


def _format_shell_command(cmd: list[str], env_overrides: dict[str, str] | None = None) -> str:
    prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in (env_overrides or {}).items())
    sanitized: list[str] = []
    redact_next = False
    for part in cmd:
        if redact_next:
            sanitized.append("<redacted>")
            redact_next = False
        elif part == "--api-key":
            sanitized.append(part)
            redact_next = True
        elif part.startswith("--api-key="):
            sanitized.append("--api-key=<redacted>")
        else:
            sanitized.append(part)
    joined = " ".join(shlex.quote(part) for part in sanitized)
    return f"{prefix} {joined}".strip()


def _detect_git_version() -> str:
    try:
        version = subprocess.run(
            ["git", "describe", "--tags", "--always"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise QualityRunError(f"cannot determine git version: {exc}; pass --warpgrid-version") from exc
    try:
        version_key(version)
    except ResultError as exc:
        raise QualityRunError(f"untagged git checkout ({version!r}); pass --warpgrid-version explicitly") from exc
    return version


def _detect_git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise QualityRunError(f"cannot determine git sha: {exc}; pass --git-sha") from exc


def _parse_suites(raw: str) -> tuple[str, ...]:
    names = []
    for token in raw.split(","):
        item = token.strip().lower().replace("_", "-")
        if not item:
            continue
        if item not in ("gbench", "teb-hardmode"):
            raise QualityRunError(f"unknown suite {token!r}; choose from gbench, teb-hardmode")
        if item not in names:
            names.append(item)
    if not names:
        raise QualityRunError("at least one suite must be selected")
    return tuple(names)


def _find_gbench_summary(output_dir: Path) -> Path:
    direct = output_dir / "summary.json"
    if direct.is_file():
        return direct
    matches = sorted(output_dir.rglob("summary.json"))
    if not matches:
        raise QualityRunError(f"gbench completed but no summary.json was found under {output_dir}")
    return matches[-1]


def _run_gbench(args, output_dir: Path) -> dict:
    if shutil.which(args.gbench_bin) is None:
        raise QualityRunError(f"{args.gbench_bin!r} is not installed or not on PATH. {GBENCH_INSTALL_HINT}")
    evals = tuple(e.strip() for e in args.gbench_evals.split(",") if e.strip())
    if not evals:
        raise QualityRunError("--gbench-evals must list at least one benchmark")
    cmd, env_overrides = build_gbench_command(
        base_url=args.base_url,
        model=args.model,
        evals=evals,
        output_dir=output_dir,
        thinking=args.eval_thinking,
        max_output_tokens=args.max_output_tokens,
        lcb_self_repair=args.lcb_self_repair,
        eval_limit=args.gbench_limit,
        tokenizer=args.tokenizer,
        gbench_bin=args.gbench_bin,
    )
    env = dict(os.environ)
    env.update(env_overrides)
    done = subprocess.run(cmd, env=env, check=False)
    if done.returncode != 0:
        raise QualityRunError(f"gbench exited with status {done.returncode}")
    summary_path = _find_gbench_summary(output_dir)
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    return parse_gbench_summary(
        raw,
        lcb_self_repair=args.lcb_self_repair,
        max_output_tokens=args.max_output_tokens,
        thinking=args.eval_thinking,
        eval_limit=args.gbench_limit,
        raw_source=str(summary_path),
    )


def _run_teb(args, json_file: Path) -> dict:
    if shutil.which(args.teb_bin) is None:
        raise QualityRunError(
            f"{args.teb_bin!r} is not installed or not on PATH. Install with:\n"
            f"  {TEB_INSTALL_CMD}\n"
            "Or pass --teb-bin /path/to/tool-eval-bench, or ingest an existing JSON with --import-teb-json <path>."
        )
    with tempfile.TemporaryDirectory(prefix="wgteb-") as run_tmp:
        fresh_json = Path(run_tmp) / "teb.json"
        cmd = build_teb_command(
            base_url=args.base_url,
            model=args.model,
            json_file=fresh_json,
            seed=args.teb_seed,
            hardmode=not args.teb_no_hardmode,
            tool_format=args.teb_format,
            thinking=args.eval_thinking,
            max_output_tokens=args.max_output_tokens,
            api_key=args.api_key,
            temperature=args.teb_temperature,
            parallel=args.teb_parallel,
            teb_bin=args.teb_bin,
        )
        done = subprocess.run(cmd, check=False)
        if done.returncode != 0:
            if fresh_json.is_file():
                try:
                    failed_payload = json.loads(fresh_json.read_text(encoding="utf-8"))
                    if isinstance(failed_payload, dict) and failed_payload.get("error"):
                        raise QualityRunError(
                            f"tool-eval-bench failed (exit {done.returncode}): {failed_payload['error']}"
                        )
                except json.JSONDecodeError:
                    pass
            raise QualityRunError(f"tool-eval-bench exited with status {done.returncode}")
        if not fresh_json.is_file():
            raise QualityRunError("tool-eval-bench succeeded but did not write its JSON output file")
        raw_text = fresh_json.read_text(encoding="utf-8")
        json_file.parent.mkdir(parents=True, exist_ok=True)
        json_file.write_text(raw_text, encoding="utf-8")
        raw = json.loads(raw_text)
    return parse_teb_json(
        raw,
        seed=args.teb_seed,
        tool_format=args.teb_format,
        hardmode=not args.teb_no_hardmode,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m bench.run_quality")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE), help="path to bench/suite.toml")
    parser.add_argument("--evals-root", default=str(DEFAULT_EVALS_ROOT), help="root directory for bench/evals/")
    parser.add_argument("--base-url", help="running OpenAI-compatible warpgrid server URL")
    parser.add_argument("--model", required=True, help="model name or Hugging Face ID")
    parser.add_argument("--quant", default="unknown", help="quantization label (e.g. NVFP4, EXL3-3.07bpw, FP8)")
    parser.add_argument("--box", required=True, help="box id from bench/suite.toml")
    parser.add_argument("--tier", help="optional tier override when box is not in bench/suite.toml")
    parser.add_argument("--warpgrid-version", help="warpgrid release/describe version (default: git describe)")
    parser.add_argument("--git-sha", help="short git commit sha (default: git rev-parse --short=7 HEAD)")
    parser.add_argument("--date", default=datetime.date.today().isoformat(), help="evaluation date (YYYY-MM-DD)")
    parser.add_argument("--out", help="optional explicit JSON output path instead of bench/evals/<tier>/<box>/<model>/<version>.json")
    parser.add_argument("--suites", default="gbench,teb-hardmode", help="comma-separated suites: gbench, teb-hardmode")
    parser.add_argument("--gbench-evals", default=",".join(DEFAULT_GBENCH_EVALS), help="comma-separated gbench eval names")
    parser.add_argument("--gbench-bin", default="gbench")
    parser.add_argument("--tokenizer", help="optional tokenizer path or HF repo id for gbench")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--eval-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lcb-self-repair", action="store_true", help="opt in to GBENCH_LCB_INCLUDE_SELF_REPAIR=1")
    parser.add_argument("--gbench-limit", type=int, help="optional --eval-limit for gbench smoke runs")
    parser.add_argument("--gbench-output-dir", help="directory for gbench raw outputs")
    parser.add_argument("--teb-bin", default="tool-eval-bench")
    parser.add_argument("--teb-seed", type=int, default=DEFAULT_TEB_SEED)
    parser.add_argument("--teb-no-hardmode", action="store_true", help="disable --hardmode (Category P)")
    parser.add_argument("--teb-format", default="openai", choices=("auto", "openai", "gemini", "anthropic"))
    parser.add_argument("--teb-temperature", type=float)
    parser.add_argument("--teb-parallel", type=int)
    parser.add_argument("--api-key")
    parser.add_argument("--teb-json-out", help="optional path to write raw tool-eval-bench JSON output")
    parser.add_argument("--import-gbench-summary", help="normalize an existing gbench summary.json without running gbench")
    parser.add_argument("--import-teb-json", help="normalize an existing tool-eval-bench --json-file output")
    parser.add_argument("--dry-run", action="store_true", help="print exact commands and env overrides without executing")
    parser.add_argument("--note", action="append", default=[], help="repeatable note recorded in the eval JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running or importing quality evaluations."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        suite = load_suite(args.suite) if Path(args.suite).is_file() else None
        version = args.warpgrid_version or _detect_git_version()
        git_sha = args.git_sha or _detect_git_sha()

        import_mode = bool(args.import_gbench_summary or args.import_teb_json)
        selected_suites = () if import_mode else _parse_suites(args.suites)

        if args.dry_run:
            if not args.base_url:
                raise QualityRunError("--base-url is required for --dry-run")
            gbench_evals = tuple(e.strip() for e in args.gbench_evals.split(",") if e.strip())
            if "gbench" in selected_suites:
                gdir = Path(args.gbench_output_dir or "/tmp/warpgrid-gbench")
                cmd, env_overrides = build_gbench_command(
                    base_url=args.base_url,
                    model=args.model,
                    evals=gbench_evals,
                    output_dir=gdir,
                    thinking=args.eval_thinking,
                    max_output_tokens=args.max_output_tokens,
                    lcb_self_repair=args.lcb_self_repair,
                    eval_limit=args.gbench_limit,
                    tokenizer=args.tokenizer,
                    gbench_bin=args.gbench_bin,
                )
                print(_format_shell_command(cmd, env_overrides))
            if "teb-hardmode" in selected_suites:
                tjson = Path(args.teb_json_out or "/tmp/warpgrid-teb.json")
                cmd = _build_teb_base_command(
                    base_url=args.base_url,
                    model=args.model,
                    json_file=tjson,
                    seed=args.teb_seed,
                    hardmode=not args.teb_no_hardmode,
                    tool_format=args.teb_format,
                    thinking=args.eval_thinking,
                    max_output_tokens=args.max_output_tokens,
                    temperature=args.teb_temperature,
                    parallel=args.teb_parallel,
                    teb_bin=args.teb_bin,
                )
                print(_format_shell_command(cmd))
                if args.api_key:
                    print("  (with --api-key <redacted>)")
            return 0

        suites_payload: dict[str, dict] = {}
        if import_mode:
            if args.import_gbench_summary:
                summary_path = Path(args.import_gbench_summary)
                raw_g = json.loads(summary_path.read_text(encoding="utf-8"))
                suites_payload["gbench"] = parse_gbench_summary(
                    raw_g,
                    lcb_self_repair=args.lcb_self_repair,
                    max_output_tokens=args.max_output_tokens,
                    thinking=args.eval_thinking,
                    eval_limit=args.gbench_limit,
                    raw_source=str(summary_path),
                )
            if args.import_teb_json:
                teb_path = Path(args.import_teb_json)
                raw_t = json.loads(teb_path.read_text(encoding="utf-8"))
                suites_payload["teb_hardmode"] = parse_teb_json(
                    raw_t,
                    seed=args.teb_seed,
                    tool_format=args.teb_format,
                    hardmode=not args.teb_no_hardmode,
                )
        else:
            if not args.base_url:
                raise QualityRunError("--base-url is required unless using --import-gbench-summary / --import-teb-json")
            with tempfile.TemporaryDirectory(prefix="wgquality-") as tmp:
                tmp_path = Path(tmp)
                if "gbench" in selected_suites:
                    gdir = Path(args.gbench_output_dir) if args.gbench_output_dir else tmp_path / "gbench"
                    gdir.mkdir(parents=True, exist_ok=True)
                    suites_payload["gbench"] = _run_gbench(args, gdir)
                if "teb-hardmode" in selected_suites:
                    tjson = Path(args.teb_json_out) if args.teb_json_out else tmp_path / "teb.json"
                    suites_payload["teb_hardmode"] = _run_teb(args, tjson)

        doc: dict = {
            "schema": EVAL_SCHEMA,
            "box": args.box,
            "model": args.model,
            "quant": args.quant,
            "warpgrid_version": version,
            "git_sha": git_sha,
            "date": args.date,
            "thinking": args.eval_thinking,
            "max_output_tokens": args.max_output_tokens,
            "suites": suites_payload,
        }
        if args.tier:
            doc["tier"] = args.tier
        if args.note:
            doc["notes"] = list(args.note)

        evals_root = Path(args.evals_root)
        target_path = Path(args.out) if args.out else eval_path(
            evals_root, suite, args.box, args.model, version, quant=args.quant, tier=args.tier
        )
        existing = json.loads(target_path.read_text(encoding="utf-8")) if target_path.is_file() else None
        merged = merge_eval_data(existing, doc)
        written = write_eval(evals_root, suite, merged, out_path=Path(args.out) if args.out else None)
    except (QualityRunError, EvalError, SpecError, ResultError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
