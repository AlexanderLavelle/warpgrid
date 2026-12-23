"""Quality evaluation schema, validation, and canonical storage under ``bench/evals/``."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from bench.spec import Suite
from bench.store import COMMIT_RE, DATE_RE, ResultError, canonical_json, release_key, version_key

EVAL_SCHEMA = 1
DEFAULT_EVALS_ROOT = Path(__file__).resolve().parent / "evals"
DEFAULT_GBENCH_EVALS = ("lcb", "cruxeval", "ifeval", "mmlu_pro")
DEFAULT_MAX_OUTPUT_TOKENS = 16384
DEFAULT_TEB_SEED = 42
SUPPORTED_EVAL_SUITES = ("gbench", "teb_hardmode")
SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9._-]+")


class EvalError(ValueError):
    """Raised when a quality evaluation document or store is invalid."""


@dataclass(frozen=True)
class GbenchMetric:
    """Normalized score for one ``gbench`` benchmark."""

    score_pct: float
    passed: int | None = None
    total: int | None = None
    submetrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GbenchSuiteResult:
    """Normalized results for a ``gbench`` evaluation run."""

    evals: dict[str, GbenchMetric]
    lcb_self_repair: bool = False
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    thinking: bool = True
    eval_limit: int | None = None
    raw_source: str | None = None


@dataclass(frozen=True)
class TebCategoryResult:
    """Normalized score for one ``tool-eval-bench`` category (A-P)."""

    category: str
    label: str
    percent: float
    earned: int | None = None
    max_points: int | None = None
    pass_count: int | None = None
    partial_count: int | None = None
    fail_count: int | None = None


@dataclass(frozen=True)
class TebHardmodeResult:
    """Normalized results for a ``tool-eval-bench`` (standard + Hard Mode) run."""

    overall_pct: float
    hardmode_pct: float | None
    seed: int = DEFAULT_TEB_SEED
    tool_format: str = "openai"
    hardmode: bool = True
    final_score: int | None = None
    total_points: int | None = None
    max_points: int | None = None
    total_scenarios: int | None = None
    safety_warnings: tuple[str, ...] = ()
    median_turn_ms: float | None = None
    teb_version: str | None = None
    categories: dict[str, TebCategoryResult] = field(default_factory=dict)


@dataclass(frozen=True)
class QualityEvalResult:
    """A validated quality evaluation file for one box, model, and warpgrid version."""

    box: str
    tier: str
    model: str
    quant: str
    warpgrid_version: str
    git_sha: str
    date: str
    thinking: bool
    max_output_tokens: int
    gbench: GbenchSuiteResult | None = None
    teb_hardmode: TebHardmodeResult | None = None
    notes: tuple[str, ...] = ()


def slugify_model(model: str) -> str:
    """Convert a model identifier into a safe single path segment."""
    if not isinstance(model, str) or not model.strip():
        raise EvalError(f"model must be a non-empty string, got {model!r}")
    normalized = model.strip().lower().replace("/", "-")
    slug = SLUG_UNSAFE_RE.sub("-", normalized).strip("-.")
    while ".." in slug:
        slug = slug.replace("..", "-")
    slug = slug.strip("-.")
    if not slug:
        raise EvalError(f"model {model!r} produced an empty path slug")
    return slug


def eval_path(
    root: Path,
    suite: Suite | None,
    box_id: str,
    model: str,
    version: str,
    *,
    quant: str | None = None,
    tier: str | None = None,
) -> Path:
    """Return the canonical storage path ``<root>/<tier>/<box>/<model_slug>/<version>.json``."""
    resolved_tier = tier
    if suite is not None:
        box = suite.boxes.get(box_id)
        if box is None:
            raise EvalError(f"unknown box {box_id!r}")
        resolved_tier = box.tier
    if not isinstance(resolved_tier, str) or not resolved_tier:
        raise EvalError(f"tier is required for box {box_id!r}")
    _validate_version(version)
    model_slug = slugify_model(model)
    if quant is not None:
        quant_slug = slugify_model(quant)
        if not model_slug.endswith(f"-{quant_slug}"):
            model_slug = f"{model_slug}-{quant_slug}"
    return Path(root) / resolved_tier / box_id / model_slug / f"{version}.json"


def _validate_version(version: str) -> None:
    if not isinstance(version, str) or not version:
        raise EvalError("warpgrid_version must be a non-empty string")
    try:
        version_key(version)
    except ResultError as exc:
        raise EvalError(str(exc)) from exc


def _nonempty_str(data: dict, key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise EvalError(f"{where}.{key} must be a non-empty string")
    return value


def _pct(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvalError(f"{where} must be a finite percentage, got {value!r}")
    val = float(value)
    if val < 0.0 or val > 100.0:
        raise EvalError(f"{where} must be within [0, 100], got {val!r}")
    return val


def _opt_nonneg_int(data: dict, key: str, where: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvalError(f"{where}.{key} must be a non-negative integer, got {value!r}")
    return value


def _opt_nonneg_float(data: dict, key: str, where: str) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise EvalError(f"{where}.{key} must be a finite non-negative number, got {value!r}")
    return float(value)


def _parse_gbench(raw: dict) -> GbenchSuiteResult:
    where = "suites.gbench"
    if not isinstance(raw, dict):
        raise EvalError(f"{where} must be an object")
    evals_raw = raw.get("evals")
    if not isinstance(evals_raw, dict) or not evals_raw:
        raise EvalError(f"{where}.evals must be a non-empty object")
    evals: dict[str, GbenchMetric] = {}
    for name, entry in evals_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise EvalError(f"{where}.evals keys must be non-empty strings")
        if not isinstance(entry, dict):
            raise EvalError(f"{where}.evals.{name} must be an object")
        ewhere = f"{where}.evals.{name}"
        score_pct = _pct(entry.get("score_pct"), f"{ewhere}.score_pct")
        passed = _opt_nonneg_int(entry, "passed", ewhere)
        total = _opt_nonneg_int(entry, "total", ewhere)
        if passed is not None and total is not None and passed > total:
            raise EvalError(f"{ewhere}: passed ({passed}) exceeds total ({total})")
        sub_raw = entry.get("submetrics", {})
        if not isinstance(sub_raw, dict):
            raise EvalError(f"{ewhere}.submetrics must be an object")
        submetrics = {str(k): _pct(v, f"{ewhere}.submetrics.{k}") for k, v in sub_raw.items()}
        evals[name] = GbenchMetric(score_pct=score_pct, passed=passed, total=total, submetrics=submetrics)

    lcb_self_repair = raw.get("lcb_self_repair", False)
    if not isinstance(lcb_self_repair, bool):
        raise EvalError(f"{where}.lcb_self_repair must be a boolean")
    max_output_tokens = raw.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS)
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens <= 0:
        raise EvalError(f"{where}.max_output_tokens must be a positive integer")
    thinking = raw.get("thinking", True)
    if not isinstance(thinking, bool):
        raise EvalError(f"{where}.thinking must be a boolean")
    eval_limit = _opt_nonneg_int(raw, "eval_limit", where)
    raw_source = raw.get("raw_source")
    if raw_source is not None and not isinstance(raw_source, str):
        raise EvalError(f"{where}.raw_source must be a string")
    return GbenchSuiteResult(
        evals=evals,
        lcb_self_repair=lcb_self_repair,
        max_output_tokens=max_output_tokens,
        thinking=thinking,
        eval_limit=eval_limit,
        raw_source=raw_source,
    )


def _parse_teb(raw: dict) -> TebHardmodeResult:
    where = "suites.teb_hardmode"
    if not isinstance(raw, dict):
        raise EvalError(f"{where} must be an object")
    overall_pct = _pct(raw.get("overall_pct"), f"{where}.overall_pct")
    hardmode_raw = raw.get("hardmode_pct")
    hardmode_pct = _pct(hardmode_raw, f"{where}.hardmode_pct") if hardmode_raw is not None else None
    seed = raw.get("seed", DEFAULT_TEB_SEED)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvalError(f"{where}.seed must be an integer")
    tool_format = _nonempty_str(raw, "tool_format", where) if "tool_format" in raw else "openai"
    hardmode = raw.get("hardmode", True)
    if not isinstance(hardmode, bool):
        raise EvalError(f"{where}.hardmode must be a boolean")
    final_score = _opt_nonneg_int(raw, "final_score", where)
    if final_score is not None and final_score > 100:
        raise EvalError(f"{where}.final_score must be <= 100, got {final_score}")
    total_points = _opt_nonneg_int(raw, "total_points", where)
    max_points = _opt_nonneg_int(raw, "max_points", where)
    if total_points is not None and max_points is not None and total_points > max_points:
        raise EvalError(f"{where}: total_points ({total_points}) exceeds max_points ({max_points})")
    total_scenarios = _opt_nonneg_int(raw, "total_scenarios", where)
    warnings_raw = raw.get("safety_warnings", [])
    if not isinstance(warnings_raw, list) or not all(isinstance(w, str) for w in warnings_raw):
        raise EvalError(f"{where}.safety_warnings must be a list of strings")
    median_turn_ms = _opt_nonneg_float(raw, "median_turn_ms", where)
    teb_version = raw.get("teb_version")
    if teb_version is not None and not isinstance(teb_version, str):
        raise EvalError(f"{where}.teb_version must be a string")

    cats_raw = raw.get("categories", {})
    if not isinstance(cats_raw, dict):
        raise EvalError(f"{where}.categories must be an object")
    categories: dict[str, TebCategoryResult] = {}
    for code, entry in cats_raw.items():
        if not isinstance(entry, dict):
            raise EvalError(f"{where}.categories.{code} must be an object")
        cwhere = f"{where}.categories.{code}"
        cat_code = _nonempty_str(entry, "category", cwhere) if "category" in entry else str(code)
        label = entry.get("label") if isinstance(entry.get("label"), str) and entry.get("label") else cat_code
        percent = _pct(entry.get("percent"), f"{cwhere}.percent")
        earned = _opt_nonneg_int(entry, "earned", cwhere)
        cat_max = _opt_nonneg_int(entry, "max_points", cwhere)
        if earned is not None and cat_max is not None and earned > cat_max:
            raise EvalError(f"{cwhere}: earned ({earned}) exceeds max_points ({cat_max})")
        categories[cat_code] = TebCategoryResult(
            category=cat_code,
            label=label,
            percent=percent,
            earned=earned,
            max_points=cat_max,
            pass_count=_opt_nonneg_int(entry, "pass_count", cwhere),
            partial_count=_opt_nonneg_int(entry, "partial_count", cwhere),
            fail_count=_opt_nonneg_int(entry, "fail_count", cwhere),
        )
    return TebHardmodeResult(
        overall_pct=overall_pct,
        hardmode_pct=hardmode_pct,
        seed=seed,
        tool_format=tool_format,
        hardmode=hardmode,
        final_score=final_score,
        total_points=total_points,
        max_points=max_points,
        total_scenarios=total_scenarios,
        safety_warnings=tuple(warnings_raw),
        median_turn_ms=median_turn_ms,
        teb_version=teb_version,
        categories=categories,
    )


def parse_eval(data: dict, suite: Suite | None = None) -> QualityEvalResult:
    """Validate a decoded quality evaluation JSON document and return a :class:`QualityEvalResult`."""
    if not isinstance(data, dict):
        raise EvalError("quality eval document must be a JSON object")
    if data.get("schema") != EVAL_SCHEMA:
        raise EvalError(f"schema must be {EVAL_SCHEMA}, got {data.get('schema')!r}")
    box_id = _nonempty_str(data, "box", "eval")
    tier = data.get("tier")
    if suite is not None:
        box = suite.boxes.get(box_id)
        if box is None:
            raise EvalError(f"unknown box {box_id!r}")
        if tier is not None and tier != box.tier:
            raise EvalError(f"tier {tier!r} does not match box {box_id!r} tier {box.tier!r}")
        tier = box.tier
    elif not isinstance(tier, str) or not tier.strip():
        raise EvalError("eval.tier must be a non-empty string")

    model = _nonempty_str(data, "model", "eval")
    slugify_model(model)
    quant = _nonempty_str(data, "quant", "eval")
    warpgrid_version = _nonempty_str(data, "warpgrid_version", "eval")
    _validate_version(warpgrid_version)
    git_sha = _nonempty_str(data, "git_sha", "eval")
    if not COMMIT_RE.match(git_sha):
        raise EvalError(f"git_sha must be a lowercase hex git hash, got {git_sha!r}")
    date = _nonempty_str(data, "date", "eval")
    if not DATE_RE.match(date):
        raise EvalError(f"date must be a YYYY-MM-DD date, got {date!r}")
    thinking = data.get("thinking")
    if not isinstance(thinking, bool):
        raise EvalError(f"thinking must be a boolean, got {thinking!r}")
    max_output_tokens = data.get("max_output_tokens")
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens <= 0:
        raise EvalError(f"max_output_tokens must be a positive integer, got {max_output_tokens!r}")

    suites = data.get("suites")
    if not isinstance(suites, dict) or not suites:
        raise EvalError("suites must be a non-empty object")
    unknown = [k for k in suites if k not in SUPPORTED_EVAL_SUITES]
    if unknown:
        raise EvalError(f"unknown eval suite(s): {', '.join(unknown)}")
    gbench = _parse_gbench(suites["gbench"]) if "gbench" in suites else None
    teb = _parse_teb(suites["teb_hardmode"]) if "teb_hardmode" in suites else None
    if gbench is None and teb is None:
        raise EvalError("suites must include at least one of gbench or teb_hardmode")

    notes = data.get("notes", [])
    if not isinstance(notes, list) or not all(isinstance(n, str) for n in notes):
        raise EvalError("notes must be a list of strings")

    return QualityEvalResult(
        box=box_id,
        tier=tier,
        model=model,
        quant=quant,
        warpgrid_version=warpgrid_version,
        git_sha=git_sha,
        date=date,
        thinking=thinking,
        max_output_tokens=max_output_tokens,
        gbench=gbench,
        teb_hardmode=teb,
        notes=tuple(notes),
    )


def write_eval(root: Path, suite: Suite | None, data: dict, *, out_path: Path | None = None) -> Path:
    """Validate ``data`` and write it canonically under ``root`` (or to ``out_path`` if specified)."""
    parsed = parse_eval(data, suite)
    normalized = dict(data)
    normalized["tier"] = parsed.tier
    path = Path(out_path) if out_path is not None else eval_path(
        root, suite, parsed.box, parsed.model, parsed.warpgrid_version, quant=parsed.quant, tier=parsed.tier
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(normalized), encoding="utf-8")
    return path


def load_eval(path: Path, suite: Suite | None = None, *, root: Path | None = None) -> QualityEvalResult:
    """Load and validate one quality eval file, enforcing canonical path when ``root`` is given."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        parsed = parse_eval(data, suite)
    except (OSError, json.JSONDecodeError, EvalError) as exc:
        raise EvalError(f"{path}: {exc}") from exc
    if root is not None:
        expected = eval_path(
            root, suite, parsed.box, parsed.model, parsed.warpgrid_version, quant=parsed.quant, tier=parsed.tier
        )
        if expected.resolve() != path.resolve():
            raise EvalError(f"{path}: belongs at {expected}")
    return parsed


def sort_evals(suite: Suite | None, evals: list[QualityEvalResult]) -> list[QualityEvalResult]:
    """Order quality eval results deterministically by tier, box, model, quant, and version."""
    tier_order = {tier.id: i for i, tier in enumerate(suite.tiers)} if suite else {}
    box_order = {box_id: i for i, box_id in enumerate(suite.boxes)} if suite else {}
    return sorted(
        evals,
        key=lambda e: (
            tier_order.get(e.tier, len(tier_order)),
            box_order.get(e.box, len(box_order)),
            e.box,
            e.model.lower(),
            e.quant.lower(),
            release_key(e.warpgrid_version),
        ),
    )


def load_eval_store(root: Path, suite: Suite | None = None) -> list[QualityEvalResult]:
    """Load every quality eval file under ``root``; return an empty list if ``root`` does not exist."""
    root = Path(root)
    if not root.is_dir():
        return []
    items = [load_eval(path, suite, root=root) for path in sorted(root.rglob("*.json"))]
    return sort_evals(suite, items)


def merge_eval_data(existing: dict | None, new: dict) -> dict:
    """Merge a new quality eval document into an existing one for the same box, model, and version."""
    if existing is None:
        return new
    for key in ("box", "model", "quant", "warpgrid_version", "git_sha", "thinking", "max_output_tokens"):
        if existing.get(key) != new.get(key):
            raise EvalError(
                f"stored quality eval has {key}={existing.get(key)!r}, new run has {new.get(key)!r}"
            )
    merged = dict(existing)
    merged.update({k: v for k, v in new.items() if k not in ("suites", "notes")})
    suites = dict(existing.get("suites") or {})
    suites.update(new.get("suites") or {})
    merged["suites"] = suites
    notes = list(dict.fromkeys((existing.get("notes") or []) + (new.get("notes") or [])))
    if notes:
        merged["notes"] = notes
    return merged
