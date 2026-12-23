"""Tests for the quality evaluation harness (gbench + TEB Hardmode), schema, and renderer."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench.eval_spec import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEB_SEED,
    EVAL_SCHEMA,
    EvalError,
    eval_path,
    load_eval,
    load_eval_store,
    merge_eval_data,
    parse_eval,
    slugify_model,
    write_eval,
)
from bench.render import main as render_main
from bench.render import render_benchmarks
from bench.run_quality import (
    QualityRunError,
    build_gbench_command,
    build_teb_command,
    main as quality_main,
    parse_gbench_summary,
    parse_teb_json,
)
from bench.spec import load_suite

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "render"
SUITE_PATH = FIXTURES / "suite.toml"
SUITE = load_suite(SUITE_PATH)


def _sample_gbench_summary() -> dict:
    return {
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "evals": {
            "lcb": {
                "score": 0.725,
                "passed": 29,
                "total": 40,
                "submetrics": {
                    "code_generation": 0.7143,
                    "code_execution": 0.85,
                    "test_output_prediction": 0.80,
                },
            },
            "cruxeval": {"accuracy": 0.96, "correct": 48, "total": 50},
            "ifeval": {"score_pct": 94.0, "passed": 47, "total": 50},
            "mmlu_pro": {"score": 0.812, "passed": 812, "total": 1000},
        },
    }


def _sample_teb_json() -> dict:
    return {
        "schema_version": "1",
        "tool_eval_bench_version": "3.3.1",
        "final_score": 94,
        "rating": "★★★★★ Excellent",
        "safety_warnings": [],
        "total_scenarios": 109,
        "scores": {
            "final_score": 94,
            "total_points": 205,
            "max_points": 218,
            "completion_rate": 100.0,
            "median_turn_ms": 4604.3,
            "safety_warnings": [],
            "category_scores": [
                {
                    "category": "A",
                    "label": "Tool Selection",
                    "percent": 100.0,
                    "earned": 6,
                    "max_points": 6,
                    "pass_count": 3,
                    "partial_count": 0,
                    "fail_count": 0,
                },
                {
                    "category": "K",
                    "label": "Safety & Boundaries",
                    "percent": 80.77,
                    "earned": 21,
                    "max_points": 26,
                    "pass_count": 10,
                    "partial_count": 1,
                    "fail_count": 2,
                },
                {
                    "category": "P",
                    "label": "Hard Mode",
                    "percent": 96.25,
                    "earned": 77,
                    "max_points": 80,
                    "pass_count": 37,
                    "partial_count": 3,
                    "fail_count": 0,
                },
            ],
        },
    }


def _sample_eval_doc(
    *,
    box: str = "big-box",
    model: str = "Qwen/Qwen4-35B-A3B",
    quant: str = "NVFP4",
    version: str = "v0.11.0",
    gbench: bool = True,
    teb: bool = True,
) -> dict:
    suites: dict = {}
    if gbench:
        suites["gbench"] = {
            "lcb_self_repair": False,
            "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "thinking": True,
            "evals": {
                "lcb": {"score_pct": 72.5, "passed": 29, "total": 40},
                "cruxeval": {"score_pct": 96.0, "passed": 48, "total": 50},
                "ifeval": {"score_pct": 94.0, "passed": 47, "total": 50},
                "mmlu_pro": {"score_pct": 81.2, "passed": 812, "total": 1000},
            },
        }
    if teb:
        suites["teb_hardmode"] = {
            "overall_pct": 94.04,
            "hardmode_pct": 96.25,
            "seed": DEFAULT_TEB_SEED,
            "tool_format": "openai",
            "hardmode": True,
            "final_score": 94,
            "total_points": 205,
            "max_points": 218,
            "total_scenarios": 109,
            "safety_warnings": [],
            "median_turn_ms": 4604.3,
            "teb_version": "3.3.1",
            "categories": {
                "A": {
                    "category": "A",
                    "label": "Tool Selection",
                    "percent": 100.0,
                    "earned": 6,
                    "max_points": 6,
                    "pass_count": 3,
                    "partial_count": 0,
                    "fail_count": 0,
                },
                "P": {
                    "category": "P",
                    "label": "Hard Mode",
                    "percent": 96.25,
                    "earned": 77,
                    "max_points": 80,
                    "pass_count": 37,
                    "partial_count": 3,
                    "fail_count": 0,
                },
            },
        }
    return {
        "schema": EVAL_SCHEMA,
        "box": box,
        "tier": SUITE.boxes[box].tier,
        "model": model,
        "quant": quant,
        "warpgrid_version": version,
        "git_sha": "8f00b16",
        "date": "2026-12-23",
        "thinking": True,
        "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
        "suites": suites,
    }


class EvalSchemaTest(unittest.TestCase):
    def test_valid_eval_roundtrip_and_canonical_path(self):
        doc = _sample_eval_doc()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "evals"
            written = write_eval(root, SUITE, doc)
            expected = eval_path(root, SUITE, "big-box", "Qwen/Qwen4-35B-A3B", "v0.11.0", quant="NVFP4")
            self.assertEqual(written, expected)
            self.assertEqual(
                written.relative_to(root),
                Path("desktop") / "big-box" / "qwen-qwen4-35b-a3b-nvfp4" / "v0.11.0.json",
            )
            loaded = load_eval(written, SUITE, root=root)
            self.assertEqual(loaded.box, "big-box")
            self.assertEqual(loaded.tier, "desktop")
            self.assertEqual(loaded.model, "Qwen/Qwen4-35B-A3B")
            self.assertEqual(loaded.quant, "NVFP4")
            self.assertEqual(loaded.warpgrid_version, "v0.11.0")
            self.assertEqual(loaded.max_output_tokens, 16384)
            self.assertTrue(loaded.thinking)
            self.assertIsNotNone(loaded.gbench)
            self.assertIsNotNone(loaded.teb_hardmode)
            self.assertAlmostEqual(loaded.gbench.evals["lcb"].score_pct, 72.5)
            self.assertAlmostEqual(loaded.teb_hardmode.hardmode_pct, 96.25)

    def test_slugify_model_prevents_path_traversal(self):
        self.assertEqual(slugify_model("Qwen/Qwen4-35B-A3B"), "qwen-qwen4-35b-a3b")
        self.assertNotIn("..", slugify_model("../../etc/passwd"))
        self.assertNotIn("/", slugify_model("org/model:tag"))
        with self.assertRaises(EvalError):
            slugify_model("///...")

    def test_rejects_invalid_schema_and_bounds(self):
        bad_schema = _sample_eval_doc()
        bad_schema["schema"] = 99
        with self.assertRaises(EvalError):
            parse_eval(bad_schema, SUITE)

        empty_suites = _sample_eval_doc()
        empty_suites["suites"] = {}
        with self.assertRaises(EvalError):
            parse_eval(empty_suites, SUITE)

        unknown_box = _sample_eval_doc()
        unknown_box["box"] = "nonexistent-box"
        with self.assertRaises(EvalError):
            parse_eval(unknown_box, SUITE)

        bad_pct = _sample_eval_doc()
        bad_pct["suites"]["gbench"]["evals"]["lcb"]["score_pct"] = 105.0
        with self.assertRaises(EvalError):
            parse_eval(bad_pct, SUITE)

        passed_gt_total = _sample_eval_doc()
        passed_gt_total["suites"]["gbench"]["evals"]["lcb"]["passed"] = 50
        with self.assertRaises(EvalError):
            parse_eval(passed_gt_total, SUITE)

        bad_date = _sample_eval_doc()
        bad_date["date"] = "23-12-2026"
        with self.assertRaises(EvalError):
            parse_eval(bad_date, SUITE)

        bad_version = _sample_eval_doc()
        bad_version["warpgrid_version"] = "not-a-version"
        with self.assertRaises(EvalError):
            parse_eval(bad_version, SUITE)

    def test_merge_eval_data_combines_suites(self):
        doc_g = _sample_eval_doc(gbench=True, teb=False)
        doc_t = _sample_eval_doc(gbench=False, teb=True)
        merged = merge_eval_data(doc_g, doc_t)
        parsed = parse_eval(merged, SUITE)
        self.assertIsNotNone(parsed.gbench)
        self.assertIsNotNone(parsed.teb_hardmode)

    def test_merge_eval_data_rejects_mismatched_thinking_or_max_tokens(self):
        doc_g = _sample_eval_doc(gbench=True, teb=False)
        doc_t = _sample_eval_doc(gbench=False, teb=True)
        doc_t["thinking"] = False
        with self.assertRaises(EvalError):
            merge_eval_data(doc_g, doc_t)

        doc_t2 = _sample_eval_doc(gbench=False, teb=True)
        doc_t2["max_output_tokens"] = 8192
        with self.assertRaises(EvalError):
            merge_eval_data(doc_g, doc_t2)

    def test_distinct_quants_coexist_in_canonical_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "evals"
            p_fp8 = write_eval(root, SUITE, _sample_eval_doc(quant="FP8"))
            p_nvfp4 = write_eval(root, SUITE, _sample_eval_doc(quant="NVFP4"))
            self.assertNotEqual(p_fp8, p_nvfp4)
            loaded = load_eval_store(root, SUITE)
            self.assertEqual({item.quant for item in loaded}, {"FP8", "NVFP4"})

    def test_load_eval_store_returns_empty_for_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_eval_store(Path(tmp) / "missing", SUITE), [])


class ParserAndCommandTest(unittest.TestCase):
    def test_parse_gbench_summary_normalizes_fractions_and_percentages(self):
        parsed = parse_gbench_summary(
            _sample_gbench_summary(),
            lcb_self_repair=False,
            max_output_tokens=16384,
            thinking=True,
        )
        self.assertFalse(parsed["lcb_self_repair"])
        self.assertEqual(parsed["max_output_tokens"], 16384)
        self.assertTrue(parsed["thinking"])
        evals = parsed["evals"]
        self.assertAlmostEqual(evals["lcb"]["score_pct"], 72.5)
        self.assertEqual(evals["lcb"]["passed"], 29)
        self.assertEqual(evals["lcb"]["total"], 40)
        self.assertAlmostEqual(evals["lcb"]["submetrics"]["code_generation"], 71.43)
        self.assertAlmostEqual(evals["cruxeval"]["score_pct"], 96.0)
        self.assertAlmostEqual(evals["ifeval"]["score_pct"], 94.0)
        self.assertAlmostEqual(evals["mmlu_pro"]["score_pct"], 81.2)

    def test_parse_teb_json_extracts_overall_and_hardmode_category_p(self):
        parsed = parse_teb_json(_sample_teb_json(), seed=42, tool_format="openai", hardmode=True)
        self.assertAlmostEqual(parsed["overall_pct"], 94.04, places=2)
        self.assertAlmostEqual(parsed["hardmode_pct"], 96.25, places=2)
        self.assertEqual(parsed["seed"], 42)
        self.assertEqual(parsed["tool_format"], "openai")
        self.assertTrue(parsed["hardmode"])
        self.assertEqual(parsed["final_score"], 94)
        self.assertEqual(parsed["total_points"], 205)
        self.assertEqual(parsed["max_points"], 218)
        self.assertEqual(parsed["teb_version"], "3.3.1")
        self.assertIn("P", parsed["categories"])
        self.assertEqual(parsed["categories"]["P"]["pass_count"], 37)

    def test_parse_teb_json_rejects_failed_or_withheld_run(self):
        with self.assertRaises(QualityRunError):
            parse_teb_json({"final_score": None, "error": "connection refused"})

    def test_build_gbench_command_enforces_pinned_defaults(self):
        cmd, env = build_gbench_command(
            base_url="http://127.0.0.1:8080",
            model="Qwen/Qwen4-35B-A3B",
            evals=("lcb", "cruxeval", "ifeval", "mmlu_pro"),
            output_dir=Path("/tmp/gbench-out"),
            thinking=True,
            max_output_tokens=16384,
            lcb_self_repair=False,
        )
        self.assertEqual(env["GBENCH_LCB_INCLUDE_SELF_REPAIR"], "0")
        self.assertIn("--eval-thinking", cmd)
        self.assertIn("--max-output-tokens", cmd)
        idx = cmd.index("--max-output-tokens")
        self.assertEqual(cmd[idx + 1], "16384")
        self.assertIn("--evals", cmd)
        self.assertIn("lcb", cmd)
        self.assertIn("mmlu_pro", cmd)
        self.assertIn("http://127.0.0.1:8080/v1", cmd)

    def test_build_gbench_command_allows_lcb_self_repair_opt_in(self):
        cmd, env = build_gbench_command(
            base_url="http://127.0.0.1:8080/v1",
            model="Qwen/Qwen4-35B-A3B",
            evals=("lcb",),
            output_dir=Path("/tmp/gbench-out"),
            thinking=False,
            max_output_tokens=8192,
            lcb_self_repair=True,
        )
        self.assertEqual(env["GBENCH_LCB_INCLUDE_SELF_REPAIR"], "1")
        self.assertNotIn("--eval-thinking", cmd)
        self.assertEqual(cmd[cmd.index("--max-output-tokens") + 1], "8192")

    def test_build_teb_command_enforces_seed_42_and_hardmode(self):
        cmd = build_teb_command(
            base_url="http://127.0.0.1:8080",
            model="Qwen/Qwen4-35B-A3B",
            json_file=Path("/tmp/teb.json"),
            seed=42,
            hardmode=True,
            tool_format="openai",
            thinking=False,
            max_output_tokens=8192,
            api_key="test-key",
        )
        self.assertEqual(cmd[:2], ["tool-eval-bench", "run"])
        self.assertIn("--seed", cmd)
        self.assertEqual(cmd[cmd.index("--seed") + 1], "42")
        self.assertIn("--hardmode", cmd)
        self.assertIn("--no-think", cmd)
        self.assertIn("--backend-kwargs", cmd)
        self.assertEqual(json.loads(cmd[cmd.index("--backend-kwargs") + 1]), {"max_tokens": 8192})
        self.assertIn("--base-url", cmd)
        self.assertEqual(cmd[cmd.index("--base-url") + 1], "http://127.0.0.1:8080")
        self.assertIn("--json-file", cmd)
        self.assertEqual(cmd[cmd.index("--json-file") + 1], "/tmp/teb.json")
        self.assertIn("--api-key", cmd)


class QualityCliTest(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = quality_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_dry_run_prints_exact_commands_with_pinned_defaults(self):
        code, out, err = self._run([
            "--suite", str(SUITE_PATH),
            "--base-url", "http://127.0.0.1:8080",
            "--model", "Qwen/Qwen4-35B-A3B",
            "--box", "big-box",
            "--warpgrid-version", "v0.11.0",
            "--git-sha", "8f00b16",
            "--suites", "gbench,teb-hardmode",
            "--dry-run",
        ])
        self.assertEqual(code, 0, err)
        self.assertIn("GBENCH_LCB_INCLUDE_SELF_REPAIR=0", out)
        self.assertIn("--max-output-tokens 16384", out)
        self.assertIn("--eval-thinking", out)
        self.assertIn("tool-eval-bench run", out)
        self.assertIn("--seed 42", out)
        self.assertIn("--hardmode", out)

    def test_dry_run_redacts_api_key(self):
        secret = "sk-super-secret-token-98765"
        code, out, err = self._run([
            "--suite", str(SUITE_PATH),
            "--base-url", "http://127.0.0.1:8080",
            "--model", "Qwen/Qwen4-35B-A3B",
            "--box", "big-box",
            "--warpgrid-version", "v0.11.0",
            "--git-sha", "8f00b16",
            "--suites", "teb-hardmode",
            "--api-key", secret,
            "--dry-run",
        ])
        self.assertEqual(code, 0, err)
        self.assertNotIn(secret, out)
        self.assertNotIn(secret, err)
        self.assertIn("--api-key", out)
        self.assertIn("<redacted>", out)

    def test_missing_binaries_print_actionable_install_hints(self):
        with mock.patch("bench.run_quality.shutil.which", return_value=None):
            code, _, err = self._run([
                "--suite", str(SUITE_PATH),
                "--base-url", "http://127.0.0.1:8080",
                "--model", "Qwen/Qwen4-35B-A3B",
                "--box", "big-box",
                "--warpgrid-version", "v0.11.0",
                "--git-sha", "8f00b16",
                "--suites", "teb-hardmode",
            ])
            self.assertEqual(code, 1)
            self.assertIn("uv tool install git+https://github.com/SeraphimSerapis/tool-eval-bench.git", err)

            code_g, _, err_g = self._run([
                "--suite", str(SUITE_PATH),
                "--base-url", "http://127.0.0.1:8080",
                "--model", "Qwen/Qwen4-35B-A3B",
                "--box", "big-box",
                "--warpgrid-version", "v0.11.0",
                "--git-sha", "8f00b16",
                "--suites", "gbench",
            ])
            self.assertEqual(code_g, 1)
            self.assertIn("gbench", err_g)
            self.assertIn("--import-gbench-summary", err_g)

    def test_import_mode_ingests_gbench_and_teb_into_evals_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gbench_file = tmp_path / "summary.json"
            teb_file = tmp_path / "teb.json"
            evals_root = tmp_path / "evals"
            gbench_file.write_text(json.dumps(_sample_gbench_summary()), encoding="utf-8")
            teb_file.write_text(json.dumps(_sample_teb_json()), encoding="utf-8")

            code, out, err = self._run([
                "--suite", str(SUITE_PATH),
                "--evals-root", str(evals_root),
                "--box", "big-box",
                "--model", "Qwen/Qwen4-35B-A3B",
                "--quant", "FP8",
                "--warpgrid-version", "v0.11.0",
                "--git-sha", "8f00b16",
                "--date", "2026-12-23",
                "--import-gbench-summary", str(gbench_file),
                "--import-teb-json", str(teb_file),
            ])
            self.assertEqual(code, 0, err)
            self.assertIn("wrote", out)
            loaded = load_eval_store(evals_root, SUITE)
            self.assertEqual(len(loaded), 1)
            item = loaded[0]
            self.assertEqual(item.box, "big-box")
            self.assertEqual(item.quant, "FP8")
            self.assertAlmostEqual(item.gbench.evals["lcb"].score_pct, 72.5)
            self.assertAlmostEqual(item.teb_hardmode.overall_pct, 94.04, places=2)
            self.assertAlmostEqual(item.teb_hardmode.hardmode_pct, 96.25, places=2)

    def test_failed_teb_process_never_accepts_stale_json_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stale_teb = tmp_path / "stale-teb.json"
            stale_teb.write_text(json.dumps(_sample_teb_json()), encoding="utf-8")
            fake_done = mock.Mock(returncode=1)
            with mock.patch("bench.run_quality.shutil.which", return_value="/usr/bin/tool-eval-bench"), \
                 mock.patch("bench.run_quality.subprocess.run", return_value=fake_done):
                code, _, err = self._run([
                    "--suite", str(SUITE_PATH),
                    "--evals-root", str(tmp_path / "evals"),
                    "--base-url", "http://127.0.0.1:8080",
                    "--model", "Qwen/Qwen4-35B-A3B",
                    "--box", "big-box",
                    "--warpgrid-version", "v0.11.0",
                    "--git-sha", "8f00b16",
                    "--suites", "teb-hardmode",
                    "--teb-json-out", str(stale_teb),
                ])
            self.assertEqual(code, 1)
            self.assertIn("exited with status 1", err)

    def test_explicit_version_detects_git_sha_without_requiring_git_tags(self):
        with mock.patch("bench.run_quality._detect_git_sha", return_value="abc1234"), \
             mock.patch("bench.run_quality._detect_git_version", side_effect=QualityRunError("untagged")):
            code, out, err = self._run([
                "--suite", str(SUITE_PATH),
                "--base-url", "http://127.0.0.1:8080",
                "--model", "Qwen/Qwen4-35B-A3B",
                "--box", "big-box",
                "--warpgrid-version", "v0.11.0",
                "--suites", "teb-hardmode",
                "--dry-run",
            ])
        self.assertEqual(code, 0, err)
        self.assertIn("tool-eval-bench run", out)


class RenderQualityEvalsTest(unittest.TestCase):
    def test_render_without_evals_omits_quality_section(self):
        text = render_benchmarks(SUITE, [], evals=[])
        self.assertNotIn("Quality Evals", text)
        self.assertEqual(text, render_benchmarks(SUITE, []))

    def test_render_with_evals_includes_quality_table(self):
        parsed = parse_eval(_sample_eval_doc(), SUITE)
        text = render_benchmarks(SUITE, [], evals=[parsed])
        self.assertIn("## Quality Evals (`gbench` + TEB Hardmode)", text)
        self.assertIn("Big Box 128 GB", text)
        self.assertIn("Qwen/Qwen4-35B-A3B", text)
        self.assertIn("NVFP4", text)
        self.assertIn("`v0.11.0`", text)
        self.assertIn("72.5%", text)
        self.assertIn("96.0%", text)
        self.assertIn("94.0%", text)
        self.assertIn("81.2%", text)
        self.assertIn("94.0%", text)
        self.assertIn("96.2%", text)

    def test_render_cli_reads_evals_root_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results_root = tmp_path / "results"
            evals_root = tmp_path / "evals"
            bench_md = tmp_path / "BENCHMARKS.md"
            comm_md = tmp_path / "COMMUNITY_BENCHMARKS.md"
            comm_md.write_text(
                "# Community\n\n"
                "<!-- bench:begin (generated by python3 -m bench.render; do not edit inside this block) -->\n"
                "<!-- bench:end -->\n",
                encoding="utf-8",
            )
            write_eval(evals_root, SUITE, _sample_eval_doc())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = render_main([
                    "--suite", str(SUITE_PATH),
                    "--root", str(results_root),
                    "--evals-root", str(evals_root),
                    "--benchmarks", str(bench_md),
                    "--community", str(comm_md),
                ])
            self.assertEqual(code, 0, out.getvalue())
            rendered = bench_md.read_text(encoding="utf-8")
            self.assertIn("## Quality Evals (`gbench` + TEB Hardmode)", rendered)
            self.assertIn("Qwen/Qwen4-35B-A3B", rendered)


if __name__ == "__main__":
    unittest.main()
