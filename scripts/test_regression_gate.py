"""Unit tests for scripts/regression_gate.py (Python 3.10+ stdlib only)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import tempfile
import unittest

import regression_gate


def make_report(
    *,
    backend_resolved: str = "cuda",
    profile: str = "cross-backend-f32",
    measured_runs: int = 2,
    decode_median: float = 100.0,
    decode_iqr: float = 1.0,
    prefill_median: float = 500.0,
    prefill_iqr: float = 5.0,
    ttft_median: float = 20.0,
    ttft_iqr: float = 0.2,
    private_rss_growth_kib: int = 0,
    device_memory_bytes: dict | None = None,
    cpu_fallback_count: int | None = 0,
    logit_metrics: dict | None = None,
    ppl: dict | None = None,
    mode_checks: list[dict] | None = None,
    verdict: str = "pass",
    fail_reasons: list[str] | None = None,
) -> dict:
    """Build a schema_version=1 VerifyReport matching src/verify.rs."""
    if device_memory_bytes is None:
        device_memory_bytes = {
            "sessions": [{"used_bytes": 1_000_000}, {"used_bytes": 1_000_000}],
            "monotonic_growth_bytes": 0,
        }
    if logit_metrics is None:
        logit_metrics = {
            "rows_scored": 33,
            "non_finite_candidate": 0,
            "non_finite_reference": 0,
            "kl_div_mean": 1e-5,
            "kl_div_max": 5e-5,
            "js_div_mean": 5e-6,
            "js_div_max": 2e-5,
            "cosine_sim_min": 0.9999,
            "cosine_sim_mean": 0.99995,
            "max_abs_diff": 1e-4,
            "rms_diff_max": 5e-5,
            "top1_agree_rate": 1.0,
            "top5_overlap_rate": 1.0,
            "delta_nll_mean": 0.0,
            "delta_nll_max": 0.0,
            "greedy_sha256": "deadbeef",
        }
    if ppl is None:
        ppl = {
            "tokens_scored": 64,
            "nll_mean": 2.0,
            "perplexity": 7.38905609893065,
            "non_finite": 0,
        }
    return {
        "schema_version": 1,
        "metadata": {
            "binary_sha256": "abc123",
            "host_os": "linux",
            "host_arch": "x86_64",
            "backend_resolved": backend_resolved,
            "device_name": f"{backend_resolved}:0",
            "model_name": "tiny-qwen3.gguf",
            "model_bytes": 12345678,
            "load_options": {
                "n_ctx": 512,
                "kv_cache_type": "f32",
                "prefill_chunk": 1024,
                "expert_placement": "auto",
                "vram_expert_cache": "auto",
                "cuda_graph": True,
                "max_decode_batch": 4,
            },
            "prompt_sha256": "prompt0001",
            "prompt_tokens": 64,
            "decode_tokens": 32,
        },
        "correctness": {
            "reference_kind": "saved_ref",
            "profile": profile,
            "logit_metrics": logit_metrics,
            "greedy_tokens": [1, 2, 3],
            "greedy_sha256": "deadbeef",
            "ppl": ppl,
            "mode_checks": mode_checks if mode_checks is not None else [],
            "verdict": verdict,
            "fail_reasons": fail_reasons if fail_reasons is not None else [],
        },
        "performance": {
            "warmup_runs": 1,
            "measured_runs": measured_runs,
            "prefill_tps": {
                "samples": [prefill_median] * measured_runs,
                "median": prefill_median,
                "min": prefill_median - prefill_iqr,
                "max": prefill_median + prefill_iqr,
                "iqr": prefill_iqr,
            },
            "decode_tps": {
                "samples": [decode_median] * measured_runs,
                "median": decode_median,
                "min": decode_median - decode_iqr,
                "max": decode_median + decode_iqr,
                "iqr": decode_iqr,
            },
            "ttft_ms": {
                "samples": [ttft_median] * measured_runs,
                "median": ttft_median,
                "min": ttft_median - ttft_iqr,
                "max": ttft_median + ttft_iqr,
                "iqr": ttft_iqr,
            },
            "total_ms": {
                "samples": [500.0] * measured_runs,
                "median": 500.0,
                "min": 495.0,
                "max": 505.0,
                "iqr": 5.0,
            },
            "host_memory_kib": {
                "sessions": [{"rss_anon": 1000, "vm_rss": 2000, "vm_swap": 0}],
                "private_rss_growth_kib": private_rss_growth_kib,
            },
            "device_memory_bytes": device_memory_bytes,
            "cpu_fallback_count": cpu_fallback_count,
        },
    }


def run_cli(
    baseline: dict,
    candidate: dict,
    extra_args: list[str] | None = None,
) -> int:
    """Write baseline/candidate to temp files and invoke regression_gate.main."""
    with tempfile.TemporaryDirectory(prefix="reg_gate_test_") as tmp_str:
        tmp = Path(tmp_str)
        base_path = tmp / "baseline.json"
        cand_path = tmp / "candidate.json"
        base_path.write_text(json.dumps(baseline), encoding="utf-8")
        cand_path.write_text(json.dumps(candidate), encoding="utf-8")
        argv = ["--baseline", str(base_path), "--candidate", str(cand_path)]
        if extra_args:
            argv.extend(extra_args)
        return regression_gate.main(argv)


class RegressionGateTests(unittest.TestCase):
    def test_identical_reports_pass(self):
        base = make_report()
        cand = copy.deepcopy(base)
        self.assertEqual(run_cli(base, cand), 0)

    def test_significant_throughput_drop_fails(self):
        base = make_report(decode_median=100.0, decode_iqr=1.0)
        cand = make_report(decode_median=88.0, decode_iqr=0.88)  # 12% drop, 1% IQR
        self.assertEqual(run_cli(base, cand), 1)

    def test_noisy_throughput_drop_does_not_hard_fail(self):
        base = make_report(decode_median=100.0, decode_iqr=6.0)  # 6% IQR
        cand = make_report(decode_median=92.0, decode_iqr=5.52)  # 8% drop <= 2*6%
        self.assertEqual(run_cli(base, cand), 0)
        self.assertEqual(run_cli(base, cand, ["--strict"]), 1)

    def test_high_jitter_warns_even_with_small_drop(self):
        base = make_report(decode_median=100.0, decode_iqr=8.0)  # 8% IQR > 5%
        cand = make_report(decode_median=99.0, decode_iqr=7.92)  # 1% drop
        with tempfile.TemporaryDirectory() as tmp_str:
            out_json = Path(tmp_str) / "warn.json"
            self.assertEqual(run_cli(base, cand, ["--json-out", str(out_json)]), 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "warn")
        self.assertTrue(payload["warnings"])
        self.assertEqual(run_cli(base, cand, ["--strict"]), 1)

    def test_zero_iqr_baseline_no_div_by_zero(self):
        base = make_report(
            decode_median=100.0,
            decode_iqr=0.0,
            prefill_median=500.0,
            prefill_iqr=0.0,
            ttft_median=20.0,
            ttft_iqr=0.0,
        )
        cand_drop = make_report(
            decode_median=90.0,
            decode_iqr=0.0,
            prefill_median=500.0,
            prefill_iqr=0.0,
            ttft_median=20.0,
            ttft_iqr=0.0,
        )
        self.assertEqual(run_cli(base, cand_drop), 1)

        cand_same = copy.deepcopy(base)
        self.assertEqual(run_cli(base, cand_same), 0)

    def test_nan_overrides_inconclusive_run_count(self):
        base = make_report(measured_runs=2)
        cand = make_report(measured_runs=1)
        cand["correctness"]["logit_metrics"]["non_finite_candidate"] = 1
        self.assertEqual(run_cli(base, cand), 1)

    def test_missing_ppl_in_candidate_when_baseline_has_ppl_is_inconclusive(self):
        base = make_report()
        cand = make_report()
        cand["correctness"]["ppl"] = None
        self.assertEqual(run_cli(base, cand), 2)

        # Missing in both without --require-correctness -> skipped, pass
        base_no_ppl = make_report()
        base_no_ppl["correctness"]["ppl"] = None
        cand_no_ppl = make_report()
        cand_no_ppl["correctness"]["ppl"] = None
        with tempfile.TemporaryDirectory() as tmp_str:
            out_json = Path(tmp_str) / "skip.json"
            self.assertEqual(
                run_cli(base_no_ppl, cand_no_ppl, ["--json-out", str(out_json)]), 0
            )
            payload = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["correctness"]["ppl_status"], "skipped")

        # Missing in both WITH --require-correctness -> inconclusive (exit 2)
        self.assertEqual(
            run_cli(base_no_ppl, cand_no_ppl, ["--require-correctness"]), 2
        )

    def test_rss_and_vram_growth_and_fallback_delta_fail(self):
        base = make_report(
            private_rss_growth_kib=0,
            device_memory_bytes={
                "sessions": [{"used_bytes": 1000}, {"used_bytes": 1000}],
                "monotonic_growth_bytes": 0,
            },
            cpu_fallback_count=1,
        )

        rss_bad = make_report(private_rss_growth_kib=8192)
        self.assertEqual(run_cli(base, rss_bad), 1)

        vram_bad = make_report(
            device_memory_bytes={
                "sessions": [{"used_bytes": 1000}, {"used_bytes": 10_000_000}],
                "monotonic_growth_bytes": 9_999_000,
            }
        )
        self.assertEqual(run_cli(base, vram_bad), 1)

        fallback_bad = make_report(cpu_fallback_count=2)
        self.assertEqual(run_cli(base, fallback_bad), 1)

        # Null cpu_fallback_count or null device_memory_bytes must not fail
        null_cand = make_report(cpu_fallback_count=None)
        null_cand["performance"]["device_memory_bytes"] = None
        self.assertEqual(run_cli(base, null_cand), 0)

    def test_cross_backend_and_profile_override(self):
        base = make_report(backend_resolved="cpu", profile="exact-same-backend")
        cand = make_report(
            backend_resolved="cuda",
            profile="cross-backend-f32",
            decode_median=10.0,  # huge perf diff should be skipped cross-backend
        )
        cand["correctness"]["logit_metrics"]["kl_div_mean"] = 5e-5
        cand["correctness"]["logit_metrics"]["kl_div_max"] = 5e-4
        cand["correctness"]["logit_metrics"]["top1_agree_rate"] = 0.96

        # Without --allow-cross-backend -> exit 2 (inconclusive)
        self.assertEqual(run_cli(base, cand), 2)

        # With --allow-cross-backend -> candidate profile (cross-backend-f32) governs, perf skipped
        self.assertEqual(run_cli(base, cand, ["--allow-cross-backend"]), 0)

        # Candidate profile fails if kl_div_mean exceeds cross-backend-f32 (1e-4)
        cand_worse = copy.deepcopy(cand)
        cand_worse["correctness"]["logit_metrics"]["kl_div_mean"] = 5e-4
        cand_worse["correctness"]["logit_metrics"]["kl_div_max"] = 5e-3
        self.assertEqual(run_cli(base, cand_worse, ["--allow-cross-backend"]), 1)

        # --profile override (compressed-kv-f16 allows kl_div_mean <= 1e-3, kl_div_max <= 1e-2)
        self.assertEqual(
            run_cli(
                base,
                cand_worse,
                ["--allow-cross-backend", "--profile", "compressed_kv_f16"],
            ),
            0,
        )

    def test_markdown_and_json_outputs_written(self):
        base = make_report()
        cand = copy.deepcopy(base)
        with tempfile.TemporaryDirectory(prefix="reg_gate_out_") as tmp_str:
            tmp = Path(tmp_str)
            json_out = tmp / "nested" / "gate.json"
            md_out = tmp / "nested" / "gate.md"
            code = run_cli(
                base,
                cand,
                ["--json-out", str(json_out), "--markdown-out", str(md_out)],
            )
            self.assertEqual(code, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())
            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "pass")
            self.assertEqual(data["exit_code"], 0)
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("pass", md_text.lower())
            self.assertIn("decode_tps", md_text)

    def test_mode_check_failure_and_ttft_warn_and_warn_band(self):
        base = make_report(measured_runs=2, ttft_median=20.0)
        cand_mode_fail = make_report(
            measured_runs=1,
            mode_checks=[
                {
                    "name": "multi_chunk_prefill",
                    "status": "failed",
                    "metrics": None,
                    "reasons": ["max_abs_diff > 1e-4"],
                }
            ],
        )
        # Mode check failure overrides measured_runs == 1 inconclusive
        self.assertEqual(run_cli(base, cand_mode_fail), 1)

        # TTFT regression > max_perf_regression warns (0 normal, 1 --strict)
        cand_ttft = make_report(ttft_median=25.0)
        self.assertEqual(run_cli(base, cand_ttft), 0)
        self.assertEqual(run_cli(base, cand_ttft, ["--strict"]), 1)

        # Throughput drop in [warn_perf_regression, max_perf_regression] warns
        cand_warn_band = make_report(decode_median=95.0, decode_iqr=0.95)  # 5% drop
        self.assertEqual(run_cli(base, cand_warn_band), 0)
        self.assertEqual(run_cli(base, cand_warn_band, ["--strict"]), 1)

    def test_baseline_save_ref_none_logits_with_candidate_ref_logits(self):
        base = make_report()
        base["correctness"]["reference_kind"] = "none"
        base["correctness"]["logit_metrics"] = None
        cand = make_report()
        self.assertEqual(run_cli(base, cand), 0)

        # Missing in candidate when present in baseline -> inconclusive (2)
        base_with_logits = make_report()
        cand_no_logits = make_report()
        cand_no_logits["correctness"]["logit_metrics"] = None
        self.assertEqual(run_cli(base_with_logits, cand_no_logits), 2)

        # Missing in both without --require-correctness -> skipped (0), with -> 2
        self.assertEqual(run_cli(base, cand_no_logits), 0)
        self.assertEqual(run_cli(base, cand_no_logits, ["--require-correctness"]), 2)

    def test_metadata_comparability_mismatches_are_inconclusive(self):
        base = make_report()
        for mutator in (
            lambda r: r.__setitem__("schema_version", 99),
            lambda r: r["metadata"].__setitem__("model_bytes", 999),
            lambda r: r["metadata"].__setitem__("prompt_sha256", "other"),
            lambda r: r["metadata"].__setitem__("prompt_tokens", 128),
            lambda r: r["metadata"].__setitem__("decode_tokens", 16),
            lambda r: r["metadata"]["load_options"].__setitem__("n_ctx", 1024),
        ):
            cand = copy.deepcopy(base)
            mutator(cand)
            self.assertEqual(run_cli(base, cand), 2)

    def test_tolerance_profiles_match_rust_correctness_rs(self):
        """Ensure embedded TOLERANCE_PROFILES matches src/correctness.rs 100%."""
        correctness_rs = Path(__file__).resolve().parent.parent / "src" / "correctness.rs"
        if not correctness_rs.is_file():
            self.skipTest("src/correctness.rs not present")
        text = correctness_rs.read_text(encoding="utf-8")

        # Extract ProfileName::as_str mapping and ToleranceProfile::for_name arms.
        arm_pattern = re.compile(
            r"ProfileName::(\w+)\s*=>\s*Self\s*\{(.*?)\}",
            re.DOTALL,
        )
        as_str_pattern = re.compile(
            r'Self::(\w+)\s*=>\s*"([^"]+)"'
        )
        variant_to_name = dict(as_str_pattern.findall(text))
        fields = (
            "max_abs_diff",
            "kl_div_mean",
            "kl_div_max",
            "js_div_mean",
            "cosine_sim_min",
            "top1_agree_rate",
            "delta_ppl_rel",
        )
        rust_profiles = {}
        for variant, body in arm_pattern.findall(text):
            name = variant_to_name[variant]
            parsed = {}
            for field in fields:
                m = re.search(rf"{field}:\s*(None|Some\(([^)]+)\))", body)
                self.assertIsNotNone(m, f"missing {field} in {variant}")
                parsed[field] = None if m.group(1) == "None" else float(m.group(2))
            rust_profiles[name] = parsed

        self.assertEqual(
            set(rust_profiles.keys()),
            set(regression_gate.TOLERANCE_PROFILES.keys()),
        )
        for name, expected in rust_profiles.items():
            actual = regression_gate.TOLERANCE_PROFILES[name]
            for field, val in expected.items():
                self.assertEqual(
                    actual[field], val, f"mismatch for {name}.{field}"
                )


if __name__ == "__main__":
    unittest.main()
