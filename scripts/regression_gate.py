#!/usr/bin/env python3
"""Stdlib-only baseline comparator and regression gate for `joshua verify` artifacts.

Consumes `schema_version: 1` VerifyReport JSON artifacts emitted by `joshua verify`
and exits:
  0 — pass (or warn without --strict)
  1 — hard fail (correctness/NaN, memory/fallback breach, significant perf drop, or warn with --strict)
  2 — inconclusive (incompatible metadata, < 2 measured runs, or missing required correctness data)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

SUPPORTED_SCHEMA_VERSION = 1

# Mirrors `ToleranceProfile::for_name` in `src/correctness.rs`.
TOLERANCE_PROFILES: dict[str, dict[str, float | None]] = {
    "exact-same-backend": {
        "max_abs_diff": 1e-4,
        "kl_div_mean": None,
        "kl_div_max": 1e-6,
        "js_div_mean": None,
        "cosine_sim_min": None,
        "top1_agree_rate": 1.0,
        "delta_ppl_rel": None,
    },
    "batched-decode-gpu-f32": {
        "max_abs_diff": 1e-3,
        "kl_div_mean": None,
        "kl_div_max": 1e-4,
        "js_div_mean": None,
        "cosine_sim_min": 0.999,
        "top1_agree_rate": None,
        "delta_ppl_rel": None,
    },
    "batched-decode-gpu-compressed": {
        "max_abs_diff": 2e-3,
        "kl_div_mean": None,
        "kl_div_max": 1e-4,
        "js_div_mean": None,
        "cosine_sim_min": 0.999,
        "top1_agree_rate": None,
        "delta_ppl_rel": None,
    },
    "cross-backend-f32": {
        "max_abs_diff": None,
        "kl_div_mean": 1e-4,
        "kl_div_max": 1e-3,
        "js_div_mean": None,
        "cosine_sim_min": 0.999,
        "top1_agree_rate": 0.95,
        "delta_ppl_rel": 0.001,
    },
    "compressed-kv-f16": {
        "max_abs_diff": None,
        "kl_div_mean": 1e-3,
        "kl_div_max": 1e-2,
        "js_div_mean": None,
        "cosine_sim_min": 0.995,
        "top1_agree_rate": None,
        "delta_ppl_rel": 0.002,
    },
    "compressed-kv-q8": {
        "max_abs_diff": None,
        "kl_div_mean": 5e-3,
        "kl_div_max": 5e-2,
        "js_div_mean": None,
        "cosine_sim_min": 0.99,
        "top1_agree_rate": None,
        "delta_ppl_rel": 0.01,
    },
    "moe-cross-backend": {
        "max_abs_diff": None,
        "kl_div_mean": None,
        "kl_div_max": None,
        "js_div_mean": 2e-2,
        "cosine_sim_min": 0.985,
        "top1_agree_rate": None,
        "delta_ppl_rel": 0.015,
    },
    "synthetic-moe-cross-backend": {
        "max_abs_diff": None,
        "kl_div_mean": None,
        "kl_div_max": None,
        "js_div_mean": 0.15,
        "cosine_sim_min": 0.85,
        "top1_agree_rate": None,
        "delta_ppl_rel": None,
    },
}

_UPPER_BOUND_LOGIT_FIELDS = (
    "max_abs_diff",
    "kl_div_mean",
    "kl_div_max",
    "js_div_mean",
)
_LOWER_BOUND_LOGIT_FIELDS = (
    "cosine_sim_min",
    "top1_agree_rate",
)


def normalize_profile_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _is_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _as_int(mapping: dict[str, Any], key: str, default: int = 0) -> int | None:
    """Read an integer field; missing returns `default`, explicit null/non-int returns None."""
    if key not in mapping:
        return default
    val = mapping[key]
    if val is None or isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def _is_non_logit_reason(reason: str) -> bool:
    low = reason.strip().lower()
    return low.startswith("ppl ") or low.startswith("ppl.") or low.startswith("mode check ")


def _check_comparability(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    allow_cross_backend: bool,
) -> tuple[list[str], bool]:
    """Return (inconclusive_reasons, is_cross_backend)."""
    reasons: list[str] = []

    base_schema = baseline.get("schema_version")
    cand_schema = candidate.get("schema_version")
    if base_schema != SUPPORTED_SCHEMA_VERSION or cand_schema != SUPPORTED_SCHEMA_VERSION:
        reasons.append(
            f"schema_version mismatch or unsupported (baseline={base_schema}, candidate={cand_schema}, expected={SUPPORTED_SCHEMA_VERSION})"
        )
        return reasons, False

    base_meta = baseline.get("metadata") or {}
    cand_meta = candidate.get("metadata") or {}

    for key in (
        "model_bytes",
        "prompt_sha256",
        "prompt_tokens",
        "decode_tokens",
    ):
        if base_meta.get(key) != cand_meta.get(key):
            reasons.append(
                f"metadata.{key} mismatch (baseline={base_meta.get(key)!r}, candidate={cand_meta.get(key)!r})"
            )

    base_n_ctx = (base_meta.get("load_options") or {}).get("n_ctx")
    cand_n_ctx = (cand_meta.get("load_options") or {}).get("n_ctx")
    if base_n_ctx != cand_n_ctx:
        reasons.append(
            f"metadata.load_options.n_ctx mismatch (baseline={base_n_ctx!r}, candidate={cand_n_ctx!r})"
        )

    base_backend = base_meta.get("backend_resolved")
    cand_backend = cand_meta.get("backend_resolved")
    is_cross_backend = base_backend != cand_backend
    if is_cross_backend and not allow_cross_backend:
        reasons.append(
            f"metadata.backend_resolved mismatch (baseline={base_backend!r}, candidate={cand_backend!r}; pass --allow-cross-backend to compare across backends)"
        )

    return reasons, is_cross_backend


def _check_ppl_corpus_compatibility(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> list[str]:
    """Return reasons the PPL corpus cannot be compared.

    The PPL corpus is scored independently from the prompt and decode probes,
    so a corpus mismatch only skips PPL comparison; it does not make logit or
    performance gates non-comparable.
    """
    reasons: list[str] = []
    base_meta = baseline.get("metadata") or {}
    cand_meta = candidate.get("metadata") or {}
    for key in ("ppl_sha256", "ppl_tokens"):
        if base_meta.get(key) != cand_meta.get(key):
            reasons.append(
                f"metadata.{key} mismatch (baseline={base_meta.get(key)!r}, candidate={cand_meta.get(key)!r})"
            )
    return reasons


def _evaluate_logit_metrics(
    cand_corr: dict[str, Any],
    base_corr: dict[str, Any],
    profile: dict[str, float | None],
    require_correctness: bool,
    hard_fails: list[str],
    inconclusive_reasons: list[str],
) -> str:
    cand_logits = cand_corr.get("logit_metrics")
    base_logits = base_corr.get("logit_metrics")

    if cand_logits is None:
        if cand_corr.get("verdict") == "fail":
            reasons = cand_corr.get("fail_reasons") or ["candidate correctness verdict=fail"]
            logit_failed = False
            for reason in reasons:
                text = str(reason)
                hard_fails.append(text)
                if not _is_non_logit_reason(text):
                    logit_failed = True
            if logit_failed:
                return "fail"
        if base_logits is not None:
            inconclusive_reasons.append(
                "candidate logit_metrics missing while present in baseline"
            )
            return "inconclusive"
        if require_correctness:
            inconclusive_reasons.append(
                "logit_metrics missing in both artifacts (--require-correctness set)"
            )
            return "inconclusive"
        return "skipped"

    before_fails = len(hard_fails)
    non_finite_cand = _as_int(cand_logits, "non_finite_candidate")
    non_finite_ref = _as_int(cand_logits, "non_finite_reference")
    rows_scored = _as_int(cand_logits, "rows_scored")
    if non_finite_cand is None:
        hard_fails.append(
            f"non_finite_candidate={cand_logits.get('non_finite_candidate')!r} (expected integer)"
        )
    elif non_finite_cand > 0:
        hard_fails.append(f"non_finite_candidate={non_finite_cand} (must be 0)")
    if non_finite_ref is None:
        hard_fails.append(
            f"non_finite_reference={cand_logits.get('non_finite_reference')!r} (expected integer)"
        )
    elif non_finite_ref > 0:
        hard_fails.append(f"non_finite_reference={non_finite_ref} (must be 0)")
    if rows_scored is None:
        hard_fails.append(
            f"rows_scored={cand_logits.get('rows_scored')!r} (expected integer)"
        )
    elif rows_scored == 0:
        hard_fails.append("rows_scored=0 (no finite rows scored)")

    for field in _UPPER_BOUND_LOGIT_FIELDS:
        limit = profile.get(field)
        if limit is None:
            continue
        val = cand_logits.get(field)
        if not _is_finite(val) or val > limit:
            hard_fails.append(f"logit_metrics.{field}={val!r} > {limit:.6g}")

    for field in _LOWER_BOUND_LOGIT_FIELDS:
        limit = profile.get(field)
        if limit is None:
            continue
        val = cand_logits.get(field)
        if not _is_finite(val) or val < limit:
            hard_fails.append(f"logit_metrics.{field}={val!r} < {limit:.6g}")

    return "fail" if len(hard_fails) > before_fails else "pass"


def _evaluate_ppl(
    cand_corr: dict[str, Any],
    base_corr: dict[str, Any],
    profile: dict[str, float | None],
    require_correctness: bool,
    hard_fails: list[str],
    inconclusive_reasons: list[str],
    *,
    compare_baseline: bool = True,
) -> tuple[str, float | None]:
    cand_ppl = cand_corr.get("ppl")
    base_ppl = base_corr.get("ppl")

    if cand_ppl is None:
        if base_ppl is not None:
            inconclusive_reasons.append(
                "candidate ppl missing while present in baseline"
            )
            return "inconclusive", None
        if require_correctness:
            inconclusive_reasons.append(
                "ppl missing in both artifacts (--require-correctness set)"
            )
            return "inconclusive", None
        return "skipped", None

    before_fails = len(hard_fails)
    cand_nf = _as_int(cand_ppl, "non_finite")
    cand_val = cand_ppl.get("perplexity")
    cand_nll = cand_ppl.get("nll_mean")
    if cand_nf is None:
        hard_fails.append(
            f"ppl.non_finite={cand_ppl.get('non_finite')!r} (expected integer)"
        )
    elif cand_nf > 0:
        hard_fails.append(f"ppl.non_finite={cand_nf} (must be 0)")
    if not _is_finite(cand_val) or not _is_finite(cand_nll):
        hard_fails.append("candidate ppl contains non-finite perplexity or nll_mean")

    delta_ppl_rel: float | None = None
    ppl_inconclusive = not compare_baseline
    if compare_baseline and base_ppl is not None:
        base_nf = _as_int(base_ppl, "non_finite")
        base_val = base_ppl.get("perplexity")
        if base_nf is None or base_nf > 0 or not _is_finite(base_val) or base_val <= 0.0:
            inconclusive_reasons.append(
                f"baseline ppl is invalid or non-finite (non_finite={base_ppl.get('non_finite')!r}, perplexity={base_val!r})"
            )
            ppl_inconclusive = True
        elif _is_finite(cand_val):
            delta_ppl_rel = (cand_val - base_val) / base_val
            limit = profile.get("delta_ppl_rel")
            if limit is not None and delta_ppl_rel > limit:
                hard_fails.append(
                    f"delta_ppl_rel={delta_ppl_rel:.6f} > {limit:.6f}"
                )
    elif compare_baseline and require_correctness and profile.get("delta_ppl_rel") is not None:
        inconclusive_reasons.append(
            "baseline ppl missing for delta_ppl_rel (--require-correctness set)"
        )
        ppl_inconclusive = True

    if len(hard_fails) > before_fails:
        return "fail", delta_ppl_rel
    if ppl_inconclusive:
        return "inconclusive", delta_ppl_rel
    return "pass", delta_ppl_rel


def _evaluate_mode_checks(
    cand_corr: dict[str, Any],
    hard_fails: list[str],
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for check in cand_corr.get("mode_checks") or []:
        name = check.get("name", "unknown")
        status = check.get("status", "unknown")
        reasons = list(check.get("reasons") or [])
        metrics = check.get("metrics")
        if isinstance(metrics, dict):
            nf_cand = _as_int(metrics, "non_finite_candidate")
            nf_ref = _as_int(metrics, "non_finite_reference")
            if nf_cand is None:
                hard_fails.append(
                    f"mode check '{name}' non_finite_candidate={metrics.get('non_finite_candidate')!r} (expected integer)"
                )
            elif nf_cand > 0:
                hard_fails.append(
                    f"mode check '{name}' non_finite_candidate={nf_cand}"
                )
            if nf_ref is None:
                hard_fails.append(
                    f"mode check '{name}' non_finite_reference={metrics.get('non_finite_reference')!r} (expected integer)"
                )
            elif nf_ref > 0:
                hard_fails.append(
                    f"mode check '{name}' non_finite_reference={nf_ref}"
                )
        if status == "failed":
            detail = f": {'; '.join(reasons)}" if reasons else ""
            hard_fails.append(f"mode check '{name}' failed{detail}")
        summaries.append({"name": name, "status": status, "reasons": reasons})
    return summaries


def _evaluate_throughput_metric(
    name: str,
    base_stat: dict[str, Any],
    cand_stat: dict[str, Any],
    max_perf_regression: float,
    warn_perf_regression: float,
    hard_fails: list[str],
    warnings: list[str],
    inconclusive_reasons: list[str],
) -> dict[str, Any]:
    base_med = base_stat.get("median")
    cand_med = cand_stat.get("median")
    base_iqr = base_stat.get("iqr", 0.0)
    cand_iqr = cand_stat.get("iqr", 0.0)

    if (
        not _is_finite(base_med)
        or not _is_finite(cand_med)
        or base_med <= 0.0
        or cand_med <= 0.0
    ):
        inconclusive_reasons.append(
            f"{name} has non-positive or non-finite median (baseline={base_med!r}, candidate={cand_med!r})"
        )
        return {
            "baseline_median": base_med,
            "candidate_median": cand_med,
            "rel_drop": None,
            "baseline_iqr_rel": None,
            "candidate_iqr_rel": None,
        }

    rel_drop = (base_med - cand_med) / base_med
    base_iqr_rel = (base_iqr / base_med) if (_is_finite(base_iqr) and base_iqr >= 0.0) else 0.0
    cand_iqr_rel = (cand_iqr / cand_med) if (_is_finite(cand_iqr) and cand_iqr >= 0.0) else 0.0
    max_iqr_rel = max(base_iqr_rel, cand_iqr_rel)

    if rel_drop > max_perf_regression and rel_drop > 2.0 * max_iqr_rel:
        hard_fails.append(
            f"{name} dropped {rel_drop * 100:.2f}% (> {max_perf_regression * 100:.2f}% and > 2*noise {2.0 * max_iqr_rel * 100:.2f}%)"
        )
    elif rel_drop > max_perf_regression:
        warnings.append(
            f"{name} dropped {rel_drop * 100:.2f}% (> {max_perf_regression * 100:.2f}%), masked by noise floor (2*iqr_rel={2.0 * max_iqr_rel * 100:.2f}%)"
        )
    elif rel_drop > warn_perf_regression:
        warnings.append(
            f"{name} dropped {rel_drop * 100:.2f}% (> warn {warn_perf_regression * 100:.2f}%)"
        )

    if base_iqr_rel > 0.05 or cand_iqr_rel > 0.05:
        warnings.append(
            f"{name} high noise (baseline_iqr_rel={base_iqr_rel * 100:.2f}%, candidate_iqr_rel={cand_iqr_rel * 100:.2f}% > 5.00%)"
        )

    return {
        "baseline_median": base_med,
        "candidate_median": cand_med,
        "rel_drop": rel_drop,
        "baseline_iqr_rel": base_iqr_rel,
        "candidate_iqr_rel": cand_iqr_rel,
    }


def _evaluate_performance(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    max_perf_regression: float,
    warn_perf_regression: float,
    max_rss_growth_kib: int,
    max_vram_growth_bytes: int,
    hard_fails: list[str],
    warnings: list[str],
    inconclusive_reasons: list[str],
) -> dict[str, Any]:
    base_perf = baseline.get("performance") or {}
    cand_perf = candidate.get("performance") or {}

    base_runs = _as_int(base_perf, "measured_runs")
    cand_runs = _as_int(cand_perf, "measured_runs")
    if base_runs is None or cand_runs is None or base_runs < 2 or cand_runs < 2:
        inconclusive_reasons.append(
            f"fewer than 2 measured runs (baseline={base_perf.get('measured_runs')!r}, candidate={cand_perf.get('measured_runs')!r})"
        )

    metrics: dict[str, Any] = {}
    for metric_name in ("decode_tps", "prefill_tps"):
        metrics[metric_name] = _evaluate_throughput_metric(
            metric_name,
            base_perf.get(metric_name) or {},
            cand_perf.get(metric_name) or {},
            max_perf_regression,
            warn_perf_regression,
            hard_fails,
            warnings,
            inconclusive_reasons,
        )

    # TTFT regression (lower is better) warns when exceeding max_perf_regression.
    base_ttft = (base_perf.get("ttft_ms") or {}).get("median")
    cand_ttft = (cand_perf.get("ttft_ms") or {}).get("median")
    ttft_rel_increase: float | None = None
    if _is_finite(base_ttft) and _is_finite(cand_ttft) and base_ttft > 0.0:
        ttft_rel_increase = (cand_ttft - base_ttft) / base_ttft
        if ttft_rel_increase > max_perf_regression:
            warnings.append(
                f"ttft_ms regressed {ttft_rel_increase * 100:.2f}% (> {max_perf_regression * 100:.2f}%)"
            )
    metrics["ttft_ms"] = {
        "baseline_median": base_ttft,
        "candidate_median": cand_ttft,
        "rel_increase": ttft_rel_increase,
    }

    # Host RSS growth.
    host_mem = cand_perf.get("host_memory_kib") or {}
    if "private_rss_growth_kib" in host_mem:
        rss_growth = _as_int(host_mem, "private_rss_growth_kib")
        if rss_growth is None:
            inconclusive_reasons.append(
                f"private_rss_growth_kib={host_mem.get('private_rss_growth_kib')!r} (expected integer)"
            )
        elif rss_growth > max_rss_growth_kib:
            hard_fails.append(
                f"private_rss_growth_kib={rss_growth} > {max_rss_growth_kib}"
            )
    else:
        rss_growth = None

    # Device VRAM monotonic growth.
    dev_mem = cand_perf.get("device_memory_bytes")
    vram_growth: int | None = None
    if dev_mem is not None:
        vram_growth = _as_int(dev_mem, "monotonic_growth_bytes")
        if vram_growth is None:
            inconclusive_reasons.append(
                f"device_memory_bytes.monotonic_growth_bytes={dev_mem.get('monotonic_growth_bytes')!r} (expected integer)"
            )
        elif vram_growth > max_vram_growth_bytes:
            hard_fails.append(
                f"device_memory_bytes.monotonic_growth_bytes={vram_growth} > {max_vram_growth_bytes}"
            )

    # Single-run CPU fallback count delta.
    base_fb = base_perf.get("cpu_fallback_count")
    cand_fb = cand_perf.get("cpu_fallback_count")
    if base_fb is not None and cand_fb is not None:
        if (
            isinstance(base_fb, bool)
            or not isinstance(base_fb, int)
            or isinstance(cand_fb, bool)
            or not isinstance(cand_fb, int)
        ):
            inconclusive_reasons.append(
                f"cpu_fallback_count invalid (baseline={base_fb!r}, candidate={cand_fb!r})"
            )
        elif cand_fb > base_fb:
            hard_fails.append(
                f"cpu_fallback_count increased from {base_fb} to {cand_fb}"
            )

    return {
        "status": "evaluated",
        "baseline_measured_runs": base_runs,
        "candidate_measured_runs": cand_runs,
        "metrics": metrics,
        "private_rss_growth_kib": rss_growth,
        "device_vram_growth_bytes": vram_growth,
        "cpu_fallback_count": {
            "baseline": base_fb,
            "candidate": cand_fb,
        },
    }


def evaluate_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_perf_regression: float = 0.07,
    warn_perf_regression: float = 0.03,
    max_rss_growth_kib: int = 4096,
    max_vram_growth_bytes: int = 4194304,
    profile_override: str | None = None,
    require_correctness: bool = False,
    allow_cross_backend: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    """Compare candidate VerifyReport against baseline and return gate verdict dict."""
    hard_fails: list[str] = []
    warnings: list[str] = []
    comparability_reasons, is_cross_backend = _check_comparability(
        baseline, candidate, allow_cross_backend
    )
    ppl_corpus_reasons = _check_ppl_corpus_compatibility(baseline, candidate)
    inconclusive_reasons = list(comparability_reasons)

    cand_corr = candidate.get("correctness") or {}
    base_corr = baseline.get("correctness") or {}

    raw_profile = profile_override or cand_corr.get("profile") or "cross-backend-f32"
    active_profile_name = normalize_profile_name(raw_profile)
    profile = TOLERANCE_PROFILES.get(active_profile_name)

    if profile is None:
        inconclusive_reasons.append(f"unknown tolerance profile {raw_profile!r}")
        logit_status = "inconclusive"
        ppl_status = "inconclusive"
        delta_ppl_rel = None
        mode_checks = _evaluate_mode_checks(cand_corr, hard_fails)
    elif comparability_reasons:
        # Still detect candidate NaN/Inf or failed mode checks so crashes never downgrade to INCONCLUSIVE.
        mode_checks = _evaluate_mode_checks(cand_corr, hard_fails)
        logit_failed = False
        ppl_failed = False
        cand_logits = cand_corr.get("logit_metrics")
        if isinstance(cand_logits, dict):
            nf_cand = _as_int(cand_logits, "non_finite_candidate")
            nf_ref = _as_int(cand_logits, "non_finite_reference")
            if nf_cand is None:
                hard_fails.append(
                    f"non_finite_candidate={cand_logits.get('non_finite_candidate')!r} (expected integer)"
                )
                logit_failed = True
            elif nf_cand > 0:
                hard_fails.append(f"non_finite_candidate={nf_cand} (must be 0)")
                logit_failed = True
            if nf_ref is None:
                hard_fails.append(
                    f"non_finite_reference={cand_logits.get('non_finite_reference')!r} (expected integer)"
                )
                logit_failed = True
            elif nf_ref > 0:
                hard_fails.append(f"non_finite_reference={nf_ref} (must be 0)")
                logit_failed = True
        elif cand_corr.get("verdict") == "fail":
            for reason in cand_corr.get("fail_reasons") or []:
                text = str(reason)
                low = text.strip().lower()
                if "non_finite" in low or "non-finite" in low:
                    hard_fails.append(text)
                    if low.startswith("ppl ") or low.startswith("ppl."):
                        ppl_failed = True
                    elif not low.startswith("mode check "):
                        logit_failed = True
        cand_ppl = cand_corr.get("ppl")
        if isinstance(cand_ppl, dict):
            cand_ppl_nf = _as_int(cand_ppl, "non_finite")
            if cand_ppl_nf is None:
                hard_fails.append(
                    f"ppl.non_finite={cand_ppl.get('non_finite')!r} (expected integer)"
                )
                ppl_failed = True
            elif (
                cand_ppl_nf > 0
                or not _is_finite(cand_ppl.get("perplexity"))
                or not _is_finite(cand_ppl.get("nll_mean"))
            ):
                hard_fails.append("candidate ppl contains non-finite values")
                ppl_failed = True
        logit_status = "fail" if logit_failed else "inconclusive"
        ppl_status = "fail" if ppl_failed else "inconclusive"
        delta_ppl_rel = None
    else:
        logit_status = _evaluate_logit_metrics(
            cand_corr,
            base_corr,
            profile,
            require_correctness,
            hard_fails,
            inconclusive_reasons,
        )
        if ppl_corpus_reasons:
            inconclusive_reasons.extend(ppl_corpus_reasons)
        ppl_status, delta_ppl_rel = _evaluate_ppl(
            cand_corr,
            base_corr,
            profile,
            require_correctness,
            hard_fails,
            inconclusive_reasons,
            compare_baseline=not ppl_corpus_reasons,
        )
        mode_checks = _evaluate_mode_checks(cand_corr, hard_fails)

    if comparability_reasons:
        perf_summary: dict[str, Any] = {
            "status": "skipped",
            "reason": "baseline and candidate metadata are not comparable",
        }
    elif is_cross_backend and allow_cross_backend:
        perf_summary = {
            "status": "skipped",
            "reason": "cross-backend comparison skips performance gates",
        }
    else:
        perf_summary = _evaluate_performance(
            baseline,
            candidate,
            max_perf_regression,
            warn_perf_regression,
            max_rss_growth_kib,
            max_vram_growth_bytes,
            hard_fails,
            warnings,
            inconclusive_reasons,
        )

    # Precedence: correctness/hard failures override inconclusive; inconclusive
    # overrides warnings; --strict turns warnings into exit 1.
    if hard_fails:
        status = "fail"
        exit_code = 1
    elif inconclusive_reasons:
        status = "inconclusive"
        exit_code = 2
    elif warnings:
        status = "warn"
        exit_code = 1 if strict else 0
    else:
        status = "pass"
        exit_code = 0

    return {
        "status": status,
        "exit_code": exit_code,
        "profile": active_profile_name,
        "strict": strict,
        "allow_cross_backend": allow_cross_backend,
        "is_cross_backend": is_cross_backend,
        "hard_fails": hard_fails,
        "warnings": warnings,
        "inconclusive_reasons": inconclusive_reasons,
        "correctness": {
            "logit_status": logit_status,
            "ppl_status": ppl_status,
            "delta_ppl_rel": delta_ppl_rel,
            "mode_checks": mode_checks,
        },
        "performance": perf_summary,
        "baseline_metadata": baseline.get("metadata"),
        "candidate_metadata": candidate.get("metadata"),
    }


def _fmt_pct(value: float | None) -> str:
    if value is None or not _is_finite(value):
        return "n/a"
    return f"{value * 100:+.2f}%"


def render_markdown(result: dict[str, Any]) -> str:
    """Render a concise Markdown summary for CI logs and PR comments."""
    base_meta = result.get("baseline_metadata") or {}
    cand_meta = result.get("candidate_metadata") or {}
    corr = result["correctness"]
    perf = result["performance"]

    lines = [
        f"## Joshua Regression Gate: `{result['status'].upper()}` (exit {result['exit_code']})",
        "",
        f"- **Model:** `{cand_meta.get('model_name', 'unknown')}`",
        f"- **Backends:** baseline=`{base_meta.get('backend_resolved', 'unknown')}` vs candidate=`{cand_meta.get('backend_resolved', 'unknown')}`",
        f"- **Profile:** `{result['profile']}`",
        f"- **Correctness:** logits=`{corr['logit_status']}`, ppl=`{corr['ppl_status']}`"
        + (
            f" (delta_ppl={_fmt_pct(corr['delta_ppl_rel'])})"
            if corr["delta_ppl_rel"] is not None
            else ""
        ),
    ]

    if perf["status"] == "skipped":
        lines.append(f"- **Performance:** skipped ({perf['reason']})")
    else:
        metrics = perf["metrics"]
        lines.extend(
            [
                "",
                "| Metric | Baseline | Candidate | Delta |",
                "|---|---:|---:|---:|",
            ]
        )
        for name in ("decode_tps", "prefill_tps"):
            m = metrics[name]
            delta = -m["rel_drop"] if m["rel_drop"] is not None else None
            lines.append(
                f"| `{name}` | {m['baseline_median']} | {m['candidate_median']} | {_fmt_pct(delta)} |"
            )
        ttft = metrics["ttft_ms"]
        lines.append(
            f"| `ttft_ms` | {ttft['baseline_median']} | {ttft['candidate_median']} | {_fmt_pct(ttft['rel_increase'])} |"
        )
        lines.append("")
        lines.append(
            f"- **Memory / Fallbacks:** rss_growth_kib=`{perf['private_rss_growth_kib']}`, "
            f"vram_growth_bytes=`{perf['device_vram_growth_bytes']}`, "
            f"cpu_fallback=`{perf['cpu_fallback_count']['baseline']} -> {perf['cpu_fallback_count']['candidate']}`"
        )

    for heading, key in (
        ("Hard Failures", "hard_fails"),
        ("Inconclusive Reasons", "inconclusive_reasons"),
        ("Warnings", "warnings"),
    ):
        items = result[key]
        if items:
            lines.append("")
            lines.append(f"### {heading}")
            for item in items:
                lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare candidate VerifyReport JSON against a pinned baseline."
    )
    parser.add_argument("--baseline", required=True, type=Path, help="Baseline VerifyReport JSON path")
    parser.add_argument("--candidate", required=True, type=Path, help="Candidate VerifyReport JSON path")
    parser.add_argument(
        "--max-perf-regression",
        type=float,
        default=0.07,
        help="Max allowed relative throughput drop / TTFT increase (default: 0.07)",
    )
    parser.add_argument(
        "--warn-perf-regression",
        type=float,
        default=0.03,
        help="Relative throughput drop warning threshold (default: 0.03)",
    )
    parser.add_argument(
        "--max-rss-growth-kib",
        type=int,
        default=4096,
        help="Max allowed private RSS growth in KiB (default: 4096)",
    )
    parser.add_argument(
        "--max-vram-growth-bytes",
        type=int,
        default=4194304,
        help="Max allowed monotonic device VRAM growth in bytes (default: 4194304)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Override ToleranceProfile name (kebab-case or snake_case)",
    )
    parser.add_argument(
        "--require-correctness",
        action="store_true",
        help="Exit 2 (inconclusive) if logit_metrics or ppl is missing",
    )
    parser.add_argument(
        "--allow-cross-backend",
        action="store_true",
        help="Allow mismatched backend_resolved and skip performance gates",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures (exit 1 instead of 0)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write gate result JSON")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Write Markdown summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.profile is not None:
        normalized = normalize_profile_name(args.profile)
        if normalized not in TOLERANCE_PROFILES:
            parser.error(
                f"unknown --profile {args.profile!r}; expected one of: {', '.join(sorted(TOLERANCE_PROFILES))}"
            )

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))

    result = evaluate_reports(
        baseline,
        candidate,
        max_perf_regression=args.max_perf_regression,
        warn_perf_regression=args.warn_perf_regression,
        max_rss_growth_kib=args.max_rss_growth_kib,
        max_vram_growth_bytes=args.max_vram_growth_bytes,
        profile_override=args.profile,
        require_correctness=args.require_correctness,
        allow_cross_backend=args.allow_cross_backend,
        strict=args.strict,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    md = render_markdown(result)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    print(
        f"regression_gate: status={result['status']} exit={result['exit_code']} profile={result['profile']}"
    )
    for item in result["hard_fails"]:
        print(f"  FAIL: {item}", file=sys.stderr)
    for item in result["inconclusive_reasons"]:
        print(f"  INCONCLUSIVE: {item}", file=sys.stderr)
    for item in result["warnings"]:
        print(f"  WARN: {item}", file=sys.stderr)

    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
