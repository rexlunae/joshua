//! VRAM expert-cache placement, secondary/overflow cache budgeting, and
//! diagnostic reporting helpers for [`super::Engine`].

use candle_core::Device;

use crate::error::JoshuaError;
use crate::placement::{ExpertPlacement, VramExpertCache};

/// Memory reserved for the KV cache and the OS when auto-sizing the expert
/// cache (see [`super::Engine::auto_expert_budget`]).
pub(super) const AUTO_EXPERT_HEADROOM: u64 = 2 * 1024 * 1024 * 1024;
/// Reserved KV-cache bytes kept clear of the VRAM expert cache (#62 §5):
/// the cache must never push a session's KV out of memory.
pub(super) const DEVICE_KV_RESERVE_BYTES: u64 = 1 << 30;

/// Device memory left for transient buffers (prefill dequantize scratch,
/// packed index/weight uploads, outputs in flight) when the VRAM expert
/// cache is sized automatically: the dense set on the CPU leaves only the
/// expert kernels' scratch on the device; with it on the device the dense
/// prefill dequantize joins in.
pub(super) const DEVICE_SCRATCH_RESERVE_DENSE_ON_CPU: u64 = 512 << 20;
pub(super) const DEVICE_SCRATCH_RESERVE_DENSE_ON_DEVICE: u64 = 1 << 30;

pub(super) struct VramCachePlacementInput {
    pub(super) requested_placement: ExpertPlacement,
    pub(super) placement: crate::placement::ResolvedPlacement,
    pub(super) cache_capable: bool,
    pub(super) qwen4_cuda_cache_capable: bool,
    /// The Qwen loader's whole-expert cache can run (dense set on the
    /// accelerator, experts on the host). Auto never engages it, but an
    /// explicit budget is held to the leftover.
    pub(super) qwen_host_cache_capable: bool,
    pub(super) dense_on_cpu: bool,
    pub(super) expert_on_cpu: bool,
    pub(super) expert_bytes: u64,
    pub(super) dense_upper: u64,
    pub(super) device_budget: Option<u64>,
    pub(super) device_budget_explicit: bool,
    pub(super) session_reserve: u64,
    pub(super) probe_decode_speedup: Option<f64>,
    pub(super) setting: VramExpertCache,
}

#[derive(Debug, PartialEq)]
pub(super) struct VramCachePlacement {
    pub(super) dense_on_cpu: bool,
    pub(super) dense_for_cache: bool,
    pub(super) expert_on_device: bool,
    pub(super) device_expert_cache: Option<u64>,
    pub(super) dense_term: u64,
    pub(super) kv_reserve: u64,
    pub(super) scratch: u64,
    pub(super) leftover: Option<u64>,
    pub(super) auto_sized: bool,
    pub(super) implied: bool,
    pub(super) auto_engaged: bool,
    pub(super) decline: Option<crate::placement::AutoVramCacheDecline>,
}

/// Budget the VRAM expert cache when placed on a separate accelerator from
/// `dense_device`. Neither dense weights nor the KV cache occupy the
/// secondary card, so only headroom and CPU-dense scratch are reserved.
///
/// When `free_memory_measured` is `false` (SYCL/OpenCL without an explicit
/// `--vram-budget`), `Auto`/`Unset` stays disabled rather than sizing from
/// total capacity; explicit `Bytes` budgets are still capped against the
/// reported allowance.
pub(super) fn resolve_secondary_cache_plan(
    qwen_host_cache_capable: bool,
    cache_device_budget: Option<u64>,
    free_memory_measured: bool,
    setting: VramExpertCache,
) -> std::result::Result<Option<u64>, JoshuaError> {
    if !qwen_host_cache_capable {
        return Ok(None);
    }
    let leftover = cache_device_budget.map(|free| {
        crate::placement::device_expert_cache_bytes(
            free,
            0,
            crate::placement::DEVICE_PLACEMENT_HEADROOM + DEVICE_SCRATCH_RESERVE_DENSE_ON_CPU,
            0,
        )
    });
    match setting {
        VramExpertCache::Disabled | VramExpertCache::Bytes(0) => Ok(None),
        VramExpertCache::Auto | VramExpertCache::Unset => {
            if !free_memory_measured {
                Ok(None)
            } else {
                Ok(leftover.filter(|&b| b > 0))
            }
        }
        VramExpertCache::Bytes(requested) => {
            if let Some(available) = leftover {
                if requested > available {
                    return Err(JoshuaError::ModelLoad(format!(
                        "--vram-expert-cache requests {:.2} GiB, but only {:.2} GiB is available \
                         on --expert-cache-device after headroom and scratch reserves; reduce the \
                         cache budget or use `auto`",
                        requested as f64 / 2f64.powi(30),
                        available as f64 / 2f64.powi(30),
                    )));
                }
            }
            Ok(Some(requested))
        }
    }
}

/// Pure decision for sizing the VRAM expert cache and promoting
/// `expert_device` onto the accelerator when a cache-capable architecture
/// (`DeepSeek4` / `DeepSeek41`) keeps the dense set on CPU-BLAS.
pub(super) fn resolve_vram_cache_placement(
    input: &VramCachePlacementInput,
) -> std::result::Result<VramCachePlacement, JoshuaError> {
    let device_cache_target = input.expert_bytes > 0 && input.cache_capable;
    // Only budget a partial cache when a loader can run it on an actual
    // accelerator. A CPU software pool or a second copy of fully uploaded
    // experts would not accelerate decode and could crowd out a draft.
    let can_cache = (device_cache_target
        && (!input.dense_on_cpu || input.requested_placement != ExpertPlacement::Host))
        || (input.expert_bytes > 0 && input.qwen4_cuda_cache_capable);
    let mut dense_on_cpu = input.dense_on_cpu;
    let (mut dense_term, mut kv_reserve, mut scratch) = if dense_on_cpu {
        (0, 0, DEVICE_SCRATCH_RESERVE_DENSE_ON_CPU)
    } else {
        (
            input.dense_upper,
            input.session_reserve,
            DEVICE_SCRATCH_RESERVE_DENSE_ON_DEVICE,
        )
    };
    let mut leftover = input.device_budget.map(|free| {
        crate::placement::device_expert_cache_bytes(
            free,
            dense_term,
            crate::placement::DEVICE_PLACEMENT_HEADROOM + scratch,
            kv_reserve,
        )
    });
    let expert_cache_implied = input.cache_capable
        && input.placement == crate::placement::ResolvedPlacement::Device
        && matches!(input.setting, VramExpertCache::Unset);
    // #114: the auto engagement may move the dense set to CPU-BLAS to grow
    // the cache over the residency floor (see `dense_to_cpu_for_cache`).
    let mut dense_for_cache = false;
    let mut implied = false;
    let mut auto_engaged = false;
    let mut decline_out = None;
    let mut device_expert_cache: Option<u64> = match input.setting {
        VramExpertCache::Disabled | VramExpertCache::Bytes(0) => None,
        VramExpertCache::Bytes(n) => Some(n),
        VramExpertCache::Auto => can_cache.then_some(0),
        VramExpertCache::Unset if expert_cache_implied => {
            implied = true;
            Some(0)
        }
        VramExpertCache::Unset => {
            // The probe figure is the dense set's Q4_K GEMM — a proxy for
            // the expert kernels (the cached deepseek4 experts run
            // IQ2_XXS gate/up and Q2_K down on the device), so this gate
            // is a coarse filter; confirm on hardware.  See
            // `auto_vram_expert_cache`.
            match crate::placement::auto_vram_expert_cache(
                input.requested_placement,
                input.placement,
                input.cache_capable,
                leftover,
                input.expert_bytes,
                input.probe_decode_speedup,
            ) {
                Ok(()) => {
                    auto_engaged = true;
                    Some(0)
                }
                Err(decline) => {
                    // #114: when the only decline is residency and the dense
                    // set on the card is what squeezes the leftover, moving
                    // dense to CPU-BLAS can grow the cache over the floor.
                    if let (Some(avail), Some(speedup)) = (leftover, input.probe_decode_speedup) {
                        if crate::placement::dense_to_cpu_for_cache(
                            &decline,
                            input.cache_capable,
                            dense_term,
                            avail,
                            input.expert_bytes,
                            Some(speedup),
                        )
                        .is_some()
                        {
                            dense_for_cache = true;
                            Some(0)
                        } else {
                            decline_out = Some(decline);
                            None
                        }
                    } else {
                        decline_out = Some(decline);
                        None
                    }
                }
            }
        }
    };
    if dense_for_cache {
        // The engagement moved dense to CPU-BLAS (#114): recompute the
        // leftover with the dense set and dense KV reserve freed, then size
        // the cache from the new leftover below.
        dense_on_cpu = true;
        dense_term = 0;
        kv_reserve = 0;
        scratch = DEVICE_SCRATCH_RESERVE_DENSE_ON_CPU;
        leftover = input.device_budget.map(|free| {
            crate::placement::device_expert_cache_bytes(
                free,
                0,
                crate::placement::DEVICE_PLACEMENT_HEADROOM + scratch,
                0,
            )
        });
    }
    if can_cache || device_cache_target || input.qwen_host_cache_capable {
        if let (Some(requested), Some(available)) = (device_expert_cache, leftover) {
            if requested > available {
                return Err(JoshuaError::ModelLoad(format!(
                    "--vram-expert-cache requests {:.2} GiB, but only {:.2} GiB is available \
                     after dense weights and device reserves ({}); reduce the cache budget, \
                     use `auto`, or adjust --vram-budget",
                    requested as f64 / 2f64.powi(30),
                    available as f64 / 2f64.powi(30),
                    if input.device_budget_explicit {
                        "--vram-budget"
                    } else {
                        "probed free memory"
                    },
                )));
            }
        }
    }
    let auto_sized = device_expert_cache == Some(0);
    if auto_sized {
        // Resolve the auto-size sentinel, including the legacy Unset policy.
        device_expert_cache = match leftover {
            Some(0) | None => None,
            Some(budget) => Some(budget),
        };
    }
    let expert_on_device = if device_cache_target && device_expert_cache.is_some_and(|b| b > 0) {
        true
    } else {
        !input.expert_on_cpu
    };
    Ok(VramCachePlacement {
        dense_on_cpu,
        dense_for_cache,
        expert_on_device,
        device_expert_cache,
        dense_term,
        kv_reserve,
        scratch,
        leftover,
        auto_sized,
        implied,
        auto_engaged,
        decline: decline_out,
    })
}

/// Emit the startup diagnostic log lines describing a primary [`VramCachePlacement`].
pub(super) fn log_primary_cache_plan(
    setting: VramExpertCache,
    cache_plan: &VramCachePlacement,
    device: &Device,
    dense_upper: u64,
    device_budget: Option<u64>,
    probe_decode_speedup: Option<f64>,
) {
    match setting {
        VramExpertCache::Disabled => {
            tracing::info!("vram expert cache: disabled (--vram-expert-cache 0)");
        }
        VramExpertCache::Bytes(0) => {
            tracing::info!("vram expert cache: disabled (a zero byte budget)");
        }
        VramExpertCache::Unset if cache_plan.implied => {
            tracing::info!(
                "expert placement `device` on {device:?}: the routed experts run from a bounded VRAM cache; sizing it as --vram-expert-cache auto"
            );
        }
        VramExpertCache::Unset if cache_plan.auto_engaged => {
            tracing::info!(
                "expert placement `auto` fell back to the host with device memory to spare on {device:?}: engaging a bounded VRAM expert cache over the host pool, sized as --vram-expert-cache auto (#110)"
            );
        }
        VramExpertCache::Unset if cache_plan.dense_for_cache => {
            tracing::info!(
                "vram expert cache: moving the dense set to CPU-BLAS frees \
                 {:.2} GiB on {device:?} and grows the auto cache over the \
                 residency floor (#114); the probe put the device's dense \
                 decode at {:.2}x CPU-BLAS, so the expert residency is the \
                 better use of the card",
                dense_upper as f64 / 2f64.powi(30),
                probe_decode_speedup.unwrap_or(0.0),
            );
        }
        VramExpertCache::Unset => {
            if let Some(decline) = cache_plan.decline.filter(|d| d.applicable()) {
                tracing::info!(
                    "vram expert cache not engaged: {}; --vram-expert-cache auto forces it",
                    decline.describe()
                );
            }
        }
        VramExpertCache::Bytes(_) | VramExpertCache::Auto => {}
    }
    if cache_plan.auto_sized {
        match cache_plan.leftover {
            Some(0) => {
                tracing::info!(
                    "vram-expert-cache auto: no memory left after reserves; disabled"
                );
            }
            Some(budget) => {
                tracing::info!(
                    "vram-expert-cache auto: {:.2} GiB on {:?} ({:.2} GiB device memory − {:.2} GiB dense − {:.2} GiB headroom+scratch − {:.2} GiB KV reserve)",
                    budget as f64 / 2f64.powi(30),
                    device,
                    device_budget.expect("a leftover implies a budget") as f64 / 2f64.powi(30),
                    cache_plan.dense_term as f64 / 2f64.powi(30),
                    (crate::placement::DEVICE_PLACEMENT_HEADROOM + cache_plan.scratch) as f64
                        / 2f64.powi(30),
                    cache_plan.kv_reserve as f64 / 2f64.powi(30),
                );
            }
            None => {
                tracing::info!(
                    "vram-expert-cache auto: no device memory probe and no --vram-budget; disabled"
                );
            }
        }
    }
}

/// Format a single tier's [`crate::residency::DeviceCacheReport`] (plus
/// optional split-dispatch phase timing) as JSON.
fn tier_cache_diagnostics_json(
    report: &crate::residency::DeviceCacheReport,
    split_timing: Option<crate::moe::SplitTimingReport>,
) -> serde_json::Value {
    serde_json::json!({
        "slots": report.slots,
        "budget_bytes": report.budget_bytes,
        "resident": report.resident,
        "hits": report.stats.hits,
        "misses": report.stats.misses,
        "uploads": report.stats.uploads,
        "evictions": report.stats.evictions,
        "upload_failures": report.stats.upload_failures,
        "refused": report.stats.refused,
        "upload_requests": report.upload_requests,
        "upload_drops": report.upload_drops,
        "split_timing": split_timing,
    })
}

/// Build the full diagnostics JSON payload for [`super::Engine::expert_cache_diagnostics`].
pub(super) fn expert_cache_diagnostics_json(
    model: &crate::model::QuantizedModel,
) -> Option<serde_json::Value> {
    let report = model.device_expert_cache()?;
    let overflow = model.overflow_expert_cache().map(|ov| {
        let mut json = tier_cache_diagnostics_json(&ov, model.overflow_split_timing());
        json["host_releases"] = serde_json::json!(ov.host_releases);
        if let Some(info) = model.overflow_cache_info() {
            json["tier_order"] = serde_json::json!(info.tier_order.as_str());
            json["cpu_ram_us"] = serde_json::json!(info.cpu_ram_us);
            json["overflow_gpu_us"] = serde_json::json!(info.overflow_gpu_us);
            json["ram_hits"] = serde_json::json!(info.ram_hits);
            json["drop_host_pages"] = serde_json::json!(info.drop_host_pages);
        }
        json
    });
    let mut payload = tier_cache_diagnostics_json(&report, model.split_timing());
    payload["overflow"] = overflow.unwrap_or(serde_json::Value::Null);
    Some(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_cache_placement_bounds_explicit_qwen_host_cache() {
        const GIB: u64 = 1 << 30;
        let base = VramCachePlacementInput {
            requested_placement: ExpertPlacement::Host,
            placement: crate::placement::ResolvedPlacement::Host,
            cache_capable: false,
            qwen4_cuda_cache_capable: false,
            qwen_host_cache_capable: true,
            dense_on_cpu: false,
            expert_on_cpu: true,
            expert_bytes: 40 * GIB,
            dense_upper: 4 * GIB,
            device_budget: Some(12 * GIB),
            device_budget_explicit: true,
            session_reserve: GIB,
            probe_decode_speedup: None,
            setting: VramExpertCache::Bytes(2 * GIB),
        };
        // A budget that fits is passed through; auto still leaves it off.
        let fits = resolve_vram_cache_placement(&base).unwrap();
        assert_eq!(fits.device_expert_cache, Some(2 * GIB));
        let auto = resolve_vram_cache_placement(&VramCachePlacementInput {
            setting: VramExpertCache::Auto,
            ..base
        })
        .unwrap();
        assert_eq!(auto.device_expert_cache, None);
        // One larger than the VRAM left after dense weights and reserves is
        // refused rather than crowding out the session.
        let err = resolve_vram_cache_placement(&VramCachePlacementInput {
            setting: VramExpertCache::Bytes(11 * GIB),
            ..base
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--vram-expert-cache requests 11.00 GiB"),
            "got: {err}"
        );
    }

    #[test]
    fn vram_cache_placement_keeps_ds4_cache_on_accelerator_with_cpu_dense() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let base = VramCachePlacementInput {
            requested_placement: ExpertPlacement::Auto,
            placement: crate::placement::ResolvedPlacement::Host,
            cache_capable: true,
            qwen4_cuda_cache_capable: false,
            qwen_host_cache_capable: false,
            dense_on_cpu: true,
            expert_on_cpu: true,
            expert_bytes: 72 * GIB,
            dense_upper: 9 * GIB,
            device_budget: Some(16 * GIB),
            device_budget_explicit: true,
            session_reserve: GIB,
            probe_decode_speedup: Some(0.5),
            setting: VramExpertCache::Auto,
        };

        // Default Auto with CPU dense and Auto expert placement sizes from the
        // full card minus headroom and CPU-dense scratch (no KV reserve) and
        // promotes expert_device onto the accelerator.
        let auto = resolve_vram_cache_placement(&base).unwrap();
        assert!(auto.dense_on_cpu);
        assert!(auto.expert_on_device);
        assert!(auto.auto_sized);
        assert_eq!(auto.kv_reserve, 0);
        assert_eq!(auto.device_expert_cache, Some(14 * GIB + 512 * MIB));

        // Explicit byte budget within the available allowance targets the card.
        let fixed = resolve_vram_cache_placement(&VramCachePlacementInput {
            setting: VramExpertCache::Bytes(4 * GIB),
            ..base
        })
        .unwrap();
        assert!(fixed.expert_on_device);
        assert_eq!(fixed.device_expert_cache, Some(4 * GIB));

        // Oversized explicit budget is rejected even when dense is on CPU.
        let err = resolve_vram_cache_placement(&VramCachePlacementInput {
            setting: VramExpertCache::Bytes(15 * GIB),
            ..base
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("only 14.50 GiB is available"), "got: {err}");

        // Explicit Host + Auto stays disabled (preserves opt-out semantics).
        let host_auto = resolve_vram_cache_placement(&VramCachePlacementInput {
            requested_placement: ExpertPlacement::Host,
            ..base
        })
        .unwrap();
        assert!(!host_auto.expert_on_device);
        assert_eq!(host_auto.device_expert_cache, None);

        // Explicit Host + fixed Bytes on a cache-capable accelerator still runs
        // the cache on the accelerator rather than falling back to CPU.
        let host_fixed = resolve_vram_cache_placement(&VramCachePlacementInput {
            requested_placement: ExpertPlacement::Host,
            setting: VramExpertCache::Bytes(4 * GIB),
            ..base
        })
        .unwrap();
        assert!(host_fixed.expert_on_device);
        assert_eq!(host_fixed.device_expert_cache, Some(4 * GIB));

        // Explicit disable opts out cleanly.
        let disabled = resolve_vram_cache_placement(&VramCachePlacementInput {
            setting: VramExpertCache::Disabled,
            ..base
        })
        .unwrap();
        assert!(!disabled.expert_on_device);
        assert_eq!(disabled.device_expert_cache, None);

        // Unset + dense_for_cache (#114) moves dense to CPU, drops kv_reserve
        // to 0, re-sizes from the freed leftover, and keeps expert_on_device.
        let dense_for_cache = resolve_vram_cache_placement(&VramCachePlacementInput {
            dense_on_cpu: false,
            device_budget: Some(13 * GIB),
            probe_decode_speedup: Some(1.0),
            setting: VramExpertCache::Unset,
            ..base
        })
        .unwrap();
        assert!(dense_for_cache.dense_for_cache);
        assert!(dense_for_cache.dense_on_cpu);
        assert!(dense_for_cache.expert_on_device);
        assert_eq!(dense_for_cache.kv_reserve, 0);
        assert_eq!(
            dense_for_cache.device_expert_cache,
            Some(11 * GIB + 512 * MIB)
        );

        // CPU backend (cache_capable = false): Auto stays off, explicit Bytes
        // stays on CPU.
        let cpu_auto = resolve_vram_cache_placement(&VramCachePlacementInput {
            cache_capable: false,
            ..base
        })
        .unwrap();
        assert!(!cpu_auto.expert_on_device);
        assert_eq!(cpu_auto.device_expert_cache, None);

        let cpu_fixed = resolve_vram_cache_placement(&VramCachePlacementInput {
            cache_capable: false,
            setting: VramExpertCache::Bytes(MIB),
            ..base
        })
        .unwrap();
        assert!(!cpu_fixed.expert_on_device);
        assert_eq!(cpu_fixed.device_expert_cache, Some(MIB));
    }

    #[test]
    fn secondary_cache_plan_reserves_only_headroom_and_scratch() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let auto = resolve_secondary_cache_plan(true, Some(16 * GIB), true, VramExpertCache::Auto)
            .unwrap();
        assert_eq!(auto, Some(14 * GIB + 512 * MIB));
        // When the backend only reports total capacity (SYCL/OpenCL), Auto stays off.
        let unmeasured_auto =
            resolve_secondary_cache_plan(true, Some(16 * GIB), false, VramExpertCache::Auto)
                .unwrap();
        assert_eq!(unmeasured_auto, None);
        let fixed = resolve_secondary_cache_plan(
            true,
            Some(16 * GIB),
            false,
            VramExpertCache::Bytes(2 * GIB),
        )
        .unwrap();
        assert_eq!(fixed, Some(2 * GIB));
        let err = resolve_secondary_cache_plan(
            true,
            Some(16 * GIB),
            false,
            VramExpertCache::Bytes(15 * GIB),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("only 14.50 GiB is available"), "got: {err}");
        assert_eq!(
            resolve_secondary_cache_plan(
                false,
                Some(16 * GIB),
                true,
                VramExpertCache::Bytes(2 * GIB),
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn tier_cache_diagnostics_json_matches_expected_schema() {
        let report = crate::residency::DeviceCacheReport {
            slots: 64,
            budget_bytes: 1024 * 1024,
            resident: 12,
            resident_bytes: 512 * 1024,
            stats: crate::residency::DeviceResidencyStats {
                hits: 100,
                misses: 20,
                uploads: 12,
                evictions: 3,
                upload_failures: 1,
                refused: 2,
            },
            upload_requests: 15,
            upload_drops: 0,
            host_releases: 0,
        };
        let v = tier_cache_diagnostics_json(&report, None);
        assert_eq!(v["slots"], 64);
        assert_eq!(v["budget_bytes"], 1024 * 1024);
        assert_eq!(v["resident"], 12);
        assert_eq!(v["hits"], 100);
        assert_eq!(v["misses"], 20);
        assert_eq!(v["uploads"], 12);
        assert_eq!(v["evictions"], 3);
        assert_eq!(v["upload_failures"], 1);
        assert_eq!(v["refused"], 2);
        assert_eq!(v["upload_requests"], 15);
        assert_eq!(v["upload_drops"], 0);
        assert!(v["split_timing"].is_null());
    }
}
