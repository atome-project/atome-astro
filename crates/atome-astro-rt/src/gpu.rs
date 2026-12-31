// SPDX-License-Identifier: MIT

//! # Live-GPU wave-front renderer (`--features cuda`)
//!
//! Executes `kernels/grrt_woodcock.cu` (`grrt_init_rays`, `grrt_woodcock_step`,
//! `grrt_accumulate_chunk`) together with `atome-mc-cuda`'s shared
//! `compact_queue.cu` and `reduce_tallies.cu` directly on NVIDIA silicon via
//! `atome_mc_cuda::driver::GpuLaunch`. This crate remains strictly
//! `#![forbid(unsafe_code)]`.

use atome_mc_cuda::launch::{BlockRule, GridRule, KernelDescriptor, ParamKind};

use ParamKind::{
    ConstF64, ConstU32, ConstU64, F64, MutF64, MutU8, MutU32, MutU64, U32, U64,
};

// - kernel descriptor section                                                        - //

/// Embedded header-free CUDA C++20 source for all three `grrt_*` kernels.
pub const GRRT_WOODCOCK_SRC: &str = include_str!("../kernels/grrt_woodcock.cu");

/// Embedded header-free CUDA C++20 source for all three `grrt_kerr_*` kernels.
pub const GRRT_KERR_SRC: &str = include_str!("../kernels/grrt_kerr.cu");

/// Embedded header-free CUDA C++20 source for both `grrt_kerr_pol_*` kernels.
pub const GRRT_KERR_POL_SRC: &str = include_str!("../kernels/grrt_kerr_pol.cu");

/// Static [`KernelDescriptor`] matching `grrt_init_rays` (40 parameters).
#[rustfmt::skip]
pub const GRRT_INIT_RAYS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_woodcock",
    name: "grrt_init_rays",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        U32, U32, U32, U32, U32, U32, U32,
        U64, U64, U64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutU64, MutU64, MutU32, MutU32,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_woodcock_step` (28 parameters).
#[rustfmt::skip]
pub const GRRT_WOODCOCK_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_woodcock",
    name: "grrt_woodcock_step",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        ConstU64, MutU64, U64,
        MutU8, MutU32,
        F64, F64, F64, F64, F64, F64, F64, F64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_accumulate_chunk` (8 parameters).
#[rustfmt::skip]
pub const GRRT_ACCUMULATE_CHUNK_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_woodcock",
    name: "grrt_accumulate_chunk",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64,
        U32, U32,
    ],
};

/// All descriptors in `kernels/grrt_woodcock.cu` in declaration order.
pub const GRRT_DESCRIPTORS: [KernelDescriptor; 3] = [
    GRRT_INIT_RAYS_DESCRIPTOR,
    GRRT_WOODCOCK_DESCRIPTOR,
    GRRT_ACCUMULATE_CHUNK_DESCRIPTOR,
];

/// Static [`KernelDescriptor`] matching `grrt_kerr_init_rays` (42 parameters).
#[rustfmt::skip]
pub const GRRT_KERR_INIT_RAYS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr",
    name: "grrt_kerr_init_rays",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        U32, U32, U32, U32, U32, U32, U32,
        U64, U64, U64,
        F64, F64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutU64, MutU64, MutU32, MutU32,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_kerr_step` (22 parameters).
#[rustfmt::skip]
pub const GRRT_KERR_STEP_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr",
    name: "grrt_kerr_step",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 96,
    params: &[
        ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        ConstU64, MutU64, U64,
        MutU8, MutU8, MutU32,
        ConstF64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_kerr_shade_escaped` (16 params).
#[rustfmt::skip]
pub const GRRT_KERR_SHADE_ESCAPED_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr",
    name: "grrt_kerr_shade_escaped",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ParamKind::ConstU8,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64,
        F64, F64,
        U32,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_kerr_slowlight_trace` (18 params).
#[rustfmt::skip]
pub const GRRT_KERR_SLOWLIGHT_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr",
    name: "grrt_kerr_slowlight_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        U32, U32, U32, U32, U32, U32, U32,
        U64, U64, U64,
        U32,
        ConstF64,
        U32, U32,
        MutF64, MutF64, MutF64, MutU32,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_kerr_grmhd_trace` (16 params).
#[rustfmt::skip]
pub const GRRT_KERR_GRMHD_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr",
    name: "grrt_kerr_grmhd_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64, ConstF64,
        U32, U32, U32,
        U32, U32, U32, U32,
        U64,
        MutF64, MutF64, MutF64, MutU64,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_kerr_accumulate_chunk` (8 params).
#[rustfmt::skip]
pub const GRRT_KERR_ACCUMULATE_CHUNK_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr",
    name: "grrt_kerr_accumulate_chunk",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64,
        U32, U32,
    ],
};

/// All descriptors in `kernels/grrt_kerr.cu` in declaration order.
pub const KERR_DESCRIPTORS: [KernelDescriptor; 6] = [
    GRRT_KERR_INIT_RAYS_DESCRIPTOR,
    GRRT_KERR_STEP_DESCRIPTOR,
    GRRT_KERR_SHADE_ESCAPED_DESCRIPTOR,
    GRRT_KERR_ACCUMULATE_CHUNK_DESCRIPTOR,
    GRRT_KERR_SLOWLIGHT_TRACE_DESCRIPTOR,
    GRRT_KERR_GRMHD_TRACE_DESCRIPTOR,
];

/// Static [`KernelDescriptor`] matching `grrt_kerr_pol_step` (17 parameters).
#[rustfmt::skip]
pub const GRRT_KERR_POL_STEP_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr_pol",
    name: "grrt_kerr_pol_step",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        MutF64, MutF64, MutF64, MutF64,
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        F64,
        U32,
    ],
};

/// Static [`KernelDescriptor`] matching `grrt_kerr_pol_transport` (15 parameters).
#[rustfmt::skip]
pub const GRRT_KERR_POL_TRANSPORT_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr_pol",
    name: "grrt_kerr_pol_transport",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        MutF64, MutF64, MutF64, MutF64,
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        F64, F64, F64,
        U32,
    ],
};

/// Embedded header-free CUDA C++20 source for GPU bloom & tonemap kernels.
pub const POSTPROC_BLOOM_SRC: &str = include_str!("../kernels/postproc_bloom.cu");

/// Static [`KernelDescriptor`] matching `grrt_kerr_pol_trace` (10 parameters).
#[rustfmt::skip]
pub const GRRT_KERR_POL_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "grrt_kerr_pol",
    name: "grrt_kerr_pol_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, U32, U32, U32, F64, F64,
        MutF64, MutF64, MutF64, MutF64,
    ],
};

/// All descriptors in `kernels/grrt_kerr_pol.cu` in declaration order.
pub const KERR_POL_DESCRIPTORS: [KernelDescriptor; 3] = [
    GRRT_KERR_POL_STEP_DESCRIPTOR,
    GRRT_KERR_POL_TRANSPORT_DESCRIPTOR,
    GRRT_KERR_POL_TRACE_DESCRIPTOR,
];

/// Static [`KernelDescriptor`] matching `postproc_regrade_hdr` (4 params).
#[rustfmt::skip]
pub const POSTPROC_REGRADE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "postproc_bloom",
    name: "postproc_regrade_hdr",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, MutU32, U32, U32],
};

/// Static [`KernelDescriptor`] matching `postproc_bright_down2` (6 params).
#[rustfmt::skip]
pub const POSTPROC_BRIGHT_DOWN2_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "postproc_bloom",
    name: "postproc_bright_down2",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, MutU32, U32, U32, U32, U32],
};

/// Static [`KernelDescriptor`] matching `postproc_down2` (6 params).
#[rustfmt::skip]
pub const POSTPROC_DOWN2_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "postproc_bloom",
    name: "postproc_down2",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, MutU32, U32, U32, U32, U32],
};

/// Static [`KernelDescriptor`] matching `postproc_blur_h` (4 params).
#[rustfmt::skip]
pub const POSTPROC_BLUR_H_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "postproc_bloom",
    name: "postproc_blur_h",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, MutU32, U32, U32],
};

/// Static [`KernelDescriptor`] matching `postproc_blur_v` (4 params).
#[rustfmt::skip]
pub const POSTPROC_BLUR_V_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "postproc_bloom",
    name: "postproc_blur_v",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, MutU32, U32, U32],
};

/// Static [`KernelDescriptor`] matching `postproc_accum_up` (8 params).
#[rustfmt::skip]
pub const POSTPROC_ACCUM_UP_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "postproc_bloom",
    name: "postproc_accum_up",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, MutU32, U32, U32, U32, U32, F64, U32],
};

/// Static [`KernelDescriptor`] matching `postproc_tonemap_u8` (9 params).
#[rustfmt::skip]
pub const POSTPROC_TONEMAP_U8_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "postproc_bloom",
    name: "postproc_tonemap_u8",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, ConstU32, MutU8, U32, U32, U32, U32, F64, U32],
};

/// Default inner-loop geodesic/Woodcock sub-steps per GPU compaction launch.
pub const DEFAULT_STEPS_PER_LAUNCH: u32 = 64;

/// Upper bound on concurrent rays per VRAM chunk (`<= ~3.3 GiB` `SoA` working set).
pub const MAX_CHUNK_RAYS: usize = 24_000_000;

/// GPU execution tuning options controlling batching and VRAM chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuExecOptions {
    /// Geodesic/Woodcock sub-steps executed in registers per kernel launch.
    pub steps_per_launch: u32,
    /// Optional explicit samples-per-chunk override (`None` = auto from VRAM).
    pub chunk_spp_override: Option<u32>,
}

impl Default for GpuExecOptions {
    fn default() -> Self {
        Self {
            steps_per_launch: DEFAULT_STEPS_PER_LAUNCH,
            chunk_spp_override: None,
        }
    }
}

/// Computes a safe VRAM-bounded `chunk_spp` for `n_pixels` and `total_spp`.
#[must_use]
pub fn auto_chunk_spp(n_pixels: usize, total_spp: u32, total_vram_bytes: usize) -> u32 {
    if n_pixels == 0 || total_spp == 0 {
        return 1;
    }
    // Conservative ~160 B/ray working set using <= 25% of total VRAM.
    let vram_budget = (total_vram_bytes / 4) / 160;
    let max_rays = vram_budget.clamp(65_536, MAX_CHUNK_RAYS);
    let max_spp_fit = u32::try_from(max_rays / n_pixels)
        .unwrap_or(u32::MAX)
        .max(1);
    max_spp_fit.min(total_spp)
}

// - live cuda renderer section                                                       - //

#[cfg(feature = "cuda")]
mod live {
    use super::{
        GRRT_ACCUMULATE_CHUNK_DESCRIPTOR, GRRT_INIT_RAYS_DESCRIPTOR,
        GRRT_KERR_ACCUMULATE_CHUNK_DESCRIPTOR, GRRT_KERR_INIT_RAYS_DESCRIPTOR,
        GRRT_KERR_SRC, GRRT_KERR_STEP_DESCRIPTOR, GRRT_WOODCOCK_DESCRIPTOR,
        GRRT_WOODCOCK_SRC, GpuExecOptions, auto_chunk_spp,
    };
    use crate::kerr::{
        KerrDiskCorona, KerrRenderConfig, build_kerr_camera, validate_kerr_config,
    };
    use crate::medium::SchwarzschildDiskCorona;
    use crate::render::{FrameBuffer, RenderConfig, build_camera, validate_config};
    use atome_mc_cuda::driver::{
        CudaFunction, CudaModule, CudaRuntime, CudaSlice, CudaStream, GpuLaunch,
        GpuReduceWorkspace, PtxDiskCache, embedded_kernel_source,
    };
    use atome_mc_cuda::launch::{DEFAULT_BLOCK_DIM, kernel_descriptor};
    use atome_mc_kernel::error::McError;
    use atome_mc_kernel::estimator::{Estimator, EstimatorKind, TallyId, TallyStore};
    use std::sync::Arc;

    struct RayDeviceBuffers {
        pos_x: CudaSlice<f64>,
        pos_y: CudaSlice<f64>,
        pos_z: CudaSlice<f64>,
        dir_u: CudaSlice<f64>,
        dir_v: CudaSlice<f64>,
        dir_w: CudaSlice<f64>,
        th_r: CudaSlice<f64>,
        th_g: CudaSlice<f64>,
        th_b: CudaSlice<f64>,
        rad_r: CudaSlice<f64>,
        rad_g: CudaSlice<f64>,
        rad_b: CudaSlice<f64>,
        rng_origin: CudaSlice<u64>,
        rng_counter: CudaSlice<u64>,
    }

    struct CompactScratch {
        active_in: CudaSlice<u32>,
        active_out: CudaSlice<u32>,
        keep_flags: CudaSlice<u8>,
        escaped_flags: CudaSlice<u8>,
        ray_err: CudaSlice<u32>,
        compact_status: CudaSlice<u32>,
        local_offsets: CudaSlice<u32>,
        block_totals: CudaSlice<u32>,
        block_offsets: CudaSlice<u32>,
        global_offsets: CudaSlice<u32>,
        kept: CudaSlice<u32>,
        scan_status: CudaSlice<u32>,
    }

    struct AccumBuffers {
        r: CudaSlice<f64>,
        g: CudaSlice<f64>,
        b: CudaSlice<f64>,
    }

    struct LoadedKernels {
        init_rays: CudaFunction,
        step: CudaFunction,
        accum: CudaFunction,
        kerr_init: CudaFunction,
        kerr_step: CudaFunction,
        kerr_shade_escaped: CudaFunction,
        kerr_slowlight: CudaFunction,
        kerr_grmhd: CudaFunction,
        kerr_accum: CudaFunction,
        block_scan: CudaFunction,
        scan_blocks: CudaFunction,
        compact: CudaFunction,
        reduce_mod: Arc<CudaModule>,
    }

    fn load_kernels(
        rt: &CudaRuntime,
        cache: &PtxDiskCache,
    ) -> Result<LoadedKernels, McError> {
        let step_mod =
            rt.compile_and_load_module(cache, "grrt_woodcock", GRRT_WOODCOCK_SRC, &[])?;
        let kerr_mod =
            rt.compile_and_load_module(cache, "grrt_kerr", GRRT_KERR_SRC, &[])?;
        let cmp_src = embedded_kernel_source("compact_queue")
            .ok_or_else(|| McError::Launch("missing compact_queue.cu".into()))?;
        let cmp_mod = rt.compile_and_load_module(cache, "compact_queue", cmp_src, &[])?;
        let red_src = embedded_kernel_source("reduce_tallies")
            .ok_or_else(|| McError::Launch("missing reduce_tallies.cu".into()))?;
        let reduce_mod =
            rt.compile_and_load_module(cache, "reduce_tallies", red_src, &[])?;
        Ok(LoadedKernels {
            init_rays: CudaRuntime::load_function(&step_mod, "grrt_init_rays")?,
            step: CudaRuntime::load_function(&step_mod, "grrt_woodcock_step")?,
            accum: CudaRuntime::load_function(&step_mod, "grrt_accumulate_chunk")?,
            kerr_init: CudaRuntime::load_function(&kerr_mod, "grrt_kerr_init_rays")?,
            kerr_step: CudaRuntime::load_function(&kerr_mod, "grrt_kerr_step")?,
            kerr_shade_escaped: CudaRuntime::load_function(
                &kerr_mod,
                "grrt_kerr_shade_escaped",
            )?,
            kerr_slowlight: CudaRuntime::load_function(
                &kerr_mod,
                "grrt_kerr_slowlight_trace",
            )?,
            kerr_grmhd: CudaRuntime::load_function(&kerr_mod, "grrt_kerr_grmhd_trace")?,
            kerr_accum: CudaRuntime::load_function(
                &kerr_mod,
                "grrt_kerr_accumulate_chunk",
            )?,
            block_scan: CudaRuntime::load_function(&cmp_mod, "compact_queue_block_scan")?,
            scan_blocks: CudaRuntime::load_function(
                &cmp_mod,
                "compact_queue_scan_blocks",
            )?,
            compact: CudaRuntime::load_function(&cmp_mod, "compact_queue")?,
            reduce_mod,
        })
    }

    fn check_status(status: &[u32], kernel: &str) -> Result<(), McError> {
        for (i, &code) in status.iter().enumerate() {
            if code != 0 {
                return Err(McError::Launch(format!(
                    "kernel {kernel} status {code} at lane {i}"
                )));
            }
        }
        Ok(())
    }

    struct AllocatedWorkspace {
        n_pixels: usize,
        chunk_rays: usize,
        rays: RayDeviceBuffers,
        sc: CompactScratch,
        accum: AccumBuffers,
        d_kerr_scene: CudaSlice<f64>,
        d_red_norm: CudaSlice<f64>,
        reduce_ws: GpuReduceWorkspace,
        host_kept: [u32; 1],
        host_scan_st: [u32; 1],
        host_ray_err: Vec<u32>,
        host_acc_r: Vec<f64>,
        host_acc_g: Vec<f64>,
        host_acc_b: Vec<f64>,
        host_red_norm: Vec<f64>,
    }

    /// Persistent live-GPU renderer reusing compiled PTX modules, VRAM ray
    /// banks, accumulation buffers, and `GpuReduceWorkspace` across every
    /// sample chunk and animation frame.
    pub struct GpuRenderer {
        stream: Arc<CudaStream>,
        kernels: LoadedKernels,
        ws: Option<AllocatedWorkspace>,
    }

    struct InitChunkArgs<'a> {
        cfg: &'a RenderConfig,
        row_start: usize,
        tile_height: usize,
        sample_offset: u32,
        chunk_spp: u32,
        stride: u64,
    }

    struct StepChunkArgs<'a> {
        medium: &'a SchwarzschildDiskCorona,
        chunk_rays: usize,
        n_active: u32,
        sub_steps: u32,
        stride: u64,
    }

    struct KerrInitChunkArgs<'a> {
        cfg: &'a KerrRenderConfig,
        medium: &'a KerrDiskCorona,
        row_start: usize,
        tile_height: usize,
        sample_offset: u32,
        chunk_spp: u32,
        stride: u64,
    }

    struct KerrStepChunkArgs {
        chunk_rays: usize,
        n_active: u32,
        sub_steps: u32,
        stride: u64,
    }

    impl GpuRenderer {
        /// Compiles/loads all required CUDA modules once on `rt`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if `NVRTC` compilation or entry-point
        /// lookup fails.
        pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
            let kernels = load_kernels(rt, cache)?;
            Ok(Self {
                stream: rt.default_stream(),
                kernels,
                ws: None,
            })
        }

        fn ensure_workspace(
            &mut self,
            rt: &CudaRuntime,
            n_pixels: usize,
            chunk_rays: usize,
        ) -> Result<(), McError> {
            let reuse = self
                .ws
                .as_ref()
                .is_some_and(|w| w.n_pixels >= n_pixels && w.chunk_rays >= chunk_rays);
            if reuse {
                return Ok(());
            }
            let cap_u32 = u32::try_from(chunk_rays)
                .map_err(|_| McError::Launch("chunk_rays overflows u32".into()))?;
            let max_blocks = usize::try_from(cap_u32.div_ceil(DEFAULT_BLOCK_DIM))
                .map_err(|_| McError::Launch("max_blocks overflow".into()))?;
            let s = &self.stream;
            let rays = RayDeviceBuffers {
                pos_x: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                pos_y: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                pos_z: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                dir_u: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                dir_v: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                dir_w: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                th_r: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                th_g: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                th_b: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                rad_r: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                rad_g: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                rad_b: rt.alloc_zeros::<f64>(s, chunk_rays)?,
                rng_origin: rt.alloc_zeros::<u64>(s, chunk_rays)?,
                rng_counter: rt.alloc_zeros::<u64>(s, chunk_rays)?,
            };
            let sc = CompactScratch {
                active_in: rt.alloc_zeros::<u32>(s, chunk_rays)?,
                active_out: rt.alloc_zeros::<u32>(s, chunk_rays)?,
                keep_flags: rt.alloc_zeros::<u8>(s, chunk_rays)?,
                escaped_flags: rt.alloc_zeros::<u8>(s, chunk_rays)?,
                ray_err: rt.alloc_zeros::<u32>(s, chunk_rays)?,
                compact_status: rt.alloc_zeros::<u32>(s, chunk_rays)?,
                local_offsets: rt.alloc_zeros::<u32>(s, chunk_rays)?,
                block_totals: rt.alloc_zeros::<u32>(s, max_blocks)?,
                block_offsets: rt.alloc_zeros::<u32>(s, max_blocks)?,
                global_offsets: rt.alloc_zeros::<u32>(s, chunk_rays + 1)?,
                kept: rt.alloc_zeros::<u32>(s, 1)?,
                scan_status: rt.alloc_zeros::<u32>(s, 1)?,
            };
            let accum = AccumBuffers {
                r: rt.alloc_zeros::<f64>(s, n_pixels)?,
                g: rt.alloc_zeros::<f64>(s, n_pixels)?,
                b: rt.alloc_zeros::<f64>(s, n_pixels)?,
            };
            let d_kerr_scene = rt.alloc_zeros::<f64>(s, 12)?;
            let d_red_norm = rt.alloc_zeros::<f64>(s, n_pixels)?;
            let reduce_ws =
                GpuReduceWorkspace::new(rt, s, &self.kernels.reduce_mod, n_pixels, 1)?;
            self.ws = Some(AllocatedWorkspace {
                n_pixels,
                chunk_rays,
                rays,
                sc,
                accum,
                d_kerr_scene,
                d_red_norm,
                reduce_ws,
                host_kept: [0_u32],
                host_scan_st: [0_u32],
                host_ray_err: vec![0_u32; chunk_rays],
                host_acc_r: vec![0.0_f64; n_pixels],
                host_acc_g: vec![0.0_f64; n_pixels],
                host_acc_b: vec![0.0_f64; n_pixels],
                host_red_norm: vec![0.0_f64; n_pixels],
            });
            Ok(())
        }

        fn launch_init_chunk(
            &mut self,
            args: &InitChunkArgs<'_>,
            n_pixels: usize,
            chunk_rays: usize,
        ) -> Result<(), McError> {
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
            let cam = build_camera(args.cfg)?;
            let width_u32 = u32::try_from(args.cfg.width)
                .map_err(|_| McError::Launch("width overflows u32".into()))?;
            let height_u32 = u32::try_from(args.cfg.height)
                .map_err(|_| McError::Launch("height overflows u32".into()))?;
            let row_start_u32 = u32::try_from(args.row_start)
                .map_err(|_| McError::Launch("row_start overflows u32".into()))?;
            let tile_h_u32 = u32::try_from(args.tile_height)
                .map_err(|_| McError::Launch("tile_height overflows u32".into()))?;
            let rays_u32 = u32::try_from(chunk_rays)
                .map_err(|_| McError::Launch("chunk_rays overflows u32".into()))?;
            let grid = rays_u32.div_ceil(DEFAULT_BLOCK_DIM);
            let _ = n_pixels;

            GpuLaunch::new(
                &self.stream,
                &self.kernels.init_rays,
                &GRRT_INIT_RAYS_DESCRIPTOR,
            )
            .u32(&width_u32)
            .u32(&height_u32)
            .u32(&row_start_u32)
            .u32(&tile_h_u32)
            .u32(&args.cfg.spp)
            .u32(&args.sample_offset)
            .u32(&args.chunk_spp)
            .u64(&args.cfg.seed)
            .u64(&args.cfg.frame_index)
            .u64(&args.stride)
            .f64(&cam.eye.x)
            .f64(&cam.eye.y)
            .f64(&cam.eye.z)
            .f64(&cam.fwd.u)
            .f64(&cam.fwd.v)
            .f64(&cam.fwd.w)
            .f64(&cam.right.u)
            .f64(&cam.right.v)
            .f64(&cam.right.w)
            .f64(&cam.up.u)
            .f64(&cam.up.v)
            .f64(&cam.up.w)
            .f64(&cam.half_w)
            .f64(&cam.half_h)
            .mut_f64(&mut ws.rays.pos_x, chunk_rays)
            .mut_f64(&mut ws.rays.pos_y, chunk_rays)
            .mut_f64(&mut ws.rays.pos_z, chunk_rays)
            .mut_f64(&mut ws.rays.dir_u, chunk_rays)
            .mut_f64(&mut ws.rays.dir_v, chunk_rays)
            .mut_f64(&mut ws.rays.dir_w, chunk_rays)
            .mut_f64(&mut ws.rays.th_r, chunk_rays)
            .mut_f64(&mut ws.rays.th_g, chunk_rays)
            .mut_f64(&mut ws.rays.th_b, chunk_rays)
            .mut_f64(&mut ws.rays.rad_r, chunk_rays)
            .mut_f64(&mut ws.rays.rad_g, chunk_rays)
            .mut_f64(&mut ws.rays.rad_b, chunk_rays)
            .mut_u64(&mut ws.rays.rng_origin, chunk_rays)
            .mut_u64(&mut ws.rays.rng_counter, chunk_rays)
            .mut_u32(&mut ws.sc.active_in, chunk_rays)
            .mut_u32(&mut ws.sc.ray_err, chunk_rays)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        fn launch_step_and_compact(
            &mut self,
            rt: &CudaRuntime,
            p: &StepChunkArgs<'_>,
        ) -> Result<u32, McError> {
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
            let n_act_usize = usize::try_from(p.n_active)
                .map_err(|_| McError::Launch("n_active conversion overflow".into()))?;
            let n_blocks = p.n_active.div_ceil(DEFAULT_BLOCK_DIM);
            let n_blk_usize = usize::try_from(n_blocks)
                .map_err(|_| McError::Launch("n_blocks conversion overflow".into()))?;
            let desc_bscan = kernel_descriptor("compact_queue_block_scan")
                .ok_or_else(|| McError::Launch("missing block_scan descriptor".into()))?;
            let desc_sblk =
                kernel_descriptor("compact_queue_scan_blocks").ok_or_else(|| {
                    McError::Launch("missing scan_blocks descriptor".into())
                })?;
            let desc_cmp = kernel_descriptor("compact_queue").ok_or_else(|| {
                McError::Launch("missing compact_queue descriptor".into())
            })?;

            let m = p.medium;
            GpuLaunch::new(&self.stream, &self.kernels.step, &GRRT_WOODCOCK_DESCRIPTOR)
                .const_u32(&ws.sc.active_in, n_act_usize)
                .mut_f64(&mut ws.rays.pos_x, p.chunk_rays)
                .mut_f64(&mut ws.rays.pos_y, p.chunk_rays)
                .mut_f64(&mut ws.rays.pos_z, p.chunk_rays)
                .mut_f64(&mut ws.rays.dir_u, p.chunk_rays)
                .mut_f64(&mut ws.rays.dir_v, p.chunk_rays)
                .mut_f64(&mut ws.rays.dir_w, p.chunk_rays)
                .mut_f64(&mut ws.rays.th_r, p.chunk_rays)
                .mut_f64(&mut ws.rays.th_g, p.chunk_rays)
                .mut_f64(&mut ws.rays.th_b, p.chunk_rays)
                .mut_f64(&mut ws.rays.rad_r, p.chunk_rays)
                .mut_f64(&mut ws.rays.rad_g, p.chunk_rays)
                .mut_f64(&mut ws.rays.rad_b, p.chunk_rays)
                .const_u64(&ws.rays.rng_origin, p.chunk_rays)
                .mut_u64(&mut ws.rays.rng_counter, p.chunk_rays)
                .u64(&p.stride)
                .mut_u8(&mut ws.sc.keep_flags, n_act_usize)
                .mut_u32(&mut ws.sc.ray_err, p.chunk_rays)
                .f64(&m.r_s)
                .f64(&m.r_outer)
                .f64(&m.r_in)
                .f64(&m.r_out)
                .f64(&m.disk_sigma0)
                .f64(&m.corona_sigma0)
                .f64(&m.albedo)
                .f64(&m.hg_asymmetry)
                .u32(&p.sub_steps)
                .u32(&p.n_active)
                .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(&self.stream, &self.kernels.block_scan, desc_bscan)
                .const_u8(&ws.sc.keep_flags, n_act_usize)
                .mut_u32(&mut ws.sc.local_offsets, n_act_usize)
                .mut_u32(&mut ws.sc.block_totals, n_blk_usize)
                .mut_u32(&mut ws.sc.compact_status, n_act_usize)
                .u32(&p.n_active)
                .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(&self.stream, &self.kernels.scan_blocks, desc_sblk)
                .const_u32(&ws.sc.block_totals, n_blk_usize)
                .mut_u32(&mut ws.sc.block_offsets, n_blk_usize)
                .mut_u32(&mut ws.sc.kept, 1)
                .mut_u32(&mut ws.sc.scan_status, 1)
                .u32(&n_blocks)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(&self.stream, &self.kernels.compact, desc_cmp)
                .const_u32(&ws.sc.active_in, n_act_usize)
                .const_u8(&ws.sc.keep_flags, n_act_usize)
                .const_u32(&ws.sc.local_offsets, n_act_usize)
                .const_u32(&ws.sc.block_offsets, n_blk_usize)
                .const_u32(&ws.sc.kept, 1)
                .mut_u32(&mut ws.sc.active_out, n_act_usize)
                .mut_u32(&mut ws.sc.global_offsets, n_act_usize + 1)
                .mut_u32(&mut ws.sc.compact_status, n_act_usize)
                .u32(&p.n_active)
                .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

            rt.dtoh_into(&self.stream, &ws.sc.scan_status, &mut ws.host_scan_st)?;
            check_status(&ws.host_scan_st, "compact_queue_scan_blocks")?;
            rt.dtoh_into(&self.stream, &ws.sc.kept, &mut ws.host_kept)?;
            std::mem::swap(&mut ws.sc.active_in, &mut ws.sc.active_out);
            Ok(ws.host_kept[0])
        }

        fn accumulate_and_check(
            &mut self,
            rt: &CudaRuntime,
            n_pixels: usize,
            chunk_rays: usize,
            chunk_spp: u32,
        ) -> Result<(), McError> {
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
            let err_slice = ws
                .host_ray_err
                .get_mut(..chunk_rays)
                .ok_or_else(|| McError::Launch("short host_ray_err buffer".into()))?;
            rt.dtoh_into(&self.stream, &ws.sc.ray_err, err_slice)?;
            check_status(err_slice, "grrt_woodcock_step")?;
            rt.dtoh_into(&self.stream, &ws.sc.compact_status, err_slice)?;
            check_status(err_slice, "compact_queue")?;

            let n_px_u32 = u32::try_from(n_pixels)
                .map_err(|_| McError::Launch("n_pixels overflows u32".into()))?;
            let grid = n_px_u32.div_ceil(DEFAULT_BLOCK_DIM);
            GpuLaunch::new(
                &self.stream,
                &self.kernels.accum,
                &GRRT_ACCUMULATE_CHUNK_DESCRIPTOR,
            )
            .const_f64(&ws.rays.rad_r, chunk_rays)
            .const_f64(&ws.rays.rad_g, chunk_rays)
            .const_f64(&ws.rays.rad_b, chunk_rays)
            .mut_f64(&mut ws.accum.r, n_pixels)
            .mut_f64(&mut ws.accum.g, n_pixels)
            .mut_f64(&mut ws.accum.b, n_pixels)
            .u32(&n_px_u32)
            .u32(&chunk_spp)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        fn finalize_gpu_frame(
            &mut self,
            rt: &CudaRuntime,
            width: usize,
            height: usize,
            spp: u32,
            n_pixels: usize,
        ) -> Result<FrameBuffer, McError> {
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
            let acc_r = ws
                .host_acc_r
                .get_mut(..n_pixels)
                .ok_or_else(|| McError::Launch("short host_acc_r".into()))?;
            let acc_g = ws
                .host_acc_g
                .get_mut(..n_pixels)
                .ok_or_else(|| McError::Launch("short host_acc_g".into()))?;
            let acc_b = ws
                .host_acc_b
                .get_mut(..n_pixels)
                .ok_or_else(|| McError::Launch("short host_acc_b".into()))?;
            rt.dtoh_into(&self.stream, &ws.accum.r, acc_r)?;
            rt.dtoh_into(&self.stream, &ws.accum.g, acc_g)?;
            rt.dtoh_into(&self.stream, &ws.accum.b, acc_b)?;

            let inv_spp = 1.0 / f64::from(spp);
            let mut rgb = Vec::with_capacity(n_pixels);
            let red_norm = ws
                .host_red_norm
                .get_mut(..n_pixels)
                .ok_or_else(|| McError::Launch("short host_red_norm".into()))?;
            let mut store = TallyStore::with_capacity(3);
            let red_id = TallyId {
                cell: 0,
                reaction: 0,
                energy_bin: 0,
            };
            for p in 0..n_pixels {
                let r = acc_r.get(p).copied().unwrap_or(0.0) * inv_spp;
                let g = acc_g.get(p).copied().unwrap_or(0.0) * inv_spp;
                let b = acc_b.get(p).copied().unwrap_or(0.0) * inv_spp;
                rgb.push([r, g, b]);
                if let Some(dst) = red_norm.get_mut(p) {
                    *dst = r;
                }
                store.track_length(&red_id, r, 1.0, 1.0);
            }
            rt.htod_into(&self.stream, red_norm, &mut ws.d_red_norm)?;
            let red_channel_sum = ws
                .reduce_ws
                .reduce_device_tallies(rt, &self.stream, &ws.d_red_norm, n_pixels, 1)?
                .first()
                .copied()
                .unwrap_or(0.0);
            let global_red_tally = store
                .score(&atome_mc_kernel::estimator::TallyKey::new(
                    red_id,
                    EstimatorKind::TrackLength,
                ))
                .map_or(0.0, |s| s.value);

            Ok(FrameBuffer {
                width,
                height,
                rgb,
                real_collisions: 0,
                virtual_collisions: 0,
                boundary_events: 0,
                horizon_absorptions: 0,
                red_channel_sum,
                global_red_tally,
            })
        }

        /// Renders one frame on the live GPU using VRAM-bounded sample chunking
        /// and batched inner-loop stepping with zero host ray allocation.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid configuration, driver errors, or
        /// non-zero device status codes.
        pub fn render_frame(
            &mut self,
            cfg: &RenderConfig,
            medium: &SchwarzschildDiskCorona,
            rt: &CudaRuntime,
            exec: &GpuExecOptions,
        ) -> Result<FrameBuffer, McError> {
            self.render_tile(cfg, medium, rt, exec, 0, cfg.height)
        }

        /// Renders horizontal strip `[row_start, row_start + tile_height)` on
        /// the live GPU with exact global RNG indexing (`0`-ULP identical to
        /// [`Self::render_frame`]), enabling VRAM-bounded 18K IMAX stills.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid strip bounds, driver errors, or
        /// non-zero device status codes.
        pub fn render_tile(
            &mut self,
            cfg: &RenderConfig,
            medium: &SchwarzschildDiskCorona,
            rt: &CudaRuntime,
            exec: &GpuExecOptions,
            row_start: usize,
            tile_height: usize,
        ) -> Result<FrameBuffer, McError> {
            let _ = validate_config(cfg)?;
            if tile_height == 0 || row_start.saturating_add(tile_height) > cfg.height {
                return Err(McError::Launch(
                    "tile strip out of bounds for frame height".into(),
                ));
            }
            let n_pixels = cfg
                .width
                .checked_mul(tile_height)
                .ok_or_else(|| McError::Launch("tile pixel count overflow".into()))?;
            let stride = u64::from(cfg.max_steps) * 4 + 16;
            let steps_per_launch = exec.steps_per_launch.max(1);
            let max_chunk_spp = exec.chunk_spp_override.map_or_else(
                || auto_chunk_spp(n_pixels, cfg.spp, rt.info.total_vram_bytes),
                |s| s.max(1).min(cfg.spp),
            );
            let max_chunk_rays = n_pixels
                .checked_mul(usize::try_from(max_chunk_spp).unwrap_or(1))
                .ok_or_else(|| McError::Launch("max_chunk_rays overflow".into()))?;
            self.ensure_workspace(rt, n_pixels, max_chunk_rays)?;

            {
                let ws = self
                    .ws
                    .as_mut()
                    .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
                rt.memset_zeros(&self.stream, &mut ws.accum.r)?;
                rt.memset_zeros(&self.stream, &mut ws.accum.g)?;
                rt.memset_zeros(&self.stream, &mut ws.accum.b)?;
            }

            let mut sample_offset = 0_u32;
            while sample_offset < cfg.spp {
                let chunk_spp = max_chunk_spp.min(cfg.spp - sample_offset);
                let chunk_rays = n_pixels
                    .checked_mul(usize::try_from(chunk_spp).unwrap_or(1))
                    .ok_or_else(|| McError::Launch("chunk_rays overflow".into()))?;
                let init_args = InitChunkArgs {
                    cfg,
                    row_start,
                    tile_height,
                    sample_offset,
                    chunk_spp,
                    stride,
                };
                self.launch_init_chunk(&init_args, n_pixels, chunk_rays)?;
                if let Some(ws) = self.ws.as_mut() {
                    rt.memset_zeros(&self.stream, &mut ws.sc.compact_status)?;
                }

                let mut n_active = u32::try_from(chunk_rays)
                    .map_err(|_| McError::Launch("chunk_rays overflows u32".into()))?;
                let mut done_steps = 0_u32;
                while done_steps < cfg.max_steps && n_active > 0 {
                    let sub_steps = steps_per_launch.min(cfg.max_steps - done_steps);
                    let step_args = StepChunkArgs {
                        medium,
                        chunk_rays,
                        n_active,
                        sub_steps,
                        stride,
                    };
                    n_active = self.launch_step_and_compact(rt, &step_args)?;
                    done_steps = done_steps.saturating_add(sub_steps);
                }

                self.accumulate_and_check(rt, n_pixels, chunk_rays, chunk_spp)?;
                sample_offset = sample_offset.saturating_add(chunk_spp);
            }

            self.finalize_gpu_frame(rt, cfg.width, tile_height, cfg.spp, n_pixels)
        }

        fn launch_kerr_init_chunk(
            &mut self,
            args: &KerrInitChunkArgs<'_>,
            n_pixels: usize,
            chunk_rays: usize,
        ) -> Result<(), McError> {
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
            let cam = build_kerr_camera(args.cfg)?;
            let width_u32 = u32::try_from(args.cfg.width)
                .map_err(|_| McError::Launch("width overflows u32".into()))?;
            let height_u32 = u32::try_from(args.cfg.height)
                .map_err(|_| McError::Launch("height overflows u32".into()))?;
            let row_start_u32 = u32::try_from(args.row_start)
                .map_err(|_| McError::Launch("row_start overflows u32".into()))?;
            let tile_h_u32 = u32::try_from(args.tile_height)
                .map_err(|_| McError::Launch("tile_height overflows u32".into()))?;
            let rays_u32 = u32::try_from(chunk_rays)
                .map_err(|_| McError::Launch("chunk_rays overflows u32".into()))?;
            let grid = rays_u32.div_ceil(DEFAULT_BLOCK_DIM);
            let _ = n_pixels;
            let m = args.medium;

            GpuLaunch::new(
                &self.stream,
                &self.kernels.kerr_init,
                &GRRT_KERR_INIT_RAYS_DESCRIPTOR,
            )
            .u32(&width_u32)
            .u32(&height_u32)
            .u32(&row_start_u32)
            .u32(&tile_h_u32)
            .u32(&args.cfg.spp)
            .u32(&args.sample_offset)
            .u32(&args.chunk_spp)
            .u64(&args.cfg.seed)
            .u64(&args.cfg.frame_index)
            .u64(&args.stride)
            .f64(&m.mass)
            .f64(&m.spin)
            .f64(&cam.eye.x)
            .f64(&cam.eye.y)
            .f64(&cam.eye.z)
            .f64(&cam.fwd.u)
            .f64(&cam.fwd.v)
            .f64(&cam.fwd.w)
            .f64(&cam.right.u)
            .f64(&cam.right.v)
            .f64(&cam.right.w)
            .f64(&cam.up.u)
            .f64(&cam.up.v)
            .f64(&cam.up.w)
            .f64(&cam.half_w)
            .f64(&cam.half_h)
            .mut_f64(&mut ws.rays.pos_x, chunk_rays)
            .mut_f64(&mut ws.rays.pos_y, chunk_rays)
            .mut_f64(&mut ws.rays.pos_z, chunk_rays)
            .mut_f64(&mut ws.rays.dir_u, chunk_rays)
            .mut_f64(&mut ws.rays.dir_v, chunk_rays)
            .mut_f64(&mut ws.rays.dir_w, chunk_rays)
            .mut_f64(&mut ws.rays.th_r, chunk_rays)
            .mut_f64(&mut ws.rays.th_g, chunk_rays)
            .mut_f64(&mut ws.rays.th_b, chunk_rays)
            .mut_f64(&mut ws.rays.rad_r, chunk_rays)
            .mut_f64(&mut ws.rays.rad_g, chunk_rays)
            .mut_f64(&mut ws.rays.rad_b, chunk_rays)
            .mut_u64(&mut ws.rays.rng_origin, chunk_rays)
            .mut_u64(&mut ws.rays.rng_counter, chunk_rays)
            .mut_u32(&mut ws.sc.active_in, chunk_rays)
            .mut_u32(&mut ws.sc.ray_err, chunk_rays)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        fn launch_kerr_step_and_compact(
            &mut self,
            rt: &CudaRuntime,
            p: &KerrStepChunkArgs,
        ) -> Result<u32, McError> {
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
            let n_act_usize = usize::try_from(p.n_active)
                .map_err(|_| McError::Launch("n_active conversion overflow".into()))?;
            let n_blocks = p.n_active.div_ceil(DEFAULT_BLOCK_DIM);
            let n_blk_usize = usize::try_from(n_blocks)
                .map_err(|_| McError::Launch("n_blocks conversion overflow".into()))?;
            let desc_bscan = kernel_descriptor("compact_queue_block_scan")
                .ok_or_else(|| McError::Launch("missing block_scan descriptor".into()))?;
            let desc_sblk =
                kernel_descriptor("compact_queue_scan_blocks").ok_or_else(|| {
                    McError::Launch("missing scan_blocks descriptor".into())
                })?;
            let desc_cmp = kernel_descriptor("compact_queue").ok_or_else(|| {
                McError::Launch("missing compact_queue descriptor".into())
            })?;

            GpuLaunch::new(
                &self.stream,
                &self.kernels.kerr_step,
                &GRRT_KERR_STEP_DESCRIPTOR,
            )
            .const_u32(&ws.sc.active_in, n_act_usize)
            .mut_f64(&mut ws.rays.pos_x, p.chunk_rays)
            .mut_f64(&mut ws.rays.pos_y, p.chunk_rays)
            .mut_f64(&mut ws.rays.pos_z, p.chunk_rays)
            .mut_f64(&mut ws.rays.dir_u, p.chunk_rays)
            .mut_f64(&mut ws.rays.dir_v, p.chunk_rays)
            .mut_f64(&mut ws.rays.dir_w, p.chunk_rays)
            .mut_f64(&mut ws.rays.th_r, p.chunk_rays)
            .mut_f64(&mut ws.rays.th_g, p.chunk_rays)
            .mut_f64(&mut ws.rays.th_b, p.chunk_rays)
            .mut_f64(&mut ws.rays.rad_r, p.chunk_rays)
            .mut_f64(&mut ws.rays.rad_g, p.chunk_rays)
            .mut_f64(&mut ws.rays.rad_b, p.chunk_rays)
            .const_u64(&ws.rays.rng_origin, p.chunk_rays)
            .mut_u64(&mut ws.rays.rng_counter, p.chunk_rays)
            .u64(&p.stride)
            .mut_u8(&mut ws.sc.keep_flags, n_act_usize)
            .mut_u8(&mut ws.sc.escaped_flags, p.chunk_rays)
            .mut_u32(&mut ws.sc.ray_err, p.chunk_rays)
            .const_f64(&ws.d_kerr_scene, 12)
            .u32(&p.sub_steps)
            .u32(&p.n_active)
            .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(&self.stream, &self.kernels.block_scan, desc_bscan)
                .const_u8(&ws.sc.keep_flags, n_act_usize)
                .mut_u32(&mut ws.sc.local_offsets, n_act_usize)
                .mut_u32(&mut ws.sc.block_totals, n_blk_usize)
                .mut_u32(&mut ws.sc.compact_status, n_act_usize)
                .u32(&p.n_active)
                .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(&self.stream, &self.kernels.scan_blocks, desc_sblk)
                .const_u32(&ws.sc.block_totals, n_blk_usize)
                .mut_u32(&mut ws.sc.block_offsets, n_blk_usize)
                .mut_u32(&mut ws.sc.kept, 1)
                .mut_u32(&mut ws.sc.scan_status, 1)
                .u32(&n_blocks)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(&self.stream, &self.kernels.compact, desc_cmp)
                .const_u32(&ws.sc.active_in, n_act_usize)
                .const_u8(&ws.sc.keep_flags, n_act_usize)
                .const_u32(&ws.sc.local_offsets, n_act_usize)
                .const_u32(&ws.sc.block_offsets, n_blk_usize)
                .const_u32(&ws.sc.kept, 1)
                .mut_u32(&mut ws.sc.active_out, n_act_usize)
                .mut_u32(&mut ws.sc.global_offsets, n_act_usize + 1)
                .mut_u32(&mut ws.sc.compact_status, n_act_usize)
                .u32(&p.n_active)
                .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)?;

            rt.dtoh_into(&self.stream, &ws.sc.scan_status, &mut ws.host_scan_st)?;
            check_status(&ws.host_scan_st, "compact_queue_scan_blocks")?;
            rt.dtoh_into(&self.stream, &ws.sc.kept, &mut ws.host_kept)?;
            std::mem::swap(&mut ws.sc.active_in, &mut ws.sc.active_out);
            Ok(ws.host_kept[0])
        }

        fn accumulate_kerr_and_check(
            &mut self,
            rt: &CudaRuntime,
            n_pixels: usize,
            chunk_rays: usize,
            chunk_spp: u32,
            step_label: &str,
            check_compact: bool,
        ) -> Result<(), McError> {
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
            let err_slice = ws
                .host_ray_err
                .get_mut(..chunk_rays)
                .ok_or_else(|| McError::Launch("short host_ray_err buffer".into()))?;
            rt.dtoh_into(&self.stream, &ws.sc.ray_err, err_slice)?;
            check_status(err_slice, step_label)?;
            if check_compact {
                rt.dtoh_into(&self.stream, &ws.sc.compact_status, err_slice)?;
                check_status(err_slice, "compact_queue")?;
            }

            let n_px_u32 = u32::try_from(n_pixels)
                .map_err(|_| McError::Launch("n_pixels overflows u32".into()))?;
            let grid = n_px_u32.div_ceil(DEFAULT_BLOCK_DIM);
            GpuLaunch::new(
                &self.stream,
                &self.kernels.kerr_accum,
                &GRRT_KERR_ACCUMULATE_CHUNK_DESCRIPTOR,
            )
            .const_f64(&ws.rays.rad_r, chunk_rays)
            .const_f64(&ws.rays.rad_g, chunk_rays)
            .const_f64(&ws.rays.rad_b, chunk_rays)
            .mut_f64(&mut ws.accum.r, n_pixels)
            .mut_f64(&mut ws.accum.g, n_pixels)
            .mut_f64(&mut ws.accum.b, n_pixels)
            .u32(&n_px_u32)
            .u32(&chunk_spp)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Renders one rotating Kerr frame on the live GPU using VRAM-bounded
        /// sample chunking and batched inner-loop stepping.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid configuration, driver errors, or
        /// non-zero device status codes.
        pub fn render_kerr_frame(
            &mut self,
            cfg: &KerrRenderConfig,
            medium: &KerrDiskCorona,
            rt: &CudaRuntime,
            exec: &GpuExecOptions,
        ) -> Result<FrameBuffer, McError> {
            self.render_kerr_tile(cfg, medium, rt, exec, 0, cfg.height)
        }

        /// Renders rotating Kerr strip `[row_start, row_start + tile_height)`
        /// on the live GPU with exact global RNG indexing (`0`-ULP identical to
        /// [`Self::render_kerr_frame`]).
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid strip bounds, driver errors, or
        /// non-zero device status codes.
        #[allow(
            clippy::too_many_lines,
            reason = "manages GPU Kerr ray init, stepping, compaction, and shading"
        )]
        pub fn render_kerr_tile(
            &mut self,
            cfg: &KerrRenderConfig,
            medium: &KerrDiskCorona,
            rt: &CudaRuntime,
            exec: &GpuExecOptions,
            row_start: usize,
            tile_height: usize,
        ) -> Result<FrameBuffer, McError> {
            let _ = validate_kerr_config(cfg)?;
            if tile_height == 0 || row_start.saturating_add(tile_height) > cfg.height {
                return Err(McError::Launch(
                    "Kerr tile strip out of bounds for frame height".into(),
                ));
            }
            let n_pixels = cfg
                .width
                .checked_mul(tile_height)
                .ok_or_else(|| McError::Launch("tile pixel count overflow".into()))?;
            let stride = u64::from(cfg.max_steps) * 4 + 16;
            let max_chunk_spp = exec.chunk_spp_override.map_or_else(
                || auto_chunk_spp(n_pixels, cfg.spp, rt.info.total_vram_bytes),
                |s| s.max(1).min(cfg.spp),
            );
            let max_chunk_rays = n_pixels
                .checked_mul(usize::try_from(max_chunk_spp).unwrap_or(1))
                .ok_or_else(|| McError::Launch("max_chunk_rays overflow".into()))?;
            let steps_per_launch = if exec.steps_per_launch
                == super::DEFAULT_STEPS_PER_LAUNCH
                && max_chunk_rays > 262_144
            {
                16
            } else {
                exec.steps_per_launch.max(1)
            };
            self.ensure_workspace(rt, n_pixels, max_chunk_rays)?;

            {
                let ws = self
                    .ws
                    .as_mut()
                    .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
                rt.memset_zeros(&self.stream, &mut ws.accum.r)?;
                rt.memset_zeros(&self.stream, &mut ws.accum.g)?;
                rt.memset_zeros(&self.stream, &mut ws.accum.b)?;
                let scene_host = [
                    medium.mass,
                    medium.spin,
                    medium.r_outer,
                    medium.rho_in,
                    medium.rho_out,
                    medium.disk_sigma0,
                    medium.corona_sigma0,
                    medium.albedo,
                    medium.hg_asymmetry,
                    medium.t_peak_k,
                    cfg.camera_radius,
                    medium.disk_time,
                ];
                rt.htod_into(&self.stream, &scene_host, &mut ws.d_kerr_scene)?;
            }

            let mut sample_offset = 0_u32;
            while sample_offset < cfg.spp {
                let chunk_spp = max_chunk_spp.min(cfg.spp - sample_offset);
                let chunk_rays = n_pixels
                    .checked_mul(usize::try_from(chunk_spp).unwrap_or(1))
                    .ok_or_else(|| McError::Launch("chunk_rays overflow".into()))?;
                let init_args = KerrInitChunkArgs {
                    cfg,
                    medium,
                    row_start,
                    tile_height,
                    sample_offset,
                    chunk_spp,
                    stride,
                };
                self.launch_kerr_init_chunk(&init_args, n_pixels, chunk_rays)?;
                if let Some(ws) = self.ws.as_mut() {
                    rt.memset_zeros(&self.stream, &mut ws.sc.compact_status)?;
                    rt.memset_zeros(&self.stream, &mut ws.sc.escaped_flags)?;
                }

                let mut n_active = u32::try_from(chunk_rays)
                    .map_err(|_| McError::Launch("chunk_rays overflows u32".into()))?;
                let mut done_steps = 0_u32;
                while done_steps < cfg.max_steps && n_active > 0 {
                    let sub_steps = steps_per_launch.min(cfg.max_steps - done_steps);
                    let step_args = KerrStepChunkArgs {
                        chunk_rays,
                        n_active,
                        sub_steps,
                        stride,
                    };
                    n_active = self.launch_kerr_step_and_compact(rt, &step_args)?;
                    done_steps = done_steps.saturating_add(sub_steps);
                }

                {
                    let ws = self
                        .ws
                        .as_mut()
                        .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
                    let cr_u32 = u32::try_from(chunk_rays)
                        .map_err(|_| McError::Launch("chunk_rays overflow".into()))?;
                    let sgrid = cr_u32.div_ceil(DEFAULT_BLOCK_DIM);
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.kerr_shade_escaped,
                        &super::GRRT_KERR_SHADE_ESCAPED_DESCRIPTOR,
                    )
                    .const_u8(&ws.sc.escaped_flags, chunk_rays)
                    .const_f64(&ws.rays.pos_x, chunk_rays)
                    .const_f64(&ws.rays.pos_y, chunk_rays)
                    .const_f64(&ws.rays.pos_z, chunk_rays)
                    .const_f64(&ws.rays.dir_u, chunk_rays)
                    .const_f64(&ws.rays.dir_v, chunk_rays)
                    .const_f64(&ws.rays.dir_w, chunk_rays)
                    .const_f64(&ws.rays.th_r, chunk_rays)
                    .const_f64(&ws.rays.th_g, chunk_rays)
                    .const_f64(&ws.rays.th_b, chunk_rays)
                    .mut_f64(&mut ws.rays.rad_r, chunk_rays)
                    .mut_f64(&mut ws.rays.rad_g, chunk_rays)
                    .mut_f64(&mut ws.rays.rad_b, chunk_rays)
                    .f64(&medium.mass)
                    .f64(&medium.spin)
                    .u32(&cr_u32)
                    .launch_1d(sgrid, DEFAULT_BLOCK_DIM)?;
                }

                self.accumulate_kerr_and_check(
                    rt,
                    n_pixels,
                    chunk_rays,
                    chunk_spp,
                    "grrt_kerr_step",
                    true,
                )?;
                sample_offset = sample_offset.saturating_add(chunk_spp);
            }

            self.finalize_gpu_frame(rt, cfg.width, tile_height, cfg.spp, n_pixels)
        }

        /// Renders a slow-light/flare Kerr tile strip directly on GPU.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA launch failure.
        #[allow(
            clippy::too_many_lines,
            reason = "manages GPU ray init, slow-light trace launch, and copyback"
        )]
        pub fn render_kerr_slowlight_tile(
            &mut self,
            cfg: &KerrRenderConfig,
            medium: &KerrDiskCorona,
            rt: &CudaRuntime,
            exec: &GpuExecOptions,
            row_start: usize,
            tile_height: usize,
        ) -> Result<FrameBuffer, McError> {
            let _ = validate_kerr_config(cfg)?;
            if tile_height == 0 || row_start.saturating_add(tile_height) > cfg.height {
                return Err(McError::Launch(
                    "Kerr slowlight tile strip out of bounds".into(),
                ));
            }
            let n_pixels = cfg
                .width
                .checked_mul(tile_height)
                .ok_or_else(|| McError::Launch("tile pixel count overflow".into()))?;
            let stride = u64::from(cfg.max_steps) * 4 + 16;
            let max_chunk_spp = exec.chunk_spp_override.map_or_else(
                || auto_chunk_spp(n_pixels, cfg.spp, rt.info.total_vram_bytes),
                |s| s.max(1).min(cfg.spp),
            );
            let max_chunk_rays =
                n_pixels.saturating_mul(usize::try_from(max_chunk_spp).unwrap_or(1));
            self.ensure_workspace(rt, n_pixels, max_chunk_rays)?;

            let cam = build_kerr_camera(cfg)?;
            let params_arr = [
                medium.mass,
                medium.spin,
                cam.eye.x,
                cam.eye.y,
                cam.eye.z,
                cam.fwd.u,
                cam.fwd.v,
                cam.fwd.w,
                cam.right.u,
                cam.right.v,
                cam.right.w,
                cam.up.u,
                cam.up.v,
                cam.up.w,
                cam.half_w,
                cam.half_h,
                medium.r_outer,
                medium.rho_in,
                medium.rho_out,
                medium.disk_sigma0,
                medium.corona_sigma0,
                medium.albedo,
                medium.hg_asymmetry,
                medium.t_peak_k,
                cfg.camera_radius,
                medium.disk_time,
                cfg.flare_radius,
                cfg.flare_phase,
                cfg.flare_width,
                cfg.flare_temp_k,
            ];
            let d_params = rt.htod(&self.stream, &params_arr)?;
            {
                let ws = self
                    .ws
                    .as_mut()
                    .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
                rt.memset_zeros(&self.stream, &mut ws.accum.r)?;
                rt.memset_zeros(&self.stream, &mut ws.accum.g)?;
                rt.memset_zeros(&self.stream, &mut ws.accum.b)?;
                let scene_host = [
                    medium.mass,
                    medium.spin,
                    medium.r_outer,
                    medium.rho_in,
                    medium.rho_out,
                    medium.disk_sigma0,
                    medium.corona_sigma0,
                    medium.albedo,
                    medium.hg_asymmetry,
                    medium.t_peak_k,
                    cfg.camera_radius,
                    medium.disk_time,
                ];
                rt.htod_into(&self.stream, &scene_host, &mut ws.d_kerr_scene)?;
            }
            let w_u32 = u32::try_from(cfg.width).unwrap_or(1);
            let h_u32 = u32::try_from(cfg.height).unwrap_or(1);
            let rs_u32 = u32::try_from(row_start).unwrap_or(0);
            let th_u32 = u32::try_from(tile_height).unwrap_or(1);
            let sl_u32 = u32::from(cfg.slow_light);
            let fl_u32 = u32::from(cfg.flare);
            let mut sample_offset = 0_u32;
            while sample_offset < cfg.spp {
                let chunk_spp = max_chunk_spp.min(cfg.spp - sample_offset);
                let chunk_rays =
                    n_pixels.saturating_mul(usize::try_from(chunk_spp).unwrap_or(1));
                let grid = u32::try_from(chunk_rays)
                    .unwrap_or(1)
                    .div_ceil(DEFAULT_BLOCK_DIM);
                {
                    let ws = self
                        .ws
                        .as_mut()
                        .ok_or_else(|| McError::Launch("missing GPU workspace".into()))?;
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.kerr_slowlight,
                        &super::GRRT_KERR_SLOWLIGHT_TRACE_DESCRIPTOR,
                    )
                    .u32(&w_u32)
                    .u32(&h_u32)
                    .u32(&rs_u32)
                    .u32(&th_u32)
                    .u32(&cfg.spp)
                    .u32(&sample_offset)
                    .u32(&chunk_spp)
                    .u64(&cfg.seed)
                    .u64(&cfg.frame_index)
                    .u64(&stride)
                    .u32(&cfg.max_steps)
                    .const_f64(&d_params, params_arr.len())
                    .u32(&sl_u32)
                    .u32(&fl_u32)
                    .mut_f64(&mut ws.rays.rad_r, chunk_rays)
                    .mut_f64(&mut ws.rays.rad_g, chunk_rays)
                    .mut_f64(&mut ws.rays.rad_b, chunk_rays)
                    .mut_u32(&mut ws.sc.ray_err, chunk_rays)
                    .launch_1d(grid, DEFAULT_BLOCK_DIM)?;
                }
                self.accumulate_kerr_and_check(
                    rt,
                    n_pixels,
                    chunk_rays,
                    chunk_spp,
                    "grrt_kerr_slowlight_trace",
                    false,
                )?;
                sample_offset = sample_offset.saturating_add(chunk_spp);
            }
            self.finalize_gpu_frame(rt, cfg.width, tile_height, cfg.spp, n_pixels)
        }

        /// Renders a 3D GRMHD snapshot frame directly on GPU.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA launch failure.
        pub fn render_kerr_grmhd_frame(
            &self,
            cfg: &KerrRenderConfig,
            grid: &crate::grmhd::GrmhdGrid,
            rt: &CudaRuntime,
        ) -> Result<FrameBuffer, McError> {
            let _ = validate_kerr_config(cfg)?;
            let cam = build_kerr_camera(cfg)?;
            let n_px = cfg
                .width
                .checked_mul(cfg.height)
                .ok_or_else(|| McError::Launch("GRMHD frame overflow".into()))?;
            let n_cells = grid.len();
            let s = &self.stream;
            let d_rho = rt.htod(s, &grid.rho)?;
            let d_u = rt.htod(s, &grid.u_int)?;
            let d_sig = rt.htod(s, &grid.sigma_tot)?;
            let cam_arr = [
                cam.eye.x,
                cam.eye.y,
                cam.eye.z,
                cam.fwd.u,
                cam.fwd.v,
                cam.fwd.w,
                cam.right.u,
                cam.right.v,
                cam.right.w,
                cam.up.u,
                cam.up.v,
                cam.up.w,
                cam.half_w,
                cam.half_h,
                grid.r_in,
                grid.r_out,
                grid.spin,
            ];
            let d_cam = rt.htod(s, &cam_arr)?;
            let mut d_r = rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_g = rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_b = rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_abs = rt.alloc_zeros::<u64>(s, n_px)?;
            let nr_u = u32::try_from(grid.nr).unwrap_or(1);
            let nt_u = u32::try_from(grid.ntheta).unwrap_or(1);
            let np_u = u32::try_from(grid.nphi).unwrap_or(1);
            let w_u = u32::try_from(cfg.width).unwrap_or(1);
            let h_u = u32::try_from(cfg.height).unwrap_or(1);
            let gdim = u32::try_from(n_px).unwrap_or(1).div_ceil(DEFAULT_BLOCK_DIM);
            GpuLaunch::new(
                s,
                &self.kernels.kerr_grmhd,
                &super::GRRT_KERR_GRMHD_TRACE_DESCRIPTOR,
            )
            .const_f64(&d_rho, n_cells)
            .const_f64(&d_u, n_cells)
            .const_f64(&d_sig, n_cells)
            .const_f64(&d_cam, cam_arr.len())
            .u32(&nr_u)
            .u32(&nt_u)
            .u32(&np_u)
            .u32(&w_u)
            .u32(&h_u)
            .u32(&cfg.spp)
            .u32(&cfg.max_steps)
            .u64(&cfg.seed)
            .mut_f64(&mut d_r, n_px)
            .mut_f64(&mut d_g, n_px)
            .mut_f64(&mut d_b, n_px)
            .mut_u64(&mut d_abs, n_px)
            .launch_1d(gdim, DEFAULT_BLOCK_DIM)?;
            let hr = rt.dtoh(s, &d_r)?;
            let hg = rt.dtoh(s, &d_g)?;
            let hb = rt.dtoh(s, &d_b)?;
            let ha = rt.dtoh(s, &d_abs)?;
            let mut rgb = Vec::with_capacity(n_px);
            let mut red_sum = 0.0_f64;
            for i in 0..n_px {
                let rv = hr.get(i).copied().unwrap_or(0.0);
                let gv = hg.get(i).copied().unwrap_or(0.0);
                let bv = hb.get(i).copied().unwrap_or(0.0);
                red_sum += rv;
                rgb.push([rv, gv, bv]);
            }
            let hor: u64 = ha.iter().sum();
            Ok(FrameBuffer {
                width: cfg.width,
                height: cfg.height,
                rgb,
                real_collisions: 0,
                virtual_collisions: 0,
                boundary_events: 0,
                horizon_absorptions: hor,
                red_channel_sum: red_sum,
                global_red_tally: red_sum,
            })
        }
    }

    /// Convenience wrapper rendering one Kerr frame with default options.
    ///
    /// # Errors
    ///
    /// Returns [`McError`] on invalid dimensions, `NVRTC` compilation failure,
    /// device execution error, or non-zero kernel status codes.
    pub fn render_kerr_frame_cuda_gpu(
        cfg: &KerrRenderConfig,
        medium: &KerrDiskCorona,
        rt: &CudaRuntime,
        cache: &PtxDiskCache,
    ) -> Result<FrameBuffer, McError> {
        let mut renderer = GpuRenderer::new(rt, cache)?;
        renderer.render_kerr_frame(cfg, medium, rt, &GpuExecOptions::default())
    }

    /// Persistent live-GPU wrapper for `kernels/grrt_kerr_pol.cu` enforcing
    /// descriptor validation via [`GpuLaunch`].
    pub struct GpuKerrPolSolver {
        stream: Arc<CudaStream>,
        pol_step: CudaFunction,
        pol_transport: CudaFunction,
        pol_trace: CudaFunction,
    }

    impl GpuKerrPolSolver {
        /// Compiles and loads all three polarized Kerr CUDA entry points on `rt`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if `NVRTC` compilation or lookup fails.
        pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
            let pol_mod = rt.compile_and_load_module(
                cache,
                "grrt_kerr_pol",
                super::GRRT_KERR_POL_SRC,
                &[],
            )?;
            Ok(Self {
                stream: rt.default_stream(),
                pol_step: CudaRuntime::load_function(&pol_mod, "grrt_kerr_pol_step")?,
                pol_transport: CudaRuntime::load_function(
                    &pol_mod,
                    "grrt_kerr_pol_transport",
                )?,
                pol_trace: CudaRuntime::load_function(&pol_mod, "grrt_kerr_pol_trace")?,
            })
        }

        /// Renders a full 4-Stokes polarized Kerr frame directly on GPU.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA launch failure.
        pub fn render_kerr_pol_frame(
            &self,
            rt: &CudaRuntime,
            cfg: &KerrRenderConfig,
            spin: f64,
            freq_ghz: f64,
        ) -> Result<crate::pol::StokesMap, McError> {
            let metric = crate::kerr::KerrMetric::new(1.0, spin)?;
            let cam = build_kerr_camera(cfg)?;
            let mut map = crate::pol::StokesMap::zeros(cfg.width, cfg.height, freq_ghz)?;
            let n_px = cfg
                .width
                .checked_mul(cfg.height)
                .ok_or_else(|| McError::Launch("pol frame overflow".into()))?;
            if n_px == 0 {
                return Ok(map);
            }
            let cam_arr = [
                cam.eye.x,
                cam.eye.y,
                cam.eye.z,
                cam.fwd.u,
                cam.fwd.v,
                cam.fwd.w,
                cam.right.u,
                cam.right.v,
                cam.right.w,
                cam.up.u,
                cam.up.v,
                cam.up.w,
                cam.half_w,
                cam.half_h,
                metric.isco_prograde(),
                metric.horizon_radius(),
            ];
            let s = &self.stream;
            let d_cam = rt.htod(s, &cam_arr)?;
            let mut d_i = rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_q = rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_u = rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_v = rt.alloc_zeros::<f64>(s, n_px)?;
            let w_u = u32::try_from(cfg.width).unwrap_or(1);
            let h_u = u32::try_from(cfg.height).unwrap_or(1);
            let grid = u32::try_from(n_px).unwrap_or(1).div_ceil(DEFAULT_BLOCK_DIM);
            GpuLaunch::new(s, &self.pol_trace, &super::GRRT_KERR_POL_TRACE_DESCRIPTOR)
                .const_f64(&d_cam, cam_arr.len())
                .u32(&w_u)
                .u32(&h_u)
                .u32(&cfg.max_steps)
                .f64(&spin)
                .f64(&freq_ghz)
                .mut_f64(&mut d_i, n_px)
                .mut_f64(&mut d_q, n_px)
                .mut_f64(&mut d_u, n_px)
                .mut_f64(&mut d_v, n_px)
                .launch_1d(grid, DEFAULT_BLOCK_DIM)?;
            let hi = rt.dtoh(s, &d_i)?;
            let hq = rt.dtoh(s, &d_q)?;
            let hu = rt.dtoh(s, &d_u)?;
            let hv = rt.dtoh(s, &d_v)?;
            for (idx, dst) in map.pixels.iter_mut().enumerate() {
                *dst = crate::pol::StokesVector::new(
                    hi.get(idx).copied().unwrap_or(0.0),
                    hq.get(idx).copied().unwrap_or(0.0),
                    hu.get(idx).copied().unwrap_or(0.0),
                    hv.get(idx).copied().unwrap_or(0.0),
                );
            }
            Ok(map)
        }

        /// Validates and launches `grrt_kerr_pol_step` on device Stokes buffers.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat SoA CUDA entry point grrt_kerr_pol_step"
        )]
        pub fn launch_pol_step(
            &self,
            stokes_i: &mut CudaSlice<f64>,
            stokes_q: &mut CudaSlice<f64>,
            stokes_u: &mut CudaSlice<f64>,
            stokes_v: &mut CudaSlice<f64>,
            em: (
                &CudaSlice<f64>,
                &CudaSlice<f64>,
                &CudaSlice<f64>,
                &CudaSlice<f64>,
            ),
            ab: (
                &CudaSlice<f64>,
                &CudaSlice<f64>,
                &CudaSlice<f64>,
                &CudaSlice<f64>,
            ),
            fa: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            ds: f64,
            n_rays: u32,
        ) -> Result<(), McError> {
            let nr = usize::try_from(n_rays).unwrap_or(0);
            let grid = n_rays.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.pol_step,
                &super::GRRT_KERR_POL_STEP_DESCRIPTOR,
            )
            .mut_f64(stokes_i, nr)
            .mut_f64(stokes_q, nr)
            .mut_f64(stokes_u, nr)
            .mut_f64(stokes_v, nr)
            .const_f64(em.0, nr)
            .const_f64(em.1, nr)
            .const_f64(em.2, nr)
            .const_f64(em.3, nr)
            .const_f64(ab.0, nr)
            .const_f64(ab.1, nr)
            .const_f64(ab.2, nr)
            .const_f64(ab.3, nr)
            .const_f64(fa.0, nr)
            .const_f64(fa.1, nr)
            .const_f64(fa.2, nr)
            .f64(&ds)
            .u32(&n_rays)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `grrt_kerr_pol_transport` on device buffers.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat SoA CUDA entry point grrt_kerr_pol_transport"
        )]
        pub fn launch_pol_transport(
            &self,
            f_t: &mut CudaSlice<f64>,
            f_x: &mut CudaSlice<f64>,
            f_y: &mut CudaSlice<f64>,
            f_z: &mut CudaSlice<f64>,
            k: (
                &CudaSlice<f64>,
                &CudaSlice<f64>,
                &CudaSlice<f64>,
                &CudaSlice<f64>,
            ),
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            mass: f64,
            spin: f64,
            dlambda: f64,
            n_rays: u32,
        ) -> Result<(), McError> {
            let nr = usize::try_from(n_rays).unwrap_or(0);
            let grid = n_rays.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.pol_transport,
                &super::GRRT_KERR_POL_TRANSPORT_DESCRIPTOR,
            )
            .mut_f64(f_t, nr)
            .mut_f64(f_x, nr)
            .mut_f64(f_y, nr)
            .mut_f64(f_z, nr)
            .const_f64(k.0, nr)
            .const_f64(k.1, nr)
            .const_f64(k.2, nr)
            .const_f64(k.3, nr)
            .const_f64(pos.0, nr)
            .const_f64(pos.1, nr)
            .const_f64(pos.2, nr)
            .f64(&mass)
            .f64(&spin)
            .f64(&dlambda)
            .u32(&n_rays)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }
    }

    /// GPU 5-octave pyramid bloom and exact display tonemapper (`postproc_bloom.cu`).
    pub struct GpuPostProc {
        stream: Arc<CudaStream>,
        regrade: CudaFunction,
        bright_down2: CudaFunction,
        down2: CudaFunction,
        blur_h: CudaFunction,
        blur_v: CudaFunction,
        accum_up: CudaFunction,
        tonemap_u8: CudaFunction,
    }

    impl GpuPostProc {
        /// Compiles and loads all 7 `postproc_bloom.cu` entry points on `rt`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on `NVRTC` compilation or lookup failure.
        pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
            let m = rt.compile_and_load_module(
                cache,
                "postproc_bloom",
                super::POSTPROC_BLOOM_SRC,
                &[],
            )?;
            Ok(Self {
                stream: rt.default_stream(),
                regrade: CudaRuntime::load_function(&m, "postproc_regrade_hdr")?,
                bright_down2: CudaRuntime::load_function(&m, "postproc_bright_down2")?,
                down2: CudaRuntime::load_function(&m, "postproc_down2")?,
                blur_h: CudaRuntime::load_function(&m, "postproc_blur_h")?,
                blur_v: CudaRuntime::load_function(&m, "postproc_blur_v")?,
                accum_up: CudaRuntime::load_function(&m, "postproc_accum_up")?,
                tonemap_u8: CudaRuntime::load_function(&m, "postproc_tonemap_u8")?,
            })
        }

        /// Runs linear regrade, 5-octave pyramid bloom, and exact display
        /// tonemapping on GPU, returning packed `RGB` `u8` pixels (`3*w*h`).
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid dimensions or CUDA failure.
        #[allow(
            clippy::too_many_lines,
            reason = "orchestrates 5-octave GPU pyramid bloom and tonemap pipeline"
        )]
        pub fn encode_hdr_rgb_u8(
            &self,
            rt: &CudaRuntime,
            img: &crate::ppm::HdrImage,
            bloom_strength: f64,
            mode: crate::ppm::ToneMapMode,
        ) -> Result<Vec<u8>, McError> {
            let w = img.width;
            let h = img.height;
            let n_px = w
                .checked_mul(h)
                .ok_or_else(|| McError::Launch("postproc pixel overflow".into()))?;
            if n_px == 0 {
                return Ok(Vec::new());
            }
            let mut in_bits = Vec::with_capacity(n_px * 3);
            for p in &img.rgb_f32 {
                in_bits.push(p[0].to_bits());
                in_bits.push(p[1].to_bits());
                in_bits.push(p[2].to_bits());
            }
            let s = &self.stream;
            let d_in = rt.htod(s, &in_bits)?;
            let (mode_id, out_mode) = match mode {
                crate::ppm::ToneMapMode::AcesFilmic => (0_u32, 0_u32),
                crate::ppm::ToneMapMode::LuptonAsinh => (1_u32, 1_u32),
                crate::ppm::ToneMapMode::GargantuaOrange => (2_u32, 0_u32),
                crate::ppm::ToneMapMode::JwstInfrared => (3_u32, 1_u32),
                crate::ppm::ToneMapMode::MonochromeBw => (4_u32, 4_u32),
            };
            let n_u32 = u32::try_from(n_px).unwrap_or(1);
            let w_u32 = u32::try_from(w).unwrap_or(1);
            let h_u32 = u32::try_from(h).unwrap_or(1);
            let g_full = n_u32.div_ceil(DEFAULT_BLOCK_DIM);

            let d_base = if mode_id >= 2 {
                let mut d_rg = rt.alloc_zeros::<u32>(s, n_px * 3)?;
                GpuLaunch::new(s, &self.regrade, &super::POSTPROC_REGRADE_DESCRIPTOR)
                    .const_u32(&d_in, n_px * 3)
                    .mut_u32(&mut d_rg, n_px * 3)
                    .u32(&mode_id)
                    .u32(&n_u32)
                    .launch_1d(g_full, DEFAULT_BLOCK_DIM)?;
                d_rg
            } else {
                d_in
            };

            let use_bloom = bloom_strength.is_finite() && bloom_strength > 0.0;
            let (l0_w, l0_h, d_bloom) = if use_bloom {
                let l0w = w.div_ceil(2).max(1);
                let l0h = h.div_ceil(2).max(1);
                let mut lvls: Vec<(usize, usize, CudaSlice<u32>)> = Vec::with_capacity(5);
                let mut d0 = rt.alloc_zeros::<u32>(s, l0w * l0h * 3)?;
                let l0w_u = u32::try_from(l0w).unwrap_or(1);
                let l0h_u = u32::try_from(l0h).unwrap_or(1);
                let g0 = u32::try_from(l0w * l0h)
                    .unwrap_or(1)
                    .div_ceil(DEFAULT_BLOCK_DIM);
                GpuLaunch::new(
                    s,
                    &self.bright_down2,
                    &super::POSTPROC_BRIGHT_DOWN2_DESCRIPTOR,
                )
                .const_u32(&d_base, n_px * 3)
                .mut_u32(&mut d0, l0w * l0h * 3)
                .u32(&w_u32)
                .u32(&h_u32)
                .u32(&l0w_u)
                .u32(&l0h_u)
                .launch_1d(g0, DEFAULT_BLOCK_DIM)?;
                lvls.push((l0w, l0h, d0));
                while lvls.len() < 5 {
                    let Some((pw, ph, prev)) = lvls.last() else {
                        break;
                    };
                    if *pw <= 1 && *ph <= 1 {
                        break;
                    }
                    let nw = pw.div_ceil(2).max(1);
                    let nh = ph.div_ceil(2).max(1);
                    let mut next = rt.alloc_zeros::<u32>(s, nw * nh * 3)?;
                    let pw_u = u32::try_from(*pw).unwrap_or(1);
                    let ph_u = u32::try_from(*ph).unwrap_or(1);
                    let nw_u = u32::try_from(nw).unwrap_or(1);
                    let nh_u = u32::try_from(nh).unwrap_or(1);
                    let gn = u32::try_from(nw * nh)
                        .unwrap_or(1)
                        .div_ceil(DEFAULT_BLOCK_DIM);
                    GpuLaunch::new(s, &self.down2, &super::POSTPROC_DOWN2_DESCRIPTOR)
                        .const_u32(prev, pw * ph * 3)
                        .mut_u32(&mut next, nw * nh * 3)
                        .u32(&pw_u)
                        .u32(&ph_u)
                        .u32(&nw_u)
                        .u32(&nh_u)
                        .launch_1d(gn, DEFAULT_BLOCK_DIM)?;
                    lvls.push((nw, nh, next));
                }
                let mut d_tmp = rt.alloc_zeros::<u32>(s, l0w * l0h * 3)?;
                for (lw, lh, buf) in &mut lvls {
                    let lpx = *lw * *lh;
                    let lw_u = u32::try_from(*lw).unwrap_or(1);
                    let lh_u = u32::try_from(*lh).unwrap_or(1);
                    let gl = u32::try_from(lpx).unwrap_or(1).div_ceil(DEFAULT_BLOCK_DIM);
                    GpuLaunch::new(s, &self.blur_h, &super::POSTPROC_BLUR_H_DESCRIPTOR)
                        .const_u32(buf, lpx * 3)
                        .mut_u32(&mut d_tmp, lpx * 3)
                        .u32(&lw_u)
                        .u32(&lh_u)
                        .launch_1d(gl, DEFAULT_BLOCK_DIM)?;
                    GpuLaunch::new(s, &self.blur_v, &super::POSTPROC_BLUR_V_DESCRIPTOR)
                        .const_u32(&d_tmp, lpx * 3)
                        .mut_u32(buf, lpx * 3)
                        .u32(&lw_u)
                        .u32(&lh_u)
                        .launch_1d(gl, DEFAULT_BLOCK_DIM)?;
                }
                let weights = [0.34_f64, 0.28_f64, 0.20_f64, 0.12_f64, 0.06_f64];
                let mut wsum = 0.0_f64;
                for i in 0..lvls.len() {
                    wsum += weights.get(i).copied().unwrap_or(0.06);
                }
                let inv_w = if wsum > 0.0 { 1.0 / wsum } else { 1.0 };
                let mut d_acc = rt.alloc_zeros::<u32>(s, l0w * l0h * 3)?;
                for (i, (lw, lh, buf)) in lvls.iter().enumerate() {
                    let wt = weights.get(i).copied().unwrap_or(0.06) * inv_w;
                    let rep = u32::from(i == 0);
                    let lw_u = u32::try_from(*lw).unwrap_or(1);
                    let lh_u = u32::try_from(*lh).unwrap_or(1);
                    GpuLaunch::new(
                        s,
                        &self.accum_up,
                        &super::POSTPROC_ACCUM_UP_DESCRIPTOR,
                    )
                    .const_u32(buf, *lw * *lh * 3)
                    .mut_u32(&mut d_acc, l0w * l0h * 3)
                    .u32(&lw_u)
                    .u32(&lh_u)
                    .u32(&l0w_u)
                    .u32(&l0h_u)
                    .f64(&wt)
                    .u32(&rep)
                    .launch_1d(g0, DEFAULT_BLOCK_DIM)?;
                }
                (l0w_u, l0h_u, d_acc)
            } else {
                let d_empty = rt.alloc_zeros::<u32>(s, 3)?;
                (0_u32, 0_u32, d_empty)
            };

            let b_len = if use_bloom {
                usize::try_from(l0_w).unwrap_or(1)
                    * usize::try_from(l0_h).unwrap_or(1)
                    * 3
            } else {
                3
            };
            let mut d_out = rt.alloc_zeros::<u8>(s, n_px * 3)?;
            let eff_bloom = if use_bloom { bloom_strength } else { 0.0 };
            GpuLaunch::new(s, &self.tonemap_u8, &super::POSTPROC_TONEMAP_U8_DESCRIPTOR)
                .const_u32(&d_base, n_px * 3)
                .const_u32(&d_bloom, b_len)
                .mut_u8(&mut d_out, n_px * 3)
                .u32(&w_u32)
                .u32(&h_u32)
                .u32(&l0_w)
                .u32(&l0_h)
                .f64(&eff_bloom)
                .u32(&out_mode)
                .launch_1d(g_full, DEFAULT_BLOCK_DIM)?;
            rt.dtoh(s, &d_out)
        }
    }

    /// Convenience wrapper rendering one frame with default [`GpuExecOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`McError`] on invalid dimensions, `NVRTC` compilation failure,
    /// device execution error, or non-zero kernel status codes.
    pub fn render_frame_cuda_gpu(
        cfg: &RenderConfig,
        medium: &SchwarzschildDiskCorona,
        rt: &CudaRuntime,
        cache: &PtxDiskCache,
    ) -> Result<FrameBuffer, McError> {
        let mut renderer = GpuRenderer::new(rt, cache)?;
        renderer.render_frame(cfg, medium, rt, &GpuExecOptions::default())
    }
}

#[cfg(feature = "cuda")]
pub use live::{
    GpuKerrPolSolver, GpuPostProc, GpuRenderer, render_frame_cuda_gpu,
    render_kerr_frame_cuda_gpu,
};

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_mc_cuda::launch::{parse_cu_entry_points, strip_cu_comments};
    use atome_mc_kernel::error::McError;

    #[test]
    fn grrt_woodcock_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !GRRT_WOODCOCK_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "grrt_woodcock.cu must be header-free"
        );
        let stripped = strip_cu_comments(GRRT_WOODCOCK_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "grrt_woodcock.cu must not use atomicAdd"
        );
        let faial_open = GRRT_WOODCOCK_SRC.matches("/*@").count();
        let faial_close = GRRT_WOODCOCK_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 3);

        let parsed = parse_cu_entry_points(GRRT_WOODCOCK_SRC)?;
        assert_eq!(parsed.len(), GRRT_DESCRIPTORS.len());
        for ((name, params), desc) in parsed.iter().zip(&GRRT_DESCRIPTORS) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[test]
    fn grrt_kerr_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !GRRT_KERR_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "grrt_kerr.cu must be header-free"
        );
        let stripped = strip_cu_comments(GRRT_KERR_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "grrt_kerr.cu must not use atomicAdd"
        );
        let faial_open = GRRT_KERR_SRC.matches("/*@").count();
        let faial_close = GRRT_KERR_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 3);

        let parsed = parse_cu_entry_points(GRRT_KERR_SRC)?;
        assert_eq!(parsed.len(), KERR_DESCRIPTORS.len());
        for ((name, params), desc) in parsed.iter().zip(&KERR_DESCRIPTORS) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[test]
    fn grrt_kerr_pol_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !GRRT_KERR_POL_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "grrt_kerr_pol.cu must be header-free"
        );
        let stripped = strip_cu_comments(GRRT_KERR_POL_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "grrt_kerr_pol.cu must not use atomicAdd"
        );
        let faial_open = GRRT_KERR_POL_SRC.matches("/*@").count();
        let faial_close = GRRT_KERR_POL_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 2);

        let parsed = parse_cu_entry_points(GRRT_KERR_POL_SRC)?;
        assert_eq!(parsed.len(), KERR_POL_DESCRIPTORS.len());
        for ((name, params), desc) in parsed.iter().zip(&KERR_POL_DESCRIPTORS) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[test]
    fn auto_chunk_spp_bounds_vram_and_handles_edges() {
        assert_eq!(auto_chunk_spp(0, 16, 24_000_000_000), 1);
        assert_eq!(auto_chunk_spp(1920 * 1080, 256, 24_000_000_000), 11);
        assert_eq!(auto_chunk_spp(3840 * 2160, 512, 96_000_000_000), 2);
        assert_eq!(auto_chunk_spp(512 * 384, 8, 24_000_000_000), 8);
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and CPU vs GPU parity metrics"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "live GPU parity test checks chunks, batching, remainder, and tiles"
    )]
    #[test]
    fn gpu_grrt_woodcock_matches_cpu_parity() -> Result<(), McError> {
        use crate::medium::SchwarzschildDiskCorona;
        use crate::ppm::{encode_ppm_p6, sha256_hex};
        use crate::render::{
            FrameBuffer, RenderConfig, compare_frames_ulp, render_frame_cpu,
        };
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_grrt_woodcock_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_grrt_woodcock_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_grrt_woodcock_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_grrt_woodcock_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_gpu_tests");
        let medium = SchwarzschildDiskCorona::default();
        let cfg = RenderConfig {
            width: 16,
            height: 12,
            spp: 4,
            max_steps: 384,
            ..RenderConfig::default()
        };
        let cpu = render_frame_cpu(&cfg, &medium)?;
        let mut renderer = GpuRenderer::new(&rt, &cache)?;
        let g_s1 = renderer.render_frame(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 1,
                chunk_spp_override: Some(4),
            },
        )?;
        let g_s16 = renderer.render_frame(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(4),
            },
        )?;
        let g_chunk = renderer.render_frame(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
        )?;
        let g_chunk_rep = renderer.render_frame(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
        )?;

        let batch_det = compare_frames_ulp(&g_s1, &g_s16)?;
        assert_eq!(batch_det.max_ulp_diff, 0);
        assert_eq!(batch_det.mismatched_channels, 0);
        let det = compare_frames_ulp(&g_chunk, &g_chunk_rep)?;
        assert_eq!(det.max_ulp_diff, 0);
        assert_eq!(det.mismatched_channels, 0);
        let chunk_assoc = compare_frames_ulp(&g_s16, &g_chunk)?;
        assert!(chunk_assoc.max_abs_diff <= 1.0e-12);

        let cpu_sha = sha256_hex(&encode_ppm_p6(&cpu));
        let gpu_sha = sha256_hex(&encode_ppm_p6(&g_chunk));
        assert_eq!(gpu_sha, sha256_hex(&encode_ppm_p6(&g_chunk_rep)));
        let cmp = compare_frames_ulp(&cpu, &g_chunk)?;
        eprintln!(
            "ASTRO_GPU_DEVICE={} ({})",
            rt.info.name,
            rt.info.arch.sm_tag()
        );
        eprintln!("CPU_PPM_SHA256={cpu_sha}");
        eprintln!("GPU_PPM_SHA256={gpu_sha}");
        eprintln!("CPU_RED_BITS=0x{:016x}", cpu.red_channel_sum.to_bits());
        eprintln!("GPU_RED_BITS=0x{:016x}", g_chunk.red_channel_sum.to_bits());
        eprintln!(
            "PARITY max_ulp={} mismatched={} max_abs_diff={:.3e} chunk_diff={:.3e}",
            cmp.max_ulp_diff,
            cmp.mismatched_channels,
            cmp.max_abs_diff,
            chunk_assoc.max_abs_diff
        );
        for px in &g_chunk.rgb {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        }
        assert!(cmp.max_abs_diff <= 1.0e-9);

        // Exercise a non-dividing remainder chunk (spp = 5 -> 3 + 2).
        let rem_cfg = RenderConfig {
            width: 16,
            height: 12,
            spp: 5,
            max_steps: 384,
            ..RenderConfig::default()
        };
        let rem_cpu = render_frame_cpu(&rem_cfg, &medium)?;
        let rem_gpu = renderer.render_frame(
            &rem_cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(3),
            },
        )?;
        let rem_cmp = compare_frames_ulp(&rem_cpu, &rem_gpu)?;
        eprintln!(
            "REMAINDER_PARITY spp=5(3+2) max_ulp={} max_abs_diff={:.3e}",
            rem_cmp.max_ulp_diff, rem_cmp.max_abs_diff
        );
        for px in &rem_gpu.rgb {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        }
        assert!(rem_cmp.max_abs_diff <= 1.0e-9);

        // Verify 0-ULP bit-identity between untiled and 2-strip tiled GPU renders.
        let top = renderer.render_tile(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
            0,
            6,
        )?;
        let bot = renderer.render_tile(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
            6,
            6,
        )?;
        let mut tiled_rgb = Vec::with_capacity(cfg.width * cfg.height);
        tiled_rgb.extend_from_slice(&top.rgb);
        tiled_rgb.extend_from_slice(&bot.rgb);
        let tiled = FrameBuffer {
            rgb: tiled_rgb,
            ..g_chunk.clone()
        };
        let tile_cmp = compare_frames_ulp(&g_chunk, &tiled)?;
        assert_eq!(tile_cmp.max_ulp_diff, 0);
        assert_eq!(tile_cmp.mismatched_channels, 0);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and Kerr CPU vs GPU parity"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "live GPU Kerr parity test checks chunks, batching, remainder, and tiles"
    )]
    #[test]
    fn gpu_grrt_kerr_matches_cpu_parity() -> Result<(), McError> {
        use crate::kerr::{KerrDiskCorona, KerrRenderConfig, render_kerr_frame_cpu};
        use crate::ppm::{encode_ppm_p6, sha256_hex};
        use crate::render::{FrameBuffer, compare_frames_ulp};
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_grrt_kerr_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_grrt_kerr_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_grrt_kerr_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_grrt_kerr_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_kerr_gpu_tests");
        let medium = KerrDiskCorona::default();
        let cfg = KerrRenderConfig {
            width: 12,
            height: 8,
            spp: 4,
            max_steps: 512,
            ..KerrRenderConfig::default()
        };
        let cpu = render_kerr_frame_cpu(&cfg, &medium)?;
        let mut renderer = GpuRenderer::new(&rt, &cache)?;
        let g_full = renderer.render_kerr_frame(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
        )?;
        let g_rep = renderer.render_kerr_frame(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
        )?;
        let det = compare_frames_ulp(&g_full, &g_rep)?;
        assert_eq!(det.max_ulp_diff, 0);
        assert_eq!(det.mismatched_channels, 0);

        let cmp = compare_frames_ulp(&cpu, &g_full)?;
        eprintln!("KERR_CPU_PPM_SHA256={}", sha256_hex(&encode_ppm_p6(&cpu)));
        eprintln!(
            "KERR_GPU_PPM_SHA256={}",
            sha256_hex(&encode_ppm_p6(&g_full))
        );
        eprintln!(
            "KERR_GPU_PARITY max_ulp={} max_abs_diff={:.3e}",
            cmp.max_ulp_diff, cmp.max_abs_diff
        );
        for px in &g_full.rgb {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        }
        assert!(cmp.max_abs_diff <= 1.0e-9);

        let top = renderer.render_kerr_tile(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
            0,
            4,
        )?;
        let bot = renderer.render_kerr_tile(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
            4,
            4,
        )?;
        let mut tiled_rgb = Vec::with_capacity(cfg.width * cfg.height);
        tiled_rgb.extend_from_slice(&top.rgb);
        tiled_rgb.extend_from_slice(&bot.rgb);
        let tiled = FrameBuffer {
            rgb: tiled_rgb,
            ..g_full.clone()
        };
        let tile_cmp = compare_frames_ulp(&g_full, &tiled)?;
        assert_eq!(tile_cmp.max_ulp_diff, 0);
        assert_eq!(tile_cmp.mismatched_channels, 0);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and polarized CPU vs GPU parity"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies both grrt_kerr_pol_step and grrt_kerr_pol_transport on GPU"
    )]
    #[allow(
        clippy::cognitive_complexity,
        reason = "fires on rustc 1.100 clippy but not 1.101; verifies both kernels"
    )]
    #[test]
    fn gpu_grrt_kerr_pol_matches_cpu_parity() -> Result<(), McError> {
        use crate::pol::{
            FaradayCoefficients, PolarizedAbsorption, PolarizedEmission, StokesVector,
            parallel_transport_step, polarized_transfer_step,
        };
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_grrt_kerr_pol_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_grrt_kerr_pol_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_grrt_kerr_pol_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_grrt_kerr_pol_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_kerr_pol_gpu_tests");
        let solver = GpuKerrPolSolver::new(&rt, &cache)?;
        let n = 64_usize;
        let n_u32 = u32::try_from(n).unwrap_or(0);
        let stream = rt.default_stream();

        let (mut si, mut sq, mut su, mut sv) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut ji, mut jq, mut ju, mut jv) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut ai, mut aq, mut au, mut av) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut rq, mut ru, mut rv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut ft, mut fx, mut fy, mut fz) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut kt, mut kx, mut ky, mut kz) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut px, mut py, mut pz) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut cpu_stokes = Vec::with_capacity(n);
        let mut cpu_f = Vec::with_capacity(n);

        for idx in 0..n {
            let t = f64::from(u32::try_from(idx).unwrap_or(0)) * 0.031_25;
            let s0 = StokesVector::new(1.0 + 0.1 * t, 0.4 - 0.05 * t, 0.2 * t, -0.05);
            let em = PolarizedEmission {
                j_i: 0.35 + 0.02 * t,
                j_q: 0.12,
                j_u: -0.04,
                j_v: 0.01,
            };
            let ab = PolarizedAbsorption {
                alpha_i: 0.08 + 0.01 * t,
                alpha_q: 0.02,
                alpha_u: -0.01,
                alpha_v: 0.005,
            };
            let fa = FaradayCoefficients {
                rho_q: 0.15 + 0.01 * t,
                rho_u: -0.03,
                rho_v: 0.42 + 0.02 * t,
            };
            cpu_stokes.push(polarized_transfer_step(&s0, &em, &ab, &fa, 0.125));
            let pos = [5.5 + 0.1 * t, 1.2 - 0.05 * t, 4.0 + 0.08 * t];
            let k = [1.0, -0.2, 0.05, -0.85];
            let f = [0.05, 0.7, 0.2, -0.15];
            cpu_f.push(parallel_transport_step(f, k, pos, 1.0, 0.9, 0.025));

            if let Some(d) = si.get_mut(idx) {
                *d = s0.i;
            }
            if let Some(d) = sq.get_mut(idx) {
                *d = s0.q;
            }
            if let Some(d) = su.get_mut(idx) {
                *d = s0.u;
            }
            if let Some(d) = sv.get_mut(idx) {
                *d = s0.v;
            }
            if let Some(d) = ji.get_mut(idx) {
                *d = em.j_i;
            }
            if let Some(d) = jq.get_mut(idx) {
                *d = em.j_q;
            }
            if let Some(d) = ju.get_mut(idx) {
                *d = em.j_u;
            }
            if let Some(d) = jv.get_mut(idx) {
                *d = em.j_v;
            }
            if let Some(d) = ai.get_mut(idx) {
                *d = ab.alpha_i;
            }
            if let Some(d) = aq.get_mut(idx) {
                *d = ab.alpha_q;
            }
            if let Some(d) = au.get_mut(idx) {
                *d = ab.alpha_u;
            }
            if let Some(d) = av.get_mut(idx) {
                *d = ab.alpha_v;
            }
            if let Some(d) = rq.get_mut(idx) {
                *d = fa.rho_q;
            }
            if let Some(d) = ru.get_mut(idx) {
                *d = fa.rho_u;
            }
            if let Some(d) = rv.get_mut(idx) {
                *d = fa.rho_v;
            }
            if let Some(d) = ft.get_mut(idx) {
                *d = f[0];
            }
            if let Some(d) = fx.get_mut(idx) {
                *d = f[1];
            }
            if let Some(d) = fy.get_mut(idx) {
                *d = f[2];
            }
            if let Some(d) = fz.get_mut(idx) {
                *d = f[3];
            }
            if let Some(d) = kt.get_mut(idx) {
                *d = k[0];
            }
            if let Some(d) = kx.get_mut(idx) {
                *d = k[1];
            }
            if let Some(d) = ky.get_mut(idx) {
                *d = k[2];
            }
            if let Some(d) = kz.get_mut(idx) {
                *d = k[3];
            }
            if let Some(d) = px.get_mut(idx) {
                *d = pos[0];
            }
            if let Some(d) = py.get_mut(idx) {
                *d = pos[1];
            }
            if let Some(d) = pz.get_mut(idx) {
                *d = pos[2];
            }
        }

        let mut d_si = rt.htod(&stream, &si)?;
        let mut d_sq = rt.htod(&stream, &sq)?;
        let mut d_su = rt.htod(&stream, &su)?;
        let mut d_sv = rt.htod(&stream, &sv)?;
        let d_ji = rt.htod(&stream, &ji)?;
        let d_jq = rt.htod(&stream, &jq)?;
        let d_ju = rt.htod(&stream, &ju)?;
        let d_jv = rt.htod(&stream, &jv)?;
        let d_ai = rt.htod(&stream, &ai)?;
        let d_aq = rt.htod(&stream, &aq)?;
        let d_au = rt.htod(&stream, &au)?;
        let d_av = rt.htod(&stream, &av)?;
        let d_rq = rt.htod(&stream, &rq)?;
        let d_ru = rt.htod(&stream, &ru)?;
        let d_rv = rt.htod(&stream, &rv)?;
        solver.launch_pol_step(
            &mut d_si,
            &mut d_sq,
            &mut d_su,
            &mut d_sv,
            (&d_ji, &d_jq, &d_ju, &d_jv),
            (&d_ai, &d_aq, &d_au, &d_av),
            (&d_rq, &d_ru, &d_rv),
            0.125,
            n_u32,
        )?;
        rt.dtoh_into(&stream, &d_si, &mut si)?;
        rt.dtoh_into(&stream, &d_sq, &mut sq)?;
        rt.dtoh_into(&stream, &d_su, &mut su)?;
        rt.dtoh_into(&stream, &d_sv, &mut sv)?;

        let mut d_ft = rt.htod(&stream, &ft)?;
        let mut d_fx = rt.htod(&stream, &fx)?;
        let mut d_fy = rt.htod(&stream, &fy)?;
        let mut d_fz = rt.htod(&stream, &fz)?;
        let d_kt = rt.htod(&stream, &kt)?;
        let d_kx = rt.htod(&stream, &kx)?;
        let d_ky = rt.htod(&stream, &ky)?;
        let d_kz = rt.htod(&stream, &kz)?;
        let d_px = rt.htod(&stream, &px)?;
        let d_py = rt.htod(&stream, &py)?;
        let d_pz = rt.htod(&stream, &pz)?;
        solver.launch_pol_transport(
            &mut d_ft,
            &mut d_fx,
            &mut d_fy,
            &mut d_fz,
            (&d_kt, &d_kx, &d_ky, &d_kz),
            (&d_px, &d_py, &d_pz),
            1.0,
            0.9,
            0.025,
            n_u32,
        )?;
        rt.dtoh_into(&stream, &d_ft, &mut ft)?;
        rt.dtoh_into(&stream, &d_fx, &mut fx)?;
        rt.dtoh_into(&stream, &d_fy, &mut fy)?;
        rt.dtoh_into(&stream, &d_fz, &mut fz)?;

        let mut max_s_diff = 0.0_f64;
        let mut max_f_diff = 0.0_f64;
        for idx in 0..n {
            if let Some(cs) = cpu_stokes.get(idx) {
                max_s_diff = max_s_diff
                    .max((si.get(idx).copied().unwrap_or(0.0) - cs.i).abs())
                    .max((sq.get(idx).copied().unwrap_or(0.0) - cs.q).abs())
                    .max((su.get(idx).copied().unwrap_or(0.0) - cs.u).abs())
                    .max((sv.get(idx).copied().unwrap_or(0.0) - cs.v).abs());
            }
            if let Some(cf) = cpu_f.get(idx) {
                max_f_diff = max_f_diff
                    .max((ft.get(idx).copied().unwrap_or(0.0) - cf[0]).abs())
                    .max((fx.get(idx).copied().unwrap_or(0.0) - cf[1]).abs())
                    .max((fy.get(idx).copied().unwrap_or(0.0) - cf[2]).abs())
                    .max((fz.get(idx).copied().unwrap_or(0.0) - cf[3]).abs());
            }
        }
        eprintln!(
            "KERR_POL_GPU_PARITY max_stokes_diff={max_s_diff:.3e} \
             max_f_diff={max_f_diff:.3e}"
        );
        assert!(max_s_diff <= 1.0e-12);
        assert!(max_f_diff <= 1.0e-12);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and slowlight parity metrics"
    )]
    #[test]
    fn gpu_grrt_kerr_slowlight_matches_cpu_parity() -> Result<(), McError> {
        use crate::kerr::{KerrDiskCorona, KerrRenderConfig, render_kerr_frame_cpu};
        use crate::render::compare_frames_ulp;
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_grrt_kerr_slowlight_matches_cpu_parity: GPU required"
            );
            eprintln!("[gpu-test] gpu_grrt_kerr_slowlight_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_grrt_kerr_slowlight_matches_cpu_parity: init failed: {e}"
                );
                eprintln!(
                    "[gpu-test] gpu_grrt_kerr_slowlight_matches_cpu_parity: skipped"
                );
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_kerr_sl_gpu_tests");
        let medium = KerrDiskCorona::default();
        let cfg = KerrRenderConfig {
            width: 16,
            height: 12,
            spp: 2,
            max_steps: 512,
            slow_light: true,
            flare: true,
            flare_radius: 2.6,
            flare_phase: 1.2,
            flare_width: 0.36,
            flare_temp_k: 14_000.0,
            ..KerrRenderConfig::default()
        };
        let cpu = render_kerr_frame_cpu(&cfg, &medium)?;
        let mut renderer = GpuRenderer::new(&rt, &cache)?;
        let gpu = renderer.render_kerr_slowlight_tile(
            &cfg,
            &medium,
            &rt,
            &GpuExecOptions {
                steps_per_launch: 16,
                chunk_spp_override: Some(2),
            },
            0,
            cfg.height,
        )?;
        let cmp = compare_frames_ulp(&cpu, &gpu)?;
        eprintln!(
            "KERR_SLOWLIGHT_GPU_PARITY max_ulp={} max_abs_diff={:.3e}",
            cmp.max_ulp_diff, cmp.max_abs_diff
        );
        for px in &gpu.rgb {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        }
        assert!(cmp.max_abs_diff <= 1.0e-9);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and GRMHD parity metrics"
    )]
    #[test]
    fn gpu_grrt_kerr_grmhd_matches_cpu_parity() -> Result<(), McError> {
        use crate::grmhd::{
            SyntheticMadConfig, generate_synthetic_mad, render_kerr_grmhd_frame_cpu,
        };
        use crate::kerr::KerrRenderConfig;
        use crate::render::compare_frames_ulp;
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_grrt_kerr_grmhd_matches_cpu_parity: GPU required"
            );
            eprintln!("[gpu-test] gpu_grrt_kerr_grmhd_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_grrt_kerr_grmhd_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_grrt_kerr_grmhd_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_kerr_grmhd_gpu_tests");
        let grid = generate_synthetic_mad(&SyntheticMadConfig {
            dims: (24, 16, 16),
            r_in: 1.4,
            r_out: 36.0,
            ..SyntheticMadConfig::default()
        })?;
        let cfg = KerrRenderConfig {
            width: 16,
            height: 12,
            spp: 2,
            max_steps: 256,
            ..KerrRenderConfig::default()
        };
        let cpu = render_kerr_grmhd_frame_cpu(&cfg, &grid)?;
        let renderer = GpuRenderer::new(&rt, &cache)?;
        let gpu = renderer.render_kerr_grmhd_frame(&cfg, &grid, &rt)?;
        let cmp = compare_frames_ulp(&cpu, &gpu)?;
        eprintln!(
            "KERR_GRMHD_GPU_PARITY max_ulp={} max_abs_diff={:.3e}",
            cmp.max_ulp_diff, cmp.max_abs_diff
        );
        for px in &gpu.rgb {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        }
        assert!(cmp.max_abs_diff <= 1.0e-9);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and postproc bloom/tonemap parity"
    )]
    #[test]
    fn gpu_postproc_bloom_matches_cpu_parity() -> Result<(), McError> {
        use crate::ppm::{HdrImage, ToneMapMode, encode_ppm_p6_with_mode, f64_to_f32};
        use crate::render::FrameBuffer;
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_postproc_bloom_matches_cpu_parity: GPU required"
            );
            eprintln!("[gpu-test] gpu_postproc_bloom_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_postproc_bloom_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_postproc_bloom_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_postproc_gpu_tests");
        let pp = GpuPostProc::new(&rt, &cache)?;
        let (w, h) = (32_usize, 24_usize);
        let mut img = HdrImage::zeros(w, h);
        let mut fb = FrameBuffer {
            width: w,
            height: h,
            rgb: vec![[0.0; 3]; w * h],
            real_collisions: 0,
            virtual_collisions: 0,
            boundary_events: 0,
            horizon_absorptions: 0,
            red_channel_sum: 0.0,
            global_red_tally: 0.0,
        };
        for y in 0..h {
            for x in 0..w {
                let fx = u32::try_from(x).map_or(0.0, f64::from) / 31.0;
                let fy = u32::try_from(y).map_or(0.0, f64::from) / 23.0;
                let spike = if x == 16 && y == 12 { 18.0 } else { 0.0 };
                let r = 0.05 + 2.5 * fx + spike;
                let g = 0.03 + 1.8 * fy + 0.6 * spike;
                let b = 0.02 + 1.4 * (1.0 - fx) + 0.3 * spike;
                let idx = y * w + x;
                if let Some(p) = img.rgb_f32.get_mut(idx) {
                    p[0] = f64_to_f32(r);
                    p[1] = f64_to_f32(g);
                    p[2] = f64_to_f32(b);
                }
                if let Some(p) = fb.rgb.get_mut(idx) {
                    *p = [r, g, b];
                }
            }
        }
        let modes = [
            ToneMapMode::AcesFilmic,
            ToneMapMode::LuptonAsinh,
            ToneMapMode::GargantuaOrange,
            ToneMapMode::JwstInfrared,
            ToneMapMode::MonochromeBw,
        ];
        let hdr_len = format!("P6\n{w} {h}\n255\n").len();
        for &mode in &modes {
            for &bloom in &[0.0_f64, 0.55_f64] {
                let gpu_rgb = pp.encode_hdr_rgb_u8(&rt, &img, bloom, mode)?;
                let cpu_ppm = encode_ppm_p6_with_mode(&fb, bloom, mode);
                let cpu_rgb = cpu_ppm.get(hdr_len..).unwrap_or(&[]);
                assert_eq!(gpu_rgb.len(), cpu_rgb.len());
                let max_diff = gpu_rgb
                    .iter()
                    .zip(cpu_rgb)
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                eprintln!(
                    "POSTPROC_GPU_PARITY mode={mode:?} bloom={bloom:.2} \
                     max_byte_diff={max_diff}"
                );
                assert!(
                    max_diff <= 1,
                    "postproc GPU/CPU mismatch mode={mode:?} bloom={bloom}: {max_diff}"
                );
            }
        }
        Ok(())
    }
}
