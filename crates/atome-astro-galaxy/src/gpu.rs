// SPDX-License-Identifier: MIT

//! # Live-GPU N-body solver (`--features cuda`)
//!
//! Executes `kernels/galaxy_nbody.cu` (`galaxy_direct_accel`,
//! `galaxy_kick_drift`, `galaxy_kick_close`) together with `atome-mc-cuda`'s
//! shared `reduce_tallies.cu` directly on NVIDIA silicon via
//! `atome_mc_cuda::driver::GpuLaunch`. This crate remains strictly
//! `#![forbid(unsafe_code)]`.

use atome_mc_cuda::launch::{BlockRule, GridRule, KernelDescriptor, ParamKind};

use ParamKind::{
    ConstF64, ConstU8, ConstU32, ConstU64, F64, MutF64, MutU8, MutU32, MutU64, U32,
};

// - kernel descriptor section                                                        - //

/// Embedded header-free CUDA C++20 source for all three `galaxy_*` kernels.
pub const GALAXY_NBODY_SRC: &str = include_str!("../kernels/galaxy_nbody.cu");

/// Static [`KernelDescriptor`] matching `galaxy_direct_accel` (11 parameters).
#[rustfmt::skip]
pub const GALAXY_DIRECT_ACCEL_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_nbody",
    name: "galaxy_direct_accel",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 8_192,
    params: &[
        ConstF64, ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64, MutF64,
        F64, F64, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_kick_drift` (11 parameters).
#[rustfmt::skip]
pub const GALAXY_KICK_DRIFT_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_nbody",
    name: "galaxy_kick_drift",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        ConstF64, ConstF64, ConstF64,
        F64, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_kick_close` (12 parameters).
#[rustfmt::skip]
pub const GALAXY_KICK_CLOSE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_nbody",
    name: "galaxy_kick_close",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        MutF64, MutF64, MutF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64,
        MutF64, MutF64,
        F64, U32,
    ],
};

/// All descriptors in `kernels/galaxy_nbody.cu` in declaration order.
pub const GALAXY_DESCRIPTORS: [KernelDescriptor; 3] = [
    GALAXY_DIRECT_ACCEL_DESCRIPTOR,
    GALAXY_KICK_DRIFT_DESCRIPTOR,
    GALAXY_KICK_CLOSE_DESCRIPTOR,
];

// - lbvh and sph kernel descriptors section                                          - //

/// Embedded header-free CUDA C++20 source for `galaxy_tree.cu`.
pub const GALAXY_TREE_SRC: &str = include_str!("../kernels/galaxy_tree.cu");

/// Embedded header-free CUDA C++20 source for `galaxy_sph.cu`.
pub const GALAXY_SPH_SRC: &str = include_str!("../kernels/galaxy_sph.cu");

/// Embedded header-free CUDA C++20 source for `galaxy_volrt.cu`.
pub const GALAXY_VOLRT_SRC: &str = include_str!("../kernels/galaxy_volrt.cu");

/// Static [`KernelDescriptor`] matching `galaxy_tree_accel` (27 parameters).
#[rustfmt::skip]
pub const GALAXY_TREE_ACCEL_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_tree",
    name: "galaxy_tree_accel",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64, MutF64,
        ConstU32, ConstU32,
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64,
        ConstU32, ConstU32, ConstU32,
        F64, F64, F64, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_sph_density_h` (37 parameters).
#[rustfmt::skip]
pub const GALAXY_SPH_DENSITY_H_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_sph",
    name: "galaxy_sph_density_h",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstU8,
        MutF64, MutF64, ConstF64,
        MutF64, MutF64, MutF64, MutF64, MutF64,
        ConstU32, ConstU32, ConstU32,
        ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64,
        ConstU32, ConstU32, ConstU32,
        F64, F64, F64, F64, F64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_sph_forces` (36 parameters).
#[rustfmt::skip]
pub const GALAXY_SPH_FORCES_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_sph",
    name: "galaxy_sph_forces",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32, ConstU32,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64,
        ConstF64, ConstF64, ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64, MutF64,
        ConstU32, ConstU32, ConstU32, ConstF64,
        ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64,
        ConstU32, ConstU32, ConstU32,
        F64, F64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_sph_cool_sfr` (12 parameters).
#[rustfmt::skip]
pub const GALAXY_SPH_COOL_SFR_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_sph",
    name: "galaxy_sph_cool_sfr",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, MutF64, ConstF64, MutF64,
        F64, F64, F64, F64, F64, F64, F64,
        U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_kdk_hydro_step` (15 parameters).
#[rustfmt::skip]
pub const GALAXY_KDK_HYDRO_STEP_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_sph",
    name: "galaxy_kdk_hydro_step",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        ConstF64, ConstF64, ConstF64,
        ConstU32,
        MutF64, ConstF64,
        F64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_kdk_hydro_close` (15 parameters).
#[rustfmt::skip]
pub const GALAXY_KDK_HYDRO_CLOSE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_sph",
    name: "galaxy_kdk_hydro_close",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        MutF64, MutF64, MutF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstU32,
        MutF64, ConstF64,
        F64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_tree_accel_quad_f32` (32).
#[rustfmt::skip]
pub const GALAXY_TREE_ACCEL_QUAD_F32_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_tree",
    name: "galaxy_tree_accel_quad_f32",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32, ConstU32, ConstU32,
        MutF64, MutF64, MutF64, MutF64,
        ConstU32, ConstU32, ConstU32, ConstU32, ConstU32,
        ConstU32, ConstU32, ConstU32,
        ConstU32, ConstU32, ConstU32,
        ConstU32, ConstU32, ConstU32, ConstU32,
        ConstU32, ConstU32, ConstU32, ConstU32, ConstU32,
        F64, F64, F64, U32,
    ],
};

/// All descriptors in `kernels/galaxy_tree.cu` and `kernels/galaxy_sph.cu`.
pub const GALAXY_TREE_SPH_DESCRIPTORS: [KernelDescriptor; 7] = [
    GALAXY_TREE_ACCEL_DESCRIPTOR,
    GALAXY_TREE_ACCEL_QUAD_F32_DESCRIPTOR,
    GALAXY_SPH_DENSITY_H_DESCRIPTOR,
    GALAXY_SPH_FORCES_DESCRIPTOR,
    GALAXY_SPH_COOL_SFR_DESCRIPTOR,
    GALAXY_KDK_HYDRO_STEP_DESCRIPTOR,
    GALAXY_KDK_HYDRO_CLOSE_DESCRIPTOR,
];

// - volrt kernel descriptors section                                                 - //

/// Static [`KernelDescriptor`] matching `galaxy_volrt_deposit` (40 parameters).
#[rustfmt::skip]
pub const GALAXY_VOLRT_DEPOSIT_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_deposit",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstU8, ConstU32,
        ConstF64, ConstF64, ConstF64, ConstF64,
        MutU32, MutU32, MutU32, MutU32,
        ConstU32, ConstU32, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstU32, ConstU32, ConstU32,
        F64, F64, F64, F64, F64, F64,
        U32, U32, U32, U32, U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_volrt_majorant` (8 parameters).
#[rustfmt::skip]
pub const GALAXY_VOLRT_MAJORANT_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_majorant",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, MutF64,
        U32, U32, U32, U32, U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_volrt_track` (33 parameters).
#[rustfmt::skip]
pub const GALAXY_VOLRT_TRACK_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_track",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutU64,
        ConstU32, ConstU32, ConstU32, ConstU32,
        ConstF64,
        F64, F64, F64, F64, F64, F64,
        U32, U32, U32, U32, U32, U32,
        F64, U32, U32,
    ],
};

/// Per-phase timings (ms) returned by CPU/GPU LBVH and SPH step runners.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepTimings {
    /// Time spent building the flat LBVH hierarchy (`ms`).
    pub lbvh_build_ms: f64,
    /// Time spent evaluating Barnes-Hut LBVH gravitational accelerations (`ms`).
    pub gravity_ms: f64,
    /// Time spent in adaptive SPH density / smoothing-length solve (`ms`).
    pub sph_density_ms: f64,
    /// Time spent evaluating SPH pressure, viscosity, and `du/dt` (`ms`).
    pub sph_forces_ms: f64,
    /// Time spent in closing kick, radiative cooling, and K-S SFR (`ms`).
    pub sph_cool_ms: f64,
    /// Total wall-clock time across all requested steps (`ms`).
    pub total_ms: f64,
}

/// Per-phase timings (ms) for nested 3D `VolRT` upload, deposit, and majorants.
#[derive(Debug, Clone, Copy, Default)]
pub struct VolrtDepositTimings {
    /// Time spent depositing particles onto `inner` and `outer` grids (`ms`).
    pub deposit_ms: f64,
    /// Time spent computing `8x8x8` block majorants (`ms`).
    pub majorant_ms: f64,
    /// Total grid setup time (`ms`).
    pub total_ms: f64,
}

/// Static [`KernelDescriptor`] matching `galaxy_volrt_render_nested` (24 params).
#[rustfmt::skip]
pub const GALAXY_VOLRT_RENDER_NESTED_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_render_nested",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32, ConstU32, ConstU32, ConstU32,
        ConstU32, ConstU32, ConstU32, ConstU32, ConstU32,
        ConstF64, ConstF64, ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        U32, U32, U32, U32,
        ParamKind::U64,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_volrt_occ_mask` (11 params).
#[rustfmt::skip]
pub const GALAXY_VOLRT_OCC_MASK_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_occ_mask",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32, ConstU32, ConstU32,
        MutU32,
        U32, U32, U32, U32, U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_volrt_composite_sky_f32` (15).
#[rustfmt::skip]
pub const GALAXY_VOLRT_COMPOSITE_SKY_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_composite_sky_f32",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64,
        MutU32,
        U32, U32, U32, U32, U32,
        F64,
        ParamKind::U64,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_volrt_star_attenuate` (13).
#[rustfmt::skip]
pub const GALAXY_VOLRT_STAR_ATTENUATE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_star_attenuate",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        ConstU8,
        ConstU32, ConstU32,
        ConstF64, ConstU32,
        F64, F64, F64,
        MutF64,
        U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_volrt_agn_pass` (13 params).
#[rustfmt::skip]
pub const GALAXY_VOLRT_AGN_PASS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_volrt",
    name: "galaxy_volrt_agn_pass",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64,
        U32, U32, U32, U32,
    ],
};

/// All descriptors in `kernels/galaxy_volrt.cu` in declaration order.
pub const GALAXY_VOLRT_DESCRIPTORS: [KernelDescriptor; 8] = [
    GALAXY_VOLRT_DEPOSIT_DESCRIPTOR,
    GALAXY_VOLRT_MAJORANT_DESCRIPTOR,
    GALAXY_VOLRT_TRACK_DESCRIPTOR,
    GALAXY_VOLRT_RENDER_NESTED_DESCRIPTOR,
    GALAXY_VOLRT_OCC_MASK_DESCRIPTOR,
    GALAXY_VOLRT_COMPOSITE_SKY_DESCRIPTOR,
    GALAXY_VOLRT_STAR_ATTENUATE_DESCRIPTOR,
    GALAXY_VOLRT_AGN_PASS_DESCRIPTOR,
];

// - gpu lbvh build kernel descriptors section                                        - //

/// Embedded header-free CUDA C++20 source for `galaxy_lbvh_build.cu`.
pub const GALAXY_LBVH_BUILD_SRC: &str = include_str!("../kernels/galaxy_lbvh_build.cu");

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_morton_codes` (9 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_MORTON_CODES_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_morton_codes",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        MutU64,
        F64, F64, F64, F64,
        U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_karras_ranges` (4 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_KARRAS_RANGES_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_karras_ranges",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU64, MutU32, MutU32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_aabb_leaf` (16 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_AABB_LEAF_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_aabb_leaf",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64,
        U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_aabb_merge` (15 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_AABB_MERGE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_aabb_merge",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64,
        ConstU32, U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_bbox_block` (5 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_BBOX_BLOCK_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_bbox_block",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 12_288,
    params: &[ConstF64, ConstF64, ConstF64, MutF64, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_bbox_finalize` (3 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_BBOX_FINALIZE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_bbox_finalize",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::SingleBlock,
    static_shared_bytes: 12_288,
    params: &[ConstF64, MutF64, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_morton_init` (7 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_MORTON_INIT_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_morton_init",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstF64, ConstF64, ConstF64, ConstF64, MutU64, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_radix_hist` (5 params).
#[rustfmt::skip]
pub const GALAXY_RADIX_HIST_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_radix_hist",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 1_024,
    params: &[ConstU64, MutU32, U32, U32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_radix_scan_tile` (4 params).
#[rustfmt::skip]
pub const GALAXY_RADIX_SCAN_TILE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_radix_scan_tile",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 1_024,
    params: &[ConstU32, MutU32, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_radix_scan_top` (3 params).
#[rustfmt::skip]
pub const GALAXY_RADIX_SCAN_TOP_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_radix_scan_top",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::SingleBlock,
    static_shared_bytes: 1_024,
    params: &[ConstU32, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_radix_add_offsets` (3 params).
#[rustfmt::skip]
pub const GALAXY_RADIX_ADD_OFFSETS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_radix_add_offsets",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[MutU32, ConstU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_radix_scatter` (8 params).
#[rustfmt::skip]
pub const GALAXY_RADIX_SCATTER_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_radix_scatter",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 1_024,
    params: &[
        ConstU64, ConstU32, ConstU32,
        MutU64, MutU32,
        U32, U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_init_leaf_links` (3 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_INIT_LEAF_LINKS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_init_leaf_links",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[MutU32, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_init_parents` (6 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_INIT_PARENTS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_init_parents",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, ConstU32, MutU32, MutU32, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_compute_skip` (5 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_COMPUTE_SKIP_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_compute_skip",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, ConstU32, ConstU32, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_compute_depths` (3 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_COMPUTE_DEPTHS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_compute_depths",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_max_depth` (3 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_MAX_DEPTH_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_max_depth",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 1_024,
    params: &[ConstU32, MutU32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_aabb_leaf_full` (22 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_AABB_LEAF_FULL_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_aabb_leaf_full",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64, ConstF64,
        ConstU8, ConstU32, ConstF64, ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutU32, MutF64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_merge_depth` (17 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_MERGE_DEPTH_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_merge_depth",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32, ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutU32, MutF64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_h_leaf` (6 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_H_LEAF_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_h_leaf",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, ConstU32, ConstF64, MutF64, U32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_merge_h_depth` (6 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_MERGE_H_DEPTH_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_merge_h_depth",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, ConstU32, ConstU32, MutF64, U32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_gas_flags` (6 params).
#[rustfmt::skip]
pub const GALAXY_LBVH_GAS_FLAGS_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_gas_flags",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstU32, ConstU32, MutU32, MutU8, U32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_quad_leaf_f32` (21).
#[rustfmt::skip]
pub const GALAXY_LBVH_QUAD_LEAF_F32_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_quad_leaf_f32",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstU32, ConstU32, ConstU32, ConstU32, ConstU32,
        MutU32, MutU32, MutU32, MutU32, MutU32, MutU32,
        MutU32, MutU32, MutU32, MutU32,
        MutU32, MutU32, MutU32, MutU32, MutU32,
        U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_quad_merge_depth_f32` (20).
#[rustfmt::skip]
pub const GALAXY_LBVH_QUAD_MERGE_DEPTH_F32_DESCRIPTOR: KernelDescriptor =
    KernelDescriptor {
        module: "galaxy_lbvh_build",
        name: "galaxy_lbvh_quad_merge_depth_f32",
        block_rule: BlockRule::Exact(256),
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, ConstU32, ConstU32,
            MutU32, MutU32, MutU32, MutU32, MutU32, MutU32,
            MutU32, MutU32, MutU32, MutU32,
            MutU32, MutU32, MutU32, MutU32, MutU32,
            U32, U32,
        ],
    };

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_merge_upper` (17).
#[rustfmt::skip]
pub const GALAXY_LBVH_MERGE_UPPER_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_merge_upper",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::SingleBlock,
    static_shared_bytes: 1_060,
    params: &[
        ConstU32, ConstU32, ConstU32,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutF64, MutU32, MutF64,
        U32, U32,
    ],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_merge_h_upper` (6).
#[rustfmt::skip]
pub const GALAXY_LBVH_MERGE_H_UPPER_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "galaxy_lbvh_build",
    name: "galaxy_lbvh_merge_h_upper",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::SingleBlock,
    static_shared_bytes: 1_060,
    params: &[ConstU32, ConstU32, ConstU32, MutF64, U32, U32],
};

/// Static [`KernelDescriptor`] matching `galaxy_lbvh_quad_merge_upper_f32` (20).
#[rustfmt::skip]
pub const GALAXY_LBVH_QUAD_MERGE_UPPER_F32_DESCRIPTOR: KernelDescriptor =
    KernelDescriptor {
        module: "galaxy_lbvh_build",
        name: "galaxy_lbvh_quad_merge_upper_f32",
        block_rule: BlockRule::Exact(256),
        grid_rule: GridRule::SingleBlock,
        static_shared_bytes: 1_060,
        params: &[
            ConstU32, ConstU32, ConstU32,
            MutU32, MutU32, MutU32, MutU32, MutU32, MutU32,
            MutU32, MutU32, MutU32, MutU32,
            MutU32, MutU32, MutU32, MutU32, MutU32,
            U32, U32,
        ],
    };

/// All descriptors in `kernels/galaxy_lbvh_build.cu` in declaration order.
pub const GALAXY_LBVH_BUILD_DESCRIPTORS: [KernelDescriptor; 27] = [
    GALAXY_LBVH_MORTON_CODES_DESCRIPTOR,
    GALAXY_LBVH_KARRAS_RANGES_DESCRIPTOR,
    GALAXY_LBVH_AABB_LEAF_DESCRIPTOR,
    GALAXY_LBVH_AABB_MERGE_DESCRIPTOR,
    GALAXY_LBVH_BBOX_BLOCK_DESCRIPTOR,
    GALAXY_LBVH_BBOX_FINALIZE_DESCRIPTOR,
    GALAXY_LBVH_MORTON_INIT_DESCRIPTOR,
    GALAXY_RADIX_HIST_DESCRIPTOR,
    GALAXY_RADIX_SCAN_TILE_DESCRIPTOR,
    GALAXY_RADIX_SCAN_TOP_DESCRIPTOR,
    GALAXY_RADIX_ADD_OFFSETS_DESCRIPTOR,
    GALAXY_RADIX_SCATTER_DESCRIPTOR,
    GALAXY_LBVH_INIT_LEAF_LINKS_DESCRIPTOR,
    GALAXY_LBVH_INIT_PARENTS_DESCRIPTOR,
    GALAXY_LBVH_COMPUTE_SKIP_DESCRIPTOR,
    GALAXY_LBVH_COMPUTE_DEPTHS_DESCRIPTOR,
    GALAXY_LBVH_MAX_DEPTH_DESCRIPTOR,
    GALAXY_LBVH_AABB_LEAF_FULL_DESCRIPTOR,
    GALAXY_LBVH_MERGE_DEPTH_DESCRIPTOR,
    GALAXY_LBVH_H_LEAF_DESCRIPTOR,
    GALAXY_LBVH_MERGE_H_DEPTH_DESCRIPTOR,
    GALAXY_LBVH_GAS_FLAGS_DESCRIPTOR,
    GALAXY_LBVH_QUAD_LEAF_F32_DESCRIPTOR,
    GALAXY_LBVH_QUAD_MERGE_DEPTH_F32_DESCRIPTOR,
    GALAXY_LBVH_MERGE_UPPER_DESCRIPTOR,
    GALAXY_LBVH_MERGE_H_UPPER_DESCRIPTOR,
    GALAXY_LBVH_QUAD_MERGE_UPPER_F32_DESCRIPTOR,
];

// - live cuda galaxy solver section                                                  - //

#[cfg(feature = "cuda")]
mod live {
    use super::{
        GALAXY_DIRECT_ACCEL_DESCRIPTOR, GALAXY_KICK_CLOSE_DESCRIPTOR,
        GALAXY_KICK_DRIFT_DESCRIPTOR, GALAXY_NBODY_SRC,
    };
    use crate::types::{GalaxyState, ParticleKind, SimParams};
    use atome_mc_cuda::driver::{
        CudaFunction, CudaModule, CudaRuntime, CudaSlice, CudaStream, GpuLaunch,
        GpuReduceWorkspace, PtxDiskCache, embedded_kernel_source,
    };
    use atome_mc_cuda::launch::DEFAULT_BLOCK_DIM;
    use atome_mc_kernel::error::McError;
    use std::sync::Arc;

    struct LoadedGalaxyKernels {
        direct_accel: CudaFunction,
        kick_drift: CudaFunction,
        kick_close: CudaFunction,
        reduce_mod: Arc<CudaModule>,
    }

    struct ParticleWorkspace {
        capacity: usize,
        n: usize,
        n_u32: u32,
        x: CudaSlice<f64>,
        y: CudaSlice<f64>,
        z: CudaSlice<f64>,
        vx: CudaSlice<f64>,
        vy: CudaSlice<f64>,
        vz: CudaSlice<f64>,
        ax: CudaSlice<f64>,
        ay: CudaSlice<f64>,
        az: CudaSlice<f64>,
        pot: CudaSlice<f64>,
        mass: CudaSlice<f64>,
        ke_lane: CudaSlice<f64>,
        pe_lane: CudaSlice<f64>,
        reduce_ws: GpuReduceWorkspace,
    }

    fn load_kernels(
        rt: &CudaRuntime,
        cache: &PtxDiskCache,
    ) -> Result<LoadedGalaxyKernels, McError> {
        let nbody_mod =
            rt.compile_and_load_module(cache, "galaxy_nbody", GALAXY_NBODY_SRC, &[])?;
        let red_src = embedded_kernel_source("reduce_tallies")
            .ok_or_else(|| McError::Launch("missing reduce_tallies.cu".into()))?;
        let reduce_mod =
            rt.compile_and_load_module(cache, "reduce_tallies", red_src, &[])?;
        Ok(LoadedGalaxyKernels {
            direct_accel: CudaRuntime::load_function(&nbody_mod, "galaxy_direct_accel")?,
            kick_drift: CudaRuntime::load_function(&nbody_mod, "galaxy_kick_drift")?,
            kick_close: CudaRuntime::load_function(&nbody_mod, "galaxy_kick_close")?,
            reduce_mod,
        })
    }

    /// Persistent live-GPU N-body solver reusing compiled PTX modules, device
    /// `SoA` particle arrays, and `GpuReduceWorkspace` across time steps.
    pub struct GpuGalaxySolver {
        stream: Arc<CudaStream>,
        kernels: LoadedGalaxyKernels,
        ws: Option<ParticleWorkspace>,
    }

    impl GpuGalaxySolver {
        /// Compiles/loads `galaxy_nbody.cu` and `reduce_tallies.cu` once on `rt`.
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
            n: usize,
        ) -> Result<(), McError> {
            let n_u32 = u32::try_from(n)
                .map_err(|_| McError::Launch("particle count overflows u32".into()))?;
            if let Some(ws) = self.ws.as_mut()
                && ws.capacity >= n
            {
                ws.n = n;
                ws.n_u32 = n_u32;
                return Ok(());
            }
            let s = &self.stream;
            let reduce_ws =
                GpuReduceWorkspace::new(rt, s, &self.kernels.reduce_mod, n, 1)?;
            self.ws = Some(ParticleWorkspace {
                capacity: n,
                n,
                n_u32,
                x: rt.alloc_zeros::<f64>(s, n)?,
                y: rt.alloc_zeros::<f64>(s, n)?,
                z: rt.alloc_zeros::<f64>(s, n)?,
                vx: rt.alloc_zeros::<f64>(s, n)?,
                vy: rt.alloc_zeros::<f64>(s, n)?,
                vz: rt.alloc_zeros::<f64>(s, n)?,
                ax: rt.alloc_zeros::<f64>(s, n)?,
                ay: rt.alloc_zeros::<f64>(s, n)?,
                az: rt.alloc_zeros::<f64>(s, n)?,
                pot: rt.alloc_zeros::<f64>(s, n)?,
                mass: rt.alloc_zeros::<f64>(s, n)?,
                ke_lane: rt.alloc_zeros::<f64>(s, n)?,
                pe_lane: rt.alloc_zeros::<f64>(s, n)?,
                reduce_ws,
            });
            Ok(())
        }

        /// Uploads particle positions, velocities, accelerations, potentials, and
        /// masses from `state` to device `SoA` buffers, reallocating only if
        /// particle count exceeds the current workspace capacity.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] if `state` is invalid/empty or device copy fails.
        pub fn upload_state(
            &mut self,
            rt: &CudaRuntime,
            state: &GalaxyState,
        ) -> Result<(), McError> {
            state.validate()?;
            if state.is_empty() {
                return Err(McError::Launch(
                    "GpuGalaxySolver requires non-empty GalaxyState".into(),
                ));
            }
            let n = state.len();
            self.ensure_workspace(rt, n)?;
            let ws = self
                .ws
                .as_mut()
                .ok_or_else(|| McError::Launch("missing GPU galaxy workspace".into()))?;
            let s = &self.stream;
            rt.htod_into(s, &state.x, &mut ws.x)?;
            rt.htod_into(s, &state.y, &mut ws.y)?;
            rt.htod_into(s, &state.z, &mut ws.z)?;
            rt.htod_into(s, &state.vx, &mut ws.vx)?;
            rt.htod_into(s, &state.vy, &mut ws.vy)?;
            rt.htod_into(s, &state.vz, &mut ws.vz)?;
            rt.htod_into(s, &state.ax, &mut ws.ax)?;
            rt.htod_into(s, &state.ay, &mut ws.ay)?;
            rt.htod_into(s, &state.az, &mut ws.az)?;
            rt.htod_into(s, &state.pot, &mut ws.pot)?;
            rt.htod_into(s, &state.mass, &mut ws.mass)?;
            Ok(())
        }

        /// Computes initial direct softened gravitational accelerations and
        /// potentials on the GPU.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if no state is uploaded, `params` are
        /// invalid, or kernel launch fails.
        pub fn initialize_accel(
            &mut self,
            _rt: &CudaRuntime,
            params: &SimParams,
        ) -> Result<(), McError> {
            params.validate()?;
            let eps2 = params.softening * params.softening;
            let ws = self.ws.as_mut().ok_or_else(|| {
                McError::Launch("no GalaxyState uploaded to GPU".into())
            })?;
            let grid = ws.n_u32.div_ceil(DEFAULT_BLOCK_DIM);
            GpuLaunch::new(
                &self.stream,
                &self.kernels.direct_accel,
                &GALAXY_DIRECT_ACCEL_DESCRIPTOR,
            )
            .const_f64(&ws.x, ws.n)
            .const_f64(&ws.y, ws.n)
            .const_f64(&ws.z, ws.n)
            .const_f64(&ws.mass, ws.n)
            .mut_f64(&mut ws.ax, ws.n)
            .mut_f64(&mut ws.ay, ws.n)
            .mut_f64(&mut ws.az, ws.n)
            .mut_f64(&mut ws.pot, ws.n)
            .f64(&params.g_const)
            .f64(&eps2)
            .u32(&ws.n_u32)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Advances the uploaded state by `steps` leapfrog KDK steps purely on
        /// the GPU and invokes canonical `reduce_tallies` only once on the final
        /// step, returning total energy `KE + PE`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if `steps == 0`, no state is uploaded,
        /// `params` are invalid, kernel launch fails, or reduction reports
        /// non-zero status.
        pub fn step_kdk_n(
            &mut self,
            rt: &CudaRuntime,
            params: &SimParams,
            steps: u32,
        ) -> Result<f64, McError> {
            if steps == 0 {
                return Err(McError::Launch("steps must be >= 1".into()));
            }
            params.validate()?;
            let eps2 = params.softening * params.softening;
            let ws = self.ws.as_mut().ok_or_else(|| {
                McError::Launch("no GalaxyState uploaded to GPU".into())
            })?;
            let grid = ws.n_u32.div_ceil(DEFAULT_BLOCK_DIM);

            for _ in 0..steps {
                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.kick_drift,
                    &GALAXY_KICK_DRIFT_DESCRIPTOR,
                )
                .mut_f64(&mut ws.x, ws.n)
                .mut_f64(&mut ws.y, ws.n)
                .mut_f64(&mut ws.z, ws.n)
                .mut_f64(&mut ws.vx, ws.n)
                .mut_f64(&mut ws.vy, ws.n)
                .mut_f64(&mut ws.vz, ws.n)
                .const_f64(&ws.ax, ws.n)
                .const_f64(&ws.ay, ws.n)
                .const_f64(&ws.az, ws.n)
                .f64(&params.dt)
                .u32(&ws.n_u32)
                .launch_1d(grid, DEFAULT_BLOCK_DIM)?;

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.direct_accel,
                    &GALAXY_DIRECT_ACCEL_DESCRIPTOR,
                )
                .const_f64(&ws.x, ws.n)
                .const_f64(&ws.y, ws.n)
                .const_f64(&ws.z, ws.n)
                .const_f64(&ws.mass, ws.n)
                .mut_f64(&mut ws.ax, ws.n)
                .mut_f64(&mut ws.ay, ws.n)
                .mut_f64(&mut ws.az, ws.n)
                .mut_f64(&mut ws.pot, ws.n)
                .f64(&params.g_const)
                .f64(&eps2)
                .u32(&ws.n_u32)
                .launch_1d(grid, DEFAULT_BLOCK_DIM)?;

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.kick_close,
                    &GALAXY_KICK_CLOSE_DESCRIPTOR,
                )
                .mut_f64(&mut ws.vx, ws.n)
                .mut_f64(&mut ws.vy, ws.n)
                .mut_f64(&mut ws.vz, ws.n)
                .const_f64(&ws.ax, ws.n)
                .const_f64(&ws.ay, ws.n)
                .const_f64(&ws.az, ws.n)
                .const_f64(&ws.mass, ws.n)
                .const_f64(&ws.pot, ws.n)
                .mut_f64(&mut ws.ke_lane, ws.n)
                .mut_f64(&mut ws.pe_lane, ws.n)
                .f64(&params.dt)
                .u32(&ws.n_u32)
                .launch_1d(grid, DEFAULT_BLOCK_DIM)?;
            }

            let ke = ws
                .reduce_ws
                .reduce_device_tallies(rt, &self.stream, &ws.ke_lane, ws.n, 1)?
                .first()
                .copied()
                .ok_or_else(|| McError::Launch("empty KE reduction output".into()))?;
            let pe = ws
                .reduce_ws
                .reduce_device_tallies(rt, &self.stream, &ws.pe_lane, ws.n, 1)?
                .first()
                .copied()
                .ok_or_else(|| McError::Launch("empty PE reduction output".into()))?;
            Ok(ke + pe)
        }

        /// Advances the uploaded state by one leapfrog KDK step on the GPU and
        /// returns canonical total energy `KE + PE` via `GpuReduceWorkspace`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if no state is uploaded, `params` are
        /// invalid, kernel launch fails, or reduction reports non-zero status.
        pub fn step_kdk(
            &mut self,
            rt: &CudaRuntime,
            params: &SimParams,
        ) -> Result<f64, McError> {
            self.step_kdk_n(rt, params, 1)
        }

        /// Downloads device particle positions, velocities, accelerations, and
        /// potentials back into `state`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if no state is uploaded, `state.len()`
        /// does not match the uploaded count, or device copy fails.
        pub fn download_state(
            &mut self,
            rt: &CudaRuntime,
            state: &mut GalaxyState,
        ) -> Result<(), McError> {
            let ws = self.ws.as_ref().ok_or_else(|| {
                McError::Launch("no GalaxyState uploaded to GPU".into())
            })?;
            if state.len() != ws.n {
                return Err(McError::Launch(format!(
                    "download_state length mismatch: host {} != gpu {}",
                    state.len(),
                    ws.n
                )));
            }
            let s = &self.stream;
            rt.dtoh_into(s, &ws.x, &mut state.x)?;
            rt.dtoh_into(s, &ws.y, &mut state.y)?;
            rt.dtoh_into(s, &ws.z, &mut state.z)?;
            rt.dtoh_into(s, &ws.vx, &mut state.vx)?;
            rt.dtoh_into(s, &ws.vy, &mut state.vy)?;
            rt.dtoh_into(s, &ws.vz, &mut state.vz)?;
            rt.dtoh_into(s, &ws.ax, &mut state.ax)?;
            rt.dtoh_into(s, &ws.ay, &mut state.ay)?;
            rt.dtoh_into(s, &ws.az, &mut state.az)?;
            rt.dtoh_into(s, &ws.pot, &mut state.pot)?;
            Ok(())
        }
    }

    /// Persistent live-GPU wrapper for `galaxy_tree.cu` and `galaxy_sph.cu`
    /// enforcing descriptor validation via [`GpuLaunch`].
    pub struct GpuTreeSphSolver {
        stream: Arc<CudaStream>,
        tree_accel: CudaFunction,
        tree_accel_quad_f32: CudaFunction,
        sph_density_h: CudaFunction,
        sph_forces: CudaFunction,
        sph_cool_sfr: CudaFunction,
        kdk_hydro_step: CudaFunction,
        kdk_hydro_close: CudaFunction,
    }

    impl GpuTreeSphSolver {
        /// Compiles and loads all 6 LBVH + SPH CUDA entry points on `rt`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if `NVRTC` compilation or lookup fails.
        pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
            let tree_mod = rt.compile_and_load_module(
                cache,
                "galaxy_tree",
                super::GALAXY_TREE_SRC,
                &[],
            )?;
            let sph_mod = rt.compile_and_load_module(
                cache,
                "galaxy_sph",
                super::GALAXY_SPH_SRC,
                &[],
            )?;
            Ok(Self {
                stream: rt.default_stream(),
                tree_accel: CudaRuntime::load_function(&tree_mod, "galaxy_tree_accel")?,
                tree_accel_quad_f32: CudaRuntime::load_function(
                    &tree_mod,
                    "galaxy_tree_accel_quad_f32",
                )?,
                sph_density_h: CudaRuntime::load_function(
                    &sph_mod,
                    "galaxy_sph_density_h",
                )?,
                sph_forces: CudaRuntime::load_function(&sph_mod, "galaxy_sph_forces")?,
                sph_cool_sfr: CudaRuntime::load_function(
                    &sph_mod,
                    "galaxy_sph_cool_sfr",
                )?,
                kdk_hydro_step: CudaRuntime::load_function(
                    &sph_mod,
                    "galaxy_kdk_hydro_step",
                )?,
                kdk_hydro_close: CudaRuntime::load_function(
                    &sph_mod,
                    "galaxy_kdk_hydro_close",
                )?,
            })
        }

        /// Validates and launches `galaxy_tree_accel_quad_f32` on packed
        /// `f32`-storage buffers with strict `f64` accumulation.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::type_complexity,
            reason = "mirrors flat SoA CUDA entry point galaxy_tree_accel_quad_f32"
        )]
        pub fn launch_tree_accel_quad_f32(
            &self,
            pos_f32: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            mass_f32: &CudaSlice<u32>,
            ax: &mut CudaSlice<f64>,
            ay: &mut CudaSlice<f64>,
            az: &mut CudaSlice<f64>,
            pot: &mut CudaSlice<f64>,
            topo: (
                &CudaSlice<u32>,
                &CudaSlice<u32>,
                &CudaSlice<u32>,
                &CudaSlice<u32>,
                &CudaSlice<u32>,
            ),
            aabb_min: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            aabb_max: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            com: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            node_mass: &CudaSlice<u32>,
            quad: (
                &CudaSlice<u32>,
                &CudaSlice<u32>,
                &CudaSlice<u32>,
                &CudaSlice<u32>,
                &CudaSlice<u32>,
            ),
            g_const: f64,
            eps2: f64,
            theta: f64,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let nn = n_sz.saturating_mul(2).saturating_sub(1);
            let grid = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.tree_accel_quad_f32,
                &super::GALAXY_TREE_ACCEL_QUAD_F32_DESCRIPTOR,
            )
            .const_u32(pos_f32.0, n_sz)
            .const_u32(pos_f32.1, n_sz)
            .const_u32(pos_f32.2, n_sz)
            .const_u32(mass_f32, n_sz)
            .mut_f64(ax, n_sz)
            .mut_f64(ay, n_sz)
            .mut_f64(az, n_sz)
            .mut_f64(pot, n_sz)
            .const_u32(topo.0, nn)
            .const_u32(topo.1, nn)
            .const_u32(topo.2, nn)
            .const_u32(topo.3, nn)
            .const_u32(topo.4, n_sz)
            .const_u32(aabb_min.0, nn)
            .const_u32(aabb_min.1, nn)
            .const_u32(aabb_min.2, nn)
            .const_u32(aabb_max.0, nn)
            .const_u32(aabb_max.1, nn)
            .const_u32(aabb_max.2, nn)
            .const_u32(com.0, nn)
            .const_u32(com.1, nn)
            .const_u32(com.2, nn)
            .const_u32(node_mass, nn)
            .const_u32(quad.0, nn)
            .const_u32(quad.1, nn)
            .const_u32(quad.2, nn)
            .const_u32(quad.3, nn)
            .const_u32(quad.4, nn)
            .f64(&g_const)
            .f64(&eps2)
            .f64(&theta)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_tree_accel` on pre-uploaded buffers.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat SoA CUDA entry point galaxy_tree_accel"
        )]
        pub fn launch_tree_accel(
            &self,
            x: &CudaSlice<f64>,
            y: &CudaSlice<f64>,
            z: &CudaSlice<f64>,
            mass: &CudaSlice<f64>,
            ax: &mut CudaSlice<f64>,
            ay: &mut CudaSlice<f64>,
            az: &mut CudaSlice<f64>,
            pot: &mut CudaSlice<f64>,
            node_left: &CudaSlice<u32>,
            node_skip: &CudaSlice<u32>,
            node_mass: &CudaSlice<f64>,
            node_com: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_min: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_max: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_leaf_start: &CudaSlice<u32>,
            node_leaf_count: &CudaSlice<u32>,
            sorted_indices: &CudaSlice<u32>,
            g_const: f64,
            eps2: f64,
            theta: f64,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let nn = node_left.len();
            let grid = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.tree_accel,
                &super::GALAXY_TREE_ACCEL_DESCRIPTOR,
            )
            .const_f64(x, n_sz)
            .const_f64(y, n_sz)
            .const_f64(z, n_sz)
            .const_f64(mass, n_sz)
            .mut_f64(ax, n_sz)
            .mut_f64(ay, n_sz)
            .mut_f64(az, n_sz)
            .mut_f64(pot, n_sz)
            .const_u32(node_left, nn)
            .const_u32(node_skip, nn)
            .const_f64(node_mass, nn)
            .const_f64(node_com.0, nn)
            .const_f64(node_com.1, nn)
            .const_f64(node_com.2, nn)
            .const_f64(node_min.0, nn)
            .const_f64(node_min.1, nn)
            .const_f64(node_min.2, nn)
            .const_f64(node_max.0, nn)
            .const_f64(node_max.1, nn)
            .const_f64(node_max.2, nn)
            .const_u32(node_leaf_start, nn)
            .const_u32(node_leaf_count, nn)
            .const_u32(sorted_indices, n_sz)
            .f64(&g_const)
            .f64(&eps2)
            .f64(&theta)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_sph_cool_sfr` on device gas arrays.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat SoA CUDA entry point galaxy_sph_cool_sfr"
        )]
        pub fn launch_sph_cool_sfr(
            &self,
            rho: &CudaSlice<f64>,
            u_io: &mut CudaSlice<f64>,
            div_v: &CudaSlice<f64>,
            sfr_out: &mut CudaSlice<f64>,
            t_min: f64,
            t_warm: f64,
            t_cool: f64,
            rho_crit: f64,
            t_crit: f64,
            eps_sf: f64,
            dt: f64,
            n_gas: u32,
        ) -> Result<(), McError> {
            let ng = usize::try_from(n_gas).unwrap_or(0);
            let grid = n_gas.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.sph_cool_sfr,
                &super::GALAXY_SPH_COOL_SFR_DESCRIPTOR,
            )
            .const_f64(rho, ng)
            .mut_f64(u_io, ng)
            .const_f64(div_v, ng)
            .mut_f64(sfr_out, ng)
            .f64(&t_min)
            .f64(&t_warm)
            .f64(&t_cool)
            .f64(&rho_crit)
            .f64(&t_crit)
            .f64(&eps_sf)
            .f64(&dt)
            .u32(&n_gas)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_sph_density_h` on device buffers.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat SoA CUDA entry point galaxy_sph_density_h"
        )]
        pub fn launch_sph_density_h(
            &self,
            gas_idx: &CudaSlice<u32>,
            gas_order: &CudaSlice<u32>,
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            vel: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            mass: &CudaSlice<f64>,
            kind: &CudaSlice<u8>,
            rho_out: &mut CudaSlice<f64>,
            h_io: &mut CudaSlice<f64>,
            u_int: &CudaSlice<f64>,
            div_v_out: &mut CudaSlice<f64>,
            curl_v_out: &mut CudaSlice<f64>,
            balsara_out: &mut CudaSlice<f64>,
            pressure_out: &mut CudaSlice<f64>,
            cs_out: &mut CudaSlice<f64>,
            node_left: &CudaSlice<u32>,
            node_skip: &CudaSlice<u32>,
            node_has_gas: &CudaSlice<u32>,
            node_min: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_max: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_leaf_start: &CudaSlice<u32>,
            node_leaf_count: &CudaSlice<u32>,
            sorted_indices: &CudaSlice<u32>,
            sph_scalars: (f64, f64, f64, f64, f64),
            n_gas: u32,
            n: u32,
        ) -> Result<(), McError> {
            let ng = usize::try_from(n_gas).unwrap_or(0);
            let n_sz = usize::try_from(n).unwrap_or(0);
            let nn = node_left.len();
            let grid = n_gas.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.sph_density_h,
                &super::GALAXY_SPH_DENSITY_H_DESCRIPTOR,
            )
            .const_u32(gas_idx, ng)
            .const_u32(gas_order, ng)
            .const_f64(pos.0, n_sz)
            .const_f64(pos.1, n_sz)
            .const_f64(pos.2, n_sz)
            .const_f64(vel.0, n_sz)
            .const_f64(vel.1, n_sz)
            .const_f64(vel.2, n_sz)
            .const_f64(mass, n_sz)
            .const_u8(kind, n_sz)
            .mut_f64(rho_out, ng)
            .mut_f64(h_io, ng)
            .const_f64(u_int, ng)
            .mut_f64(div_v_out, ng)
            .mut_f64(curl_v_out, ng)
            .mut_f64(balsara_out, ng)
            .mut_f64(pressure_out, ng)
            .mut_f64(cs_out, ng)
            .const_u32(node_left, nn)
            .const_u32(node_skip, nn)
            .const_u32(node_has_gas, nn)
            .const_f64(node_min.0, nn)
            .const_f64(node_min.1, nn)
            .const_f64(node_min.2, nn)
            .const_f64(node_max.0, nn)
            .const_f64(node_max.1, nn)
            .const_f64(node_max.2, nn)
            .const_u32(node_leaf_start, nn)
            .const_u32(node_leaf_count, nn)
            .const_u32(sorted_indices, n_sz)
            .f64(&sph_scalars.0)
            .f64(&sph_scalars.1)
            .f64(&sph_scalars.2)
            .f64(&sph_scalars.3)
            .f64(&sph_scalars.4)
            .u32(&n_gas)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_sph_forces` on device buffers.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat SoA CUDA entry point galaxy_sph_forces"
        )]
        pub fn launch_sph_forces(
            &self,
            gas_idx: &CudaSlice<u32>,
            gas_order: &CudaSlice<u32>,
            particle_to_gas: &CudaSlice<u32>,
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            vel: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            mass: &CudaSlice<f64>,
            rho: &CudaSlice<f64>,
            h_smooth: &CudaSlice<f64>,
            pressure: &CudaSlice<f64>,
            cs: &CudaSlice<f64>,
            balsara_f: &CudaSlice<f64>,
            ax_hydro: &mut CudaSlice<f64>,
            ay_hydro: &mut CudaSlice<f64>,
            az_hydro: &mut CudaSlice<f64>,
            du_dt: &mut CudaSlice<f64>,
            node_left: &CudaSlice<u32>,
            node_skip: &CudaSlice<u32>,
            node_has_gas: &CudaSlice<u32>,
            node_max_h: &CudaSlice<f64>,
            node_min: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_max: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_leaf_start: &CudaSlice<u32>,
            node_leaf_count: &CudaSlice<u32>,
            sorted_indices: &CudaSlice<u32>,
            visc: (f64, f64),
            n_gas: u32,
            n: u32,
        ) -> Result<(), McError> {
            let ng = usize::try_from(n_gas).unwrap_or(0);
            let n_sz = usize::try_from(n).unwrap_or(0);
            let nn = node_left.len();
            let grid = n_gas.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.sph_forces,
                &super::GALAXY_SPH_FORCES_DESCRIPTOR,
            )
            .const_u32(gas_idx, ng)
            .const_u32(gas_order, ng)
            .const_u32(particle_to_gas, n_sz)
            .const_f64(pos.0, n_sz)
            .const_f64(pos.1, n_sz)
            .const_f64(pos.2, n_sz)
            .const_f64(vel.0, n_sz)
            .const_f64(vel.1, n_sz)
            .const_f64(vel.2, n_sz)
            .const_f64(mass, n_sz)
            .const_f64(rho, ng)
            .const_f64(h_smooth, ng)
            .const_f64(pressure, ng)
            .const_f64(cs, ng)
            .const_f64(balsara_f, ng)
            .mut_f64(ax_hydro, ng)
            .mut_f64(ay_hydro, ng)
            .mut_f64(az_hydro, ng)
            .mut_f64(du_dt, ng)
            .const_u32(node_left, nn)
            .const_u32(node_skip, nn)
            .const_u32(node_has_gas, nn)
            .const_f64(node_max_h, nn)
            .const_f64(node_min.0, nn)
            .const_f64(node_min.1, nn)
            .const_f64(node_min.2, nn)
            .const_f64(node_max.0, nn)
            .const_f64(node_max.1, nn)
            .const_f64(node_max.2, nn)
            .const_u32(node_leaf_start, nn)
            .const_u32(node_leaf_count, nn)
            .const_u32(sorted_indices, n_sz)
            .f64(&visc.0)
            .f64(&visc.1)
            .u32(&n_gas)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_kdk_hydro_step` on device buffers.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA CUDA entry point galaxy_kdk_hydro_step"
        )]
        pub fn launch_kdk_hydro_step(
            &self,
            pos: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            vel: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            acc: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            particle_to_gas: &CudaSlice<u32>,
            u_io: &mut CudaSlice<f64>,
            du_dt: &CudaSlice<f64>,
            dt: f64,
            n_gas: u32,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let ng = usize::try_from(n_gas).unwrap_or(0);
            let grid = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.kdk_hydro_step,
                &super::GALAXY_KDK_HYDRO_STEP_DESCRIPTOR,
            )
            .mut_f64(pos.0, n_sz)
            .mut_f64(pos.1, n_sz)
            .mut_f64(pos.2, n_sz)
            .mut_f64(vel.0, n_sz)
            .mut_f64(vel.1, n_sz)
            .mut_f64(vel.2, n_sz)
            .const_f64(acc.0, n_sz)
            .const_f64(acc.1, n_sz)
            .const_f64(acc.2, n_sz)
            .const_u32(particle_to_gas, n_sz)
            .mut_f64(u_io, ng)
            .const_f64(du_dt, ng)
            .f64(&dt)
            .u32(&n_gas)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_kdk_hydro_close` on device buffers.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA CUDA entry point galaxy_kdk_hydro_close"
        )]
        pub fn launch_kdk_hydro_close(
            &self,
            vel: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            acc: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            acc_h: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            particle_to_gas: &CudaSlice<u32>,
            u_io: &mut CudaSlice<f64>,
            du_dt: &CudaSlice<f64>,
            dt: f64,
            n_gas: u32,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let ng = usize::try_from(n_gas).unwrap_or(0);
            let grid = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.kdk_hydro_close,
                &super::GALAXY_KDK_HYDRO_CLOSE_DESCRIPTOR,
            )
            .mut_f64(vel.0, n_sz)
            .mut_f64(vel.1, n_sz)
            .mut_f64(vel.2, n_sz)
            .const_f64(acc.0, n_sz)
            .const_f64(acc.1, n_sz)
            .const_f64(acc.2, n_sz)
            .const_f64(acc_h.0, ng)
            .const_f64(acc_h.1, ng)
            .const_f64(acc_h.2, ng)
            .const_u32(particle_to_gas, n_sz)
            .mut_f64(u_io, ng)
            .const_f64(du_dt, ng)
            .f64(&dt)
            .u32(&n_gas)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Returns loaded function handles for the remaining SPH kernels
        /// (density/h, forces, KDK hydro step/close).
        #[must_use]
        pub fn sph_functions(
            &self,
        ) -> (&CudaFunction, &CudaFunction, &CudaFunction, &CudaFunction) {
            (
                &self.sph_density_h,
                &self.sph_forces,
                &self.kdk_hydro_step,
                &self.kdk_hydro_close,
            )
        }
    }

    /// Persistent live-GPU runner executing LBVH gravity and coupled Wendland
    /// C2 SPH hydrodynamics with device-resident tree builds and timings.
    pub struct GpuTreeSphRunner {
        /// Underlying compiled CUDA kernel handles.
        pub solver: GpuTreeSphSolver,
        /// GPU-resident Karras LBVH builder and Morton gas compactor.
        pub builder: GpuLbvhBuilder,
    }

    impl GpuTreeSphRunner {
        /// Compiles and initializes a persistent GPU LBVH+SPH runner.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if `NVRTC` compilation fails.
        pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
            Ok(Self {
                solver: GpuTreeSphSolver::new(rt, cache)?,
                builder: GpuLbvhBuilder::new(rt, cache)?,
            })
        }

        /// Advances `state` by `steps` KDK steps using GPU-resident LBVH.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA failure.
        pub fn step_lbvh_n(
            &mut self,
            rt: &CudaRuntime,
            state: &mut GalaxyState,
            params: &SimParams,
            steps: u32,
        ) -> Result<super::StepTimings, McError> {
            self.step_lbvh_n_timed(rt, state, params, steps, false)
        }

        /// Advances `state` by `steps` KDK steps with optional stream sync.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA failure.
        #[allow(
            clippy::too_many_lines,
            reason = "GPU-resident LBVH KDK loop with optional synced timings"
        )]
        pub fn step_lbvh_n_timed(
            &mut self,
            rt: &CudaRuntime,
            state: &mut GalaxyState,
            params: &SimParams,
            steps: u32,
            sync_timings: bool,
        ) -> Result<super::StepTimings, McError> {
            use std::time::Instant;
            state.validate()?;
            params.validate()?;
            let n = state.len();
            if n == 0 || steps == 0 {
                return Ok(super::StepTimings::default());
            }
            let n_u32 = u32::try_from(n)
                .map_err(|_| McError::Launch("particle count overflows u32".into()))?;
            let eps2 = params.softening * params.softening;
            let s = &self.solver.stream;
            let t_all = Instant::now();
            let mut tim = super::StepTimings::default();

            let kind_u8: Vec<u8> = state
                .kind
                .iter()
                .map(|k| match k {
                    ParticleKind::DarkMatter => 0,
                    ParticleKind::Bulge => 1,
                    ParticleKind::DiskStar => 2,
                    ParticleKind::GasNebula => 3,
                    ParticleKind::Smbh => 4,
                })
                .collect();
            let mut d_x = rt.htod(s, &state.x)?;
            let mut d_y = rt.htod(s, &state.y)?;
            let mut d_z = rt.htod(s, &state.z)?;
            let mut d_vx = rt.htod(s, &state.vx)?;
            let mut d_vy = rt.htod(s, &state.vy)?;
            let mut d_vz = rt.htod(s, &state.vz)?;
            let mut d_ax = rt.htod(s, &state.ax)?;
            let mut d_ay = rt.htod(s, &state.ay)?;
            let mut d_az = rt.htod(s, &state.az)?;
            let mut d_pot = rt.htod(s, &state.pot)?;
            let d_m = rt.htod(s, &state.mass)?;
            let d_k = rt.htod(s, &kind_u8)?;
            let d_p2g = rt.htod(s, &vec![u32::MAX; n])?;
            let d_h_dummy = rt.alloc_zeros::<f64>(s, 1)?;
            let mut d_u_dummy = rt.alloc_zeros::<f64>(s, 1)?;
            let d_du_dummy = rt.alloc_zeros::<f64>(s, 1)?;
            let d_ah_dummy = rt.alloc_zeros::<f64>(s, 1)?;

            let nn = 2 * n - 1;
            let mut d_nl = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_ns = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nm = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncy = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_minx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_miny = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_minz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxy = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_nls = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nlc = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_hg = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nmh = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_si = rt.alloc_zeros::<u32>(s, n)?;

            for _ in 0..steps {
                self.solver.launch_kdk_hydro_step(
                    (&mut d_x, &mut d_y, &mut d_z),
                    (&mut d_vx, &mut d_vy, &mut d_vz),
                    (&d_ax, &d_ay, &d_az),
                    &d_p2g,
                    &mut d_u_dummy,
                    &d_du_dummy,
                    params.dt,
                    0,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }

                let t_b = Instant::now();
                let (_span, _md) = self.builder.build_resident(
                    rt,
                    (&d_x, &d_y, &d_z),
                    &d_m,
                    &d_k,
                    &d_p2g,
                    &d_h_dummy,
                    &mut d_si,
                    &mut d_nl,
                    &mut d_ns,
                    &mut d_nls,
                    &mut d_nlc,
                    (&mut d_minx, &mut d_miny, &mut d_minz),
                    (&mut d_maxx, &mut d_maxy, &mut d_maxz),
                    (&mut d_ncx, &mut d_ncy, &mut d_ncz),
                    &mut d_nm,
                    &mut d_hg,
                    &mut d_nmh,
                    0,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.lbvh_build_ms += t_b.elapsed().as_secs_f64() * 1_000.0;

                let t_g = Instant::now();
                self.solver.launch_tree_accel(
                    &d_x,
                    &d_y,
                    &d_z,
                    &d_m,
                    &mut d_ax,
                    &mut d_ay,
                    &mut d_az,
                    &mut d_pot,
                    &d_nl,
                    &d_ns,
                    &d_nm,
                    (&d_ncx, &d_ncy, &d_ncz),
                    (&d_minx, &d_miny, &d_minz),
                    (&d_maxx, &d_maxy, &d_maxz),
                    &d_nls,
                    &d_nlc,
                    &d_si,
                    params.g_const,
                    eps2,
                    params.theta,
                    n_u32,
                )?;
                self.solver.launch_kdk_hydro_close(
                    (&mut d_vx, &mut d_vy, &mut d_vz),
                    (&d_ax, &d_ay, &d_az),
                    (&d_ah_dummy, &d_ah_dummy, &d_ah_dummy),
                    &d_p2g,
                    &mut d_u_dummy,
                    &d_du_dummy,
                    params.dt,
                    0,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.gravity_ms += t_g.elapsed().as_secs_f64() * 1_000.0;
                state.time += params.dt;
            }
            rt.dtoh_into(s, &d_x, &mut state.x)?;
            rt.dtoh_into(s, &d_y, &mut state.y)?;
            rt.dtoh_into(s, &d_z, &mut state.z)?;
            rt.dtoh_into(s, &d_vx, &mut state.vx)?;
            rt.dtoh_into(s, &d_vy, &mut state.vy)?;
            rt.dtoh_into(s, &d_vz, &mut state.vz)?;
            rt.dtoh_into(s, &d_ax, &mut state.ax)?;
            rt.dtoh_into(s, &d_ay, &mut state.ay)?;
            rt.dtoh_into(s, &d_az, &mut state.az)?;
            rt.dtoh_into(s, &d_pot, &mut state.pot)?;
            tim.total_ms = t_all.elapsed().as_secs_f64() * 1_000.0;
            Ok(tim)
        }

        /// Advances coupled self-gravitating SPH (`state`, `gas`) by `steps`
        /// KDK-hydro steps purely on GPU with Morton-ordered gas pruning.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA failure.
        pub fn step_sph_n(
            &mut self,
            rt: &CudaRuntime,
            state: &mut GalaxyState,
            gas: &mut crate::types::GasState,
            params: &SimParams,
            sph_params: &crate::types::SphParams,
            steps: u32,
        ) -> Result<super::StepTimings, McError> {
            self.step_sph_n_timed(rt, state, gas, params, sph_params, steps, false)
        }

        /// Advances coupled SPH on GPU with optional per-phase stream sync.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA failure.
        #[allow(
            clippy::too_many_lines,
            clippy::too_many_arguments,
            reason = "GPU-resident coupled LBVH+SPH KDK pipeline"
        )]
        pub fn step_sph_n_timed(
            &mut self,
            rt: &CudaRuntime,
            state: &mut GalaxyState,
            gas: &mut crate::types::GasState,
            params: &SimParams,
            sph_params: &crate::types::SphParams,
            steps: u32,
            sync_timings: bool,
        ) -> Result<super::StepTimings, McError> {
            use std::time::Instant;
            state.validate()?;
            params.validate()?;
            sph_params.validate()?;
            if gas.is_empty() {
                *gas = crate::integrator::init_gas_state(state);
            }
            if gas.is_empty() {
                return self.step_lbvh_n_timed(rt, state, params, steps, sync_timings);
            }
            gas.validate()?;
            let n = state.len();
            let ng = gas.len();
            if n == 0 || steps == 0 {
                return Ok(super::StepTimings::default());
            }
            let n_u32 = u32::try_from(n)
                .map_err(|_| McError::Launch("particle count overflows u32".into()))?;
            let ng_u32 = u32::try_from(ng)
                .map_err(|_| McError::Launch("gas count overflows u32".into()))?;
            let eps2 = params.softening * params.softening;
            let s = &self.solver.stream;
            let t_all = Instant::now();
            let mut tim = super::StepTimings::default();

            let kind_u8: Vec<u8> = state
                .kind
                .iter()
                .map(|k| match k {
                    ParticleKind::DarkMatter => 0,
                    ParticleKind::Bulge => 1,
                    ParticleKind::DiskStar => 2,
                    ParticleKind::GasNebula => 3,
                    ParticleKind::Smbh => 4,
                })
                .collect();
            let mut d_x = rt.htod(s, &state.x)?;
            let mut d_y = rt.htod(s, &state.y)?;
            let mut d_z = rt.htod(s, &state.z)?;
            let mut d_vx = rt.htod(s, &state.vx)?;
            let mut d_vy = rt.htod(s, &state.vy)?;
            let mut d_vz = rt.htod(s, &state.vz)?;
            let mut d_ax = rt.htod(s, &state.ax)?;
            let mut d_ay = rt.htod(s, &state.ay)?;
            let mut d_az = rt.htod(s, &state.az)?;
            let mut d_pot = rt.htod(s, &state.pot)?;
            let d_m = rt.htod(s, &state.mass)?;
            let d_k = rt.htod(s, &kind_u8)?;
            let d_gi = rt.htod(s, &gas.gas_indices)?;
            let d_p2g = rt.htod(s, &gas.particle_to_gas)?;

            let mut d_rho = rt.htod(s, &gas.rho)?;
            let mut d_h = rt.htod(s, &gas.h_smooth)?;
            let mut d_u = rt.htod(s, &gas.u_int)?;
            let mut d_du = rt.htod(s, &gas.du_dt)?;
            let mut d_div = rt.htod(s, &gas.div_v)?;
            let mut d_curl = rt.htod(s, &gas.curl_v)?;
            let mut d_bf = rt.htod(s, &gas.balsara_f)?;
            let mut d_p = rt.htod(s, &gas.pressure)?;
            let mut d_cs = rt.htod(s, &gas.sound_speed)?;
            let mut d_sfr = rt.htod(s, &gas.sfr)?;
            let mut d_fx = rt.alloc_zeros::<f64>(s, ng)?;
            let mut d_fy = rt.alloc_zeros::<f64>(s, ng)?;
            let mut d_fz = rt.alloc_zeros::<f64>(s, ng)?;

            let nn = 2 * n - 1;
            let mut d_nl = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_ns = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nm = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncy = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_minx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_miny = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_minz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxy = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_nls = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nlc = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_hg = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_si = rt.alloc_zeros::<u32>(s, n)?;
            let mut d_gas_order = rt.alloc_zeros::<u32>(s, n)?;
            let mut d_nmh = rt.alloc_zeros::<f64>(s, nn)?;

            for _ in 0..steps {
                self.solver.launch_kdk_hydro_step(
                    (&mut d_x, &mut d_y, &mut d_z),
                    (&mut d_vx, &mut d_vy, &mut d_vz),
                    (&d_ax, &d_ay, &d_az),
                    &d_p2g,
                    &mut d_u,
                    &d_du,
                    params.dt,
                    ng_u32,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }

                let t_b = Instant::now();
                let (raw_span, max_depth) = self.builder.build_resident(
                    rt,
                    (&d_x, &d_y, &d_z),
                    &d_m,
                    &d_k,
                    &d_p2g,
                    &d_h,
                    &mut d_si,
                    &mut d_nl,
                    &mut d_ns,
                    &mut d_nls,
                    &mut d_nlc,
                    (&mut d_minx, &mut d_miny, &mut d_minz),
                    (&mut d_maxx, &mut d_maxy, &mut d_maxz),
                    (&mut d_ncx, &mut d_ncy, &mut d_ncz),
                    &mut d_nm,
                    &mut d_hg,
                    &mut d_nmh,
                    ng_u32,
                    n_u32,
                )?;
                self.builder.build_morton_gas_order(
                    rt,
                    &d_si,
                    &d_p2g,
                    &mut d_gas_order,
                    ng_u32,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.lbvh_build_ms += t_b.elapsed().as_secs_f64() * 1_000.0;

                let span = raw_span.max(sph_params.h_min);
                let h_def =
                    (span / f64::from(ng_u32.max(1)).cbrt() * 1.5).max(sph_params.h_min);
                let h_max = (h_def * 64.0).max(100.0);

                let t_g = Instant::now();
                self.solver.launch_tree_accel(
                    &d_x,
                    &d_y,
                    &d_z,
                    &d_m,
                    &mut d_ax,
                    &mut d_ay,
                    &mut d_az,
                    &mut d_pot,
                    &d_nl,
                    &d_ns,
                    &d_nm,
                    (&d_ncx, &d_ncy, &d_ncz),
                    (&d_minx, &d_miny, &d_minz),
                    (&d_maxx, &d_maxy, &d_maxz),
                    &d_nls,
                    &d_nlc,
                    &d_si,
                    params.g_const,
                    eps2,
                    params.theta,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.gravity_ms += t_g.elapsed().as_secs_f64() * 1_000.0;

                let t_d = Instant::now();
                self.solver.launch_sph_density_h(
                    &d_gi,
                    &d_gas_order,
                    (&d_x, &d_y, &d_z),
                    (&d_vx, &d_vy, &d_vz),
                    &d_m,
                    &d_k,
                    &mut d_rho,
                    &mut d_h,
                    &d_u,
                    &mut d_div,
                    &mut d_curl,
                    &mut d_bf,
                    &mut d_p,
                    &mut d_cs,
                    &d_nl,
                    &d_ns,
                    &d_hg,
                    (&d_minx, &d_miny, &d_minz),
                    (&d_maxx, &d_maxy, &d_maxz),
                    &d_nls,
                    &d_nlc,
                    &d_si,
                    (
                        sph_params.gamma,
                        sph_params.n_ngb_target,
                        sph_params.h_min,
                        h_def,
                        h_max,
                    ),
                    ng_u32,
                    n_u32,
                )?;
                self.builder.update_max_h_resident(
                    &d_si, &d_p2g, &d_h, &d_nl, &mut d_nmh, max_depth, ng_u32, n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.sph_density_ms += t_d.elapsed().as_secs_f64() * 1_000.0;

                let t_f = Instant::now();
                self.solver.launch_sph_forces(
                    &d_gi,
                    &d_gas_order,
                    &d_p2g,
                    (&d_x, &d_y, &d_z),
                    (&d_vx, &d_vy, &d_vz),
                    &d_m,
                    &d_rho,
                    &d_h,
                    &d_p,
                    &d_cs,
                    &d_bf,
                    &mut d_fx,
                    &mut d_fy,
                    &mut d_fz,
                    &mut d_du,
                    &d_nl,
                    &d_ns,
                    &d_hg,
                    &d_nmh,
                    (&d_minx, &d_miny, &d_minz),
                    (&d_maxx, &d_maxy, &d_maxz),
                    &d_nls,
                    &d_nlc,
                    &d_si,
                    (sph_params.alpha_visc, sph_params.beta_visc),
                    ng_u32,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.sph_forces_ms += t_f.elapsed().as_secs_f64() * 1_000.0;

                let t_c = Instant::now();
                self.solver.launch_kdk_hydro_close(
                    (&mut d_vx, &mut d_vy, &mut d_vz),
                    (&d_ax, &d_ay, &d_az),
                    (&d_fx, &d_fy, &d_fz),
                    &d_p2g,
                    &mut d_u,
                    &d_du,
                    params.dt,
                    ng_u32,
                    n_u32,
                )?;
                self.solver.launch_sph_cool_sfr(
                    &d_rho,
                    &mut d_u,
                    &d_div,
                    &mut d_sfr,
                    sph_params.t_min,
                    sph_params.t_warm,
                    sph_params.t_cool,
                    sph_params.rho_crit_sfr,
                    sph_params.t_crit_sfr,
                    sph_params.eps_sf,
                    params.dt,
                    ng_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.sph_cool_ms += t_c.elapsed().as_secs_f64() * 1_000.0;
                state.time += params.dt;
            }

            rt.dtoh_into(s, &d_x, &mut state.x)?;
            rt.dtoh_into(s, &d_y, &mut state.y)?;
            rt.dtoh_into(s, &d_z, &mut state.z)?;
            rt.dtoh_into(s, &d_vx, &mut state.vx)?;
            rt.dtoh_into(s, &d_vy, &mut state.vy)?;
            rt.dtoh_into(s, &d_vz, &mut state.vz)?;
            rt.dtoh_into(s, &d_ax, &mut state.ax)?;
            rt.dtoh_into(s, &d_ay, &mut state.ay)?;
            rt.dtoh_into(s, &d_az, &mut state.az)?;
            rt.dtoh_into(s, &d_pot, &mut state.pot)?;
            rt.dtoh_into(s, &d_rho, &mut gas.rho)?;
            rt.dtoh_into(s, &d_h, &mut gas.h_smooth)?;
            rt.dtoh_into(s, &d_u, &mut gas.u_int)?;
            rt.dtoh_into(s, &d_du, &mut gas.du_dt)?;
            rt.dtoh_into(s, &d_div, &mut gas.div_v)?;
            rt.dtoh_into(s, &d_curl, &mut gas.curl_v)?;
            rt.dtoh_into(s, &d_bf, &mut gas.balsara_f)?;
            rt.dtoh_into(s, &d_p, &mut gas.pressure)?;
            rt.dtoh_into(s, &d_cs, &mut gas.sound_speed)?;
            rt.dtoh_into(s, &d_sfr, &mut gas.sfr)?;
            tim.total_ms = t_all.elapsed().as_secs_f64() * 1_000.0;
            Ok(tim)
        }

        /// Advances `state` by `steps` KDK steps using compact `f32`-storage
        /// quadrupole LBVH with strict `f64` accumulation (`< 460 MiB @ 2M`).
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA failure.
        #[allow(
            clippy::too_many_lines,
            reason = "GPU-resident compact f32 quadrupole LBVH KDK loop"
        )]
        pub fn step_lbvh_quad_f32_n_timed(
            &mut self,
            rt: &CudaRuntime,
            state: &mut GalaxyState,
            params: &SimParams,
            steps: u32,
            sync_timings: bool,
        ) -> Result<super::StepTimings, McError> {
            use std::time::Instant;
            state.validate()?;
            params.validate()?;
            let n = state.len();
            if n == 0 || steps == 0 {
                return Ok(super::StepTimings::default());
            }
            let n_u32 = u32::try_from(n)
                .map_err(|_| McError::Launch("particle count overflows u32".into()))?;
            let eps2 = params.softening * params.softening;
            let s = &self.solver.stream;
            let t_all = Instant::now();
            let mut tim = super::StepTimings::default();

            let compact = crate::lbvh::CompactParticlesF32::from_state(state);
            let kind_u8: Vec<u8> = state
                .kind
                .iter()
                .map(|k| match k {
                    ParticleKind::DarkMatter => 0,
                    ParticleKind::Bulge => 1,
                    ParticleKind::DiskStar => 2,
                    ParticleKind::GasNebula => 3,
                    ParticleKind::Smbh => 4,
                })
                .collect();
            let mut d_x = rt.htod(s, &state.x)?;
            let mut d_y = rt.htod(s, &state.y)?;
            let mut d_z = rt.htod(s, &state.z)?;
            let mut d_vx = rt.htod(s, &state.vx)?;
            let mut d_vy = rt.htod(s, &state.vy)?;
            let mut d_vz = rt.htod(s, &state.vz)?;
            let mut d_ax = rt.htod(s, &state.ax)?;
            let mut d_ay = rt.htod(s, &state.ay)?;
            let mut d_az = rt.htod(s, &state.az)?;
            let mut d_pot = rt.htod(s, &state.pot)?;
            let d_m = rt.htod(s, &state.mass)?;
            let d_k = rt.htod(s, &kind_u8)?;
            let d_p2g = rt.htod(s, &vec![u32::MAX; n])?;
            let d_h_dummy = rt.alloc_zeros::<f64>(s, 1)?;
            let mut d_u_dummy = rt.alloc_zeros::<f64>(s, 1)?;
            let d_du_dummy = rt.alloc_zeros::<f64>(s, 1)?;
            let d_ah_dummy = rt.alloc_zeros::<f64>(s, 1)?;

            let mut d_xf = rt.htod(s, &compact.x)?;
            let mut d_yf = rt.htod(s, &compact.y)?;
            let mut d_zf = rt.htod(s, &compact.z)?;
            let d_mf = rt.htod(s, &compact.mass)?;

            let nn = 2 * n - 1;
            let mut d_nl = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_ns = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nm = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncy = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_ncz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_minx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_miny = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_minz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxx = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxy = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_maxz = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_nls = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nlc = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_hg = rt.alloc_zeros::<u32>(s, nn)?;
            let mut d_nmh = rt.alloc_zeros::<f64>(s, nn)?;
            let mut d_si = rt.alloc_zeros::<u32>(s, n)?;

            let mut q_minx = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_miny = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_minz = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_maxx = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_maxy = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_maxz = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_cx = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_cy = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_cz = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_m = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_xx = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_yy = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_xy = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_xz = rt.alloc_zeros::<u32>(s, nn)?;
            let mut q_yz = rt.alloc_zeros::<u32>(s, nn)?;

            for step_idx in 0..steps {
                self.solver.launch_kdk_hydro_step(
                    (&mut d_x, &mut d_y, &mut d_z),
                    (&mut d_vx, &mut d_vy, &mut d_vz),
                    (&d_ax, &d_ay, &d_az),
                    &d_p2g,
                    &mut d_u_dummy,
                    &d_du_dummy,
                    params.dt,
                    0,
                    n_u32,
                )?;
                if step_idx > 0 {
                    rt.dtoh_into(s, &d_x, &mut state.x)?;
                    rt.dtoh_into(s, &d_y, &mut state.y)?;
                    rt.dtoh_into(s, &d_z, &mut state.z)?;
                    let c = crate::lbvh::CompactParticlesF32::from_state(state);
                    rt.htod_into(s, &c.x, &mut d_xf)?;
                    rt.htod_into(s, &c.y, &mut d_yf)?;
                    rt.htod_into(s, &c.z, &mut d_zf)?;
                }
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }

                let t_b = Instant::now();
                let (_span, max_depth) = self.builder.build_resident(
                    rt,
                    (&d_x, &d_y, &d_z),
                    &d_m,
                    &d_k,
                    &d_p2g,
                    &d_h_dummy,
                    &mut d_si,
                    &mut d_nl,
                    &mut d_ns,
                    &mut d_nls,
                    &mut d_nlc,
                    (&mut d_minx, &mut d_miny, &mut d_minz),
                    (&mut d_maxx, &mut d_maxy, &mut d_maxz),
                    (&mut d_ncx, &mut d_ncy, &mut d_ncz),
                    &mut d_nm,
                    &mut d_hg,
                    &mut d_nmh,
                    0,
                    n_u32,
                )?;
                self.builder.build_quad_f32_from_tree(
                    (&d_xf, &d_yf, &d_zf),
                    &d_mf,
                    &d_si,
                    &d_nl,
                    (&mut q_minx, &mut q_miny, &mut q_minz),
                    (&mut q_maxx, &mut q_maxy, &mut q_maxz),
                    (&mut q_cx, &mut q_cy, &mut q_cz),
                    &mut q_m,
                    (&mut q_xx, &mut q_yy, &mut q_xy, &mut q_xz, &mut q_yz),
                    max_depth,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.lbvh_build_ms += t_b.elapsed().as_secs_f64() * 1_000.0;

                let t_g = Instant::now();
                self.solver.launch_tree_accel_quad_f32(
                    (&d_xf, &d_yf, &d_zf),
                    &d_mf,
                    &mut d_ax,
                    &mut d_ay,
                    &mut d_az,
                    &mut d_pot,
                    (&d_nl, &d_ns, &d_nls, &d_nlc, &d_si),
                    (&q_minx, &q_miny, &q_minz),
                    (&q_maxx, &q_maxy, &q_maxz),
                    (&q_cx, &q_cy, &q_cz),
                    &q_m,
                    (&q_xx, &q_yy, &q_xy, &q_xz, &q_yz),
                    params.g_const,
                    eps2,
                    params.theta,
                    n_u32,
                )?;
                self.solver.launch_kdk_hydro_close(
                    (&mut d_vx, &mut d_vy, &mut d_vz),
                    (&d_ax, &d_ay, &d_az),
                    (&d_ah_dummy, &d_ah_dummy, &d_ah_dummy),
                    &d_p2g,
                    &mut d_u_dummy,
                    &d_du_dummy,
                    params.dt,
                    0,
                    n_u32,
                )?;
                if sync_timings {
                    CudaRuntime::sync(s)?;
                }
                tim.gravity_ms += t_g.elapsed().as_secs_f64() * 1_000.0;
                state.time += params.dt;
            }
            rt.dtoh_into(s, &d_x, &mut state.x)?;
            rt.dtoh_into(s, &d_y, &mut state.y)?;
            rt.dtoh_into(s, &d_z, &mut state.z)?;
            rt.dtoh_into(s, &d_vx, &mut state.vx)?;
            rt.dtoh_into(s, &d_vy, &mut state.vy)?;
            rt.dtoh_into(s, &d_vz, &mut state.vz)?;
            rt.dtoh_into(s, &d_ax, &mut state.ax)?;
            rt.dtoh_into(s, &d_ay, &mut state.ay)?;
            rt.dtoh_into(s, &d_az, &mut state.az)?;
            rt.dtoh_into(s, &d_pot, &mut state.pot)?;
            tim.total_ms = t_all.elapsed().as_secs_f64() * 1_000.0;
            Ok(tim)
        }
    }

    /// Persistent live-GPU wrapper for `galaxy_volrt.cu` enforcing
    /// descriptor validation via [`GpuLaunch`].
    pub struct GpuVolrtRenderer {
        stream: Arc<CudaStream>,
        deposit: CudaFunction,
        majorant: CudaFunction,
        track: CudaFunction,
        render_nested: CudaFunction,
        occ_mask: CudaFunction,
        composite_sky: CudaFunction,
        star_attenuate: CudaFunction,
        agn_pass: CudaFunction,
    }

    impl GpuVolrtRenderer {
        /// Compiles and loads all 8 nested `VolRT` CUDA entry points on `rt`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if `NVRTC` compilation or lookup fails.
        pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
            let vol_mod = rt.compile_and_load_module(
                cache,
                "galaxy_volrt",
                super::GALAXY_VOLRT_SRC,
                &[],
            )?;
            Ok(Self {
                stream: rt.default_stream(),
                deposit: CudaRuntime::load_function(&vol_mod, "galaxy_volrt_deposit")?,
                majorant: CudaRuntime::load_function(&vol_mod, "galaxy_volrt_majorant")?,
                track: CudaRuntime::load_function(&vol_mod, "galaxy_volrt_track")?,
                render_nested: CudaRuntime::load_function(
                    &vol_mod,
                    "galaxy_volrt_render_nested",
                )?,
                occ_mask: CudaRuntime::load_function(&vol_mod, "galaxy_volrt_occ_mask")?,
                composite_sky: CudaRuntime::load_function(
                    &vol_mod,
                    "galaxy_volrt_composite_sky_f32",
                )?,
                star_attenuate: CudaRuntime::load_function(
                    &vol_mod,
                    "galaxy_volrt_star_attenuate",
                )?,
                agn_pass: CudaRuntime::load_function(&vol_mod, "galaxy_volrt_agn_pass")?,
            })
        }

        /// Validates and launches `galaxy_volrt_deposit` (deterministic gather).
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA CUDA entry point galaxy_volrt_deposit"
        )]
        pub fn launch_deposit(
            &self,
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            mass: &CudaSlice<f64>,
            lum: &CudaSlice<f64>,
            temp_k: &CudaSlice<f64>,
            kind: &CudaSlice<u8>,
            particle_to_gas: &CudaSlice<u32>,
            gas_rho: &CudaSlice<f64>,
            gas_h: &CudaSlice<f64>,
            gas_dust: &CudaSlice<f64>,
            gas_sfr: &CudaSlice<f64>,
            kappa_out: &mut CudaSlice<u32>,
            j_out: (
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
            ),
            node_left: &CudaSlice<u32>,
            node_skip: &CudaSlice<u32>,
            node_max_h: &CudaSlice<f64>,
            node_min: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_max: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            node_leaf_start: &CudaSlice<u32>,
            node_leaf_count: &CudaSlice<u32>,
            sorted_indices: &CudaSlice<u32>,
            center: [f64; 3],
            half: [f64; 3],
            dims: (u32, u32, u32),
            n_gas: u32,
            n_part: u32,
            n_vox: u32,
        ) -> Result<(), McError> {
            let np = usize::try_from(n_part).unwrap_or(0);
            let ng = usize::try_from(n_gas).unwrap_or(0);
            let nv = usize::try_from(n_vox).unwrap_or(0);
            let nn = node_left.len();
            let grid = n_vox.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.deposit,
                &super::GALAXY_VOLRT_DEPOSIT_DESCRIPTOR,
            )
            .const_f64(pos.0, np)
            .const_f64(pos.1, np)
            .const_f64(pos.2, np)
            .const_f64(mass, np)
            .const_f64(lum, np)
            .const_f64(temp_k, np)
            .const_u8(kind, np)
            .const_u32(particle_to_gas, np)
            .const_f64(gas_rho, ng)
            .const_f64(gas_h, ng)
            .const_f64(gas_dust, ng)
            .const_f64(gas_sfr, ng)
            .mut_u32(kappa_out, nv)
            .mut_u32(j_out.0, nv)
            .mut_u32(j_out.1, nv)
            .mut_u32(j_out.2, nv)
            .const_u32(node_left, nn)
            .const_u32(node_skip, nn)
            .const_f64(node_max_h, nn)
            .const_f64(node_min.0, nn)
            .const_f64(node_min.1, nn)
            .const_f64(node_min.2, nn)
            .const_f64(node_max.0, nn)
            .const_f64(node_max.1, nn)
            .const_f64(node_max.2, nn)
            .const_u32(node_leaf_start, nn)
            .const_u32(node_leaf_count, nn)
            .const_u32(sorted_indices, np)
            .f64(&center[0])
            .f64(&center[1])
            .f64(&center[2])
            .f64(&half[0])
            .f64(&half[1])
            .f64(&half[2])
            .u32(&dims.0)
            .u32(&dims.1)
            .u32(&dims.2)
            .u32(&n_gas)
            .u32(&n_part)
            .u32(&n_vox)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_volrt_majorant` (`8x8x8` macrocells).
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat CUDA entry point galaxy_volrt_majorant"
        )]
        pub fn launch_majorant(
            &self,
            kappa_in: &CudaSlice<u32>,
            block_sigma_out: &mut CudaSlice<f64>,
            grid_dims: (u32, u32, u32),
            block_xy: (u32, u32),
            n_blocks: u32,
        ) -> Result<(), McError> {
            let nv = kappa_in.len();
            let nb = usize::try_from(n_blocks).unwrap_or(0);
            let grid = n_blocks.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.majorant,
                &super::GALAXY_VOLRT_MAJORANT_DESCRIPTOR,
            )
            .const_u32(kappa_in, nv)
            .mut_f64(block_sigma_out, nb)
            .u32(&grid_dims.0)
            .u32(&grid_dims.1)
            .u32(&grid_dims.2)
            .u32(&block_xy.0)
            .u32(&block_xy.1)
            .u32(&n_blocks)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_volrt_track` (Woodcock delta-tracking).
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA CUDA entry point galaxy_volrt_track"
        )]
        pub fn launch_track(
            &self,
            orig: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            dir: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            rad: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            tr: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            rng_states: &mut CudaSlice<u64>,
            kappa: &CudaSlice<u32>,
            j_rgb: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            block_sigma: &CudaSlice<f64>,
            center: [f64; 3],
            half: [f64; 3],
            dims: (u32, u32, u32),
            bdims: (u32, u32, u32),
            max_dist: f64,
            scatter: u32,
            n_rays: u32,
        ) -> Result<(), McError> {
            let nr = usize::try_from(n_rays).unwrap_or(0);
            let nv = kappa.len();
            let nb = block_sigma.len();
            let grid = n_rays.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.track,
                &super::GALAXY_VOLRT_TRACK_DESCRIPTOR,
            )
            .const_f64(orig.0, nr)
            .const_f64(orig.1, nr)
            .const_f64(orig.2, nr)
            .const_f64(dir.0, nr)
            .const_f64(dir.1, nr)
            .const_f64(dir.2, nr)
            .mut_f64(rad.0, nr)
            .mut_f64(rad.1, nr)
            .mut_f64(rad.2, nr)
            .mut_f64(tr.0, nr)
            .mut_f64(tr.1, nr)
            .mut_f64(tr.2, nr)
            .mut_u64(rng_states, nr)
            .const_u32(kappa, nv)
            .const_u32(j_rgb.0, nv)
            .const_u32(j_rgb.1, nv)
            .const_u32(j_rgb.2, nv)
            .const_f64(block_sigma, nb)
            .f64(&center[0])
            .f64(&center[1])
            .f64(&center[2])
            .f64(&half[0])
            .f64(&half[1])
            .f64(&half[2])
            .u32(&dims.0)
            .u32(&dims.1)
            .u32(&dims.2)
            .u32(&bdims.0)
            .u32(&bdims.1)
            .u32(&bdims.2)
            .f64(&max_dist)
            .u32(&scatter)
            .u32(&n_rays)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Validates and launches `galaxy_volrt_render_nested` across one strip.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA CUDA entry point galaxy_volrt_render_nested"
        )]
        pub fn launch_render_nested(
            &self,
            in_kappa: &CudaSlice<u32>,
            in_j: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            in_occ: &CudaSlice<u32>,
            out_kappa: &CudaSlice<u32>,
            out_j: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            out_occ: &CudaSlice<u32>,
            cam_f64: &CudaSlice<f64>,
            grid_f64: &CudaSlice<f64>,
            grid_u32: &CudaSlice<u32>,
            out_rad: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            out_tau: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            dims: (u32, u32, u32, u32),
            seed: u64,
        ) -> Result<(), McError> {
            let n_in = in_kappa.len();
            let n_out = out_kappa.len();
            let n_io = in_occ.len();
            let n_oo = out_occ.len();
            let n_px_u32 = dims.0.saturating_mul(dims.3);
            let n_px = usize::try_from(n_px_u32).unwrap_or(0);
            let grid = n_px_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.render_nested,
                &super::GALAXY_VOLRT_RENDER_NESTED_DESCRIPTOR,
            )
            .const_u32(in_kappa, n_in)
            .const_u32(in_j.0, n_in)
            .const_u32(in_j.1, n_in)
            .const_u32(in_j.2, n_in)
            .const_u32(in_occ, n_io)
            .const_u32(out_kappa, n_out)
            .const_u32(out_j.0, n_out)
            .const_u32(out_j.1, n_out)
            .const_u32(out_j.2, n_out)
            .const_u32(out_occ, n_oo)
            .const_f64(cam_f64, 16)
            .const_f64(grid_f64, 15)
            .const_u32(grid_u32, 6)
            .mut_f64(out_rad.0, n_px)
            .mut_f64(out_rad.1, n_px)
            .mut_f64(out_rad.2, n_px)
            .mut_f64(out_tau.0, n_px)
            .mut_f64(out_tau.1, n_px)
            .mut_f64(out_tau.2, n_px)
            .u32(&dims.0)
            .u32(&dims.1)
            .u32(&dims.2)
            .u32(&dims.3)
            .u64(&seed)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Launches `galaxy_volrt_occ_mask` (1-voxel padded `8x8x8` mask).
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat CUDA entry point galaxy_volrt_occ_mask"
        )]
        pub fn launch_occ_mask(
            &self,
            kappa: &CudaSlice<u32>,
            j_rgb: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            occ_out: &mut CudaSlice<u32>,
            grid_dims: (u32, u32, u32),
            block_xy: (u32, u32),
            n_blocks: u32,
        ) -> Result<(), McError> {
            let nv = kappa.len();
            let nb = usize::try_from(n_blocks).unwrap_or(0);
            let grid = n_blocks.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.occ_mask,
                &super::GALAXY_VOLRT_OCC_MASK_DESCRIPTOR,
            )
            .const_u32(kappa, nv)
            .const_u32(j_rgb.0, nv)
            .const_u32(j_rgb.1, nv)
            .const_u32(j_rgb.2, nv)
            .mut_u32(occ_out, nb)
            .u32(&grid_dims.0)
            .u32(&grid_dims.1)
            .u32(&grid_dims.2)
            .u32(&block_xy.0)
            .u32(&block_xy.1)
            .u32(&n_blocks)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Launches `galaxy_volrt_composite_sky_f32` to produce packed RGB.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat CUDA entry point galaxy_volrt_composite_sky_f32"
        )]
        pub fn launch_composite_sky_f32(
            &self,
            in_rad: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            in_tau: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            cam_f64: &CudaSlice<f64>,
            out_rgb_u32: &mut CudaSlice<u32>,
            dims: (u32, u32, u32, u32),
            show_bg: u32,
            spike_scale: f64,
            seed: u64,
        ) -> Result<(), McError> {
            let n_px_u32 = dims.0.saturating_mul(dims.3);
            let n_px = usize::try_from(n_px_u32).unwrap_or(0);
            let grid = n_px_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.composite_sky,
                &super::GALAXY_VOLRT_COMPOSITE_SKY_DESCRIPTOR,
            )
            .const_f64(in_rad.0, n_px)
            .const_f64(in_rad.1, n_px)
            .const_f64(in_rad.2, n_px)
            .const_f64(in_tau.0, n_px)
            .const_f64(in_tau.1, n_px)
            .const_f64(in_tau.2, n_px)
            .const_f64(cam_f64, 16)
            .mut_u32(out_rgb_u32, n_px.saturating_mul(3))
            .u32(&dims.0)
            .u32(&dims.1)
            .u32(&dims.2)
            .u32(&dims.3)
            .u32(&show_bg)
            .f64(&spike_scale)
            .u64(&seed)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Launches `galaxy_volrt_star_attenuate` (20-step dust optical depth).
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat CUDA entry point galaxy_volrt_star_attenuate"
        )]
        pub fn launch_star_attenuate(
            &self,
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            kind: &CudaSlice<u8>,
            in_kappa: &CudaSlice<u32>,
            out_kappa: &CudaSlice<u32>,
            grid_f64: &CudaSlice<f64>,
            grid_u32: &CudaSlice<u32>,
            eye: [f64; 3],
            tau_out: &mut CudaSlice<f64>,
            n_part: u32,
        ) -> Result<(), McError> {
            let np = usize::try_from(n_part).unwrap_or(0);
            let grid = n_part.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.star_attenuate,
                &super::GALAXY_VOLRT_STAR_ATTENUATE_DESCRIPTOR,
            )
            .const_f64(pos.0, np)
            .const_f64(pos.1, np)
            .const_f64(pos.2, np)
            .const_u8(kind, np)
            .const_u32(in_kappa, in_kappa.len())
            .const_u32(out_kappa, out_kappa.len())
            .const_f64(grid_f64, 15)
            .const_u32(grid_u32, 6)
            .f64(&eye[0])
            .f64(&eye[1])
            .f64(&eye[2])
            .mut_f64(tau_out, np)
            .u32(&n_part)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Launches `galaxy_volrt_agn_pass` to add AGN/superwind/jet and
        /// cluster strong-lensing Einstein arcs in-place per disjoint pixel.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat CUDA entry point galaxy_volrt_agn_pass"
        )]
        pub fn launch_agn_pass(
            &self,
            cam_f64: &CudaSlice<f64>,
            agn_f64: &CudaSlice<f64>,
            lens_f64: &CudaSlice<f64>,
            in_tau: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            out_rad: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            dims: (u32, u32, u32, u32),
        ) -> Result<(), McError> {
            let n_px_u32 = dims.0.saturating_mul(dims.3);
            let n_px = usize::try_from(n_px_u32).unwrap_or(0);
            let grid = n_px_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.agn_pass,
                &super::GALAXY_VOLRT_AGN_PASS_DESCRIPTOR,
            )
            .const_f64(cam_f64, 16)
            .const_f64(agn_f64, 24)
            .const_f64(lens_f64, 8)
            .const_f64(in_tau.0, n_px)
            .const_f64(in_tau.1, n_px)
            .const_f64(in_tau.2, n_px)
            .mut_f64(out_rad.0, n_px)
            .mut_f64(out_rad.1, n_px)
            .mut_f64(out_rad.2, n_px)
            .u32(&dims.0)
            .u32(&dims.1)
            .u32(&dims.2)
            .u32(&dims.3)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Returns loaded deposit and Woodcock tracking kernel handles.
        #[must_use]
        pub fn volrt_functions(&self) -> (&CudaFunction, &CudaFunction) {
            (&self.deposit, &self.track)
        }
    }

    struct VolrtTileScratch {
        cap_px: usize,
        d_cam: CudaSlice<f64>,
        d_agn: CudaSlice<f64>,
        d_lens: CudaSlice<f64>,
        d_rr: CudaSlice<f64>,
        d_rg: CudaSlice<f64>,
        d_rb: CudaSlice<f64>,
        d_tr: CudaSlice<f64>,
        d_tg: CudaSlice<f64>,
        d_tb: CudaSlice<f64>,
        d_rgb_u32: CudaSlice<u32>,
        h_rgb_u32: Vec<u32>,
        d_star_tau: CudaSlice<f64>,
        h_star_tau: Vec<f64>,
        cached_eye: Option<[f64; 3]>,
        cached_style_bits: [u64; 6],
    }

    /// Resident 2-level nested 3D `VolRT` scene deposited once on GPU and
    /// reused across arbitrary tiled renders (including 18K IMAX strips).
    pub struct GpuVolrtScene {
        in_kappa: CudaSlice<u32>,
        in_jr: CudaSlice<u32>,
        in_jg: CudaSlice<u32>,
        in_jb: CudaSlice<u32>,
        in_occ: CudaSlice<u32>,
        out_kappa: CudaSlice<u32>,
        out_jr: CudaSlice<u32>,
        out_jg: CudaSlice<u32>,
        out_jb: CudaSlice<u32>,
        out_occ: CudaSlice<u32>,
        grid_f64: CudaSlice<f64>,
        grid_f64_base: [f64; 9],
        grid_u32: CudaSlice<u32>,
        d_px: CudaSlice<f64>,
        d_py: CudaSlice<f64>,
        d_pz: CudaSlice<f64>,
        d_kind: CudaSlice<u8>,
        n_part: u32,
        scratch: Option<VolrtTileScratch>,
        /// Total voxel count across `inner` + `outer` grids.
        pub total_voxels: usize,
    }

    impl GpuVolrtScene {
        /// Uploads particle/gas/LBVH arrays once, deposits `inner` + `outer`
        /// grids on GPU, and computes `8x8x8` block majorants.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on invalid inputs or CUDA failure.
        #[allow(
            clippy::too_many_lines,
            reason = "uploads scene once and deposits inner+outer nested grids"
        )]
        pub fn upload_and_deposit(
            rt: &CudaRuntime,
            renderer: &GpuVolrtRenderer,
            state: &GalaxyState,
            gas: &crate::types::GasState,
            tree: &crate::lbvh::FlatLbvH,
            preset: crate::volrt::VolRtGridPreset,
        ) -> Result<(Self, super::VolrtDepositTimings), McError> {
            use crate::volrt::{
                INNER_GRID_DIMS, INNER_GRID_HALF, MAJORANT_BLOCK, MEDIUM_INNER_DIMS,
                MEDIUM_OUTER_DIMS, OUTER_GRID_DIMS, OUTER_GRID_HALF, compute_com,
            };
            use std::time::Instant;

            let t_all = Instant::now();
            let s = &renderer.stream;
            let com = compute_com(state);
            let (in_dims, out_dims) = match preset {
                crate::volrt::VolRtGridPreset::Standard => {
                    (INNER_GRID_DIMS, OUTER_GRID_DIMS)
                }
                crate::volrt::VolRtGridPreset::High => ([320, 320, 128], [256, 256, 256]),
                crate::volrt::VolRtGridPreset::Medium => {
                    (MEDIUM_INNER_DIMS, MEDIUM_OUTER_DIMS)
                }
                crate::volrt::VolRtGridPreset::Tiny => ([16, 16, 16], [16, 16, 16]),
            };
            let in_nv = in_dims[0] * in_dims[1] * in_dims[2];
            let out_nv = out_dims[0] * out_dims[1] * out_dims[2];
            let n = state.len();
            let ng = gas.len().max(1);
            let kind_u8: Vec<u8> = state
                .kind
                .iter()
                .map(|k| match k {
                    ParticleKind::DarkMatter => 0,
                    ParticleKind::Bulge => 1,
                    ParticleKind::DiskStar => 2,
                    ParticleKind::GasNebula => 3,
                    ParticleKind::Smbh => 4,
                })
                .collect();

            let d_x = rt.htod(s, &state.x)?;
            let d_y = rt.htod(s, &state.y)?;
            let d_z = rt.htod(s, &state.z)?;
            let d_m = rt.htod(s, &state.mass)?;
            let d_l = rt.htod(s, &state.lum)?;
            let d_t = rt.htod(s, &state.temp_k)?;
            let d_k = rt.htod(s, &kind_u8)?;
            let d_p2g = rt.htod(s, &gas.particle_to_gas)?;
            let d_gr = if gas.is_empty() {
                rt.alloc_zeros::<f64>(s, 1)?
            } else {
                rt.htod(s, &gas.rho)?
            };
            let d_gh = if gas.is_empty() {
                rt.alloc_zeros::<f64>(s, 1)?
            } else {
                rt.htod(s, &gas.h_smooth)?
            };
            let d_gd = if gas.is_empty() {
                rt.alloc_zeros::<f64>(s, 1)?
            } else {
                rt.htod(s, &gas.dust_frac)?
            };
            let d_gs = if gas.is_empty() {
                rt.alloc_zeros::<f64>(s, 1)?
            } else {
                rt.htod(s, &gas.sfr)?
            };
            let d_nl = rt.htod(s, &tree.left)?;
            let d_ns = rt.htod(s, &tree.skip_index)?;
            let d_nmh = rt.htod(s, &tree.max_h_smooth)?;
            let d_minx = rt.htod(s, &tree.aabb_min_x)?;
            let d_miny = rt.htod(s, &tree.aabb_min_y)?;
            let d_minz = rt.htod(s, &tree.aabb_min_z)?;
            let d_maxx = rt.htod(s, &tree.aabb_max_x)?;
            let d_maxy = rt.htod(s, &tree.aabb_max_y)?;
            let d_maxz = rt.htod(s, &tree.aabb_max_z)?;
            let d_nls = rt.htod(s, &tree.leaf_start)?;
            let d_nlc = rt.htod(s, &tree.leaf_count)?;
            let d_si = rt.htod(s, &tree.sorted_indices)?;

            let mut in_kappa = rt.alloc_zeros::<u32>(s, in_nv)?;
            let mut in_jr = rt.alloc_zeros::<u32>(s, in_nv)?;
            let mut in_jg = rt.alloc_zeros::<u32>(s, in_nv)?;
            let mut in_jb = rt.alloc_zeros::<u32>(s, in_nv)?;
            let mut out_kappa = rt.alloc_zeros::<u32>(s, out_nv)?;
            let mut out_jr = rt.alloc_zeros::<u32>(s, out_nv)?;
            let mut out_jg = rt.alloc_zeros::<u32>(s, out_nv)?;
            let mut out_jb = rt.alloc_zeros::<u32>(s, out_nv)?;

            let ng_u32 = u32::try_from(ng).unwrap_or(1);
            let np_u32 = u32::try_from(n).unwrap_or(0);
            let in_u32 = (
                u32::try_from(in_dims[0]).unwrap_or(1),
                u32::try_from(in_dims[1]).unwrap_or(1),
                u32::try_from(in_dims[2]).unwrap_or(1),
            );
            let out_u32 = (
                u32::try_from(out_dims[0]).unwrap_or(1),
                u32::try_from(out_dims[1]).unwrap_or(1),
                u32::try_from(out_dims[2]).unwrap_or(1),
            );

            let t_dep = Instant::now();
            renderer.launch_deposit(
                (&d_x, &d_y, &d_z),
                &d_m,
                &d_l,
                &d_t,
                &d_k,
                &d_p2g,
                &d_gr,
                &d_gh,
                &d_gd,
                &d_gs,
                &mut in_kappa,
                (&mut in_jr, &mut in_jg, &mut in_jb),
                &d_nl,
                &d_ns,
                &d_nmh,
                (&d_minx, &d_miny, &d_minz),
                (&d_maxx, &d_maxy, &d_maxz),
                &d_nls,
                &d_nlc,
                &d_si,
                com,
                INNER_GRID_HALF,
                in_u32,
                ng_u32,
                np_u32,
                u32::try_from(in_nv).unwrap_or(0),
            )?;
            renderer.launch_deposit(
                (&d_x, &d_y, &d_z),
                &d_m,
                &d_l,
                &d_t,
                &d_k,
                &d_p2g,
                &d_gr,
                &d_gh,
                &d_gd,
                &d_gs,
                &mut out_kappa,
                (&mut out_jr, &mut out_jg, &mut out_jb),
                &d_nl,
                &d_ns,
                &d_nmh,
                (&d_minx, &d_miny, &d_minz),
                (&d_maxx, &d_maxy, &d_maxz),
                &d_nls,
                &d_nlc,
                &d_si,
                com,
                [OUTER_GRID_HALF; 3],
                out_u32,
                ng_u32,
                np_u32,
                u32::try_from(out_nv).unwrap_or(0),
            )?;
            CudaRuntime::sync(s)?;
            let deposit_ms = t_dep.elapsed().as_secs_f64() * 1_000.0;

            let t_maj = Instant::now();
            let in_bx = in_dims[0].div_ceil(MAJORANT_BLOCK);
            let in_by = in_dims[1].div_ceil(MAJORANT_BLOCK);
            let in_bz = in_dims[2].div_ceil(MAJORANT_BLOCK);
            let in_nb = in_bx * in_by * in_bz;
            let mut in_bs = rt.alloc_zeros::<f64>(s, in_nb)?;
            let mut in_occ = rt.alloc_zeros::<u32>(s, in_nb)?;
            renderer.launch_majorant(
                &in_kappa,
                &mut in_bs,
                in_u32,
                (
                    u32::try_from(in_bx).unwrap_or(1),
                    u32::try_from(in_by).unwrap_or(1),
                ),
                u32::try_from(in_nb).unwrap_or(1),
            )?;
            renderer.launch_occ_mask(
                &in_kappa,
                (&in_jr, &in_jg, &in_jb),
                &mut in_occ,
                in_u32,
                (
                    u32::try_from(in_bx).unwrap_or(1),
                    u32::try_from(in_by).unwrap_or(1),
                ),
                u32::try_from(in_nb).unwrap_or(1),
            )?;
            let out_bx = out_dims[0].div_ceil(MAJORANT_BLOCK);
            let out_by = out_dims[1].div_ceil(MAJORANT_BLOCK);
            let out_bz = out_dims[2].div_ceil(MAJORANT_BLOCK);
            let out_nb = out_bx * out_by * out_bz;
            let mut out_bs = rt.alloc_zeros::<f64>(s, out_nb)?;
            let mut out_occ = rt.alloc_zeros::<u32>(s, out_nb)?;
            renderer.launch_majorant(
                &out_kappa,
                &mut out_bs,
                out_u32,
                (
                    u32::try_from(out_bx).unwrap_or(1),
                    u32::try_from(out_by).unwrap_or(1),
                ),
                u32::try_from(out_nb).unwrap_or(1),
            )?;
            renderer.launch_occ_mask(
                &out_kappa,
                (&out_jr, &out_jg, &out_jb),
                &mut out_occ,
                out_u32,
                (
                    u32::try_from(out_bx).unwrap_or(1),
                    u32::try_from(out_by).unwrap_or(1),
                ),
                u32::try_from(out_nb).unwrap_or(1),
            )?;
            CudaRuntime::sync(s)?;
            let majorant_ms = t_maj.elapsed().as_secs_f64() * 1_000.0;

            let def_s = crate::volrt::VolRtStyle::default().pack_style_f64();
            let grid_f64_base = [
                com[0],
                com[1],
                com[2],
                INNER_GRID_HALF[0],
                INNER_GRID_HALF[1],
                INNER_GRID_HALF[2],
                OUTER_GRID_HALF,
                OUTER_GRID_HALF,
                OUTER_GRID_HALF,
            ];
            let g_f64 = [
                grid_f64_base[0],
                grid_f64_base[1],
                grid_f64_base[2],
                grid_f64_base[3],
                grid_f64_base[4],
                grid_f64_base[5],
                grid_f64_base[6],
                grid_f64_base[7],
                grid_f64_base[8],
                def_s[0],
                def_s[1],
                def_s[2],
                def_s[3],
                def_s[4],
                def_s[5],
            ];
            let g_u32 = [
                in_u32.0, in_u32.1, in_u32.2, out_u32.0, out_u32.1, out_u32.2,
            ];
            let grid_f64 = rt.htod(s, &g_f64)?;
            let grid_u32 = rt.htod(s, &g_u32)?;
            let timings = super::VolrtDepositTimings {
                deposit_ms,
                majorant_ms,
                total_ms: t_all.elapsed().as_secs_f64() * 1_000.0,
            };
            Ok((
                Self {
                    in_kappa,
                    in_jr,
                    in_jg,
                    in_jb,
                    in_occ,
                    out_kappa,
                    out_jr,
                    out_jg,
                    out_jb,
                    out_occ,
                    grid_f64,
                    grid_f64_base,
                    grid_u32,
                    d_px: d_x,
                    d_py: d_y,
                    d_pz: d_z,
                    d_kind: d_k,
                    n_part: np_u32,
                    scratch: None,
                    total_voxels: in_nv + out_nv,
                },
                timings,
            ))
        }

        fn ensure_tile_scratch(
            &mut self,
            rt: &CudaRuntime,
            s: &Arc<CudaStream>,
            max_px: usize,
        ) -> Result<&mut VolrtTileScratch, McError> {
            let need = self.scratch.as_ref().is_none_or(|sc| sc.cap_px < max_px);
            if need {
                let np = usize::try_from(self.n_part).unwrap_or(0).max(1);
                let def_s = crate::volrt::VolRtStyle::default().pack_style_f64();
                let cached_style_bits = [
                    def_s[0].to_bits(),
                    def_s[1].to_bits(),
                    def_s[2].to_bits(),
                    def_s[3].to_bits(),
                    def_s[4].to_bits(),
                    def_s[5].to_bits(),
                ];
                self.scratch = Some(VolrtTileScratch {
                    cap_px: max_px,
                    d_cam: rt.alloc_zeros::<f64>(s, 16)?,
                    d_agn: rt.alloc_zeros::<f64>(s, 24)?,
                    d_lens: rt.alloc_zeros::<f64>(s, 8)?,
                    d_rr: rt.alloc_zeros::<f64>(s, max_px)?,
                    d_rg: rt.alloc_zeros::<f64>(s, max_px)?,
                    d_rb: rt.alloc_zeros::<f64>(s, max_px)?,
                    d_tr: rt.alloc_zeros::<f64>(s, max_px)?,
                    d_tg: rt.alloc_zeros::<f64>(s, max_px)?,
                    d_tb: rt.alloc_zeros::<f64>(s, max_px)?,
                    d_rgb_u32: rt.alloc_zeros::<u32>(s, max_px.saturating_mul(3))?,
                    h_rgb_u32: vec![0_u32; max_px.saturating_mul(3)],
                    d_star_tau: rt.alloc_zeros::<f64>(s, np)?,
                    h_star_tau: vec![0.0_f64; np],
                    cached_eye: None,
                    cached_style_bits,
                });
            }
            self.scratch
                .as_mut()
                .ok_or_else(|| McError::Launch("missing VolRT tile scratch".into()))
        }

        /// Renders raw volumetric strip `[y0, y0 + tile_h)` on GPU without sky
        /// or resolved-particle compositing (used for `0`-ULP CPU vs GPU parity).
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on launch or copy failure.
        pub fn render_tile_raw(
            &self,
            rt: &CudaRuntime,
            renderer: &GpuVolrtRenderer,
            cam: &crate::render::GalaxyCamera,
            y0: usize,
            tile_h: usize,
            seed: u64,
        ) -> Result<(atome_astro_rt::ppm::HdrImage, Vec<[f64; 3]>, f64), McError>
        {
            use crate::volrt::volrt_camera_basis;
            use atome_astro_rt::ppm::{HdrImage, f64_to_f32};
            use std::time::Instant;

            let t0 = Instant::now();
            let s = &renderer.stream;
            let w = cam.width;
            let th = tile_h.min(cam.height.saturating_sub(y0));
            let mut img = HdrImage::zeros(w, th);
            if w == 0 || th == 0 {
                return Ok((img, Vec::new(), 0.0));
            }
            let basis = volrt_camera_basis(cam);
            let cam_arr = [
                basis.eye[0],
                basis.eye[1],
                basis.eye[2],
                basis.fwd[0],
                basis.fwd[1],
                basis.fwd[2],
                basis.right[0],
                basis.right[1],
                basis.right[2],
                basis.up[0],
                basis.up[1],
                basis.up[2],
                basis.half_w,
                basis.half_h,
                basis.max_dist,
                cam.exposure,
            ];
            let d_cam = rt.htod(s, &cam_arr)?;

            let max_chunk_rows = (2_097_152_usize / w.max(1)).max(1).min(th);
            let max_px = w * max_chunk_rows;
            let mut d_rr = rt.alloc_zeros::<f64>(s, max_px)?;
            let mut d_rg = rt.alloc_zeros::<f64>(s, max_px)?;
            let mut d_rb = rt.alloc_zeros::<f64>(s, max_px)?;
            let mut d_tr = rt.alloc_zeros::<f64>(s, max_px)?;
            let mut d_tg = rt.alloc_zeros::<f64>(s, max_px)?;
            let mut d_tb = rt.alloc_zeros::<f64>(s, max_px)?;

            let mut h_rr = vec![0.0_f64; max_px];
            let mut h_rg = vec![0.0_f64; max_px];
            let mut h_rb = vec![0.0_f64; max_px];
            let mut h_tr = vec![0.0_f64; max_px];
            let mut h_tg = vec![0.0_f64; max_px];
            let mut h_tb = vec![0.0_f64; max_px];
            let mut tau_all = vec![[0.0_f64; 3]; w * th];

            let mut row_off = 0_usize;
            while row_off < th {
                let rows = max_chunk_rows.min(th - row_off);
                let n_px = w * rows;
                renderer.launch_render_nested(
                    &self.in_kappa,
                    (&self.in_jr, &self.in_jg, &self.in_jb),
                    &self.in_occ,
                    &self.out_kappa,
                    (&self.out_jr, &self.out_jg, &self.out_jb),
                    &self.out_occ,
                    &d_cam,
                    &self.grid_f64,
                    &self.grid_u32,
                    (&mut d_rr, &mut d_rg, &mut d_rb),
                    (&mut d_tr, &mut d_tg, &mut d_tb),
                    (
                        u32::try_from(w).unwrap_or(1),
                        u32::try_from(cam.height).unwrap_or(1),
                        u32::try_from(y0 + row_off).unwrap_or(0),
                        u32::try_from(rows).unwrap_or(1),
                    ),
                    seed,
                )?;
                rt.dtoh_into(s, &d_rr, &mut h_rr)?;
                rt.dtoh_into(s, &d_rg, &mut h_rg)?;
                rt.dtoh_into(s, &d_rb, &mut h_rb)?;
                rt.dtoh_into(s, &d_tr, &mut h_tr)?;
                rt.dtoh_into(s, &d_tg, &mut h_tg)?;
                rt.dtoh_into(s, &d_tb, &mut h_tb)?;
                let px0 = row_off * w;
                if let (Some(dst), Some(tdst)) = (
                    img.rgb_f32.get_mut(px0..px0 + n_px),
                    tau_all.get_mut(px0..px0 + n_px),
                ) {
                    for i in 0..n_px {
                        let rr = h_rr.get(i).copied().unwrap_or(0.0);
                        let rg = h_rg.get(i).copied().unwrap_or(0.0);
                        let rb = h_rb.get(i).copied().unwrap_or(0.0);
                        let tr = h_tr.get(i).copied().unwrap_or(0.0);
                        let tg = h_tg.get(i).copied().unwrap_or(0.0);
                        let tb = h_tb.get(i).copied().unwrap_or(0.0);
                        if let Some(p) = dst.get_mut(i) {
                            *p = [f64_to_f32(rr), f64_to_f32(rg), f64_to_f32(rb)];
                        }
                        if let Some(tp) = tdst.get_mut(i) {
                            *tp = [tr, tg, tb];
                        }
                    }
                }
                row_off += rows;
            }
            CudaRuntime::sync(s)?;
            Ok((img, tau_all, t0.elapsed().as_secs_f64() * 1_000.0))
        }

        /// Renders strip `[y0, y0 + tile_h)` on GPU with persistent scratch,
        /// on-GPU deep-field sky + perimeter spikes, packed `f32` RGB download,
        /// and GPU-attenuated pinpoint stars / H-II rosettes.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on launch or copy failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::too_many_lines,
            reason = "reuses tile scratch across GPU raymarch, sky, and star tau"
        )]
        pub fn render_tile(
            &mut self,
            rt: &CudaRuntime,
            renderer: &GpuVolrtRenderer,
            state: &GalaxyState,
            gas: &crate::types::GasState,
            cam: &crate::render::GalaxyCamera,
            y0: usize,
            tile_h: usize,
            seed: u64,
        ) -> Result<(atome_astro_rt::ppm::HdrImage, f64), McError> {
            self.render_tile_styled(
                rt,
                renderer,
                state,
                gas,
                cam,
                y0,
                tile_h,
                seed,
                crate::volrt::VolRtStyle::default(),
                None,
                None,
            )
        }

        /// Styled strip renderer supporting [`crate::volrt::VolRtStyle`],
        /// optional AGN/superwind/jet pass, and optional strong lensing.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on launch or copy failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::too_many_lines,
            reason = "reuses tile scratch across raymarch, optional AGN, sky, and stars"
        )]
        pub fn render_tile_styled(
            &mut self,
            rt: &CudaRuntime,
            renderer: &GpuVolrtRenderer,
            state: &GalaxyState,
            gas: &crate::types::GasState,
            cam: &crate::render::GalaxyCamera,
            y0: usize,
            tile_h: usize,
            seed: u64,
            style: crate::volrt::VolRtStyle,
            agn: Option<&crate::agn::AgnParams>,
            lens: Option<&crate::agn::StrongLensParams>,
        ) -> Result<(atome_astro_rt::ppm::HdrImage, f64), McError> {
            use crate::volrt::{
                composite_volrt_resolved_particles_with_tau, volrt_camera_basis,
            };
            use atome_astro_rt::ppm::HdrImage;
            use std::time::Instant;

            let t0 = Instant::now();
            let s = &renderer.stream;
            let w = cam.width;
            let th = tile_h.min(cam.height.saturating_sub(y0));
            let mut img = HdrImage::zeros(w, th);
            if w == 0 || th == 0 {
                return Ok((img, 0.0));
            }
            let basis = volrt_camera_basis(cam);
            let cam_arr = [
                basis.eye[0],
                basis.eye[1],
                basis.eye[2],
                basis.fwd[0],
                basis.fwd[1],
                basis.fwd[2],
                basis.right[0],
                basis.right[1],
                basis.right[2],
                basis.up[0],
                basis.up[1],
                basis.up[2],
                basis.half_w,
                basis.half_h,
                basis.max_dist,
                cam.exposure,
            ];
            let max_chunk_rows = (2_097_152_usize / w.max(1)).max(1).min(th);
            let max_px = w * max_chunk_rows;
            let h_f = f64::from(u32::try_from(cam.height).unwrap_or(1));
            let spike_scale = (h_f / 1_080.0).powf(0.85).clamp(0.24, 3.5);
            let show_bg = u32::from(cam.show_background);
            let st_arr = style.pack_style_f64();
            let st_bits = [
                st_arr[0].to_bits(),
                st_arr[1].to_bits(),
                st_arr[2].to_bits(),
                st_arr[3].to_bits(),
                st_arr[4].to_bits(),
                st_arr[5].to_bits(),
            ];
            let run_agn = agn.is_some() || lens.is_some();

            self.ensure_tile_scratch(rt, s, max_px)?;
            let sc = self
                .scratch
                .as_mut()
                .ok_or_else(|| McError::Launch("missing VolRT tile scratch".into()))?;
            rt.htod_into(s, &cam_arr, &mut sc.d_cam)?;
            if sc.cached_style_bits != st_bits {
                let g_f64 = [
                    self.grid_f64_base[0],
                    self.grid_f64_base[1],
                    self.grid_f64_base[2],
                    self.grid_f64_base[3],
                    self.grid_f64_base[4],
                    self.grid_f64_base[5],
                    self.grid_f64_base[6],
                    self.grid_f64_base[7],
                    self.grid_f64_base[8],
                    st_arr[0],
                    st_arr[1],
                    st_arr[2],
                    st_arr[3],
                    st_arr[4],
                    st_arr[5],
                ];
                rt.htod_into(s, &g_f64, &mut self.grid_f64)?;
                sc.cached_style_bits = st_bits;
            }
            if run_agn {
                let agn_u = agn.map_or([0.0_f64; 24], crate::agn::AgnParams::pack_f64);
                let lens_u =
                    lens.map_or([0.0_f64; 8], crate::agn::StrongLensParams::pack_f64);
                rt.htod_into(s, &agn_u, &mut sc.d_agn)?;
                rt.htod_into(s, &lens_u, &mut sc.d_lens)?;
            }

            let eye_changed = sc.cached_eye.is_none_or(|ce| {
                ce[0].to_bits() != basis.eye[0].to_bits()
                    || ce[1].to_bits() != basis.eye[1].to_bits()
                    || ce[2].to_bits() != basis.eye[2].to_bits()
            });
            if eye_changed && self.n_part > 0 {
                renderer.launch_star_attenuate(
                    (&self.d_px, &self.d_py, &self.d_pz),
                    &self.d_kind,
                    &self.in_kappa,
                    &self.out_kappa,
                    &self.grid_f64,
                    &self.grid_u32,
                    basis.eye,
                    &mut sc.d_star_tau,
                    self.n_part,
                )?;
                let np = usize::try_from(self.n_part).unwrap_or(0);
                if let Some(dst) = sc.h_star_tau.get_mut(..np) {
                    rt.dtoh_into(s, &sc.d_star_tau, dst)?;
                }
                sc.cached_eye = Some(basis.eye);
            }

            let mut row_off = 0_usize;
            while row_off < th {
                let rows = max_chunk_rows.min(th - row_off);
                let n_px = w * rows;
                let dims = (
                    u32::try_from(w).unwrap_or(1),
                    u32::try_from(cam.height).unwrap_or(1),
                    u32::try_from(y0 + row_off).unwrap_or(0),
                    u32::try_from(rows).unwrap_or(1),
                );
                renderer.launch_render_nested(
                    &self.in_kappa,
                    (&self.in_jr, &self.in_jg, &self.in_jb),
                    &self.in_occ,
                    &self.out_kappa,
                    (&self.out_jr, &self.out_jg, &self.out_jb),
                    &self.out_occ,
                    &sc.d_cam,
                    &self.grid_f64,
                    &self.grid_u32,
                    (&mut sc.d_rr, &mut sc.d_rg, &mut sc.d_rb),
                    (&mut sc.d_tr, &mut sc.d_tg, &mut sc.d_tb),
                    dims,
                    seed,
                )?;
                if run_agn {
                    renderer.launch_agn_pass(
                        &sc.d_cam,
                        &sc.d_agn,
                        &sc.d_lens,
                        (&sc.d_tr, &sc.d_tg, &sc.d_tb),
                        (&mut sc.d_rr, &mut sc.d_rg, &mut sc.d_rb),
                        dims,
                    )?;
                }
                renderer.launch_composite_sky_f32(
                    (&sc.d_rr, &sc.d_rg, &sc.d_rb),
                    (&sc.d_tr, &sc.d_tg, &sc.d_tb),
                    &sc.d_cam,
                    &mut sc.d_rgb_u32,
                    dims,
                    show_bg,
                    spike_scale,
                    seed,
                )?;
                rt.dtoh_into(s, &sc.d_rgb_u32, &mut sc.h_rgb_u32)?;
                let px0 = row_off * w;
                if let Some(dst) = img.rgb_f32.get_mut(px0..px0 + n_px) {
                    for (i, p) in dst.iter_mut().enumerate() {
                        let o = i * 3;
                        let rb = sc.h_rgb_u32.get(o).copied().unwrap_or(0);
                        let gb = sc.h_rgb_u32.get(o + 1).copied().unwrap_or(0);
                        let bb = sc.h_rgb_u32.get(o + 2).copied().unwrap_or(0);
                        *p = [f32::from_bits(rb), f32::from_bits(gb), f32::from_bits(bb)];
                    }
                }
                row_off += rows;
            }
            let np = usize::try_from(self.n_part).unwrap_or(0);
            let tau_slice = sc.h_star_tau.get(..np).unwrap_or(&[]);
            composite_volrt_resolved_particles_with_tau(
                &mut img, state, gas, tau_slice, cam, y0,
            );
            Ok((img, t0.elapsed().as_secs_f64() * 1_000.0))
        }
    }

    struct LbvhResidentScratch {
        cap_n: usize,
        blk_bounds: CudaSlice<f64>,
        bbox: CudaSlice<f64>,
        codes_a: CudaSlice<u64>,
        codes_b: CudaSlice<u64>,
        vals_b: CudaSlice<u32>,
        hist: CudaSlice<u32>,
        offsets: CudaSlice<u32>,
        tile_sums: CudaSlice<u32>,
        tile_offs: CudaSlice<u32>,
        right: CudaSlice<u32>,
        parent: CudaSlice<u32>,
        depths: CudaSlice<u32>,
        max_depth_dev: CudaSlice<u32>,
        gas_gi_in: CudaSlice<u32>,
        gas_flag: CudaSlice<u8>,
        cq_local: CudaSlice<u32>,
        cq_blk_tot: CudaSlice<u32>,
        cq_blk_off: CudaSlice<u32>,
        cq_total: CudaSlice<u32>,
        cq_offsets: CudaSlice<u32>,
        cq_status: CudaSlice<u32>,
        cq_scan_status: CudaSlice<u32>,
        h_bbox: [f64; 8],
        h_max_depth: [u32; 1],
    }

    /// Persistent live-GPU wrapper for `galaxy_lbvh_build.cu` (Karras 2012)
    /// supporting full GPU-resident Morton sort, topology, AABB, `has_gas`,
    /// `max_h`, and Morton-ordered gas compaction.
    pub struct GpuLbvhBuilder {
        stream: Arc<CudaStream>,
        morton_codes: CudaFunction,
        karras_ranges: CudaFunction,
        aabb_leaf: CudaFunction,
        aabb_merge: CudaFunction,
        bbox_block: CudaFunction,
        bbox_finalize: CudaFunction,
        morton_init: CudaFunction,
        radix_hist: CudaFunction,
        radix_scan_tile: CudaFunction,
        radix_scan_top: CudaFunction,
        radix_add_offsets: CudaFunction,
        radix_scatter: CudaFunction,
        init_leaf_links: CudaFunction,
        init_parents: CudaFunction,
        compute_skip: CudaFunction,
        compute_depths: CudaFunction,
        max_depth_fn: CudaFunction,
        aabb_leaf_full: CudaFunction,
        merge_depth: CudaFunction,
        merge_upper: CudaFunction,
        h_leaf: CudaFunction,
        merge_h_depth: CudaFunction,
        merge_h_upper: CudaFunction,
        gas_flags: CudaFunction,
        quad_leaf_f32: CudaFunction,
        quad_merge_depth_f32: CudaFunction,
        quad_merge_upper_f32: CudaFunction,
        cq_block_scan: CudaFunction,
        cq_scan_blocks: CudaFunction,
        cq_compact: CudaFunction,
        scratch: Option<LbvhResidentScratch>,
    }

    impl GpuLbvhBuilder {
        /// Compiles and loads all 24 LBVH build + 3 compaction kernels.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] if `NVRTC` compilation or lookup fails.
        pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
            let m = rt.compile_and_load_module(
                cache,
                "galaxy_lbvh_build",
                super::GALAXY_LBVH_BUILD_SRC,
                &[],
            )?;
            let cmp_src = embedded_kernel_source("compact_queue")
                .ok_or_else(|| McError::Launch("missing compact_queue.cu".into()))?;
            let cm = rt.compile_and_load_module(cache, "compact_queue", cmp_src, &[])?;
            Ok(Self {
                stream: rt.default_stream(),
                morton_codes: CudaRuntime::load_function(&m, "galaxy_lbvh_morton_codes")?,
                karras_ranges: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_karras_ranges",
                )?,
                aabb_leaf: CudaRuntime::load_function(&m, "galaxy_lbvh_aabb_leaf")?,
                aabb_merge: CudaRuntime::load_function(&m, "galaxy_lbvh_aabb_merge")?,
                bbox_block: CudaRuntime::load_function(&m, "galaxy_lbvh_bbox_block")?,
                bbox_finalize: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_bbox_finalize",
                )?,
                morton_init: CudaRuntime::load_function(&m, "galaxy_lbvh_morton_init")?,
                radix_hist: CudaRuntime::load_function(&m, "galaxy_radix_hist")?,
                radix_scan_tile: CudaRuntime::load_function(
                    &m,
                    "galaxy_radix_scan_tile",
                )?,
                radix_scan_top: CudaRuntime::load_function(&m, "galaxy_radix_scan_top")?,
                radix_add_offsets: CudaRuntime::load_function(
                    &m,
                    "galaxy_radix_add_offsets",
                )?,
                radix_scatter: CudaRuntime::load_function(&m, "galaxy_radix_scatter")?,
                init_leaf_links: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_init_leaf_links",
                )?,
                init_parents: CudaRuntime::load_function(&m, "galaxy_lbvh_init_parents")?,
                compute_skip: CudaRuntime::load_function(&m, "galaxy_lbvh_compute_skip")?,
                compute_depths: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_compute_depths",
                )?,
                max_depth_fn: CudaRuntime::load_function(&m, "galaxy_lbvh_max_depth")?,
                aabb_leaf_full: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_aabb_leaf_full",
                )?,
                merge_depth: CudaRuntime::load_function(&m, "galaxy_lbvh_merge_depth")?,
                merge_upper: CudaRuntime::load_function(&m, "galaxy_lbvh_merge_upper")?,
                h_leaf: CudaRuntime::load_function(&m, "galaxy_lbvh_h_leaf")?,
                merge_h_depth: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_merge_h_depth",
                )?,
                merge_h_upper: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_merge_h_upper",
                )?,
                gas_flags: CudaRuntime::load_function(&m, "galaxy_lbvh_gas_flags")?,
                quad_leaf_f32: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_quad_leaf_f32",
                )?,
                quad_merge_depth_f32: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_quad_merge_depth_f32",
                )?,
                quad_merge_upper_f32: CudaRuntime::load_function(
                    &m,
                    "galaxy_lbvh_quad_merge_upper_f32",
                )?,
                cq_block_scan: CudaRuntime::load_function(
                    &cm,
                    "compact_queue_block_scan",
                )?,
                cq_scan_blocks: CudaRuntime::load_function(
                    &cm,
                    "compact_queue_scan_blocks",
                )?,
                cq_compact: CudaRuntime::load_function(&cm, "compact_queue")?,
                scratch: None,
            })
        }

        fn ensure_scratch(
            &mut self,
            rt: &CudaRuntime,
            n: usize,
        ) -> Result<&mut LbvhResidentScratch, McError> {
            let need = self.scratch.as_ref().is_none_or(|sc| sc.cap_n < n);
            if need {
                let s = &self.stream;
                let n_blk = n.div_ceil(256).max(1);
                let bbox_blk = n_blk.min(1024);
                let hist_len = 16 * n_blk;
                let scan_tiles = hist_len.div_ceil(256).max(1);
                let nn = n.saturating_mul(2).saturating_sub(1).max(1);
                let n_int = n.saturating_sub(1).max(1);
                self.scratch = Some(LbvhResidentScratch {
                    cap_n: n,
                    blk_bounds: rt.alloc_zeros::<f64>(s, 6 * bbox_blk)?,
                    bbox: rt.alloc_zeros::<f64>(s, 8)?,
                    codes_a: rt.alloc_zeros::<u64>(s, n)?,
                    codes_b: rt.alloc_zeros::<u64>(s, n)?,
                    vals_b: rt.alloc_zeros::<u32>(s, n)?,
                    hist: rt.alloc_zeros::<u32>(s, hist_len)?,
                    offsets: rt.alloc_zeros::<u32>(s, hist_len)?,
                    tile_sums: rt.alloc_zeros::<u32>(s, scan_tiles)?,
                    tile_offs: rt.alloc_zeros::<u32>(s, scan_tiles)?,
                    right: rt.alloc_zeros::<u32>(s, nn)?,
                    parent: rt.alloc_zeros::<u32>(s, nn)?,
                    depths: rt.alloc_zeros::<u32>(s, n_int)?,
                    max_depth_dev: rt.alloc_zeros::<u32>(s, 1)?,
                    gas_gi_in: rt.alloc_zeros::<u32>(s, n)?,
                    gas_flag: rt.alloc_zeros::<u8>(s, n)?,
                    cq_local: rt.alloc_zeros::<u32>(s, n)?,
                    cq_blk_tot: rt.alloc_zeros::<u32>(s, n_blk)?,
                    cq_blk_off: rt.alloc_zeros::<u32>(s, n_blk)?,
                    cq_total: rt.alloc_zeros::<u32>(s, 1)?,
                    cq_offsets: rt.alloc_zeros::<u32>(s, n + 1)?,
                    cq_status: rt.alloc_zeros::<u32>(s, n)?,
                    cq_scan_status: rt.alloc_zeros::<u32>(s, 1)?,
                    h_bbox: [0.0; 8],
                    h_max_depth: [0; 1],
                });
            }
            self.scratch
                .as_mut()
                .ok_or_else(|| McError::Launch("missing LBVH scratch".into()))
        }

        /// Builds the full flat Karras LBVH hierarchy purely on GPU, returning
        /// `(root_span, max_depth)`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or CUDA failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::too_many_lines,
            clippy::needless_pass_by_value,
            reason = "GPU-resident bbox, 16-pass radix sort, Karras tree, AABB merge"
        )]
        pub fn build_resident(
            &mut self,
            rt: &CudaRuntime,
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            mass: &CudaSlice<f64>,
            kind: &CudaSlice<u8>,
            p2g: &CudaSlice<u32>,
            h_gas: &CudaSlice<f64>,
            sorted_indices: &mut CudaSlice<u32>,
            left: &mut CudaSlice<u32>,
            skip: &mut CudaSlice<u32>,
            leaf_start: &mut CudaSlice<u32>,
            leaf_count: &mut CudaSlice<u32>,
            aabb_min: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            aabb_max: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            com: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            node_mass: &mut CudaSlice<f64>,
            node_has_gas: &mut CudaSlice<u32>,
            node_max_h: &mut CudaSlice<f64>,
            n_gas: u32,
            n: u32,
        ) -> Result<(f64, u32), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            if n_sz == 0 {
                return Ok((0.0, 0));
            }
            let nn_u32 = n.saturating_mul(2).saturating_sub(1);
            let nn = usize::try_from(nn_u32).unwrap_or(1);
            let n_int_u32 = n.saturating_sub(1);
            let n_int = usize::try_from(n_int_u32).unwrap_or(0);
            let n_blk_u32 = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            let _n_blk = usize::try_from(n_blk_u32).unwrap_or(1);
            let bbox_blk_u32 = n_blk_u32.min(1024);
            let bbox_blk = usize::try_from(bbox_blk_u32).unwrap_or(1);
            let hist_len_u32 = 16_u32.saturating_mul(n_blk_u32);
            let hist_len = usize::try_from(hist_len_u32).unwrap_or(16);
            let scan_tiles_u32 = hist_len_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            let scan_tiles = usize::try_from(scan_tiles_u32).unwrap_or(1);
            let ng_len = h_gas.len().max(1);

            self.ensure_scratch(rt, n_sz)?;
            let s = &self.stream;
            let sc = self
                .scratch
                .as_mut()
                .ok_or_else(|| McError::Launch("missing LBVH scratch".into()))?;

            GpuLaunch::new(
                s,
                &self.bbox_block,
                &super::GALAXY_LBVH_BBOX_BLOCK_DESCRIPTOR,
            )
            .const_f64(pos.0, n_sz)
            .const_f64(pos.1, n_sz)
            .const_f64(pos.2, n_sz)
            .mut_f64(&mut sc.blk_bounds, 6 * bbox_blk)
            .u32(&n)
            .launch_1d(bbox_blk_u32, DEFAULT_BLOCK_DIM)?;
            GpuLaunch::new(
                s,
                &self.bbox_finalize,
                &super::GALAXY_LBVH_BBOX_FINALIZE_DESCRIPTOR,
            )
            .const_f64(&sc.blk_bounds, 6 * bbox_blk)
            .mut_f64(&mut sc.bbox, 8)
            .u32(&bbox_blk_u32)
            .launch_1d(1, DEFAULT_BLOCK_DIM)?;
            GpuLaunch::new(
                s,
                &self.morton_init,
                &super::GALAXY_LBVH_MORTON_INIT_DESCRIPTOR,
            )
            .const_f64(pos.0, n_sz)
            .const_f64(pos.1, n_sz)
            .const_f64(pos.2, n_sz)
            .const_f64(&sc.bbox, 8)
            .mut_u64(&mut sc.codes_a, n_sz)
            .mut_u32(sorted_indices, n_sz)
            .u32(&n)
            .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;

            // 16 x 4-bit LSD radix passes (even count lands in codes_a, sorted_indices).
            for pass in 0..16_u32 {
                let shift = pass * 4;
                let (ka, kb, va, vb) = if pass % 2 == 0 {
                    (
                        &sc.codes_a,
                        &mut sc.codes_b,
                        &*sorted_indices,
                        &mut sc.vals_b,
                    )
                } else {
                    (
                        &sc.codes_b,
                        &mut sc.codes_a,
                        &sc.vals_b,
                        &mut *sorted_indices,
                    )
                };
                GpuLaunch::new(s, &self.radix_hist, &super::GALAXY_RADIX_HIST_DESCRIPTOR)
                    .const_u64(ka, n_sz)
                    .mut_u32(&mut sc.hist, hist_len)
                    .u32(&shift)
                    .u32(&n)
                    .u32(&n_blk_u32)
                    .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;
                GpuLaunch::new(
                    s,
                    &self.radix_scan_tile,
                    &super::GALAXY_RADIX_SCAN_TILE_DESCRIPTOR,
                )
                .const_u32(&sc.hist, hist_len)
                .mut_u32(&mut sc.offsets, hist_len)
                .mut_u32(&mut sc.tile_sums, scan_tiles)
                .u32(&hist_len_u32)
                .launch_1d(scan_tiles_u32, DEFAULT_BLOCK_DIM)?;
                GpuLaunch::new(
                    s,
                    &self.radix_scan_top,
                    &super::GALAXY_RADIX_SCAN_TOP_DESCRIPTOR,
                )
                .const_u32(&sc.tile_sums, scan_tiles)
                .mut_u32(&mut sc.tile_offs, scan_tiles)
                .u32(&scan_tiles_u32)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;
                GpuLaunch::new(
                    s,
                    &self.radix_add_offsets,
                    &super::GALAXY_RADIX_ADD_OFFSETS_DESCRIPTOR,
                )
                .mut_u32(&mut sc.offsets, hist_len)
                .const_u32(&sc.tile_offs, scan_tiles)
                .u32(&hist_len_u32)
                .launch_1d(scan_tiles_u32, DEFAULT_BLOCK_DIM)?;
                GpuLaunch::new(
                    s,
                    &self.radix_scatter,
                    &super::GALAXY_RADIX_SCATTER_DESCRIPTOR,
                )
                .const_u64(ka, n_sz)
                .const_u32(va, n_sz)
                .const_u32(&sc.offsets, hist_len)
                .mut_u64(kb, n_sz)
                .mut_u32(vb, n_sz)
                .u32(&shift)
                .u32(&n)
                .u32(&n_blk_u32)
                .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;
            }

            if n > 1 {
                let grid_int = n_int_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
                GpuLaunch::new(
                    s,
                    &self.karras_ranges,
                    &super::GALAXY_LBVH_KARRAS_RANGES_DESCRIPTOR,
                )
                .const_u64(&sc.codes_a, n_sz)
                .mut_u32(left, n_int)
                .mut_u32(&mut sc.right, n_int)
                .u32(&n)
                .launch_1d(grid_int, DEFAULT_BLOCK_DIM)?;
            }

            GpuLaunch::new(
                s,
                &self.init_leaf_links,
                &super::GALAXY_LBVH_INIT_LEAF_LINKS_DESCRIPTOR,
            )
            .mut_u32(left, nn)
            .mut_u32(&mut sc.right, nn)
            .u32(&n)
            .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;

            let grid_nn = nn_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                s,
                &self.init_parents,
                &super::GALAXY_LBVH_INIT_PARENTS_DESCRIPTOR,
            )
            .const_u32(left, nn)
            .const_u32(&sc.right, nn)
            .mut_u32(&mut sc.parent, nn)
            .mut_u32(leaf_start, nn)
            .mut_u32(leaf_count, nn)
            .u32(&n)
            .launch_1d(grid_nn, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(
                s,
                &self.compute_skip,
                &super::GALAXY_LBVH_COMPUTE_SKIP_DESCRIPTOR,
            )
            .const_u32(left, nn)
            .const_u32(&sc.right, nn)
            .const_u32(&sc.parent, nn)
            .mut_u32(skip, nn)
            .u32(&n)
            .launch_1d(grid_nn, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(
                s,
                &self.aabb_leaf_full,
                &super::GALAXY_LBVH_AABB_LEAF_FULL_DESCRIPTOR,
            )
            .const_f64(pos.0, n_sz)
            .const_f64(pos.1, n_sz)
            .const_f64(pos.2, n_sz)
            .const_f64(mass, n_sz)
            .const_u8(kind, n_sz)
            .const_u32(p2g, n_sz)
            .const_f64(h_gas, ng_len)
            .const_u32(sorted_indices, n_sz)
            .mut_f64(aabb_min.0, nn)
            .mut_f64(aabb_min.1, nn)
            .mut_f64(aabb_min.2, nn)
            .mut_f64(aabb_max.0, nn)
            .mut_f64(aabb_max.1, nn)
            .mut_f64(aabb_max.2, nn)
            .mut_f64(com.0, nn)
            .mut_f64(com.1, nn)
            .mut_f64(com.2, nn)
            .mut_f64(node_mass, nn)
            .mut_u32(node_has_gas, nn)
            .mut_f64(node_max_h, nn)
            .u32(&n_gas)
            .u32(&n)
            .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;

            let mut max_depth = 0_u32;
            if n > 1 {
                let grid_int = n_int_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
                GpuLaunch::new(
                    s,
                    &self.compute_depths,
                    &super::GALAXY_LBVH_COMPUTE_DEPTHS_DESCRIPTOR,
                )
                .const_u32(&sc.parent, nn)
                .mut_u32(&mut sc.depths, n_int)
                .u32(&n)
                .launch_1d(grid_int, DEFAULT_BLOCK_DIM)?;
                GpuLaunch::new(
                    s,
                    &self.max_depth_fn,
                    &super::GALAXY_LBVH_MAX_DEPTH_DESCRIPTOR,
                )
                .const_u32(&sc.depths, n_int)
                .mut_u32(&mut sc.max_depth_dev, 1)
                .u32(&n_int_u32)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;
                rt.dtoh_into(s, &sc.bbox, &mut sc.h_bbox)?;
                rt.dtoh_into(s, &sc.max_depth_dev, &mut sc.h_max_depth)?;
                max_depth = sc.h_max_depth[0];
                let top_d = max_depth.min(7);
                for d in ((top_d + 1)..=max_depth).rev() {
                    GpuLaunch::new(
                        s,
                        &self.merge_depth,
                        &super::GALAXY_LBVH_MERGE_DEPTH_DESCRIPTOR,
                    )
                    .const_u32(left, nn)
                    .const_u32(&sc.right, nn)
                    .const_u32(&sc.depths, n_int)
                    .mut_f64(aabb_min.0, nn)
                    .mut_f64(aabb_min.1, nn)
                    .mut_f64(aabb_min.2, nn)
                    .mut_f64(aabb_max.0, nn)
                    .mut_f64(aabb_max.1, nn)
                    .mut_f64(aabb_max.2, nn)
                    .mut_f64(com.0, nn)
                    .mut_f64(com.1, nn)
                    .mut_f64(com.2, nn)
                    .mut_f64(node_mass, nn)
                    .mut_u32(node_has_gas, nn)
                    .mut_f64(node_max_h, nn)
                    .u32(&d)
                    .u32(&n)
                    .launch_1d(grid_int, DEFAULT_BLOCK_DIM)?;
                }
                GpuLaunch::new(
                    s,
                    &self.merge_upper,
                    &super::GALAXY_LBVH_MERGE_UPPER_DESCRIPTOR,
                )
                .const_u32(left, nn)
                .const_u32(&sc.right, nn)
                .const_u32(&sc.depths, n_int)
                .mut_f64(aabb_min.0, nn)
                .mut_f64(aabb_min.1, nn)
                .mut_f64(aabb_min.2, nn)
                .mut_f64(aabb_max.0, nn)
                .mut_f64(aabb_max.1, nn)
                .mut_f64(aabb_max.2, nn)
                .mut_f64(com.0, nn)
                .mut_f64(com.1, nn)
                .mut_f64(com.2, nn)
                .mut_f64(node_mass, nn)
                .mut_u32(node_has_gas, nn)
                .mut_f64(node_max_h, nn)
                .u32(&top_d)
                .u32(&n)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;
            } else {
                rt.dtoh_into(s, &sc.bbox, &mut sc.h_bbox)?;
            }
            Ok((sc.h_bbox[6], max_depth))
        }

        /// Builds compact `f32`-storage traceless quadrupole moments from an
        /// existing resident LBVH topology (`build_resident` must run first).
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or CUDA failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::type_complexity,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA quadrupole CUDA entry points"
        )]
        pub fn build_quad_f32_from_tree(
            &self,
            pos_f32: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
            mass_f32: &CudaSlice<u32>,
            sorted_indices: &CudaSlice<u32>,
            left: &CudaSlice<u32>,
            q_min: (
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
            ),
            q_max: (
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
            ),
            q_com: (
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
            ),
            q_mass: &mut CudaSlice<u32>,
            q_quad: (
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
                &mut CudaSlice<u32>,
            ),
            max_depth: u32,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            if n_sz == 0 {
                return Ok(());
            }
            let nn = n_sz.saturating_mul(2).saturating_sub(1);
            let n_int_u32 = n.saturating_sub(1);
            let n_int = usize::try_from(n_int_u32).unwrap_or(0);
            let sc = self
                .scratch
                .as_ref()
                .ok_or_else(|| McError::Launch("build_resident not called".into()))?;
            let s = &self.stream;
            let grid_n = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                s,
                &self.quad_leaf_f32,
                &super::GALAXY_LBVH_QUAD_LEAF_F32_DESCRIPTOR,
            )
            .const_u32(pos_f32.0, n_sz)
            .const_u32(pos_f32.1, n_sz)
            .const_u32(pos_f32.2, n_sz)
            .const_u32(mass_f32, n_sz)
            .const_u32(sorted_indices, n_sz)
            .mut_u32(q_min.0, nn)
            .mut_u32(q_min.1, nn)
            .mut_u32(q_min.2, nn)
            .mut_u32(q_max.0, nn)
            .mut_u32(q_max.1, nn)
            .mut_u32(q_max.2, nn)
            .mut_u32(q_com.0, nn)
            .mut_u32(q_com.1, nn)
            .mut_u32(q_com.2, nn)
            .mut_u32(q_mass, nn)
            .mut_u32(q_quad.0, nn)
            .mut_u32(q_quad.1, nn)
            .mut_u32(q_quad.2, nn)
            .mut_u32(q_quad.3, nn)
            .mut_u32(q_quad.4, nn)
            .u32(&n)
            .launch_1d(grid_n, DEFAULT_BLOCK_DIM)?;

            if n > 1 {
                let grid_int = n_int_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
                let top_d = max_depth.min(7);
                for d in ((top_d + 1)..=max_depth).rev() {
                    GpuLaunch::new(
                        s,
                        &self.quad_merge_depth_f32,
                        &super::GALAXY_LBVH_QUAD_MERGE_DEPTH_F32_DESCRIPTOR,
                    )
                    .const_u32(left, nn)
                    .const_u32(&sc.right, nn)
                    .const_u32(&sc.depths, n_int)
                    .mut_u32(q_min.0, nn)
                    .mut_u32(q_min.1, nn)
                    .mut_u32(q_min.2, nn)
                    .mut_u32(q_max.0, nn)
                    .mut_u32(q_max.1, nn)
                    .mut_u32(q_max.2, nn)
                    .mut_u32(q_com.0, nn)
                    .mut_u32(q_com.1, nn)
                    .mut_u32(q_com.2, nn)
                    .mut_u32(q_mass, nn)
                    .mut_u32(q_quad.0, nn)
                    .mut_u32(q_quad.1, nn)
                    .mut_u32(q_quad.2, nn)
                    .mut_u32(q_quad.3, nn)
                    .mut_u32(q_quad.4, nn)
                    .u32(&d)
                    .u32(&n)
                    .launch_1d(grid_int, DEFAULT_BLOCK_DIM)?;
                }
                GpuLaunch::new(
                    s,
                    &self.quad_merge_upper_f32,
                    &super::GALAXY_LBVH_QUAD_MERGE_UPPER_F32_DESCRIPTOR,
                )
                .const_u32(left, nn)
                .const_u32(&sc.right, nn)
                .const_u32(&sc.depths, n_int)
                .mut_u32(q_min.0, nn)
                .mut_u32(q_min.1, nn)
                .mut_u32(q_min.2, nn)
                .mut_u32(q_max.0, nn)
                .mut_u32(q_max.1, nn)
                .mut_u32(q_max.2, nn)
                .mut_u32(q_com.0, nn)
                .mut_u32(q_com.1, nn)
                .mut_u32(q_com.2, nn)
                .mut_u32(q_mass, nn)
                .mut_u32(q_quad.0, nn)
                .mut_u32(q_quad.1, nn)
                .mut_u32(q_quad.2, nn)
                .mut_u32(q_quad.3, nn)
                .mut_u32(q_quad.4, nn)
                .u32(&top_d)
                .u32(&n)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;
            }
            Ok(())
        }

        /// Propagates updated gas smoothing lengths `h_gas` bottom-up on GPU.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or CUDA failure.
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors flat SoA CUDA entry points h_leaf and merge_h_depth"
        )]
        pub fn update_max_h_resident(
            &self,
            sorted_indices: &CudaSlice<u32>,
            p2g: &CudaSlice<u32>,
            h_gas: &CudaSlice<f64>,
            left: &CudaSlice<u32>,
            node_max_h: &mut CudaSlice<f64>,
            max_depth: u32,
            n_gas: u32,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            if n_sz == 0 {
                return Ok(());
            }
            let nn = n_sz.saturating_mul(2).saturating_sub(1);
            let n_int_u32 = n.saturating_sub(1);
            let n_int = usize::try_from(n_int_u32).unwrap_or(0);
            let ng_len = h_gas.len().max(1);
            let sc = self
                .scratch
                .as_ref()
                .ok_or_else(|| McError::Launch("build_resident not called".into()))?;
            let s = &self.stream;
            let grid_n = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(s, &self.h_leaf, &super::GALAXY_LBVH_H_LEAF_DESCRIPTOR)
                .const_u32(sorted_indices, n_sz)
                .const_u32(p2g, n_sz)
                .const_f64(h_gas, ng_len)
                .mut_f64(node_max_h, nn)
                .u32(&n_gas)
                .u32(&n)
                .launch_1d(grid_n, DEFAULT_BLOCK_DIM)?;
            if n > 1 {
                let grid_int = n_int_u32.div_ceil(DEFAULT_BLOCK_DIM).max(1);
                let top_d = max_depth.min(7);
                for d in ((top_d + 1)..=max_depth).rev() {
                    GpuLaunch::new(
                        s,
                        &self.merge_h_depth,
                        &super::GALAXY_LBVH_MERGE_H_DEPTH_DESCRIPTOR,
                    )
                    .const_u32(left, nn)
                    .const_u32(&sc.right, nn)
                    .const_u32(&sc.depths, n_int)
                    .mut_f64(node_max_h, nn)
                    .u32(&d)
                    .u32(&n)
                    .launch_1d(grid_int, DEFAULT_BLOCK_DIM)?;
                }
                GpuLaunch::new(
                    s,
                    &self.merge_h_upper,
                    &super::GALAXY_LBVH_MERGE_H_UPPER_DESCRIPTOR,
                )
                .const_u32(left, nn)
                .const_u32(&sc.right, nn)
                .const_u32(&sc.depths, n_int)
                .mut_f64(node_max_h, nn)
                .u32(&top_d)
                .u32(&n)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;
            }
            Ok(())
        }

        /// Compacts Morton-ordered gas indices into `gas_order[0..n_gas]`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on missing descriptor or CUDA failure.
        pub fn build_morton_gas_order(
            &mut self,
            rt: &CudaRuntime,
            sorted_indices: &CudaSlice<u32>,
            p2g: &CudaSlice<u32>,
            gas_order: &mut CudaSlice<u32>,
            n_gas: u32,
            n: u32,
        ) -> Result<(), McError> {
            use atome_mc_cuda::launch::kernel_descriptor;
            let n_sz = usize::try_from(n).unwrap_or(0);
            if n_sz == 0 || n_gas == 0 {
                return Ok(());
            }
            self.ensure_scratch(rt, n_sz)?;
            let desc_bscan = kernel_descriptor("compact_queue_block_scan")
                .ok_or_else(|| McError::Launch("missing block_scan descriptor".into()))?;
            let desc_sblk =
                kernel_descriptor("compact_queue_scan_blocks").ok_or_else(|| {
                    McError::Launch("missing scan_blocks descriptor".into())
                })?;
            let desc_cmp = kernel_descriptor("compact_queue").ok_or_else(|| {
                McError::Launch("missing compact_queue descriptor".into())
            })?;
            let n_blk_u32 = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            let n_blk = usize::try_from(n_blk_u32).unwrap_or(1);
            let s = &self.stream;
            let sc = self
                .scratch
                .as_mut()
                .ok_or_else(|| McError::Launch("missing LBVH scratch".into()))?;

            GpuLaunch::new(s, &self.gas_flags, &super::GALAXY_LBVH_GAS_FLAGS_DESCRIPTOR)
                .const_u32(sorted_indices, n_sz)
                .const_u32(p2g, n_sz)
                .mut_u32(&mut sc.gas_gi_in, n_sz)
                .mut_u8(&mut sc.gas_flag, n_sz)
                .u32(&n_gas)
                .u32(&n)
                .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;
            GpuLaunch::new(s, &self.cq_block_scan, desc_bscan)
                .const_u8(&sc.gas_flag, n_sz)
                .mut_u32(&mut sc.cq_local, n_sz)
                .mut_u32(&mut sc.cq_blk_tot, n_blk)
                .mut_u32(&mut sc.cq_status, n_sz)
                .u32(&n)
                .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;
            let mut host_status = vec![0_u32; n_sz];
            rt.dtoh_into(s, &sc.cq_status, &mut host_status)?;
            Self::check_cq_status(&host_status, "compact_queue_block_scan")?;
            GpuLaunch::new(s, &self.cq_scan_blocks, desc_sblk)
                .const_u32(&sc.cq_blk_tot, n_blk)
                .mut_u32(&mut sc.cq_blk_off, n_blk)
                .mut_u32(&mut sc.cq_total, 1)
                .mut_u32(&mut sc.cq_scan_status, 1)
                .u32(&n_blk_u32)
                .launch_1d(1, DEFAULT_BLOCK_DIM)?;
            let mut host_scan_status = [0_u32; 1];
            rt.dtoh_into(s, &sc.cq_scan_status, &mut host_scan_status)?;
            Self::check_cq_status(&host_scan_status, "compact_queue_scan_blocks")?;
            GpuLaunch::new(s, &self.cq_compact, desc_cmp)
                .const_u32(&sc.gas_gi_in, n_sz)
                .const_u8(&sc.gas_flag, n_sz)
                .const_u32(&sc.cq_local, n_sz)
                .const_u32(&sc.cq_blk_off, n_blk)
                .const_u32(&sc.cq_total, 1)
                .mut_u32(gas_order, n_sz)
                .mut_u32(&mut sc.cq_offsets, n_sz + 1)
                .mut_u32(&mut sc.cq_status, n_sz)
                .u32(&n)
                .launch_1d(n_blk_u32, DEFAULT_BLOCK_DIM)?;
            rt.dtoh_into(s, &sc.cq_status, &mut host_status)?;
            Self::check_cq_status(&host_status, "compact_queue")
        }

        fn check_cq_status(status: &[u32], kernel: &str) -> Result<(), McError> {
            if let Some((idx, &code)) = status.iter().enumerate().find(|&(_, &c)| c != 0)
            {
                let name = atome_mc_cuda::driver::decode_kernel_status(code);
                return Err(McError::Launch(format!(
                    "{kernel} failed at index {idx}: code={code} ({name})"
                )));
            }
            Ok(())
        }

        /// Launches `galaxy_lbvh_morton_codes` for `n` particles.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        pub fn launch_morton_codes(
            &self,
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            codes_out: &mut CudaSlice<u64>,
            min: [f64; 3],
            scale: f64,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let grid = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.morton_codes,
                &super::GALAXY_LBVH_MORTON_CODES_DESCRIPTOR,
            )
            .const_f64(pos.0, n_sz)
            .const_f64(pos.1, n_sz)
            .const_f64(pos.2, n_sz)
            .mut_u64(codes_out, n_sz)
            .f64(&min[0])
            .f64(&min[1])
            .f64(&min[2])
            .f64(&scale)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Launches `galaxy_lbvh_karras_ranges` for `n` sorted Morton keys.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        pub fn launch_karras_ranges(
            &self,
            sorted_codes: &CudaSlice<u64>,
            left_out: &mut CudaSlice<u32>,
            right_out: &mut CudaSlice<u32>,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let n_int = n_sz.saturating_sub(1);
            let grid = n.saturating_sub(1).div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.karras_ranges,
                &super::GALAXY_LBVH_KARRAS_RANGES_DESCRIPTOR,
            )
            .const_u64(sorted_codes, n_sz)
            .mut_u32(left_out, n_int)
            .mut_u32(right_out, n_int)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Launches `galaxy_lbvh_aabb_leaf` to initialize leaves `[n-1, 2n-1)`.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA CUDA entry point galaxy_lbvh_aabb_leaf"
        )]
        pub fn launch_aabb_leaf(
            &self,
            pos: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
            mass: &CudaSlice<f64>,
            sorted_indices: &CudaSlice<u32>,
            aabb_min: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            aabb_max: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            com: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            node_mass: &mut CudaSlice<f64>,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let nn = n_sz.saturating_mul(2).saturating_sub(1);
            let grid = n.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.aabb_leaf,
                &super::GALAXY_LBVH_AABB_LEAF_DESCRIPTOR,
            )
            .const_f64(pos.0, n_sz)
            .const_f64(pos.1, n_sz)
            .const_f64(pos.2, n_sz)
            .const_f64(mass, n_sz)
            .const_u32(sorted_indices, n_sz)
            .mut_f64(aabb_min.0, nn)
            .mut_f64(aabb_min.1, nn)
            .mut_f64(aabb_min.2, nn)
            .mut_f64(aabb_max.0, nn)
            .mut_f64(aabb_max.1, nn)
            .mut_f64(aabb_max.2, nn)
            .mut_f64(com.0, nn)
            .mut_f64(com.1, nn)
            .mut_f64(com.2, nn)
            .mut_f64(node_mass, nn)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }

        /// Launches `galaxy_lbvh_aabb_merge` for one bottom-up tree level.
        ///
        /// # Errors
        ///
        /// Returns [`McError::Launch`] on descriptor mismatch or launch failure.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_pass_by_value,
            reason = "mirrors flat SoA CUDA entry point galaxy_lbvh_aabb_merge"
        )]
        pub fn launch_aabb_merge(
            &self,
            left: &CudaSlice<u32>,
            right: &CudaSlice<u32>,
            aabb_min: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            aabb_max: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            com: (
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
                &mut CudaSlice<f64>,
            ),
            node_mass: &mut CudaSlice<f64>,
            level_nodes: &CudaSlice<u32>,
            level_count: u32,
            n: u32,
        ) -> Result<(), McError> {
            let n_sz = usize::try_from(n).unwrap_or(0);
            let n_int = n_sz.saturating_sub(1);
            let nn = n_sz.saturating_mul(2).saturating_sub(1);
            let lc = usize::try_from(level_count).unwrap_or(0);
            let grid = level_count.div_ceil(DEFAULT_BLOCK_DIM).max(1);
            GpuLaunch::new(
                &self.stream,
                &self.aabb_merge,
                &super::GALAXY_LBVH_AABB_MERGE_DESCRIPTOR,
            )
            .const_u32(left, n_int)
            .const_u32(right, n_int)
            .mut_f64(aabb_min.0, nn)
            .mut_f64(aabb_min.1, nn)
            .mut_f64(aabb_min.2, nn)
            .mut_f64(aabb_max.0, nn)
            .mut_f64(aabb_max.1, nn)
            .mut_f64(aabb_max.2, nn)
            .mut_f64(com.0, nn)
            .mut_f64(com.1, nn)
            .mut_f64(com.2, nn)
            .mut_f64(node_mass, nn)
            .const_u32(level_nodes, lc)
            .u32(&level_count)
            .u32(&n)
            .launch_1d(grid, DEFAULT_BLOCK_DIM)
        }
    }
}

#[cfg(feature = "cuda")]
pub use live::{
    GpuGalaxySolver, GpuLbvhBuilder, GpuTreeSphRunner, GpuTreeSphSolver,
    GpuVolrtRenderer, GpuVolrtScene,
};

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_mc_cuda::launch::{parse_cu_entry_points, strip_cu_comments};
    use atome_mc_kernel::error::McError;

    #[test]
    fn galaxy_nbody_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !GALAXY_NBODY_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "galaxy_nbody.cu must be header-free"
        );
        let stripped = strip_cu_comments(GALAXY_NBODY_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "galaxy_nbody.cu must not use atomicAdd"
        );
        assert!(
            !stripped.contains("atan2"),
            "galaxy_nbody.cu must not use atan2"
        );
        assert!(
            !stripped.contains("powf"),
            "galaxy_nbody.cu must not use powf"
        );
        let faial_open = GALAXY_NBODY_SRC.matches("/*@").count();
        let faial_close = GALAXY_NBODY_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 3);

        let parsed = parse_cu_entry_points(GALAXY_NBODY_SRC)?;
        assert_eq!(parsed.len(), GALAXY_DESCRIPTORS.len());
        for ((name, params), desc) in parsed.iter().zip(&GALAXY_DESCRIPTORS) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[test]
    fn galaxy_tree_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !GALAXY_TREE_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "galaxy_tree.cu must be header-free"
        );
        let stripped = strip_cu_comments(GALAXY_TREE_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "galaxy_tree.cu must not use atomicAdd"
        );
        assert!(
            !stripped.contains("atan2"),
            "galaxy_tree.cu must not use atan2"
        );
        assert!(
            !stripped.contains("powf"),
            "galaxy_tree.cu must not use powf"
        );
        let faial_open = GALAXY_TREE_SRC.matches("/*@").count();
        let faial_close = GALAXY_TREE_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 1);

        let parsed = parse_cu_entry_points(GALAXY_TREE_SRC)?;
        assert_eq!(parsed.len(), 2);
        let (name, params) = parsed
            .first()
            .ok_or_else(|| McError::Launch("no entry point in galaxy_tree.cu".into()))?;
        assert_eq!(name, GALAXY_TREE_ACCEL_DESCRIPTOR.name);
        assert_eq!(params.as_slice(), GALAXY_TREE_ACCEL_DESCRIPTOR.params);
        let (name2, params2) = parsed.get(1).ok_or_else(|| {
            McError::Launch("missing quad entry point in galaxy_tree.cu".into())
        })?;
        assert_eq!(name2, GALAXY_TREE_ACCEL_QUAD_F32_DESCRIPTOR.name);
        assert_eq!(
            params2.as_slice(),
            GALAXY_TREE_ACCEL_QUAD_F32_DESCRIPTOR.params
        );
        Ok(())
    }

    #[test]
    fn galaxy_sph_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !GALAXY_SPH_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "galaxy_sph.cu must be header-free"
        );
        let stripped = strip_cu_comments(GALAXY_SPH_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "galaxy_sph.cu must not use atomicAdd"
        );
        assert!(
            !stripped.contains("atan2"),
            "galaxy_sph.cu must not use atan2"
        );
        assert!(
            !stripped.contains("powf"),
            "galaxy_sph.cu must not use powf"
        );
        let faial_open = GALAXY_SPH_SRC.matches("/*@").count();
        let faial_close = GALAXY_SPH_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 4);

        let parsed = parse_cu_entry_points(GALAXY_SPH_SRC)?;
        assert_eq!(parsed.len(), 5);
        let expected = [
            &GALAXY_SPH_DENSITY_H_DESCRIPTOR,
            &GALAXY_SPH_FORCES_DESCRIPTOR,
            &GALAXY_SPH_COOL_SFR_DESCRIPTOR,
            &GALAXY_KDK_HYDRO_STEP_DESCRIPTOR,
            &GALAXY_KDK_HYDRO_CLOSE_DESCRIPTOR,
        ];
        for ((name, params), desc) in parsed.iter().zip(&expected) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[test]
    fn galaxy_volrt_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !GALAXY_VOLRT_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "galaxy_volrt.cu must be header-free"
        );
        let stripped = strip_cu_comments(GALAXY_VOLRT_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "galaxy_volrt.cu must not use atomicAdd"
        );
        assert!(
            !stripped.contains("atan2"),
            "galaxy_volrt.cu must not use atan2"
        );
        assert!(
            !stripped.contains("powf"),
            "galaxy_volrt.cu must not use powf"
        );
        let faial_open = GALAXY_VOLRT_SRC.matches("/*@").count();
        let faial_close = GALAXY_VOLRT_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 8);

        let parsed = parse_cu_entry_points(GALAXY_VOLRT_SRC)?;
        assert_eq!(parsed.len(), 8);
        for ((name, params), desc) in parsed.iter().zip(&GALAXY_VOLRT_DESCRIPTORS) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[test]
    fn galaxy_lbvh_build_cu_matches_descriptor_and_faial_contract() -> Result<(), McError>
    {
        assert!(
            !GALAXY_LBVH_BUILD_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "galaxy_lbvh_build.cu must be header-free"
        );
        let stripped = strip_cu_comments(GALAXY_LBVH_BUILD_SRC);
        assert!(
            !stripped.contains("atomicAdd"),
            "galaxy_lbvh_build.cu must not use atomicAdd"
        );
        assert!(
            !stripped.contains("atan2"),
            "galaxy_lbvh_build.cu must not use atan2"
        );
        assert!(
            !stripped.contains("powf"),
            "galaxy_lbvh_build.cu must not use powf"
        );
        let faial_open = GALAXY_LBVH_BUILD_SRC.matches("/*@").count();
        let faial_close = GALAXY_LBVH_BUILD_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 21);

        let parsed = parse_cu_entry_points(GALAXY_LBVH_BUILD_SRC)?;
        assert_eq!(parsed.len(), GALAXY_LBVH_BUILD_DESCRIPTORS.len());
        for ((name, params), desc) in parsed.iter().zip(&GALAXY_LBVH_BUILD_DESCRIPTORS) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and CPU vs GPU parity metrics"
    )]
    #[test]
    fn gpu_galaxy_nbody_matches_cpu_parity() -> Result<(), McError> {
        use crate::gravity::compute_conservation;
        use crate::ic::generate_parity_cluster;
        use crate::integrator::{initialize_accel, step_kdk};
        use crate::types::{SimParams, SolverKind};
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_galaxy_nbody_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_galaxy_nbody_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_galaxy_nbody_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_galaxy_nbody_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_galaxy_gpu_tests");
        let params = SimParams::default();
        let mut cpu = generate_parity_cluster(64, 0x6A1A_4701)?;
        let initial = cpu.clone();
        let mut gpu_state = initial.clone();
        let mut batch_state = initial.clone();

        initialize_accel(&mut cpu, &params, SolverKind::Direct)?;
        let mut solver = GpuGalaxySolver::new(&rt, &cache)?;
        solver.upload_state(&rt, &gpu_state)?;
        solver.initialize_accel(&rt, &params)?;

        let mut last_gpu_e = 0.0_f64;
        for _ in 0..8 {
            step_kdk(&mut cpu, &params, SolverKind::Direct)?;
            last_gpu_e = solver.step_kdk(&rt, &params)?;
        }
        solver.download_state(&rt, &mut gpu_state)?;

        solver.upload_state(&rt, &initial)?;
        solver.initialize_accel(&rt, &params)?;
        let batch_e = solver.step_kdk_n(&rt, &params, 8)?;
        solver.download_state(&rt, &mut batch_state)?;

        let report = compute_conservation(&cpu)?;
        let mut max_pos_diff = 0.0_f64;
        for ((&cx, &cy), (&gx, &gy)) in cpu
            .x
            .iter()
            .zip(&cpu.y)
            .zip(gpu_state.x.iter().zip(&gpu_state.y))
        {
            max_pos_diff = max_pos_diff.max((cx - gx).abs()).max((cy - gy).abs());
        }
        let e_diff = (report.total_energy - last_gpu_e).abs();
        eprintln!(
            "GALAXY_GPU_PARITY max_pos_diff={max_pos_diff:.3e} e_diff={e_diff:.3e}"
        );
        assert!(max_pos_diff <= 1.0e-12);
        assert!(e_diff <= 1.0e-12);
        assert_eq!(last_gpu_e.to_bits(), batch_e.to_bits());
        for ((&gx, &gy), (&bx, &by)) in gpu_state
            .x
            .iter()
            .zip(&gpu_state.y)
            .zip(batch_state.x.iter().zip(&batch_state.y))
        {
            assert_eq!(gx.to_bits(), bx.to_bits());
            assert_eq!(gy.to_bits(), by.to_bits());
        }
        for (&gz, &bz) in gpu_state.z.iter().zip(&batch_state.z) {
            assert_eq!(gz.to_bits(), bz.to_bits());
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and tree/SPH CPU vs GPU parity"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies galaxy_tree.cu and galaxy_sph.cu end-to-end on live GPU"
    )]
    #[test]
    fn gpu_galaxy_tree_sph_matches_cpu_parity() -> Result<(), McError> {
        use crate::ic::generate_parity_cluster;
        use crate::lbvh::FlatLbvH;
        use crate::sph::{
            apply_sph_cool_sfr, build_h_by_particle, compute_sph_density_h,
            compute_sph_hydro_forces,
        };
        use crate::types::{GasState, ParticleKind, SphParams};
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_galaxy_tree_sph_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_galaxy_tree_sph_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_galaxy_tree_sph_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_galaxy_tree_sph_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_tree_sph_gpu_tests");
        let solver = GpuTreeSphSolver::new(&rt, &cache)?;
        let s = rt.default_stream();

        let n = 64_usize;
        let mut cpu = generate_parity_cluster(n, 0x5350_4801)?;
        for (i, k) in cpu.kind.iter_mut().enumerate() {
            *k = if i % 2 == 0 {
                ParticleKind::GasNebula
            } else {
                ParticleKind::DiskStar
            };
        }
        let mut tree = FlatLbvH::build(&cpu)?;
        let g_const = 1.0_f64;
        let eps2 = 0.01_f64;
        let theta = 0.5_f64;
        tree.compute_accel(&mut cpu, g_const, eps2, theta);

        let mut gas_tmp = GasState::default();
        gas_tmp.rebuild_index_maps(&cpu);
        let ng = gas_tmp.gas_indices.len();
        let mut gas = GasState::zeros(ng);
        gas.u_int.fill(0.05);
        gas.dust_frac.fill(0.015);
        gas.gas_indices = gas_tmp.gas_indices;
        gas.particle_to_gas = gas_tmp.particle_to_gas;
        let sph_p = SphParams::default();
        let h_init = vec![1.0_f64; ng];
        gas.h_smooth.clone_from(&h_init);
        compute_sph_density_h(&cpu, &mut gas, &tree, &sph_p)?;
        let mut h_by_p = Vec::new();
        build_h_by_particle(n, &gas, &mut h_by_p);
        tree.propagate_max_h_smooth(&h_by_p);
        let (mut c_fx, mut c_fy, mut c_fz, mut c_du) =
            (vec![0.0; ng], vec![0.0; ng], vec![0.0; ng], vec![0.0; ng]);
        compute_sph_hydro_forces(
            &cpu, &gas, &tree, &sph_p, &mut c_fx, &mut c_fy, &mut c_fz, &mut c_du,
        )?;
        let mut c_gas_cool = gas.clone();
        c_gas_cool.du_dt.clone_from(&c_du);
        apply_sph_cool_sfr(&mut c_gas_cool, &sph_p, 0.01)?;

        let n_u32 = u32::try_from(n).unwrap_or(0);
        let ng_u32 = u32::try_from(ng).unwrap_or(0);
        let gas_idx_u32 = gas.gas_indices.clone();
        let p2g_u32 = gas.particle_to_gas.clone();
        let kind_u8: Vec<u8> = cpu
            .kind
            .iter()
            .map(|k| match k {
                ParticleKind::DarkMatter => 0,
                ParticleKind::Bulge => 1,
                ParticleKind::DiskStar => 2,
                ParticleKind::GasNebula => 3,
                ParticleKind::Smbh => 4,
            })
            .collect();

        let d_x = rt.htod(&s, &cpu.x)?;
        let d_y = rt.htod(&s, &cpu.y)?;
        let d_z = rt.htod(&s, &cpu.z)?;
        let d_vx = rt.htod(&s, &cpu.vx)?;
        let d_vy = rt.htod(&s, &cpu.vy)?;
        let d_vz = rt.htod(&s, &cpu.vz)?;
        let d_m = rt.htod(&s, &cpu.mass)?;
        let d_k = rt.htod(&s, &kind_u8)?;
        let d_gi = rt.htod(&s, &gas_idx_u32)?;
        let d_p2g = rt.htod(&s, &p2g_u32)?;
        let d_nl = rt.htod(&s, &tree.left)?;
        let d_ns = rt.htod(&s, &tree.skip_index)?;
        let d_nm = rt.htod(&s, &tree.mass)?;
        let d_ncx = rt.htod(&s, &tree.com_x)?;
        let d_ncy = rt.htod(&s, &tree.com_y)?;
        let d_ncz = rt.htod(&s, &tree.com_z)?;
        let d_nminx = rt.htod(&s, &tree.aabb_min_x)?;
        let d_nminy = rt.htod(&s, &tree.aabb_min_y)?;
        let d_nminz = rt.htod(&s, &tree.aabb_min_z)?;
        let d_nmaxx = rt.htod(&s, &tree.aabb_max_x)?;
        let d_nmaxy = rt.htod(&s, &tree.aabb_max_y)?;
        let d_nmaxz = rt.htod(&s, &tree.aabb_max_z)?;
        let d_nls = rt.htod(&s, &tree.leaf_start)?;
        let d_nlc = rt.htod(&s, &tree.leaf_count)?;
        let d_si = rt.htod(&s, &tree.sorted_indices)?;
        let d_nmh = rt.htod(&s, &tree.max_h_smooth)?;

        let mut d_ax = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_ay = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_az = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_pot = rt.alloc_zeros::<f64>(&s, n)?;
        solver.launch_tree_accel(
            &d_x,
            &d_y,
            &d_z,
            &d_m,
            &mut d_ax,
            &mut d_ay,
            &mut d_az,
            &mut d_pot,
            &d_nl,
            &d_ns,
            &d_nm,
            (&d_ncx, &d_ncy, &d_ncz),
            (&d_nminx, &d_nminy, &d_nminz),
            (&d_nmaxx, &d_nmaxy, &d_nmaxz),
            &d_nls,
            &d_nlc,
            &d_si,
            g_const,
            eps2,
            theta,
            n_u32,
        )?;
        let g_ax = rt.dtoh(&s, &d_ax)?;
        let mut max_ax = 0.0_f64;
        for (&ca, &ga) in cpu.ax.iter().zip(&g_ax) {
            max_ax = max_ax.max((ca - ga).abs());
        }

        let mut d_rho = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_h = rt.htod(&s, &h_init)?;
        let mut d_u = rt.htod(&s, &vec![0.05_f64; ng])?;
        let mut d_div = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_curl = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_bf = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_p = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_cs = rt.alloc_zeros::<f64>(&s, ng)?;
        let gas_order_id: Vec<u32> = (0..ng_u32).collect();
        let d_go = rt.htod(&s, &gas_order_id)?;
        let d_hg = rt.htod(&s, &tree.has_gas)?;
        solver.launch_sph_density_h(
            &d_gi,
            &d_go,
            (&d_x, &d_y, &d_z),
            (&d_vx, &d_vy, &d_vz),
            &d_m,
            &d_k,
            &mut d_rho,
            &mut d_h,
            &d_u,
            &mut d_div,
            &mut d_curl,
            &mut d_bf,
            &mut d_p,
            &mut d_cs,
            &d_nl,
            &d_ns,
            &d_hg,
            (&d_nminx, &d_nminy, &d_nminz),
            (&d_nmaxx, &d_nmaxy, &d_nmaxz),
            &d_nls,
            &d_nlc,
            &d_si,
            (sph_p.gamma, sph_p.n_ngb_target, sph_p.h_min, 1.0, 100.0),
            ng_u32,
            n_u32,
        )?;
        let g_rho = rt.dtoh(&s, &d_rho)?;
        let mut max_rho = 0.0_f64;
        for (&cr, &gr) in gas.rho.iter().zip(&g_rho) {
            max_rho = max_rho.max((cr - gr).abs());
        }

        let mut d_fx = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_fy = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_fz = rt.alloc_zeros::<f64>(&s, ng)?;
        let mut d_du = rt.alloc_zeros::<f64>(&s, ng)?;
        solver.launch_sph_forces(
            &d_gi,
            &d_go,
            &d_p2g,
            (&d_x, &d_y, &d_z),
            (&d_vx, &d_vy, &d_vz),
            &d_m,
            &d_rho,
            &d_h,
            &d_p,
            &d_cs,
            &d_bf,
            &mut d_fx,
            &mut d_fy,
            &mut d_fz,
            &mut d_du,
            &d_nl,
            &d_ns,
            &d_hg,
            &d_nmh,
            (&d_nminx, &d_nminy, &d_nminz),
            (&d_nmaxx, &d_nmaxy, &d_nmaxz),
            &d_nls,
            &d_nlc,
            &d_si,
            (sph_p.alpha_visc, sph_p.beta_visc),
            ng_u32,
            n_u32,
        )?;
        let g_fx = rt.dtoh(&s, &d_fx)?;
        let mut max_fx = 0.0_f64;
        for (&cf, &gf) in c_fx.iter().zip(&g_fx) {
            max_fx = max_fx.max((cf - gf).abs());
        }

        let mut d_sfr = rt.alloc_zeros::<f64>(&s, ng)?;
        solver.launch_sph_cool_sfr(
            &d_rho,
            &mut d_u,
            &d_div,
            &mut d_sfr,
            sph_p.t_min,
            sph_p.t_warm,
            sph_p.t_cool,
            sph_p.rho_crit_sfr,
            sph_p.t_crit_sfr,
            sph_p.eps_sf,
            0.01,
            ng_u32,
        )?;
        let g_u = rt.dtoh(&s, &d_u)?;
        let mut max_u = 0.0_f64;
        for (&cu, &gu) in c_gas_cool.u_int.iter().zip(&g_u) {
            max_u = max_u.max((cu - gu).abs());
        }
        eprintln!(
            "TREE_SPH_GPU_PARITY max_ax={max_ax:.3e} max_rho={max_rho:.3e} \
             max_fx={max_fx:.3e} max_u={max_u:.3e}"
        );
        assert!(max_ax <= 1.0e-11);
        assert!(max_rho <= 1.0e-11);
        assert!(max_fx <= 1.0e-11);
        assert!(max_u <= 1.0e-11);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and VolRT CPU vs GPU parity"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies deposit, majorant, and Woodcock track kernels on GPU"
    )]
    #[test]
    fn gpu_galaxy_volrt_matches_cpu_parity() -> Result<(), McError> {
        use crate::ic::generate_parity_cluster;
        use crate::lbvh::FlatLbvH;
        use crate::sph::{build_h_by_particle, compute_sph_density_h};
        use crate::types::{GasState, ParticleKind, SphParams};
        use crate::volrt::{
            VoxelGrid, compute_voxel_majorants, deposit_to_single_grid,
            woodcock_track_grid,
        };
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};
        use atome_mc_kernel::rng::SplitMix64;

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_galaxy_volrt_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_galaxy_volrt_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_galaxy_volrt_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_galaxy_volrt_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_volrt_gpu_tests");
        let renderer = GpuVolrtRenderer::new(&rt, &cache)?;
        let s = rt.default_stream();

        let n = 64_usize;
        let mut state = generate_parity_cluster(n, 0x564F_4C52)?;
        for (i, k) in state.kind.iter_mut().enumerate() {
            *k = if i % 4 == 0 {
                ParticleKind::GasNebula
            } else if i % 4 == 1 {
                ParticleKind::Bulge
            } else {
                ParticleKind::DiskStar
            };
        }
        let mut tree = FlatLbvH::build(&state)?;
        let mut gas_tmp = GasState::default();
        gas_tmp.rebuild_index_maps(&state);
        let ng = gas_tmp.gas_indices.len();
        let mut gas = GasState::zeros(ng);
        gas.u_int.fill(0.05);
        gas.dust_frac.fill(0.2);
        gas.gas_indices = gas_tmp.gas_indices;
        gas.particle_to_gas = gas_tmp.particle_to_gas;
        compute_sph_density_h(&state, &mut gas, &tree, &SphParams::default())?;
        let mut h_by_p = Vec::new();
        build_h_by_particle(n, &gas, &mut h_by_p);
        tree.propagate_max_h_smooth(&h_by_p);

        let mut grid = VoxelGrid::zeros([8, 8, 8], [0.0; 3], [6.0; 3])?;
        deposit_to_single_grid(&state, &gas, &gas.particle_to_gas, &tree, &mut grid);
        compute_voxel_majorants(&mut grid);
        let mut rng = SplitMix64::from_state(0x1234_5678_9ABC_DEF0);
        let cpu_tr = woodcock_track_grid(
            &grid,
            [0.0, 0.0, -8.0],
            [0.0, 0.0, 1.0],
            20.0,
            &mut rng,
            false,
        )?;

        let nv = grid.kappa_dust.len();
        let nb = grid.block_sigma_max.len();
        let p2g_u32 = gas.particle_to_gas.clone();
        let kind_u8: Vec<u8> = state
            .kind
            .iter()
            .map(|k| match k {
                ParticleKind::DarkMatter => 0,
                ParticleKind::Bulge => 1,
                ParticleKind::DiskStar => 2,
                ParticleKind::GasNebula => 3,
                ParticleKind::Smbh => 4,
            })
            .collect();
        let d_x = rt.htod(&s, &state.x)?;
        let d_y = rt.htod(&s, &state.y)?;
        let d_z = rt.htod(&s, &state.z)?;
        let d_m = rt.htod(&s, &state.mass)?;
        let d_l = rt.htod(&s, &state.lum)?;
        let d_t = rt.htod(&s, &state.temp_k)?;
        let d_k = rt.htod(&s, &kind_u8)?;
        let d_p2g = rt.htod(&s, &p2g_u32)?;
        let d_gr = rt.htod(&s, &gas.rho)?;
        let d_gh = rt.htod(&s, &gas.h_smooth)?;
        let d_gd = rt.htod(&s, &gas.dust_frac)?;
        let d_gs = rt.htod(&s, &gas.sfr)?;
        let d_nl = rt.htod(&s, &tree.left)?;
        let d_ns = rt.htod(&s, &tree.skip_index)?;
        let d_nmh = rt.htod(&s, &tree.max_h_smooth)?;
        let d_nminx = rt.htod(&s, &tree.aabb_min_x)?;
        let d_nminy = rt.htod(&s, &tree.aabb_min_y)?;
        let d_nminz = rt.htod(&s, &tree.aabb_min_z)?;
        let d_nmaxx = rt.htod(&s, &tree.aabb_max_x)?;
        let d_nmaxy = rt.htod(&s, &tree.aabb_max_y)?;
        let d_nmaxz = rt.htod(&s, &tree.aabb_max_z)?;
        let d_nls = rt.htod(&s, &tree.leaf_start)?;
        let d_nlc = rt.htod(&s, &tree.leaf_count)?;
        let d_si = rt.htod(&s, &tree.sorted_indices)?;
        let mut d_kap = rt.alloc_zeros::<u32>(&s, nv)?;
        let mut d_jr = rt.alloc_zeros::<u32>(&s, nv)?;
        let mut d_jg = rt.alloc_zeros::<u32>(&s, nv)?;
        let mut d_jb = rt.alloc_zeros::<u32>(&s, nv)?;
        renderer.launch_deposit(
            (&d_x, &d_y, &d_z),
            &d_m,
            &d_l,
            &d_t,
            &d_k,
            &d_p2g,
            &d_gr,
            &d_gh,
            &d_gd,
            &d_gs,
            &mut d_kap,
            (&mut d_jr, &mut d_jg, &mut d_jb),
            &d_nl,
            &d_ns,
            &d_nmh,
            (&d_nminx, &d_nminy, &d_nminz),
            (&d_nmaxx, &d_nmaxy, &d_nmaxz),
            &d_nls,
            &d_nlc,
            &d_si,
            [0.0; 3],
            [6.0; 3],
            (8, 8, 8),
            u32::try_from(ng).unwrap_or(0),
            u32::try_from(n).unwrap_or(0),
            u32::try_from(nv).unwrap_or(0),
        )?;
        let mut d_bs = rt.alloc_zeros::<f64>(&s, nb)?;
        renderer.launch_majorant(
            &d_kap,
            &mut d_bs,
            (8, 8, 8),
            (1, 1),
            u32::try_from(nb).unwrap_or(0),
        )?;
        let d_ox = rt.htod(&s, &[0.0_f64])?;
        let d_oy = rt.htod(&s, &[0.0_f64])?;
        let d_oz = rt.htod(&s, &[-8.0_f64])?;
        let d_dx = rt.htod(&s, &[0.0_f64])?;
        let d_dy = rt.htod(&s, &[0.0_f64])?;
        let d_dz = rt.htod(&s, &[1.0_f64])?;
        let mut d_rr = rt.alloc_zeros::<f64>(&s, 1)?;
        let mut d_rg = rt.alloc_zeros::<f64>(&s, 1)?;
        let mut d_rb = rt.alloc_zeros::<f64>(&s, 1)?;
        let mut d_tr = rt.alloc_zeros::<f64>(&s, 1)?;
        let mut d_tg = rt.alloc_zeros::<f64>(&s, 1)?;
        let mut d_tb = rt.alloc_zeros::<f64>(&s, 1)?;
        let mut d_rng = rt.htod(&s, &[0x1234_5678_9ABC_DEF0_u64])?;
        renderer.launch_track(
            (&d_ox, &d_oy, &d_oz),
            (&d_dx, &d_dy, &d_dz),
            (&mut d_rr, &mut d_rg, &mut d_rb),
            (&mut d_tr, &mut d_tg, &mut d_tb),
            &mut d_rng,
            &d_kap,
            (&d_jr, &d_jg, &d_jb),
            &d_bs,
            [0.0; 3],
            [6.0; 3],
            (8, 8, 8),
            (1, 1, 1),
            20.0,
            0,
            1,
        )?;
        let g_kap = rt.dtoh(&s, &d_kap)?;
        let g_bs = rt.dtoh(&s, &d_bs)?;
        let g_tr = rt.dtoh(&s, &d_tr)?;
        let mut max_kap = 0.0_f64;
        for (&ck, &gk) in grid.kappa_dust.iter().zip(&g_kap) {
            max_kap = max_kap.max(f64::from((ck - f32::from_bits(gk)).abs()));
        }
        let max_bs = grid
            .block_sigma_max
            .iter()
            .zip(&g_bs)
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let tr_diff =
            (g_tr.first().copied().unwrap_or(0.0) - cpu_tr.transmittance[0]).abs();
        eprintln!(
            "VOLRT_GPU_PARITY max_kap={max_kap:.3e} max_bs={max_bs:.3e} \
             tr_diff={tr_diff:.3e}"
        );
        assert!(max_kap <= 1.0e-6);
        assert!(max_bs <= 1.0e-11);
        assert!(tr_diff <= 1.0e-11);

        // Verify galaxy_volrt_render_nested against CPU render_volrt_tile_raw.
        let cam = crate::render::GalaxyCamera {
            width: 16,
            height: 12,
            distance: 20.0,
            azimuth: 0.4,
            elevation: 0.7,
            fov_y_rad: 0.72,
            exposure: 1.0,
            show_dark_matter: false,
            show_background: false,
            hii_scale: 1.0,
        };
        let mut ngrid = crate::volrt::NestedVoxelGrid::with_preset(
            crate::volrt::VolRtGridPreset::Tiny,
            [0.0; 3],
        )?;
        crate::volrt::deposit_particles_to_grid(&state, &gas, &tree, &mut ngrid)?;
        let (cpu_rad, _cpu_tau) =
            crate::volrt::render_volrt_tile_raw(&ngrid, &cam, 0, cam.height, 0x564F_4C52);
        let (g_scene, _tim) = GpuVolrtScene::upload_and_deposit(
            &rt,
            &renderer,
            &state,
            &gas,
            &tree,
            crate::volrt::VolRtGridPreset::Tiny,
        )?;
        let (gpu_img, _gpu_tau, _ms) =
            g_scene.render_tile_raw(&rt, &renderer, &cam, 0, cam.height, 0x564F_4C52)?;
        let mut max_nr = 0.0_f64;
        for (c, g) in cpu_rad.iter().zip(&gpu_img.rgb_f32) {
            max_nr = max_nr.max((c[0] - f64::from(g[0])).abs());
            max_nr = max_nr.max((c[1] - f64::from(g[1])).abs());
            max_nr = max_nr.max((c[2] - f64::from(g[2])).abs());
        }
        eprintln!("VOLRT_NESTED_GPU_PARITY max_diff={max_nr:.3e}");
        assert!(max_nr <= 1.0e-5);

        // Verify galaxy_volrt_agn_pass against CPU eval_agn_ray + lensing.
        let agn = crate::agn::AgnParams::quasar(true);
        let lens = crate::agn::StrongLensParams::cluster();
        let agn_u = agn.pack_f64();
        let lens_u = lens.pack_f64();
        let basis = crate::volrt::volrt_camera_basis(&cam);
        let cam_arr = [
            basis.eye[0],
            basis.eye[1],
            basis.eye[2],
            basis.fwd[0],
            basis.fwd[1],
            basis.fwd[2],
            basis.right[0],
            basis.right[1],
            basis.right[2],
            basis.up[0],
            basis.up[1],
            basis.up[2],
            basis.half_w,
            basis.half_h,
            basis.max_dist,
            cam.exposure,
        ];
        let np_a = cam.width * cam.height;
        let d_cam_a = rt.htod(&s, &cam_arr)?;
        let d_agn_a = rt.htod(&s, &agn_u)?;
        let d_lens_a = rt.htod(&s, &lens_u)?;
        let d_tau_z = rt.alloc_zeros::<f64>(&s, np_a)?;
        let mut d_or = rt.alloc_zeros::<f64>(&s, np_a)?;
        let mut d_og = rt.alloc_zeros::<f64>(&s, np_a)?;
        let mut d_ob = rt.alloc_zeros::<f64>(&s, np_a)?;
        renderer.launch_agn_pass(
            &d_cam_a,
            &d_agn_a,
            &d_lens_a,
            (&d_tau_z, &d_tau_z, &d_tau_z),
            (&mut d_or, &mut d_og, &mut d_ob),
            (
                u32::try_from(cam.width).unwrap_or(1),
                u32::try_from(cam.height).unwrap_or(1),
                0,
                u32::try_from(cam.height).unwrap_or(1),
            ),
        )?;
        let h_or = rt.dtoh(&s, &d_or)?;
        let h_og = rt.dtoh(&s, &d_og)?;
        let h_ob = rt.dtoh(&s, &d_ob)?;
        let mut max_agn = 0.0_f64;
        for gy in 0..cam.height {
            for lx in 0..cam.width {
                let dir =
                    crate::volrt::volrt_ray_dir(&basis, lx, gy, cam.width, cam.height);
                let a_rgb = crate::agn::eval_agn_ray_packed(
                    &agn_u,
                    basis.eye,
                    dir,
                    basis.max_dist,
                    [0.0; 3],
                );
                let l_rgb = crate::agn::eval_strong_lens_arcs(
                    &lens_u,
                    basis.eye,
                    dir,
                    basis.right,
                    basis.up,
                    basis.fwd,
                );
                let idx = gy * cam.width + lx;
                let er = (a_rgb[0] + l_rgb[0]) * cam.exposure;
                let eg = (a_rgb[1] + l_rgb[1]) * cam.exposure;
                let eb = (a_rgb[2] + l_rgb[2]) * cam.exposure;
                max_agn = max_agn.max((er - h_or.get(idx).copied().unwrap_or(0.0)).abs());
                max_agn = max_agn.max((eg - h_og.get(idx).copied().unwrap_or(0.0)).abs());
                max_agn = max_agn.max((eb - h_ob.get(idx).copied().unwrap_or(0.0)).abs());
            }
        }
        eprintln!("VOLRT_AGN_GPU_PARITY max_diff={max_agn:.3e}");
        assert!(max_agn <= 1.0e-10);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and LBVH build CPU vs GPU parity"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies all 4 galaxy_lbvh_build.cu kernels on live GPU"
    )]
    #[test]
    fn gpu_galaxy_lbvh_build_matches_cpu_parity() -> Result<(), McError> {
        use crate::ic::generate_parity_cluster;
        use crate::lbvh::{
            FlatLbvH, build_karras_aabbs_cpu, build_karras_topology_cpu,
            compute_karras_levels_cpu, morton_codes_cpu,
        };
        use atome_astro_kernel::morton::MORTON_MAX_COORD;
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_galaxy_lbvh_build_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_galaxy_lbvh_build_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_galaxy_lbvh_build_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_galaxy_lbvh_build_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_lbvh_build_gpu_tests");
        let builder = GpuLbvhBuilder::new(&rt, &cache)?;
        let s = rt.default_stream();

        let n = 64_usize;
        let state = generate_parity_cluster(n, 0x6A1A_4701)?;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for ((&px, &py), &pz) in state.x.iter().zip(&state.y).zip(&state.z) {
            min_x = min_x.min(px);
            min_y = min_y.min(py);
            min_z = min_z.min(pz);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
            max_z = max_z.max(pz);
        }
        let span = (max_x - min_x)
            .max(max_y - min_y)
            .max(max_z - min_z)
            .max(1.0e-12);
        let scale = f64::from(MORTON_MAX_COORD) / span;
        let cpu_codes =
            morton_codes_cpu(&state.x, &state.y, &state.z, [min_x, min_y, min_z], scale);
        let ref_tree = FlatLbvH::build(&state)?;
        let (cpu_l, cpu_r) = build_karras_topology_cpu(&ref_tree.sorted_codes)?;
        let levels = compute_karras_levels_cpu(n, &cpu_l, &cpu_r)?;
        let cpu_data =
            build_karras_aabbs_cpu(&state, &ref_tree.sorted_indices, &cpu_l, &cpu_r)?;

        let n_u32 = u32::try_from(n).unwrap_or(0);
        let n_int = n - 1;
        let nn = 2 * n - 1;
        let d_x = rt.htod(&s, &state.x)?;
        let d_y = rt.htod(&s, &state.y)?;
        let d_z = rt.htod(&s, &state.z)?;
        let d_m = rt.htod(&s, &state.mass)?;
        let mut d_codes = rt.alloc_zeros::<u64>(&s, n)?;
        builder.launch_morton_codes(
            (&d_x, &d_y, &d_z),
            &mut d_codes,
            [min_x, min_y, min_z],
            scale,
            n_u32,
        )?;
        let g_codes = rt.dtoh(&s, &d_codes)?;
        assert_eq!(g_codes, cpu_codes);

        let d_sc = rt.htod(&s, &ref_tree.sorted_codes)?;
        let d_si = rt.htod(&s, &ref_tree.sorted_indices)?;
        let mut d_l = rt.alloc_zeros::<u32>(&s, n_int)?;
        let mut d_r = rt.alloc_zeros::<u32>(&s, n_int)?;
        builder.launch_karras_ranges(&d_sc, &mut d_l, &mut d_r, n_u32)?;
        let g_l = rt.dtoh(&s, &d_l)?;
        let g_r = rt.dtoh(&s, &d_r)?;
        assert_eq!(g_l, cpu_l);
        assert_eq!(g_r, cpu_r);

        let mut d_minx = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_miny = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_minz = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_maxx = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_maxy = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_maxz = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_cx = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_cy = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_cz = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_nm = rt.alloc_zeros::<f64>(&s, nn)?;
        builder.launch_aabb_leaf(
            (&d_x, &d_y, &d_z),
            &d_m,
            &d_si,
            (&mut d_minx, &mut d_miny, &mut d_minz),
            (&mut d_maxx, &mut d_maxy, &mut d_maxz),
            (&mut d_cx, &mut d_cy, &mut d_cz),
            &mut d_nm,
            n_u32,
        )?;
        for lvl in &levels {
            let d_lvl = rt.htod(&s, lvl)?;
            let lc = u32::try_from(lvl.len()).unwrap_or(0);
            builder.launch_aabb_merge(
                &d_l,
                &d_r,
                (&mut d_minx, &mut d_miny, &mut d_minz),
                (&mut d_maxx, &mut d_maxy, &mut d_maxz),
                (&mut d_cx, &mut d_cy, &mut d_cz),
                &mut d_nm,
                &d_lvl,
                lc,
                n_u32,
            )?;
        }
        let g_cx = rt.dtoh(&s, &d_cx)?;
        let g_nm = rt.dtoh(&s, &d_nm)?;
        let mut max_diff = 0.0_f64;
        for (&a, &b) in cpu_data.com_x.iter().zip(&g_cx) {
            max_diff = max_diff.max((a - b).abs());
        }
        for (&a, &b) in cpu_data.node_mass.iter().zip(&g_nm) {
            max_diff = max_diff.max((a - b).abs());
        }
        eprintln!("LBVH_BUILD_GPU_PARITY codes=0ULP topo=exact max_diff={max_diff:.3e}");
        assert!(max_diff <= 1.0e-12);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and resident LBVH parity"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies resident LBVH build, gas order, max_h, and gravity"
    )]
    #[test]
    fn gpu_galaxy_lbvh_resident_matches_cpu_parity() -> Result<(), McError> {
        use crate::ic::generate_parity_cluster;
        use crate::lbvh::FlatLbvH;
        use crate::sph::{build_h_by_particle, compute_sph_density_h};
        use crate::types::{GasState, ParticleKind, SphParams};
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};

        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_galaxy_lbvh_resident_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_galaxy_lbvh_resident_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_galaxy_lbvh_resident_matches_cpu_parity: init failed: {e}"
                );
                eprintln!(
                    "[gpu-test] gpu_galaxy_lbvh_resident_matches_cpu_parity: skipped"
                );
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_lbvh_res_gpu_tests");
        let mut runner = GpuTreeSphRunner::new(&rt, &cache)?;
        let s = rt.default_stream();

        let n = 128_usize;
        let mut state = generate_parity_cluster(n, 0x4C42_5648)?;
        for (i, k) in state.kind.iter_mut().enumerate() {
            *k = if i % 3 == 0 {
                ParticleKind::GasNebula
            } else {
                ParticleKind::DiskStar
            };
        }
        let mut cpu_tree = FlatLbvH::build(&state)?;
        let mut gas_tmp = GasState::default();
        gas_tmp.rebuild_index_maps(&state);
        let ng = gas_tmp.gas_indices.len();
        let mut gas = GasState::zeros(ng);
        gas.u_int.fill(0.05);
        gas.gas_indices = gas_tmp.gas_indices;
        gas.particle_to_gas = gas_tmp.particle_to_gas;
        compute_sph_density_h(&state, &mut gas, &cpu_tree, &SphParams::default())?;
        let mut h_by_p = Vec::new();
        build_h_by_particle(n, &gas, &mut h_by_p);
        cpu_tree.propagate_max_h_smooth(&h_by_p);
        cpu_tree.compute_accel(&mut state, 1.0, 0.01, 0.0);

        let n_u32 = u32::try_from(n).unwrap_or(0);
        let ng_u32 = u32::try_from(ng).unwrap_or(0);
        let nn = 2 * n - 1;
        let kind_u8: Vec<u8> = state
            .kind
            .iter()
            .map(|k| match k {
                ParticleKind::DarkMatter => 0,
                ParticleKind::Bulge => 1,
                ParticleKind::DiskStar => 2,
                ParticleKind::GasNebula => 3,
                ParticleKind::Smbh => 4,
            })
            .collect();
        let d_x = rt.htod(&s, &state.x)?;
        let d_y = rt.htod(&s, &state.y)?;
        let d_z = rt.htod(&s, &state.z)?;
        let d_m = rt.htod(&s, &state.mass)?;
        let d_k = rt.htod(&s, &kind_u8)?;
        let d_p2g = rt.htod(&s, &gas.particle_to_gas)?;
        let d_h = rt.htod(&s, &gas.h_smooth)?;
        let mut d_si = rt.alloc_zeros::<u32>(&s, n)?;
        let mut d_go = rt.alloc_zeros::<u32>(&s, n)?;
        let mut d_nl = rt.alloc_zeros::<u32>(&s, nn)?;
        let mut d_ns = rt.alloc_zeros::<u32>(&s, nn)?;
        let mut d_nls = rt.alloc_zeros::<u32>(&s, nn)?;
        let mut d_nlc = rt.alloc_zeros::<u32>(&s, nn)?;
        let mut d_minx = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_miny = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_minz = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_maxx = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_maxy = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_maxz = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_cx = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_cy = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_cz = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_nm = rt.alloc_zeros::<f64>(&s, nn)?;
        let mut d_hg = rt.alloc_zeros::<u32>(&s, nn)?;
        let mut d_mh = rt.alloc_zeros::<f64>(&s, nn)?;

        let (_span, md) = runner.builder.build_resident(
            &rt,
            (&d_x, &d_y, &d_z),
            &d_m,
            &d_k,
            &d_p2g,
            &d_h,
            &mut d_si,
            &mut d_nl,
            &mut d_ns,
            &mut d_nls,
            &mut d_nlc,
            (&mut d_minx, &mut d_miny, &mut d_minz),
            (&mut d_maxx, &mut d_maxy, &mut d_maxz),
            (&mut d_cx, &mut d_cy, &mut d_cz),
            &mut d_nm,
            &mut d_hg,
            &mut d_mh,
            ng_u32,
            n_u32,
        )?;
        runner.builder.update_max_h_resident(
            &d_si, &d_p2g, &d_h, &d_nl, &mut d_mh, md, ng_u32, n_u32,
        )?;
        runner
            .builder
            .build_morton_gas_order(&rt, &d_si, &d_p2g, &mut d_go, ng_u32, n_u32)?;

        let g_nm = rt.dtoh(&s, &d_nm)?;
        let g_cx = rt.dtoh(&s, &d_cx)?;
        let g_hg = rt.dtoh(&s, &d_hg)?;
        let g_mh = rt.dtoh(&s, &d_mh)?;
        let r_nm = g_nm.first().copied().unwrap_or(f64::NAN);
        let c_nm = cpu_tree.mass.first().copied().unwrap_or(f64::INFINITY);
        let r_cx = g_cx.first().copied().unwrap_or(f64::NAN);
        let c_cx = cpu_tree.com_x.first().copied().unwrap_or(f64::INFINITY);
        let r_hg = g_hg.first().copied().unwrap_or(99);
        let c_hg = cpu_tree.has_gas.first().copied().unwrap_or(88);
        let r_mh = g_mh.first().copied().unwrap_or(f64::NAN);
        let c_mh = cpu_tree
            .max_h_smooth
            .first()
            .copied()
            .unwrap_or(f64::INFINITY);
        assert!((r_nm - c_nm).abs() <= 1.0e-12);
        assert!((r_cx - c_cx).abs() <= 1.0e-12);
        assert_eq!(r_hg, c_hg);
        assert!((r_mh - c_mh).abs() <= 1.0e-12);

        let g_go = rt.dtoh(&s, &d_go)?;
        let mut seen = vec![false; ng];
        for &gi in g_go.get(..ng).unwrap_or(&[]) {
            let idx = usize::try_from(gi).unwrap_or(ng);
            let slot = seen
                .get_mut(idx)
                .ok_or_else(|| McError::Launch("gas_order index out of range".into()))?;
            assert!(!*slot);
            *slot = true;
        }

        let mut d_ax = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_ay = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_az = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_pot = rt.alloc_zeros::<f64>(&s, n)?;
        runner.solver.launch_tree_accel(
            &d_x,
            &d_y,
            &d_z,
            &d_m,
            &mut d_ax,
            &mut d_ay,
            &mut d_az,
            &mut d_pot,
            &d_nl,
            &d_ns,
            &d_nm,
            (&d_cx, &d_cy, &d_cz),
            (&d_minx, &d_miny, &d_minz),
            (&d_maxx, &d_maxy, &d_maxz),
            &d_nls,
            &d_nlc,
            &d_si,
            1.0,
            0.01,
            0.0,
            n_u32,
        )?;
        let g_ax = rt.dtoh(&s, &d_ax)?;
        let max_ax = state
            .ax
            .iter()
            .zip(&g_ax)
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        eprintln!("LBVH_RESIDENT_GPU_PARITY max_ax={max_ax:.3e}");
        assert!(max_ax <= 1.0e-11);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::print_stderr,
        reason = "GPU test logs graceful skips and quadrupole CPU vs GPU parity"
    )]
    #[test]
    fn gpu_galaxy_quad_f32_matches_cpu_parity() -> Result<(), McError> {
        use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};
        use crate::lbvh::{CompactParticlesF32, CompactQuadLbvh, FlatLbvH};
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache, cuda_libraries_present};
        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(
                !require,
                "gpu_galaxy_quad_f32_matches_cpu_parity: GPU required but absent"
            );
            eprintln!("[gpu-test] gpu_galaxy_quad_f32_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(r) => r,
            Err(e) if !require => {
                eprintln!("skip gpu_galaxy_quad_f32_matches_cpu_parity: {e}");
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_galaxy_quad_test");
        let runner = GpuTreeSphRunner::new(&rt, &cache)?;
        let s = rt.default_stream();
        let state = generate_galaxy(&GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 128,
            seed: 0x51AA_0032,
        })?;
        let cpu_tree = FlatLbvH::build(&state)?;
        let cp = CompactParticlesF32::from_state(&state);
        let cq = CompactQuadLbvh::from_flat_lbvh(&cpu_tree);
        let (c_ax, _c_ay, _c_az, _c_pot, _op) =
            cq.eval_gravity_quad_f32(&cp, 1.0, 0.01, 0.65);

        let n = state.len();
        let n_u32 = u32::try_from(n).unwrap_or(0);
        let d_xf = rt.htod(&s, &cp.x)?;
        let d_yf = rt.htod(&s, &cp.y)?;
        let d_zf = rt.htod(&s, &cp.z)?;
        let d_mf = rt.htod(&s, &cp.mass)?;
        let d_nl = rt.htod(&s, &cq.left)?;
        let d_ns = rt.htod(&s, &cq.skip_index)?;
        let d_nls = rt.htod(&s, &cq.leaf_start)?;
        let d_nlc = rt.htod(&s, &cq.leaf_count)?;
        let d_si = rt.htod(&s, &cq.sorted_indices)?;
        let d_minx = rt.htod(&s, &cq.aabb_min_x)?;
        let d_miny = rt.htod(&s, &cq.aabb_min_y)?;
        let d_minz = rt.htod(&s, &cq.aabb_min_z)?;
        let d_maxx = rt.htod(&s, &cq.aabb_max_x)?;
        let d_maxy = rt.htod(&s, &cq.aabb_max_y)?;
        let d_maxz = rt.htod(&s, &cq.aabb_max_z)?;
        let d_cx = rt.htod(&s, &cq.com_x)?;
        let d_cy = rt.htod(&s, &cq.com_y)?;
        let d_cz = rt.htod(&s, &cq.com_z)?;
        let d_nm = rt.htod(&s, &cq.mass)?;
        let d_qxx = rt.htod(&s, &cq.q_xx)?;
        let d_qyy = rt.htod(&s, &cq.q_yy)?;
        let d_qxy = rt.htod(&s, &cq.q_xy)?;
        let d_qxz = rt.htod(&s, &cq.q_xz)?;
        let d_qyz = rt.htod(&s, &cq.q_yz)?;
        let mut d_ax = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_ay = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_az = rt.alloc_zeros::<f64>(&s, n)?;
        let mut d_pot = rt.alloc_zeros::<f64>(&s, n)?;
        runner.solver.launch_tree_accel_quad_f32(
            (&d_xf, &d_yf, &d_zf),
            &d_mf,
            &mut d_ax,
            &mut d_ay,
            &mut d_az,
            &mut d_pot,
            (&d_nl, &d_ns, &d_nls, &d_nlc, &d_si),
            (&d_minx, &d_miny, &d_minz),
            (&d_maxx, &d_maxy, &d_maxz),
            (&d_cx, &d_cy, &d_cz),
            &d_nm,
            (&d_qxx, &d_qyy, &d_qxy, &d_qxz, &d_qyz),
            1.0,
            0.01,
            0.65,
            n_u32,
        )?;
        let g_ax = rt.dtoh(&s, &d_ax)?;
        let max_err = c_ax
            .iter()
            .zip(&g_ax)
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        eprintln!("LBVH_QUAD_F32_GPU_PARITY max_ax={max_err:.3e}");
        assert!(max_err <= 1.0e-12);
        Ok(())
    }
}
