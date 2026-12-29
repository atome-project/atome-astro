// SPDX-License-Identifier: MIT

//! # atome-astro-kernel — verified pure-logic kernels for `atome-astro`
//!
//! Creusot 0.16 and Kani 0.68 verified integer, bit-interleave, grid-indexing,
//! topology, and overflow-checking kernels shared by `atome-astro-rt` and
//! `atome-astro-galaxy`. Zero `unsafe`, zero I/O, zero `as` casts.

#![forbid(unsafe_code)]
#![cfg_attr(
    creusot,
    allow(
        missing_docs,
        reason = "creusot drops doc attrs; normal builds keep the wall"
    )
)]
#![deny(clippy::indexing_slicing)]

pub mod bounds;
pub mod grid_index;
pub mod lbvh_index;
pub mod morton;

#[cfg(kani)]
mod kani_harnesses;

// - reexports section                                                                - //

pub use bounds::{
    auto_chunk_spp_checked, checked_shell_index, cubemap_face_index_checked,
    stars_phase_bin_index, validate_grmhd_header_ints, worksteal_chunk_count,
};
pub use grid_index::{
    check_majorant_array, checked_grmhd_payload_bytes, flat_to_voxel, grmhd_cell_to_flat,
    grmhd_flat_to_cell, voxel_to_flat,
};
pub use lbvh_index::{LBVH_EMPTY, lbvh_node_count, validate_lbvh_topology};
pub use morton::{
    MORTON_BITS_PER_AXIS, MORTON_MAX_COORD, morton_code_3d, morton_expand21,
};
