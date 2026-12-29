// SPDX-License-Identifier: MIT

//! # Kani 0.68 bounded model checking harnesses for `atome-astro-kernel`

use crate::{
    LBVH_EMPTY, MORTON_MAX_COORD, auto_chunk_spp_checked, checked_grmhd_payload_bytes,
    flat_to_voxel, grmhd_cell_to_flat, grmhd_flat_to_cell, lbvh_node_count,
    morton_code_3d, morton_expand21, validate_grmhd_header_ints, validate_lbvh_topology,
    voxel_to_flat,
};

// - morton harnesses section                                                         - //

#[kani::proof]
fn kani_morton_bounds_and_determinism() {
    let x: u32 = kani::any();
    let y: u32 = kani::any();
    let z: u32 = kani::any();
    kani::assume(x <= MORTON_MAX_COORD && y <= MORTON_MAX_COORD && z <= MORTON_MAX_COORD);
    let ex = morton_expand21(x);
    assert!(ex <= 0x1249_2492_4924_9249_u64);
    let c1 = morton_code_3d(x, y, z);
    let c2 = morton_code_3d(x, y, z);
    assert!(c1 == c2);
    assert!(c1 < 0x8000_0000_0000_0000_u64);
}

// - grid indexing harnesses section                                                  - //

#[kani::proof]
fn kani_grid_index_roundtrip_and_overflow() {
    let nr: usize = kani::any();
    let nt: usize = kani::any();
    let np: usize = kani::any();
    kani::assume(nr >= 1 && nr <= 8 && nt >= 1 && nt <= 8 && np >= 1 && np <= 8);
    let ir: usize = kani::any();
    let it: usize = kani::any();
    let ip: usize = kani::any();
    kani::assume(ir < nr && it < nt && ip < np);
    let flat = grmhd_cell_to_flat(ir, it, ip, nr, nt, np);
    assert!(flat.is_some());
    if let Some(f) = flat {
        assert!(grmhd_flat_to_cell(f, nr, nt, np) == Some((ir, it, ip)));
        assert!(voxel_to_flat(ir, it, ip, nr, nt, np) == Some(f));
        assert!(flat_to_voxel(f, nr, nt, np) == Some((ir, it, ip)));
    }
    assert!(checked_grmhd_payload_bytes(nr, nt, np, 10).is_some());
}

#[kani::proof]
fn kani_grid_index_overflow_never_panics() {
    let a: usize = kani::any();
    let b: usize = kani::any();
    let c: usize = kani::any();
    let _ = checked_grmhd_payload_bytes(a, b, c, 10);
    let _ = grmhd_cell_to_flat(a, b, c, a, b, c);
}

// - lbvh and header harnesses section                                                - //

#[kani::proof]
fn kani_lbvh_node_count_and_topology() {
    let n: usize = kani::any();
    if let Some(cnt) = lbvh_node_count(n) {
        assert!(n >= 1);
        assert!(cnt == 2 * n - 1);
        assert!(cnt < u32::MAX as usize);
    }
    let ok = validate_lbvh_topology(
        2,
        &[1, LBVH_EMPTY, LBVH_EMPTY],
        &[2, LBVH_EMPTY, LBVH_EMPTY],
        &[LBVH_EMPTY, 2, LBVH_EMPTY],
        &[0, 0, 1],
        &[2, 1, 1],
    );
    assert!(ok);
    let bad: u32 = kani::any();
    let _ = validate_lbvh_topology(
        2,
        &[bad, LBVH_EMPTY, LBVH_EMPTY],
        &[2, LBVH_EMPTY, LBVH_EMPTY],
        &[LBVH_EMPTY, bad, LBVH_EMPTY],
        &[0, 0, 1],
        &[2, 1, 1],
    );
}

#[kani::proof]
fn kani_auto_chunk_and_grmhd_header() {
    let px: usize = kani::any();
    let spp: u32 = kani::any();
    let budget: usize = kani::any();
    let bpr: usize = kani::any();
    kani::assume(spp >= 1);
    let chunk = auto_chunk_spp_checked(px, spp, budget, bpr);
    assert!(chunk >= 1 && chunk <= spp);

    let nr: u32 = kani::any();
    let nt: u32 = kani::any();
    let np: u32 = kani::any();
    let plen: usize = kani::any();
    let _ = validate_grmhd_header_ints(nr, nt, np, plen);

    let n_steps_b: u8 = kani::any();
    let n_bins_b: u8 = kani::any();
    let phase_step_b: u8 = kani::any();
    kani::assume(n_steps_b >= 1 && n_bins_b >= 1 && phase_step_b < n_steps_b);
    let bin = crate::stars_phase_bin_index(
        u32::from(phase_step_b),
        u32::from(n_steps_b),
        u32::from(n_bins_b),
    );
    assert!(bin < u32::from(n_bins_b));

    let idx: usize = kani::any();
    let n_shells: usize = kani::any();
    if let Some(i) = crate::checked_shell_index(idx, n_shells) {
        assert!(i == idx && i < n_shells);
    } else {
        assert!(idx >= n_shells);
    }
}

// - sky cubemap and workstealing harnesses section                                   - //

#[kani::proof]
fn kani_cubemap_face_and_worksteal_bounds() {
    let face: u64 = kani::any();
    let checked = crate::cubemap_face_index_checked(face);
    assert!(checked < 6);
    if face < 6 {
        assert!(u64::try_from(checked).ok() == Some(face));
    } else {
        assert!(checked == 5);
    }

    let len: usize = kani::any();
    let chunk_len: usize = kani::any();
    kani::assume(chunk_len >= 1);
    let n_chunks = crate::worksteal_chunk_count(len, chunk_len);
    if len == 0 {
        assert!(n_chunks == 0);
    } else {
        assert!(n_chunks >= 1);
        assert!(n_chunks <= len);
    }
}
