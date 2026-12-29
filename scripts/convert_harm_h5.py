#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert public iharm3d / HARM / BHAC / KORAL HDF5 snapshots to `.atgrmhd`.

Usage:
    python3 scripts/convert_harm_h5.py --input dump.h5 --output dump.atgrmhd \\
        --r-in 2.2 --r-out 50.0 --spin 0.998
    python3 scripts/convert_harm_h5.py --synthetic --output mad.atgrmhd \\
        --nr 32 --ntheta 16 --nphi 16
"""

import argparse
import math
import struct
import sys
from pathlib import Path

ATOMEGR1_MAGIC = b"ATOMEGR1"
ATOMEGR1_VERSION = 1
MAJORANT_SAFETY = 1.000_001
MAJORANT_FLOOR = 1.0e-6


def write_atgrmhd(
    out_path: Path,
    nr: int,
    ntheta: int,
    nphi: int,
    r_in: float,
    r_out: float,
    spin: float,
    cells_fortran: list[tuple[float, ...]],
) -> None:
    if len(cells_fortran) != nr * ntheta * nphi:
        raise ValueError("cell count mismatch")
    with out_path.open("wb") as f:
        f.write(ATOMEGR1_MAGIC)
        f.write(struct.pack("<IIII", ATOMEGR1_VERSION, nr, ntheta, nphi))
        f.write(struct.pack("<ddd", r_in, r_out, spin))
        f.write(b"\x00" * 8)
        for row in cells_fortran:
            f.write(struct.pack("<10d", *row))


def generate_synthetic(args: argparse.Namespace) -> None:
    nr, nt, np_ = args.nr, args.ntheta, args.nphi
    r_in, r_out, spin = args.r_in, args.r_out, args.spin
    r_center, h_w, jet_r0 = 8.0, 1.5, 1.8
    cells: list[tuple[float, ...]] = []
    # Fortran order: ir fastest, then it, then ip.
    for ip in range(np_):
        phi = 2.0 * math.pi * (ip + 0.5) / np_
        for it in range(nt):
            theta = math.pi * (it + 0.5) / nt
            st, ct = math.sin(theta), math.cos(theta)
            for ir in range(nr):
                r = r_in + (r_out - r_in) * (ir + 0.5) / nr
                r_cyl, z = r * st, r * ct
                r_span = max(r_center - r_in, 0.1)
                x = (r - r_in) / r_span
                radial = x * math.exp(1.0 - x) if r > r_in else 0.0
                vert = math.exp(-0.5 * (z / h_w) ** 2)
                z_rel = z / h_w
                twist = 0.85 * math.log1p(r) + 0.35 * z_rel
                mri_1 = 0.34 * math.sin(1.0 * phi + 1.8 * twist)
                mri_2 = 0.42 * math.sin(2.0 * phi + 2.6 * math.sqrt(r) + 0.7 * z_rel)
                mri_3 = 0.28 * math.cos(3.0 * phi - 0.9 * r + 1.2 * z_rel)
                mri_5 = 0.20 * math.sin(5.0 * phi + 1.4 * r - 0.8 * z_rel)
                mri = max(0.95 + mri_1 + mri_2 + mri_3 + mri_5, 0.06)
                torus = radial * vert * mri
                jet = 0.0
                if abs(z) > 1.4:
                    r_sh = jet_r0 * (abs(z) / jet_r0) ** 0.58
                    w_s = max(0.22 * r_sh, 0.24)
                    helix = max(
                        1.0 + 0.38 * math.sin(2.0 * phi - 0.75 * abs(z) + 0.4 * r_cyl),
                        0.15,
                    )
                    jet = (
                        0.08 * 0.65 * math.exp(-0.5 * ((r_cyl - r_sh) / w_s) ** 2)
                        * helix
                    )
                rho = max(torus + jet, 0.0)
                jet_norm = jet / 0.08
                u_int = rho * (0.05 + 0.30 * vert + 0.95 * jet_norm)
                omega_k = 1.0 / (r * math.sqrt(r) + spin)
                b_tor = 10.0 * vert * torus
                b_pol = 4.5 * jet_norm
                sig_t = 0.45 * rho
                sig_m = max(sig_t * MAJORANT_SAFETY, MAJORANT_FLOOR)
                cells.append((
                    rho, u_int,
                    0.01 * (r - r_center) / r_center, 0.0, omega_k,
                    b_pol * ct, -b_pol * st, b_tor,
                    sig_t, sig_m,
                ))
    write_atgrmhd(Path(args.output), nr, nt, np_, r_in, r_out, spin, cells)


def convert_hdf5(args: argparse.Namespace) -> None:
    try:
        import h5py  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"error: h5py and numpy are required to read HDF5 ({exc}). "
            "Pass --synthetic to emit a standalone synthetic MAD snapshot.",
            file=sys.stderr,
        )
        sys.exit(2)

    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"error: input HDF5 file not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    with h5py.File(in_path, "r") as hf:
        if "prims" in hf:
            prims = np.asarray(hf["prims"], dtype=np.float64)
            rho_arr = prims[0]
            u_arr = prims[1]
            u1, u2, u3 = prims[2], prims[3], prims[4]
            b1, b2, b3 = prims[5], prims[6], prims[7]
            if "header" in hf and "geom" in hf["header"]:
                g = hf["header"]["geom"]
                if "a" in g:
                    args.spin = float(g["a"][()])
                if "r_in" in g:
                    args.r_in = float(g["r_in"][()])
                if "r_out" in g:
                    args.r_out = float(g["r_out"][()])
        else:
            rho_arr = np.asarray(
                hf["rho" if "rho" in hf else "DENS"], dtype=np.float64
            )
            u_arr = np.asarray(
                hf["u"]
                if "u" in hf
                else (hf["uu"] if "uu" in hf else np.zeros_like(rho_arr)),
                dtype=np.float64,
            )

            def load_opt(names: tuple[str, ...]) -> "np.ndarray":
                for name in names:
                    if name in hf:
                        return np.asarray(hf[name], dtype=np.float64)
                return np.zeros_like(rho_arr)

            u1 = load_opt(("u1", "U1"))
            u2 = load_opt(("u2", "U2"))
            u3 = load_opt(("u3", "U3"))
            b1 = load_opt(("b1", "B1"))
            b2 = load_opt(("b2", "B2"))
            b3 = load_opt(("b3", "B3"))
        nr, nt, np_ = rho_arr.shape

    cells: list[tuple[float, ...]] = []
    # Write strictly in Fortran order (ir fastest, then it, then ip).
    for ip in range(np_):
        for it in range(nt):
            for ir in range(nr):
                rho = max(float(rho_arr[ir, it, ip]), 0.0)
                u_v = max(float(u_arr[ir, it, ip]), 0.0)
                sig_t = 0.85 * rho
                sig_m = max(sig_t * MAJORANT_SAFETY, MAJORANT_FLOOR)
                cells.append((
                    rho, u_v,
                    float(u1[ir, it, ip]), float(u2[ir, it, ip]), float(u3[ir, it, ip]),
                    float(b1[ir, it, ip]), float(b2[ir, it, ip]), float(b3[ir, it, ip]),
                    sig_t, sig_m,
                ))
    write_atgrmhd(
        Path(args.output), nr, nt, np_, args.r_in, args.r_out, args.spin, cells
    )


def write_sample_h5(args: argparse.Namespace) -> None:
    try:
        import h5py  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"error: h5py and numpy are required for --write-sample-h5 ({exc}).",
            file=sys.stderr,
        )
        sys.exit(2)

    nr, nt, np_ = args.nr, args.ntheta, args.nphi
    r_in, r_out, spin = args.r_in, args.r_out, args.spin
    r_center, h_w, jet_r0 = 8.0, 1.5, 1.8
    prims = np.zeros((8, nr, nt, np_), dtype=np.float64)
    for ip in range(np_):
        phi = 2.0 * math.pi * (ip + 0.5) / np_
        for it in range(nt):
            theta = math.pi * (it + 0.5) / nt
            st, ct = math.sin(theta), math.cos(theta)
            for ir in range(nr):
                r = r_in + (r_out - r_in) * (ir + 0.5) / nr
                r_cyl, z = r * st, r * ct
                x = (r - r_in) / max(r_center - r_in, 0.1)
                radial = x * math.exp(1.0 - x) if r > r_in else 0.0
                vert = math.exp(-0.5 * (z / h_w) ** 2)
                mri = max(1.0 + 0.35 * math.sin(2.0 * phi + 2.4 * math.sqrt(r)), 0.1)
                torus = radial * vert * mri
                jet = 0.0
                if abs(z) > 1.4:
                    r_sh = jet_r0 * (abs(z) / jet_r0) ** 0.58
                    w_s = max(0.22 * r_sh, 0.24)
                    jet = 0.08 * math.exp(-0.5 * ((r_cyl - r_sh) / w_s) ** 2)
                rho = max(torus + jet, 0.0)
                omega_k = 1.0 / (r * math.sqrt(r) + spin)
                prims[0, ir, it, ip] = rho
                prims[1, ir, it, ip] = rho * (0.08 + 0.30 * vert + 0.9 * (jet / 0.08))
                prims[2, ir, it, ip] = 0.01 * (r - r_center) / r_center
                prims[3, ir, it, ip] = 0.0
                prims[4, ir, it, ip] = omega_k
                prims[5, ir, it, ip] = 4.5 * (jet / 0.08) * ct
                prims[6, ir, it, ip] = -4.5 * (jet / 0.08) * st
                prims[7, ir, it, ip] = 10.0 * vert * torus

    out_path = Path(args.write_sample_h5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as hf:
        hdr = hf.create_group("header")
        hdr.create_dataset("n1", data=nr)
        hdr.create_dataset("n2", data=nt)
        hdr.create_dataset("n3", data=np_)
        geom = hdr.create_group("geom")
        geom.create_dataset("a", data=spin)
        geom.create_dataset("r_in", data=r_in)
        geom.create_dataset("r_out", data=r_out)
        hf.create_dataset("prims", data=prims)


def main() -> None:
    p = argparse.ArgumentParser(description="Convert HARM/BHAC HDF5 to .atgrmhd")
    p.add_argument("--input", help="Input HDF5 snapshot path")
    p.add_argument("--output", help="Output .atgrmhd file path")
    p.add_argument("--write-sample-h5", help="Emit sample iharm3d/HARM HDF5 snapshot")
    p.add_argument("--synthetic", action="store_true", help="Generate synthetic MAD")
    p.add_argument("--nr", type=int, default=128)
    p.add_argument("--ntheta", type=int, default=64)
    p.add_argument("--nphi", type=int, default=64)
    p.add_argument("--r-in", type=float, default=1.4)
    p.add_argument("--r-out", type=float, default=36.0)
    p.add_argument("--spin", type=float, default=0.998)
    args = p.parse_args()

    if args.write_sample_h5:
        write_sample_h5(args)
        if not args.output:
            return
        args.input = args.write_sample_h5
    if not args.output:
        print("error: --output is required", file=sys.stderr)
        sys.exit(2)
    if args.synthetic:
        generate_synthetic(args)
    elif args.input:
        convert_hdf5(args)
    else:
        print("error: pass either --input <file.h5> or --synthetic", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
