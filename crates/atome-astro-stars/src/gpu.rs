// SPDX-License-Identifier: MIT

//! # CUDA kernel descriptors & optional live-GPU runner for `stars_rt.cu`
//!
//! Zero-`unsafe` host descriptors and `CheckedLaunch` dispatcher for the four
//! Track E ray-tracing kernels (`stars_tde_trace`, `stars_pulsar_trace`,
//! `stars_photosphere_trace`, `stars_supernova_trace`).

use atome_mc_cuda::launch::{BlockRule, GridRule, KernelDescriptor, ParamKind};

use ParamKind::{ConstF64, MutF64, U32, U64};

// - kernel descriptor section                                                        - //

/// Embedded header-free CUDA C++20 source for all 4 `stars_rt.cu` kernels.
pub const STARS_RT_SRC: &str = include_str!("../kernels/stars_rt.cu");

/// Static [`KernelDescriptor`] matching `stars_tde_trace`.
#[rustfmt::skip]
pub const STARS_TDE_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "stars_rt",
    name: "stars_tde_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 3_504,
    params: &[ConstF64, ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U32, U64],
};

/// Static [`KernelDescriptor`] matching `stars_pulsar_trace`.
#[rustfmt::skip]
pub const STARS_PULSAR_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "stars_rt",
    name: "stars_pulsar_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstF64, ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U32, U64],
};

/// Static [`KernelDescriptor`] matching `stars_photosphere_trace`.
#[rustfmt::skip]
pub const STARS_PHOTO_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "stars_rt",
    name: "stars_photosphere_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 3_840,
    params: &[ConstF64, ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U32, U64],
};

/// Static [`KernelDescriptor`] matching `stars_supernova_trace`.
#[rustfmt::skip]
pub const STARS_SN_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "stars_rt",
    name: "stars_supernova_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 2_592,
    params: &[ConstF64, ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U32, U64],
};

/// All descriptors in `kernels/stars_rt.cu` in declaration order.
pub const STARS_RT_DESCRIPTORS: [KernelDescriptor; 4] = [
    STARS_TDE_TRACE_DESCRIPTOR,
    STARS_PULSAR_TRACE_DESCRIPTOR,
    STARS_PHOTO_TRACE_DESCRIPTOR,
    STARS_SN_TRACE_DESCRIPTOR,
];

/// Summary statistics returned by pure-kernel Track E GPU microbenchmarks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarsKernelMicroStats {
    /// Minimum kernel execution time in milliseconds.
    pub min_ms: f64,
    /// Median kernel execution time in milliseconds.
    pub median_ms: f64,
    /// Arithmetic mean kernel execution time in milliseconds.
    pub mean_ms: f64,
    /// 95th-percentile kernel execution time in milliseconds.
    pub p95_ms: f64,
    /// Standalone device-to-host RGB triple copy latency in milliseconds.
    pub d2h_ms: f64,
    /// Effective PCIe/NVLink device-to-host bandwidth in GB/s (`24 B/px`).
    pub d2h_gb_s: f64,
}

/// Computes sorted percentile statistics and D2H bandwidth from raw samples.
#[must_use]
pub fn summarize_micro_samples(
    samples_ms: &[f64],
    d2h_ms: f64,
    n_px: usize,
) -> StarsKernelMicroStats {
    let bytes = f64::from(u32::try_from(n_px).unwrap_or(0)) * 24.0;
    let d2h_gb_s = (bytes / 1.0e9) / (d2h_ms / 1_000.0).max(1.0e-9);
    if samples_ms.is_empty() {
        return StarsKernelMicroStats {
            min_ms: 0.0,
            median_ms: 0.0,
            mean_ms: 0.0,
            p95_ms: 0.0,
            d2h_ms,
            d2h_gb_s,
        };
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let min_ms = sorted.first().copied().unwrap_or(0.0);
    let sum: f64 = sorted.iter().copied().sum();
    let mean_ms = sum / f64::from(u32::try_from(n).unwrap_or(1));
    let mid = n / 2;
    let median_ms = if n % 2 == 1 {
        sorted.get(mid).copied().unwrap_or(min_ms)
    } else {
        let lo = sorted.get(mid.saturating_sub(1)).copied().unwrap_or(min_ms);
        let hi = sorted.get(mid).copied().unwrap_or(lo);
        f64::midpoint(lo, hi)
    };
    let p95_idx = n
        .saturating_mul(95)
        .div_ceil(100)
        .saturating_sub(1)
        .min(n.saturating_sub(1));
    let p95_ms = sorted.get(p95_idx).copied().unwrap_or(min_ms);
    StarsKernelMicroStats {
        min_ms,
        median_ms,
        mean_ms,
        p95_ms,
        d2h_ms,
        d2h_gb_s,
    }
}

// - live gpu renderer section                                                        - //

#[cfg(feature = "cuda")]
mod live {
    use std::sync::Arc;
    use std::time::Instant;

    use super::{
        KernelDescriptor, STARS_RT_SRC, StarsKernelMicroStats, summarize_micro_samples,
    };
    use atome_astro_rt::ppm::{HdrImage, f64_to_f32};
    use atome_mc_cuda::driver::{
        CudaModule, CudaRuntime, CudaStream, GpuLaunch, PtxDiskCache,
    };
    use atome_mc_kernel::error::McError;

    /// Live-GPU executor compiling and launching `stars_rt.cu` via `NVRTC`.
    pub struct GpuStarsRenderer {
        rt: CudaRuntime,
        stream: Arc<CudaStream>,
        module: Arc<CudaModule>,
    }

    impl GpuStarsRenderer {
        /// Initializes CUDA context and compiles `stars_rt.cu` with strict IEEE
        /// flags (`--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`).
        ///
        /// # Errors
        ///
        /// Returns [`McError`] if no CUDA device is available or `NVRTC` fails.
        pub fn new() -> Result<Self, McError> {
            let rt = CudaRuntime::try_init(0)?;
            let cache = PtxDiskCache::from_env_or_temp("atome_astro_stars_ptx");
            let stream = rt.default_stream();
            let module =
                rt.compile_and_load_module(&cache, "stars_rt", STARS_RT_SRC, &[])?;
            Ok(Self { rt, stream, module })
        }

        /// Launches a row-strip tile (`row_start..row_start+tile_rows`) of one of
        /// the 4 `stars_rt.cu` kernels and returns a `(width, tile_rows)` [`HdrImage`].
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on allocation, launch, or download failure.
        #[expect(
            clippy::too_many_arguments,
            reason = "tile geometry mirrors CUDA kernel launch parameters directly"
        )]
        pub fn render_tile(
            &self,
            desc: &KernelDescriptor,
            uniforms: &[f64; 24],
            field_f64: &[f64],
            field_n: u32,
            width: usize,
            height: usize,
            row_start: usize,
            tile_rows: usize,
            seed: u64,
        ) -> Result<HdrImage, McError> {
            let n_px = width.saturating_mul(tile_rows);
            let w_u32 = u32::try_from(width)
                .map_err(|_| McError::Geometry("width overflows u32".into()))?;
            let h_u32 = u32::try_from(height)
                .map_err(|_| McError::Geometry("height overflows u32".into()))?;
            let rs_u32 = u32::try_from(row_start)
                .map_err(|_| McError::Geometry("row_start overflows u32".into()))?;
            let tr_u32 = u32::try_from(tile_rows)
                .map_err(|_| McError::Geometry("tile_rows overflows u32".into()))?;
            let n_u32 = u32::try_from(n_px)
                .map_err(|_| McError::Geometry("n_px overflows u32".into()))?;
            let s = &self.stream;
            let mut d_u = self.rt.alloc_zeros::<f64>(s, 24)?;
            self.rt.htod_into(s, uniforms, &mut d_u)?;
            let field_src: &[f64] = if field_f64.is_empty() {
                &[0.0]
            } else {
                field_f64
            };
            let f_len = field_src.len();
            let mut d_f = self.rt.alloc_zeros::<f64>(s, f_len)?;
            self.rt.htod_into(s, field_src, &mut d_f)?;
            let mut d_r = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_g = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_b = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let func = CudaRuntime::load_function(&self.module, desc.name)?;
            let grid = n_u32.div_ceil(256).max(1);
            GpuLaunch::new(s, &func, desc)
                .const_f64(&d_u, 24)
                .const_f64(&d_f, f_len)
                .mut_f64(&mut d_r, n_px)
                .mut_f64(&mut d_g, n_px)
                .mut_f64(&mut d_b, n_px)
                .u32(&w_u32)
                .u32(&h_u32)
                .u32(&rs_u32)
                .u32(&tr_u32)
                .u32(&field_n)
                .u64(&seed)
                .launch_1d(grid, 256)?;
            CudaRuntime::sync(s)?;

            let mut hr = vec![0.0_f64; n_px];
            let mut hg = vec![0.0_f64; n_px];
            let mut hb = vec![0.0_f64; n_px];
            self.rt.dtoh_into(s, &d_r, &mut hr)?;
            self.rt.dtoh_into(s, &d_g, &mut hg)?;
            self.rt.dtoh_into(s, &d_b, &mut hb)?;

            let mut img = HdrImage::zeros(width, tile_rows);
            for i in 0..n_px {
                if let (Some(slot), Some(&r), Some(&g), Some(&b)) =
                    (img.rgb_f32.get_mut(i), hr.get(i), hg.get(i), hb.get(i))
                {
                    *slot = [f64_to_f32(r), f64_to_f32(g), f64_to_f32(b)];
                }
            }
            Ok(img)
        }

        /// Launches one of the 4 `stars_rt.cu` kernels over the full frame.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on allocation, launch, or download failure.
        #[expect(
            clippy::too_many_arguments,
            reason = "field table mirrors CUDA kernel launch parameters"
        )]
        pub fn render_kernel(
            &self,
            desc: &KernelDescriptor,
            uniforms: &[f64; 24],
            field_f64: &[f64],
            field_n: u32,
            width: usize,
            height: usize,
            seed: u64,
        ) -> Result<HdrImage, McError> {
            self.render_tile(
                desc, uniforms, field_f64, field_n, width, height, 0, height, seed,
            )
        }

        /// Microbenchmarks pure GPU kernel execution time (reusing device
        /// buffers across `warmup` and `iters`) plus one standalone D2H copy.
        ///
        /// # Errors
        ///
        /// Returns [`McError`] on allocation, launch, sync, or download failure.
        #[expect(
            clippy::too_many_arguments,
            reason = "mirrors launch dimensions plus warmup and iteration counts"
        )]
        pub fn bench_kernel_only(
            &self,
            desc: &KernelDescriptor,
            uniforms: &[f64; 24],
            field_f64: &[f64],
            field_n: u32,
            width: usize,
            height: usize,
            seed: u64,
            warmup: u32,
            iters: u32,
        ) -> Result<StarsKernelMicroStats, McError> {
            let n_px = width.saturating_mul(height);
            let w_u32 = u32::try_from(width)
                .map_err(|_| McError::Geometry("width overflows u32".into()))?;
            let h_u32 = u32::try_from(height)
                .map_err(|_| McError::Geometry("height overflows u32".into()))?;
            let rs_u32 = 0_u32;
            let n_u32 = u32::try_from(n_px)
                .map_err(|_| McError::Geometry("n_px overflows u32".into()))?;
            let s = &self.stream;
            let mut d_u = self.rt.alloc_zeros::<f64>(s, 24)?;
            self.rt.htod_into(s, uniforms, &mut d_u)?;
            let field_src: &[f64] = if field_f64.is_empty() {
                &[0.0]
            } else {
                field_f64
            };
            let f_len = field_src.len();
            let mut d_f = self.rt.alloc_zeros::<f64>(s, f_len)?;
            self.rt.htod_into(s, field_src, &mut d_f)?;
            let mut d_r = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_g = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_b = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let func = CudaRuntime::load_function(&self.module, desc.name)?;
            let grid = n_u32.div_ceil(256).max(1);

            for _ in 0..warmup {
                GpuLaunch::new(s, &func, desc)
                    .const_f64(&d_u, 24)
                    .const_f64(&d_f, f_len)
                    .mut_f64(&mut d_r, n_px)
                    .mut_f64(&mut d_g, n_px)
                    .mut_f64(&mut d_b, n_px)
                    .u32(&w_u32)
                    .u32(&h_u32)
                    .u32(&rs_u32)
                    .u32(&h_u32)
                    .u32(&field_n)
                    .u64(&seed)
                    .launch_1d(grid, 256)?;
            }
            CudaRuntime::sync(s)?;

            let n_iters = iters.max(1);
            let mut samples_ms =
                Vec::with_capacity(usize::try_from(n_iters).unwrap_or(1));
            for _ in 0..n_iters {
                let t0 = Instant::now();
                GpuLaunch::new(s, &func, desc)
                    .const_f64(&d_u, 24)
                    .const_f64(&d_f, f_len)
                    .mut_f64(&mut d_r, n_px)
                    .mut_f64(&mut d_g, n_px)
                    .mut_f64(&mut d_b, n_px)
                    .u32(&w_u32)
                    .u32(&h_u32)
                    .u32(&rs_u32)
                    .u32(&h_u32)
                    .u32(&field_n)
                    .u64(&seed)
                    .launch_1d(grid, 256)?;
                CudaRuntime::sync(s)?;
                samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }

            let mut hr = vec![0.0_f64; n_px];
            let mut hg = vec![0.0_f64; n_px];
            let mut hb = vec![0.0_f64; n_px];
            let t_d2h = Instant::now();
            self.rt.dtoh_into(s, &d_r, &mut hr)?;
            self.rt.dtoh_into(s, &d_g, &mut hg)?;
            self.rt.dtoh_into(s, &d_b, &mut hb)?;
            let d2h_ms = t_d2h.elapsed().as_secs_f64() * 1_000.0;

            Ok(summarize_micro_samples(&samples_ms, d2h_ms, n_px))
        }
    }
}

#[cfg(feature = "cuda")]
pub use live::GpuStarsRenderer;

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::{
        ConstF64, MutF64, ParamKind, STARS_RT_DESCRIPTORS, STARS_RT_SRC, U32, U64,
    };
    #[cfg(feature = "cuda")]
    use super::{
        GpuStarsRenderer, KernelDescriptor, STARS_PHOTO_TRACE_DESCRIPTOR,
        STARS_PULSAR_TRACE_DESCRIPTOR, STARS_SN_TRACE_DESCRIPTOR,
        STARS_TDE_TRACE_DESCRIPTOR,
    };
    use atome_mc_kernel::error::McError;

    fn strip_cu_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        for line in src.lines() {
            let trimmed = line.split("//").next().unwrap_or("");
            out.push_str(trimmed);
            out.push('\n');
        }
        out
    }

    fn parse_cu_entry_points(
        src: &str,
    ) -> Result<Vec<(String, Vec<ParamKind>)>, McError> {
        let mut out = Vec::new();
        let mut search = src;
        while let Some(ep) = search.find("extern \"C\" __global__") {
            let from_ep = search
                .get(ep..)
                .ok_or_else(|| McError::Geometry("parse overflow".into()))?;
            let Some(pos) = from_ep.find(" void ") else {
                break;
            };
            let after = from_ep
                .get((pos + 6)..)
                .ok_or_else(|| McError::Geometry("parse overflow".into()))?;
            let Some(paren) = after.find('(') else {
                search = after;
                continue;
            };
            let name = after.get(..paren).unwrap_or("").trim();
            if name.is_empty() || name.contains(' ') {
                search = after;
                continue;
            }
            let tail = after.get((paren + 1)..).unwrap_or("");
            let Some(end) = tail.find(')') else {
                return Err(McError::Geometry("unclosed param list".into()));
            };
            let sig = tail.get(..end).unwrap_or("");
            let mut params = Vec::new();
            for raw in sig.split(',') {
                let p = raw.trim();
                if p.is_empty() {
                    continue;
                }
                let kind = if p.contains("f64*") {
                    if p.starts_with("const ") {
                        ConstF64
                    } else {
                        MutF64
                    }
                } else if p.contains("uint64_t") {
                    U64
                } else if p.contains("uint32_t") {
                    U32
                } else {
                    return Err(McError::Geometry(format!("unknown param: {p}")));
                };
                params.push(kind);
            }
            out.push((name.to_owned(), params));
            search = tail.get((end + 1)..).unwrap_or("");
        }
        Ok(out)
    }

    #[test]
    fn stars_rt_cu_matches_descriptor_and_faial_contract() -> Result<(), McError> {
        assert!(
            !STARS_RT_SRC
                .lines()
                .any(|l| l.trim_start().starts_with("#include")),
            "stars_rt.cu must be header-free"
        );
        let stripped = strip_cu_comments(STARS_RT_SRC);
        assert!(!stripped.contains("atomicAdd"));
        assert!(!stripped.contains("atan2"));
        assert!(!stripped.contains("powf"));
        let faial_open = STARS_RT_SRC.matches("/*@").count();
        let faial_close = STARS_RT_SRC.matches("@*/").count();
        assert_eq!(faial_open, faial_close);
        assert!(faial_open >= 4);

        let parsed = parse_cu_entry_points(STARS_RT_SRC)?;
        assert_eq!(parsed.len(), 4);
        for ((name, params), desc) in parsed.iter().zip(&STARS_RT_DESCRIPTORS) {
            assert_eq!(name, desc.name);
            assert_eq!(params.as_slice(), desc.params);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    type PixelFieldFn = fn(&[f64; 24], &[f64], u32, u32, u32, u32, u32, u64) -> [f64; 3];
    #[cfg(feature = "cuda")]
    type ParityCase<'a> = (&'a KernelDescriptor, [f64; 24], Vec<f64>, u32, PixelFieldFn);

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches stars_rt.cu 11-parameter CUDA test wrapper signature"
    )]
    fn eval_tde_wrap(
        u: &[f64; 24],
        f: &[f64],
        fn_: u32,
        px: u32,
        py: u32,
        w: u32,
        h: u32,
        seed: u64,
    ) -> [f64; 3] {
        let nodes = crate::tde::build_tde_stream_nodes(u[13], u[14]);
        crate::tde::eval_tde_pixel_with_field(u, f, fn_, px, py, w, h, seed, &nodes)
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches stars_rt.cu 11-parameter CUDA test wrapper signature"
    )]
    fn eval_pul_wrap(
        u: &[f64; 24],
        _f: &[f64],
        _fn: u32,
        px: u32,
        py: u32,
        w: u32,
        h: u32,
        seed: u64,
    ) -> [f64; 3] {
        crate::neutron_star::eval_pulsar_pixel(u, px, py, w, h, seed)
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches stars_rt.cu 11-parameter CUDA test wrapper signature"
    )]
    fn eval_pho_wrap(
        u: &[f64; 24],
        f: &[f64],
        fn_: u32,
        px: u32,
        py: u32,
        w: u32,
        h: u32,
        seed: u64,
    ) -> [f64; 3] {
        let globs = (u[20] > 1.10).then(|| crate::stellar::pack_wr_globules(seed));
        crate::stellar::eval_photosphere_pixel_with_shells(
            u,
            f,
            fn_,
            px,
            py,
            w,
            h,
            seed,
            globs.as_ref(),
        )
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches stars_rt.cu 11-parameter CUDA test wrapper signature"
    )]
    fn eval_sn_wrap(
        u: &[f64; 24],
        f: &[f64],
        fn_: u32,
        px: u32,
        py: u32,
        w: u32,
        h: u32,
        seed: u64,
    ) -> [f64; 3] {
        let knots = crate::supernova::pack_supernova_knots(u[14], seed);
        crate::supernova::eval_supernova_pixel_with_shells(
            u, f, fn_, px, py, w, h, seed, &knots,
        )
    }

    #[cfg(feature = "cuda")]
    #[allow(
        clippy::too_many_lines,
        reason = "4-kernel GPU parity test with ATOME_REQUIRE_GPU guard"
    )]
    #[test]
    fn gpu_stars_rt_matches_cpu_parity() -> Result<(), McError> {
        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !atome_mc_cuda::driver::cuda_libraries_present() {
            assert!(
                !require,
                "gpu_stars_rt_matches_cpu_parity: GPU required but absent"
            );
            return Ok(());
        }
        let renderer = match GpuStarsRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_stars_rt_matches_cpu_parity: init failed: {e}"
                );
                return Ok(());
            }
        };
        let w = 32_usize;
        let h = 24_usize;
        let seed = 0x57A4_0001_u64;
        let tde_cfg = crate::tde::TdeConfig::default();
        let tde_field = crate::tde::build_parity_tde_voxel_field();
        let tde_u = crate::tde::pack_tde_uniforms_with_field(&tde_cfg, 0.2, &tde_field);
        let (sol_tbl, sol_n) =
            crate::stellar::build_parity_stellar_shell_table(5_778.0, 0.25);
        let (kn_tbl, kn_n) = crate::supernova::build_parity_supernova_shell_table(1.0);
        let cases: [ParityCase<'_>; 4] = [
            (
                &STARS_TDE_TRACE_DESCRIPTOR,
                tde_u,
                tde_field.data,
                tde_field.grid_n,
                eval_tde_wrap,
            ),
            (
                &STARS_PULSAR_TRACE_DESCRIPTOR,
                crate::neutron_star::pack_pulsar_uniforms(
                    &crate::neutron_star::PulsarConfig::default(),
                    11.8,
                ),
                vec![0.0],
                0,
                eval_pul_wrap,
            ),
            (
                &STARS_PHOTO_TRACE_DESCRIPTOR,
                crate::stellar::pack_star_uniforms(
                    crate::stellar::StarPreset::Solar,
                    0.35,
                ),
                sol_tbl,
                sol_n,
                eval_pho_wrap,
            ),
            (
                &STARS_SN_TRACE_DESCRIPTOR,
                crate::supernova::pack_supernova_uniforms(
                    crate::supernova::SupernovaPreset::KilonovaGw170817,
                    1.5,
                ),
                kn_tbl,
                kn_n,
                eval_sn_wrap,
            ),
        ];
        for (desc, u, f_buf, f_n, cpu_fn) in cases {
            let gpu_img = renderer.render_kernel(desc, &u, &f_buf, f_n, w, h, seed)?;
            let mut max_diff = 0.0_f32;
            for py in 0..h {
                for px in 0..w {
                    let c = cpu_fn(
                        &u,
                        &f_buf,
                        f_n,
                        u32::try_from(px).unwrap_or(0),
                        u32::try_from(py).unwrap_or(0),
                        u32::try_from(w).unwrap_or(1),
                        u32::try_from(h).unwrap_or(1),
                        seed,
                    );
                    let g = gpu_img
                        .rgb_f32
                        .get(py * w + px)
                        .copied()
                        .unwrap_or([0.0; 3]);
                    for (&ck, &gk) in c.iter().zip(g.iter()) {
                        let d = (atome_astro_rt::ppm::f64_to_f32(ck) - gk).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                    }
                }
            }
            assert!(
                max_diff <= 1.0e-5,
                "GPU parity drift on {}: {max_diff}",
                desc.name
            );
        }
        // Verify 2-tile row-strip split invariance on GPU.
        verify_gpu_tile_split(&renderer, w, h, seed)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn verify_gpu_tile_split(
        renderer: &GpuStarsRenderer,
        w: usize,
        h: usize,
        seed: u64,
    ) -> Result<(), McError> {
        let sn_u = crate::supernova::pack_supernova_uniforms(
            crate::supernova::SupernovaPreset::TypeIiCoreCollapse,
            18.0,
        );
        let (sn_tbl, sn_n) = crate::supernova::build_parity_supernova_shell_table(2.0);
        let full = renderer.render_kernel(
            &STARS_SN_TRACE_DESCRIPTOR,
            &sn_u,
            &sn_tbl,
            sn_n,
            w,
            h,
            seed,
        )?;
        let half = h / 2;
        let top = renderer.render_tile(
            &STARS_SN_TRACE_DESCRIPTOR,
            &sn_u,
            &sn_tbl,
            sn_n,
            w,
            h,
            0,
            half,
            seed,
        )?;
        let bot = renderer.render_tile(
            &STARS_SN_TRACE_DESCRIPTOR,
            &sn_u,
            &sn_tbl,
            sn_n,
            w,
            h,
            half,
            h - half,
            seed,
        )?;
        assert_eq!(full.rgb_f32.get(..w * half), Some(top.rgb_f32.as_slice()));
        assert_eq!(full.rgb_f32.get(w * half..), Some(bot.rgb_f32.as_slice()));
        Ok(())
    }

    #[test]
    fn summarize_micro_samples_computes_percentiles_and_bw() {
        let stats =
            super::summarize_micro_samples(&[5.0, 1.0, 3.0, 2.0, 4.0], 2.0, 1_000_000);
        assert!((stats.min_ms - 1.0).abs() < 1.0e-12);
        assert!((stats.median_ms - 3.0).abs() < 1.0e-12);
        assert!((stats.mean_ms - 3.0).abs() < 1.0e-12);
        assert!((stats.p95_ms - 5.0).abs() < 1.0e-12);
        assert!((stats.d2h_gb_s - 12.0).abs() < 1.0e-9);

        let even = super::summarize_micro_samples(&[4.0, 2.0], 1.0, 0);
        assert!((even.median_ms - 3.0).abs() < 1.0e-12);
        assert!(even.d2h_gb_s.abs() < 1.0e-12);
    }
}
