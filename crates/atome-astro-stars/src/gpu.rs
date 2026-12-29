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
    static_shared_bytes: 0,
    params: &[ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U64],
};

/// Static [`KernelDescriptor`] matching `stars_pulsar_trace`.
#[rustfmt::skip]
pub const STARS_PULSAR_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "stars_rt",
    name: "stars_pulsar_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U64],
};

/// Static [`KernelDescriptor`] matching `stars_photosphere_trace`.
#[rustfmt::skip]
pub const STARS_PHOTO_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "stars_rt",
    name: "stars_photosphere_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U64],
};

/// Static [`KernelDescriptor`] matching `stars_supernova_trace`.
#[rustfmt::skip]
pub const STARS_SN_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "stars_rt",
    name: "stars_supernova_trace",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[ConstF64, MutF64, MutF64, MutF64, U32, U32, U32, U32, U64],
};

/// All descriptors in `kernels/stars_rt.cu` in declaration order.
pub const STARS_RT_DESCRIPTORS: [KernelDescriptor; 4] = [
    STARS_TDE_TRACE_DESCRIPTOR,
    STARS_PULSAR_TRACE_DESCRIPTOR,
    STARS_PHOTO_TRACE_DESCRIPTOR,
    STARS_SN_TRACE_DESCRIPTOR,
];

// - live gpu renderer section                                                        - //

#[cfg(feature = "cuda")]
mod live {
    use std::sync::Arc;

    use super::{KernelDescriptor, STARS_RT_SRC};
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
            let mut d_r = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_g = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let mut d_b = self.rt.alloc_zeros::<f64>(s, n_px)?;
            let func = CudaRuntime::load_function(&self.module, desc.name)?;
            let grid = n_u32.div_ceil(256).max(1);
            GpuLaunch::new(s, &func, desc)
                .const_f64(&d_u, 24)
                .mut_f64(&mut d_r, n_px)
                .mut_f64(&mut d_g, n_px)
                .mut_f64(&mut d_b, n_px)
                .u32(&w_u32)
                .u32(&h_u32)
                .u32(&rs_u32)
                .u32(&tr_u32)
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
        pub fn render_kernel(
            &self,
            desc: &KernelDescriptor,
            uniforms: &[f64; 24],
            width: usize,
            height: usize,
            seed: u64,
        ) -> Result<HdrImage, McError> {
            self.render_tile(desc, uniforms, width, height, 0, height, seed)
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
    type PixelFn = fn(&[f64; 24], u32, u32, u32, u32, u64) -> [f64; 3];
    #[cfg(feature = "cuda")]
    type ParityCase<'a> = (&'a KernelDescriptor, [f64; 24], PixelFn);

    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_stars_rt_matches_cpu_parity() -> Result<(), McError> {
        let req = std::env::var("ATOME_REQUIRE_GPU").as_deref() == Ok("1");
        let renderer = match GpuStarsRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                if req {
                    return Err(e);
                }
                return Ok(());
            }
        };
        let w = 32_usize;
        let h = 24_usize;
        let seed = 0x57A4_0001_u64;
        let cases: [ParityCase<'_>; 4] = [
            (
                &STARS_TDE_TRACE_DESCRIPTOR,
                crate::tde::pack_tde_uniforms(&crate::tde::TdeConfig::default(), 0.2),
                crate::tde::eval_tde_pixel,
            ),
            (
                &STARS_PULSAR_TRACE_DESCRIPTOR,
                crate::neutron_star::pack_pulsar_uniforms(
                    &crate::neutron_star::PulsarConfig::default(),
                    11.8,
                ),
                crate::neutron_star::eval_pulsar_pixel,
            ),
            (
                &STARS_PHOTO_TRACE_DESCRIPTOR,
                crate::stellar::pack_star_uniforms(
                    crate::stellar::StarPreset::Solar,
                    0.35,
                ),
                crate::stellar::eval_photosphere_pixel,
            ),
            (
                &STARS_SN_TRACE_DESCRIPTOR,
                crate::supernova::pack_supernova_uniforms(
                    crate::supernova::SupernovaPreset::KilonovaGw170817,
                    1.5,
                ),
                crate::supernova::eval_supernova_pixel,
            ),
        ];
        for (desc, u, cpu_fn) in cases {
            let gpu_img = renderer.render_kernel(desc, &u, w, h, seed)?;
            let mut max_diff = 0.0_f32;
            for py in 0..h {
                for px in 0..w {
                    let c = cpu_fn(
                        &u,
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
        let full =
            renderer.render_kernel(&STARS_SN_TRACE_DESCRIPTOR, &sn_u, w, h, seed)?;
        let half = h / 2;
        let top = renderer.render_tile(
            &STARS_SN_TRACE_DESCRIPTOR,
            &sn_u,
            w,
            h,
            0,
            half,
            seed,
        )?;
        let bot = renderer.render_tile(
            &STARS_SN_TRACE_DESCRIPTOR,
            &sn_u,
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
}
