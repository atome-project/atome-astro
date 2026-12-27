// SPDX-License-Identifier: MIT

//! # Live-GPU N-body solver (`--features cuda`)
//!
//! Executes `kernels/galaxy_nbody.cu` (`galaxy_direct_accel`,
//! `galaxy_kick_drift`, `galaxy_kick_close`) together with `atome-mc-cuda`'s
//! shared `reduce_tallies.cu` directly on NVIDIA silicon via
//! `atome_mc_cuda::driver::GpuLaunch`. This crate remains strictly
//! `#![forbid(unsafe_code)]`.

use atome_mc_cuda::launch::{BlockRule, GridRule, KernelDescriptor, ParamKind};

use ParamKind::{ConstF64, F64, MutF64, U32};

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

// - live cuda galaxy solver section                                                  - //

#[cfg(feature = "cuda")]
mod live {
    use super::{
        GALAXY_DIRECT_ACCEL_DESCRIPTOR, GALAXY_KICK_CLOSE_DESCRIPTOR,
        GALAXY_KICK_DRIFT_DESCRIPTOR, GALAXY_NBODY_SRC,
    };
    use crate::types::{GalaxyState, SimParams};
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
}

#[cfg(feature = "cuda")]
pub use live::GpuGalaxySolver;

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
}
