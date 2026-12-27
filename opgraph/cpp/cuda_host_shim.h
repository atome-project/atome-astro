// SPDX-License-Identifier: MIT
// Host C++20 CUDA execution shim for compiling and emulating live
// crates/atome-astro-rt/kernels/*.cu without an NVIDIA GPU.
// Provides a persistent 256-thread CtaPool gated by std::barrier<> fences
// to verify CTA-arrival-order invariance across permuted block schedules.

#ifndef ATOME_ASTRO_OPGRAPH_CUDA_HOST_SHIM_H
#define ATOME_ASTRO_OPGRAPH_CUDA_HOST_SHIM_H

#include <barrier>
#include <cstddef>
#include <thread>
#include <vector>


// - host shim macros section                                              - //

#define ATOME_ASTRO_CUDA_SHIMS_DEFINED
#define ATOME_MC_CUDA_SHIMS_DEFINED
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)

namespace atome_astro_shim {

struct Dim3 {
    unsigned x;
    unsigned y;
    unsigned z;
};

}  // namespace atome_astro_shim

inline thread_local atome_astro_shim::Dim3 threadIdx{0U, 0U, 0U};
inline thread_local atome_astro_shim::Dim3 blockIdx{0U, 0U, 0U};
inline atome_astro_shim::Dim3              blockDim{1U, 1U, 1U};
inline atome_astro_shim::Dim3              gridDim{1U, 1U, 1U};
inline std::barrier<>*                     g_atome_astro_cta_bar = nullptr;

inline void __syncthreads()
{
    if (g_atome_astro_cta_bar != nullptr) {
        g_atome_astro_cta_bar->arrive_and_wait();
    }
}


// - cta pool section                                                      - //

namespace atome_astro_shim {

class CtaPool {
  public:
    static constexpr unsigned kMaxBlock = 256U;

    explicit CtaPool(const unsigned block)
        : block_(block), bar_(static_cast<std::ptrdiff_t>(block)),
          start_(static_cast<std::ptrdiff_t>(block) + 1),
          done_(static_cast<std::ptrdiff_t>(block) + 1)
    {
        ts_.reserve(block_);
        for (unsigned t = 0U; t < block_; ++t) {
            ts_.emplace_back([this, t] {
                threadIdx = {t, 0U, 0U};
                for (;;) {
                    start_.arrive_and_wait();
                    if (quit_) {
                        return;
                    }
                    blockIdx = {cur_bx_, 0U, 0U};
                    fn_(ctx_);
                    done_.arrive_and_wait();
                }
            });
        }
    }

    ~CtaPool()
    {
        quit_ = true;
        start_.arrive_and_wait();
        for (auto& th : ts_) {
            th.join();
        }
    }

    CtaPool(const CtaPool&)            = delete;
    CtaPool& operator=(const CtaPool&) = delete;

    template <class F>
    void run_schedule(const std::vector<unsigned>& schedule,
                      const unsigned               grid,
                      F&                           f)
    {
        gridDim               = {grid, 1U, 1U};
        blockDim              = {block_, 1U, 1U};
        g_atome_astro_cta_bar = &bar_;
        ctx_                  = static_cast<void*>(&f);
        fn_                   = [](void* p) { (*static_cast<F*>(p))(); };
        for (const unsigned bx : schedule) {
            cur_bx_ = bx;
            start_.arrive_and_wait();
            done_.arrive_and_wait();
        }
        g_atome_astro_cta_bar = nullptr;
    }

  private:
    unsigned       block_{0U};
    std::barrier<> bar_;
    std::barrier<> start_;
    std::barrier<> done_;
    unsigned       cur_bx_{0U};
    bool           quit_{false};
    void*          ctx_{nullptr};
    void (*fn_)(void*) = nullptr;
    std::vector<std::thread> ts_{};
};

template <class F>
inline void launch_permuted_1d(const std::vector<unsigned>& schedule,
                               const unsigned               grid,
                               const unsigned               block,
                               F                            f)
{
    if (block == CtaPool::kMaxBlock) {
        static CtaPool pool(CtaPool::kMaxBlock);
        pool.run_schedule(schedule, grid, f);
        return;
    }
    CtaPool pool(block);
    pool.run_schedule(schedule, grid, f);
}

template <class F>
inline void launch_cta_1d(const unsigned grid, const unsigned block, F f)
{
    std::vector<unsigned> sched(grid);
    for (unsigned b = 0U; b < grid; ++b) {
        sched[b] = b;
    }
    launch_permuted_1d(sched, grid, block, f);
}

}  // namespace atome_astro_shim

#endif
