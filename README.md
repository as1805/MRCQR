# Mixed-Precision Randomized CholeskyQR (MRCQR)

GPU implementation of **MRCQR** — a randomized, sketch-based QR factorization for
tall-and-skinny matrices ($m \gg n$) — at three sketch precisions (FP64, FP32, FP16),
alongside an optimised **CholeskyQR2** reference.

---

## Algorithm

MRCQR preconditions $A$ with a randomized sketch before applying a single
CholeskyQR pass, instead of the two passes required by CholeskyQR2.

**Sketch phase** (precision-dependent):
1. Apply a random Rademacher diagonal sign flip (fused int8 kernel).
2. FFT the result column-wise (`D2Z` / `R2C` / `cufftXt` for FP64 / FP32 / FP16).
3. Select $c = 3n$ rows (Re + Im parts) → sketch matrix $S \in \mathbb{R}^{2c \times n}$.
4. QR-factorize the sketch: $SA \approx Q_s R_s$.

**CholQR phase** (always FP64):
1. TrsmPre  — $A \leftarrow A R_s^{-1}$ (in-place `SIDE_RIGHT`, no transposes).
2. GEMM     — $G = A^T A$.
3. Cholesky — $G = R_c^T R_c$.
4. TrsmFin  — $A \leftarrow A R_c^{-1}$ (in-place `SIDE_RIGHT`, no transposes).

Output: $Q = A$ (orthonormal), $R = R_c \cdot R_s$ (upper triangular).

**Key optimisations vs. prior implementation:**
- In-place `SIDE_RIGHT` TRSM eliminates all `cublasDgeam` transpose copies
  (reduces wasted memory traffic from ~26 GB to 0 at $m=2^{20}$, $n=200$).
- Fused Rademacher kernel (int8 diagonal, sign flip + type cast in one pass).
- FP32/FP16 sketch halves FFT buffer size and DiagMult write bandwidth.
- Peak live $m \times n$ device buffers reduced from 4 to 2.

**CholeskyQR2** uses the same `SIDE_RIGHT` in-place optimisation (two passes,
zero `geam` calls, one live $m \times n$ buffer).

---

## Repository structure

```
common.cuh           Error-checking macros and GPU event timer (EV struct)
mrcqr.cu / .hpp      MRCQR library — mrcqr_fp64 / mrcqr_fp32 / mrcqr_fp16
cholqr2.cu / .hpp    Optimised CholQR2 library — cholqr2
driver_accuracy.cu   Accuracy benchmark: sweeps condition number 10^2 – 10^15
driver_perf.cpp      Performance benchmark: sweeps n = 10:10:500 at m = 2^20
plot_accuracy.m      MATLAB script → accuracy_vs_cond.eps
plot_perf.m          MATLAB script → perf_time.eps, perf_speedup.eps, perf_flops.eps
Makefile
```

---

## API

All functions share the same convention:

```cpp
// mrcqr.hpp
void mrcqr_fp64(const double* h_A, int m, int n, int c,
                double* h_Q, double* h_R, double& time_s, int trials = 1);
void mrcqr_fp32(const double* h_A, int m, int n, int c,
                double* h_Q, double* h_R, double& time_s, int trials = 1);
void mrcqr_fp16(const double* h_A, int m, int n, int c,
                double* h_Q, double* h_R, double& time_s, int trials = 1);

// cholqr2.hpp
void cholqr2(const double* h_A, int m, int n,
             double* h_Q, double* h_R, double& time_s, int trials = 1);
```

- `h_A`, `h_Q`, `h_R` are host pointers (column-major).
- `c` is the sketch size; recommended `c = 3*n`.
- `time_s` returns the **average GPU computation time in seconds**, excluding
  host↔device copy overhead. Device buffers are allocated once; `trials`
  timed iterations are run with a backup restore between them.

---

## Building

```bash
# Edit CUDA_PATH in Makefile if needed (default: /opt/apps/sysnet/cuda/cuda-12.8)
# Edit -gencode flags for your GPU architecture (sm_70=V100, sm_80=A100, sm_90=H100)
make            # builds driver_accuracy and driver_perf
make clean
```

No external dependencies beyond the CUDA Toolkit (no Eigen, no external BLAS).

---

## Running the experiments

```bash
# Accuracy vs. condition number (m=2^17, n=50, kappa=10^2..10^15)
make run_accuracy        # saves to results/accuracy_TIMESTAMP.txt

# Performance benchmark (m=2^20, n=10:10:500, 5 trials)
make run_perf            # saves to results/perf_TIMESTAMP.txt
```

Paste the `MATLAB DATA` block from either results file into the corresponding
`plot_*.m` script and run it in MATLAB to generate the EPS figures.

---

## GPU architecture

Compiled for `sm_70` (V100) and `sm_90` (H100) by default.
For A100 add `-gencode=arch=compute_80,code=sm_80` to `NVCCFLAGS` in the Makefile.

Memory requirements at $m = 2^{20}$, $n = 500$: ~16 GB device memory (dominated
by two live $m \times n$ double buffers).
