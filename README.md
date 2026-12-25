# kss-silicon

![kss-silicon header](assets/header.jpg)

**Abowd–Kramarz–Margolis (1999) Two-Way Worker–Firm Fixed Effects & Kline–Saggio–Sølvsten (2020) Exact Leave-One-Out Bias-Corrected Variance Decomposition in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/kss_arm64` is a **16,630-byte** standalone macOS Apple Silicon executable emitted directly from pure Python stdlib into raw 32-bit little-endian AArch64 + NEON FP64 machine words — **zero C compiler, zero assembler, zero linker, zero imported symbols (`nm -u` empty), direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`**. (The Mach-O header carries the standard `/usr/lib/libSystem.B.dylib` load command required by macOS `dyld`, while every runtime allocation, file I/O, and stdout write executes directly via kernel `svc #0x80` traps.)

On the official `rsaggio87/LeaveOutTwoWay` matched worker–firm log-wage test panel (`data/test.csv`, `1999 & 2001`: `71,614` observations → `63,462` connected → `56,044` leave-one-out connected, `28,022` workers, `1,684` firms, `6,414` movers), `dist/kss_arm64` runs the full exact pipeline (Union-Find connected component extraction, iterative Tarjan articulation-point mover pruning, Jacobi-PCG AKM solver, Reverse-BFS envelope Cholesky, triangular inverse, 2×4 register-tiled NEON `Q = W W'`, and exact per-observation leverages $P_{ii}$ & KSS bias correction) in **97.90 ms** compute-only on Apple M5 Max (**2.41× faster** than 1×4 strict-IEEE `clang -O3 -mcpu=native`, **3.17× faster** compute / **4.20× faster** wall-clock than Python `scipy.sparse.linalg`, and **dead even (`1.003×`)** with a matched 2×4 `<arm_neon.h>` NEON-intrinsics C baseline at **98.17 ms**) with **Parity Class A** (`rel < 1e-10` across all scalars and all `56,044` leverages, `max |ΔP_ii| = 5.31e-14` vs Python and `0.0` bit-identical vs 2×4 NEON-C).

![AKM vs KSS Benchmark](assets/kss_benchmark.png)

---

## Empirical Decomposition (`rsaggio87/LeaveOutTwoWay` `data/test.csv`, 1999 & 2001)

On the official `rsaggio87/LeaveOutTwoWay` matched worker–firm log-wage test panel (`N_raw = 71,614`, `W_raw = 35,807`, `F_raw = 5,301`), Union-Find extracts the largest bipartite connected component (`N_cc = 63,462`, `W_cc = 31,731`, `F_cc = 3,131`), and iterative Tarjan articulation-point mover pruning removes `1,423` bridge movers in 1 pass (recorded in `data/benchmark_results.json`) to obtain the exact **Leave-One-Out (LOO) Connected Set** (`N_loo = 56,044`, `W_loo = 28,022`, `F_loo = 1,684`, `6,414` movers, exact `max P_ii = 0.908528 < 1.0`, `sum P_ii = 29,705 = W_loo + F_loo - 1`).

Applying the KSS (2020) observation-level leave-one-out limited-mobility bias correction (under observation-level independent errors, KSS Sections 2 & 5) shifts the point estimates of the log wage variance decomposition (`Var(y) = 0.124504`):

| Variance Component | AKM Plug-In (Biased) | Share of `Var(y)` | KSS (2020) Exact LOO | Share of `Var(y)` | Obs-Level LOO Point-Estimate Shift |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Firm effects `Var(ψ)`** | `0.019821` | `15.92%` | **`0.010289`** | **`8.26%`** | Reduced by **48.1%** (`-0.009533`) |
| **Worker–firm sorting `2·Cov(α, ψ)`** | `-0.007818` | `-6.28%` | **`+0.009117`** | **`+7.32%`** | Point estimate shifts negative → positive |
| **Worker effects `Var(α)`** | `0.103539` | `83.16%` | **`0.085346`** | **`68.55%`** | Reduced by **17.6%** (`-0.018193`) |
| **Sorting correlation `Corr(α, ψ)`** | `-0.086290` | — | **`+0.153827`** | — | Point estimate shifts `-0.0863 → +0.1538` (see caveats below) |
| **AKM fit `R²`** | `0.928025` | — | — | — | Exact rank `W + F - 1 = 29,705` |

---

## Verified Interleaved Benchmarks & Parity Class A (`Apple M5 Max`, macOS arm64)

All four engines read the identical `KSS1` binary tensor (`data/kss_veneto.bin`, `1,145,872` bytes) and compute exact leverages $P_{ii}$ and exact KSS bias quadratic forms $B_{ii}^{\text{fe}}, B_{ii}^{\text{cov}}, B_{ii}^{\text{pe}}$ for all `56,044` observations (no Monte Carlo / JLL approximations):
* **`dist/kss_arm64`**, **`dist/kss_c_simd`**, and **`dist/kss_c`** share the **exact same algorithm**: Union-Find connected component + iterative Tarjan articulation-point LOO pruning + Jacobi-PCG AKM solve + 2-pass Reverse-BFS envelope Cholesky + triangular inverse + symmetric Schur inverse $Q = W W'$.
* **`baselines/python/kss_oracle.py`** is an **independent reference oracle** using `scipy.sparse.csgraph.connected_components`, iterative Tarjan pruning, `scipy.sparse.linalg.cg`, and `scipy.sparse.linalg.splu` (SuperLU).

All four engines are timed in an **interleaved round-robin schedule** (1 warmup round; 7 timed rounds for all native binaries, 5 timed rounds for Python) using Apple Silicon's fixed-frequency monotonic hardware timer (`CNTVCT_EL0 / CNTFRQ_EL0` in ARM64 & C) and `time.perf_counter` (Python).

### Interleaved Runtime Comparison (`Apple M5 Max`, Median of 7 Native / 5 Python Runs)

| Engine | Implementation / Stack | Compute-Only Median (Min–Max) | Ratio vs ARM64 | End-to-End Wall Median | Wall Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`dist/kss_arm64`** | Raw ARM64 + 128-bit NEON (`16,630` B, 0 imported symbols) | **`97.90 ms`** (`97.74–99.29`) | **`1.00×`** | **`101.57 ms`** | **`1.00×`** |
| **`dist/kss_c_simd`** | Matched 2×4 NEON-Intrinsics C (`clang -O3 -mcpu=native` + `<arm_neon.h>`, strict IEEE-754) | **`98.17 ms`** (`97.99–99.35`) | **`1.00×`** | **`102.06 ms`** | **`1.00×`** |
| **`dist/kss_c`** | 1×4 Strict-IEEE C (`clang -O3 -mcpu=native`, scalar FMA loop) | `235.95 ms` (`235.11–241.13`) | **`2.41×`** | `239.87 ms` | **`2.36×`** |
| **`kss_oracle.py`** | Python (`scipy.sparse.csgraph` + `cg` + `splu`) | `310.74 ms` (`308.68–312.67`) | **`3.17×`** | `426.54 ms` | **`4.20×`** |

**Causal Attribution (Why `dist/kss_c_simd` Matters):** Comparing `dist/kss_arm64` (`97.90 ms`) against `dist/kss_c` (`235.95 ms`) measures **2×4 register-tiled 8-accumulator NEON SIMD** against **strict-IEEE 1×4 scalar FMA C** (`2.41×` speedup, because without `-ffast-math` or explicit intrinsics, `clang` preserves strict IEEE-754 left-to-right reduction order). When `clang -O3 -mcpu=native` is given the **exact same 2×4 `<arm_neon.h>` microkernel** (`baselines/c/kss_c_simd.c`), it runs in `98.17 ms` (`1.003×`), demonstrating that virtually all of the `2.41×` gain comes from the 2×4 NEON tiling/reassociation, while raw ARM64 and LLVM reach exact performance parity (`~1.00×`, `TIE`).

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Audit Field | Verified Measurement / Finding |
| :--- | :--- |
| **`arm64_ms`** | **`97.90 ms`** post-fix (7-round interleaved median, min `97.74`, max `99.29`; pre-fix live on M5 Max: `102.25 ms` vs `93.56 ms` = `0.915×` and `116.45 ms` vs `107.18 ms` = `0.920×`; prior published M5: `113.43 ms` vs `100.22 ms` = `0.884×`) |
| **`fair_c_ms`** | **`98.17 ms`** (7-round interleaved median, min `97.99`, max `99.35`; `clang -O3 -mcpu=native -Wall -Wextra -lm`, Apple clang 21.0.0) |
| **`live_ratio`** | **`1.003×`** (`98.17 / 97.90` compute-only; `1.005×` wall; `1.023×` on independent 15-round alternating check) |
| **`asm_handicap_found`** | **Yes (Case B — fixed):** All 53 NEON/FP64 accumulator zeroings in `silicon/build_kss.py` previously emitted `eor.16b vD, vD, vD` instead of ARM64's zero-operand `movi.2d vD, #0` (`0x6F00E400`), which `clang -O3` emits automatically. On Apple M5 Max, `eor.16b` is not a dependency-breaking zero idiom and preserves a false RAW dependency across loop iterations, serializing consecutive Cholesky dot products (`P4b_chol`: `24.37 → 18.00 ms`, `-6.37 ms`), `Q = W W'` tiles (`P4d_symq`: `46.82 → 45.72 ms`, `-1.11 ms`), and PCG SpMV rows (`P3_pcg`: `1.09 → 0.64 ms`, `-0.44 ms`). Controlled microbenchmarks confirmed `2.03×` slowdown at `N = 200` (matching Cholesky's `avg_k = 196.83`, fitting inside the ROB) decaying to `1.13×` at `N = 2000`. Replacing all 53 sites with `movi_2d_zero` (`movi.2d vD, #0`) kept binary size (`16,630 B`) and all 56,044 `P_ii` values bit-identical (`0.00e+00` vs 2×4 NEON-C) while eliminating the ~8% deficit. |
| **`c_ffast_math_check`** | **CLEAN (`strict IEEE-754`)** — zero `-ffast-math`, zero `-Ofast`, zero relaxed-FP flags in `baselines/c/kss_c_simd.c` or `scripts/verify.sh`. |
| **`verdict`** | **`TIE` (`1.003×`)** — reclassified from lower-tail `LLVM_WINS` (`0.884×` prior / `0.915×` pre-fix live) to exact parity after removing the `eor.16b` false-dependency handicap. |

### Exact 17-Digit Parity Verification — **Parity Class A** (Dynamically Enforced: Relative `< 1e-10`, Unit-Scale Abs `< 1e-10`)

| Quantity | `dist/kss_arm64` | `dist/kss_c_simd` (2×4 NEON-C) | `dist/kss_c` (1×4 C) | Python `scipy.sparse.linalg` | Max Abs vs Py | Max Rel vs Py |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `n_cc / n_loo / w_loo / f_loo` | `63462 / 56044 / 28022 / 1684` | `63462 / 56044 / 28022 / 1684` | `63462 / 56044 / 28022 / 1684` | `63462 / 56044 / 28022 / 1684` | `0` | `0` |
| `loo_iters / pcg_iters` | `1 / 110` | `1 / 110` | `1 / 110` | `1 / 110` | `0` | `0` |
| `var_y` | `0.12450368574632904` | `0.12450368574632903` | `0.12450368574632903` | `0.12450368574633051` | `1.47e-15` | `1.18e-14` |
| `var_psi_pi` | `0.01982140811096881` | `0.01982140811096881` | `0.01982140811097568` | `0.01982140811097031` | `1.50e-15` | `7.58e-14` |
| `cov_ap_pi` | `-0.00390911495207851` | `-0.00390911495207851` | `-0.00390911495207855` | `-0.00390911495206863` | `9.89e-15` | `2.53e-12` |
| `var_psi_kss` | `0.01028877415150311` | `0.01028877415150311` | `0.01028877415150993` | `0.01028877415150579` | `2.67e-15` | `2.60e-13` |
| `var_alpha_kss` | `0.08534603051988690` | `0.08534603051988696` | `0.08534603051988687` | `0.08534603051991173` | `2.48e-14` | `2.91e-13` |
| `cov_ap_kss` | `0.00455831936197502` | `0.00455831936197505` | `0.00455831936197503` | `0.00455831936196442` | `1.06e-14` | `2.32e-12` |
| `corr_ap_kss` | `0.15382653897936535` | `0.15382653897936649` | `0.15382653897931475` | `0.15382653897896545` | `4.00e-13` | `2.60e-12` |
| `pii_max` | `0.9085281661103501` | `0.9085281661103500` | `0.9085281661103501` | `0.9085281661103499` | `2.22e-16` | `2.44e-16` |
| `pii_sum` (`== rank 29,705`) | `29705.000000000124` | `29705.000000000044` | `29705.000000000044` | `29705.000000000000` | `1.24e-10` | **`4.16e-15`** |
| **All 56,044 exact `P_ii`** | 56,044 FP64 values | vs NEON-C: `0.00e+00` | vs 1×4 C: `1.91e-14` | vs Python: `5.31e-14` | **`5.31e-14`** | **`6.70e-14`** |

Additional regression tests in `tests/test_parity.py` verify all four engines on: (1) an unbalanced stress panel ($T_w \in \{1, 2, 3, 4\}$ with singletons, bridge movers, and disconnected islands, enforcing `< 1e-12` abs/rel parity, `loo_iters >= 1`, `pii_max < 1`, and trace identity), (2) a brute-force dense hat-matrix small-panel exact test ($P = X(X'X)^{-1}X'$ and explicit observation-space quadratic forms to `< 1e-12`), (3) an economically valid negative-KSS-variance fixture (`var_psi_kss < 0`, verifying `corr_ap_kss = nan` prints cleanly without hanging), (4) malformed/truncated/overflow/OOB-ID/NaN inputs (clean exit code `2`), and (5) single-firm and empty-LOO degenerate graphs (clean exit code `6`).

---

## Raw Machine-Code Disassembly (`otool -tvj dist/kss_arm64`)

`dist/kss_arm64` totals **`16,630` bytes** (`4,096` B Mach-O header + load-command padding + `11,360` B `__text` [`2,840` raw ARM64 instructions] + `584` B `__const` rodata + `344` B 16 KiB page alignment padding + `246` B inline SHA-256 `LC_CODE_SIGNATURE`), including **`147` 128-bit NEON `.2d` SIMD instructions** (`94` arithmetic/broadcast `fmla.2d`, `fmls.2d`, `fmul.2d`, `fadd.2d`, `fsub.2d`, `faddp.2d`, `dup.2d` + `53` dependency-breaking `movi.2d #0` zero idioms).

### Entry Prologue, Direct XNU Syscalls & Fixed-Frequency Hardware Timer (`CNTVCT_EL0`)

| Address | Raw Hex Word | ARM64 Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100001000` | `aa0003f3` | `mov x19, x0` | Save `argc` (clean prologue, zero `mov x*, sp`) |
| `0x100001004` | `aa0103f4` | `mov x20, x1` | Save `argv` |
| `0x100001034` | `d28018b0` | `mov x16, #0xc5` | XNU `SYS_mmap` (197) for state block |
| `0x100001038` | `d4001001` | `svc #0x80` | Direct kernel trap (zero `libc` `malloc`) |
| `0x10000103c` | `54000083` | `b.lo 0x10000104c` | Check macOS carry flag (`b.cc` = success, else exit 3) |
| `0x100001108` | `d53be040` | `mrs x0, CNTVCT_EL0` | Start fixed-frequency monotonic hardware timer |
| `0x100001110` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read timer tick frequency (Hz) |

### 2×4 Register-Tiled 128-bit NEON Microkernel (`Q = W W'`, 32 FP64 FMAs / iter)

Our 2×4 NEON microkernel keeps **8 independent 128-bit FP64 accumulators (`v8–v15`)** in flight simultaneously with paired 256-bit `ldp q*, q*, [x*], #0x20` loads:

| Address | Raw Hex Word | ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100003530` | `acc11464` | `ldp q4, q5, [x3], #0x20` | Load 4× FP64 from `W[j+0, k..k+3]` |
| `0x100003534` | `acc11c86` | `ldp q6, q7, [x4], #0x20` | Load 4× FP64 from `W[j+1, k..k+3]` |
| `0x100003538` | `acc144b0` | `ldp q16, q17, [x5], #0x20` | Load 4× FP64 from `W[j+2, k..k+3]` |
| `0x10000353c` | `acc14cd2` | `ldp q18, q19, [x6], #0x20` | Load 4× FP64 from `W[j+3, k..k+3]` |
| `0x100003540` | `4e64cc08` | `fmla.2d v8, v0, v4` | `Q[i+0, j+0] += W[i+0, k..k+1] * W[j+0, k..k+1]` |
| `0x100003544` | `4e66cc09` | `fmla.2d v9, v0, v6` | `Q[i+0, j+1] += W[i+0, k..k+1] * W[j+1, k..k+1]` |
| `0x100003548` | `4e70cc0a` | `fmla.2d v10, v0, v16` | `Q[i+0, j+2] += W[i+0, k..k+1] * W[j+2, k..k+1]` |
| `0x10000354c` | `4e72cc0b` | `fmla.2d v11, v0, v18` | `Q[i+0, j+3] += W[i+0, k..k+1] * W[j+3, k..k+1]` |
| `0x100003550` | `4e64cc4c` | `fmla.2d v12, v2, v4` | `Q[i+1, j+0] += W[i+1, k..k+1] * W[j+0, k..k+1]` |
| `0x10000357c` | `4e73cc6f` | `fmla.2d v15, v3, v19` | `Q[i+1, j+3] += W[i+1, k+2..k+3] * W[j+3, k+2..k+3]` |

---

## Primary-Source Dataset & Provenance

* **Dataset:** Official matched worker–firm log-wage test panel (`1999` & `2001`), packaged as `data/test.csv` in Raffaele Saggio's [`rsaggio87/LeaveOutTwoWay`](https://github.com/rsaggio87/LeaveOutTwoWay) companion repository to Kline, Saggio & Sølvsten (2020) (documented in [`doc/VIGNETTE.tex`](https://github.com/rsaggio87/LeaveOutTwoWay/blob/master/doc/VIGNETTE.tex)).
* **Source URL:** `https://raw.githubusercontent.com/rsaggio87/LeaveOutTwoWay/master/data/test.csv`
* **Exact Checksums (pinned to LF via `.gitattributes`, verified in `data/manifest.json`):**
  * `data/kss_test.csv` (`4,156,928` bytes): SHA-256 `93e57a413a8cfccdcb043c5d793105a67b2dc9ebd27d5d3a4f1800abf89a2241`
  * `data/kss_veneto.bin` (`1,145,872` bytes): SHA-256 `ee5e00efeb0a8e846dc09a5574ecefb7a3e5a852288793433503a4165373480e`

### Academic Citations
1. Abowd, J. M., Kramarz, F., & Margolis, D. N. (1999). *High Wage Workers and High Wage Firms*. **Econometrica**, 67(2), 251–333.
2. Andrews, M. J., Gill, L., Schank, T., & Upward, R. (2008). *High wage workers and low wage firms: negative assortative matching or limited mobility bias?* **Journal of the Royal Statistical Society: Series A**, 171(3), 673–697.
3. Kline, P., Saggio, R., & Sølvsten, M. (2020). *Leave-Out Estimation of Variance Components*. **Econometrica**, 88(5), 1859–1898.

---

## Quick Reproduction

```bash
# 1. Build raw ARM64+NEON binary (zero compiler/libc) & both C baselines
python3 silicon/build_kss.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/kss_c.c -o dist/kss_c
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/kss_c_simd.c -o dist/kss_c_simd

# 2. Run directly on the LeaveOutTwoWay test panel (17-digit FP64 output + cntvct_el0 compute_ms)
./dist/kss_arm64 data/kss_veneto.bin

# 3. Run full 6-gate local verification suite (build, ruff, binary hygiene, Parity Class A + edge cases, visuals, cost guard)
./scripts/verify.sh

# 4. Re-run interleaved 4-engine benchmarks & regenerate figure
uv run --with numpy --with scipy python3 scripts/benchmark.py
uv run --with numpy --with matplotlib python3 scripts/plot_benchmark.py
```

---

## Scope, Econometric Caveats, Safety Guards & Where We Lose

* **Econometric Identification & Inference Caveats (KSS 2020, Sections 2 & 5):** Observation-level unbiasedness of $\hat{\sigma}_i^2 = y_i \hat{e}_i / (1 - P_{ii})$ relies on **conditionally independent observation-level errors** ($\mathbb{E}[\varepsilon_i \varepsilon_j \mid X] = 0$ for $i \neq j$). In multi-period employer–employee panels, **within-worker serial correlation** across spells can violate observation-level independence and require match-level leave-out (`leave_out_level = 'matches'`, block-leverage $(I - P_{\text{spell}})^{-1}$ inversions not implemented here). Moreover, a point-estimate sign reversal (`Corr(α, ψ)` from `-0.0863` to `+0.1538`) is subject to sampling uncertainty around both the numerator and denominator of the bias-corrected correlation (standard errors / KSS inference are not computed here). Additional time-varying covariates $X_{it}$ should be partialled out beforehand as in KSS Section 5.
* **Exact Schur Inverse Scales as $O(F_0^3)$ ($F_0 = F_{\text{loo}} - 1$):** Computing the exact inverse $Q = L_0^{-1}$ eliminates all Monte Carlo / Johnson–Lindenstrauss (JLL) approximation noise and runs in `97.90 ms` (`98.17 ms` in 2×4 NEON-C) at the measured panel size $F_{\text{loo}} = 1{,}684$. Because dense storage scales as $O(F_0^2)$ and factorization as $O(F_0^3)$, very large administrative registers (tens of thousands of firms) favor stochastic JLL random projections paired with combinatorial/algebraic multigrid preconditioners (`LeaveOutTwoWay` / `pytwoway`).
* **Where Compiled / Vendor Libraries Win:** On this exact 2×4 NEON microkernel after removing the `eor.16b` false-dependency handicap, `dist/kss_arm64` (`97.90 ms`) and `clang -O3 -mcpu=native` compiling matched `<arm_neon.h>` intrinsics (`baselines/c/kss_c_simd.c`, `98.17 ms`) tie within noise (`1.003×`), with raw ASM edging out Clang by ~1 ms across the five NEON kernels (`92.69` vs `93.67 ms`) and Clang reclaiming ~1.4 ms on scalar graph/CSR/transpose phases. Furthermore, `dist/kss_arm64` runs single-threaded on one Apple Silicon P-core; vendor BLAS/LAPACK libraries such as Apple Accelerate AMX (`cblas_dsyrk` / `dpotrf`, single- or multi-core; not benchmarked here) would pull ahead on larger $F_0$.
* **Runtime Safety Guards:** All three native binaries (`dist/kss_arm64`, `dist/kss_c_simd`, `dist/kss_c`) enforce overflow-checked header dimensions and mapped file length, `0 <= worker_id < W` and `0 <= firm_id < F`, finite `y`, checked `mmap` syscalls, clean exit (`6`) on empty-LOO or single-firm (`F < 2`) degenerate graphs, positive Cholesky pivots (`> 1e-14`), PCG convergence/breakdown checks, `1 - P_ii > 1e-12`, and NaN/Inf-safe printing (outputting `corr_ap_kss=nan` cleanly whenever an economically valid KSS variance estimate is `<= 0`).
* **Platform Specificity:** `dist/kss_arm64` targets macOS Apple Silicon (ARM64 Mach-O + XNU `svc #0x80` ABI). Cross-platform reproduction is provided via `baselines/c/kss_c.c` (with POSIX `clock_gettime(CLOCK_MONOTONIC)` fallback on non-AArch64 hosts) and `baselines/python/kss_oracle.py`.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (kss-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics matches raw ASM at parity (`1.003×`, `TIE`, `97.90` vs `98.17 ms` on Apple M5 Max after fixing the `eor.16b` zero-idiom handicap) and remains strictly preferable to maintain.** With 0.0 bit-identical leverages, Rust/C + NEON matches raw machine code speed on the full graph-pruning + sparse-Cholesky pipeline while delivering compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling (`rayon`/`pthread`) without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`AKM Leave-One-Out KSS (71,614 worker-firm obs, exact P_ii)`) | **`97.90 ms`** (`1.00×`) | `98.17 ms` (**`1.00×`**, `TIE`) | `235.95 ms` (`2.41×`) | 310.74 ms (`3.17×` vs SciPy sparse; `4.20×` wall) |
| **Binary Footprint & Imports** | **`16,630 B`**, `208` NEON/Q ops (`147` `.2d`), **`0` libc/libm imports** | `50,760 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT — see [LICENSE](LICENSE).
