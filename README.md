# kss-silicon

![kss-silicon header](assets/header.jpg)

**Abowd–Kramarz–Margolis (1999) Two-Way Worker–Firm Fixed Effects & Kline–Saggio–Sølvsten (2020) Exact Leave-One-Out Bias-Corrected Variance Decomposition in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/kss_arm64` is a **16,630-byte** standalone macOS Apple Silicon executable emitted directly from pure Python stdlib into raw 32-bit little-endian AArch64 + NEON FP64 machine words — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports (`nm -u` empty), direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`**.

On the official `rsaggio87/LeaveOutTwoWay` Veneto matched employer–employee sample (`71,614` observations → `63,462` connected → `56,044` leave-one-out connected, `28,022` workers, `1,684` firms, `6,414` movers), `dist/kss_arm64` executes the full exact pipeline (Union-Find connected component extraction, iterative Tarjan articulation-point mover pruning, Jacobi-PCG AKM solver, Reverse-BFS envelope Cholesky, triangular inverse, 2×4 register-tiled NEON `Q = W W'`, and exact per-observation leverages $P_{ii}$ & KSS bias correction) in **110.4 ms** compute-only (**2.21× faster** than matched `clang -O3 -mcpu=native`, **3.04× faster** than Python `scipy.sparse.linalg`, and **4.03× faster** end-to-end wall-clock than Python) with **Parity Class A** (`max |ΔP_ii| = 5.31e-14` across all `56,044` observations).

![AKM vs KSS Benchmark](assets/kss_benchmark.png)

---

## Economic Findings (Veneto 1999 & 2001 LOO Connected Set)

On the real `rsaggio87/LeaveOutTwoWay` Veneto sample (`N_raw = 71,614`, `W_raw = 35,807`, `F_raw = 5,301`), Union-Find extracts the largest bipartite connected set (`N_cc = 63,462`, `W_cc = 31,731`, `F_cc = 3,131`), and iterative Tarjan articulation-point mover pruning removes `1,423` bridge movers in 1 pass to obtain the exact **Leave-One-Out (LOO) Connected Set** (`N_loo = 56,044`, `W_loo = 28,022`, `F_loo = 1,684`, `6,414` movers, exact `max P_ii = 0.908528 < 1.0`, `sum P_ii = 29,705 = W_loo + F_loo - 1`).

Removing Andrews et al. (2008) limited-mobility bias via exact KSS (2020) leave-one-out variance components dramatically reshapes the log wage variance decomposition (`Var(y) = 0.124504`):

| Variance Component | AKM Plug-In (Biased) | Share of `Var(y)` | KSS (2020) Exact LOO | Share of `Var(y)` | Limited-Mobility Bias Correction |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Firm effects `Var(ψ)`** | `0.019821` | `15.92%` | **`0.010289`** | **`8.26%`** | Cut by **48.1%** (`-0.009533`) |
| **Worker–firm sorting `2·Cov(α, ψ)`** | `-0.007818` | `-6.28%` | **`+0.009117`** | **`+7.32%`** | **Sign flips** negative → positive |
| **Worker effects `Var(α)`** | `0.103539` | `83.16%` | **`0.085346`** | **`68.55%`** | Reduced by **17.6%** (`-0.018193`) |
| **Sorting correlation `Corr(α, ψ)`** | `-0.086290` | — | **`+0.153827`** | — | **Spurious negative sorting eliminated** |
| **AKM fit `R²`** | `0.928025` | — | — | — | Exact rank `W + F - 1 = 29,705` |

---

## Verified Benchmarks & Parity Class A (`Apple M4`, macOS arm64)

All three engines read the identical `KSS1` binary tensor (`data/kss_veneto.bin`, `1,145,872` bytes) and run the exact same algorithm (no Monte Carlo / JLL approximations; exact leverages $P_{ii}$ and exact bias quadratic forms $B_{ii}^{\text{fe}}, B_{ii}^{\text{cov}}, B_{ii}^{\text{pe}}$ for all `56,044` observations). Internal compute-only time is measured via Apple Silicon's hardware `CNTVCT_EL0 / CNTFRQ_EL0` counter (ARM64 & C) and `time.perf_counter` (Python).

### Runtime Comparison (Median of 7 Runs ARM64/C, 5 Runs Python)

| Engine | Binary / Stack | Compute-Only Median (Min–Max) | Compute Speedup | End-to-End Wall Median | Wall Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`dist/kss_arm64`** | Raw ARM64 + 128-bit NEON (`16,630` B, 0 libc) | **`110.41 ms`** (`110.00–111.16`) | **`1.00×`** | **`113.13 ms`** | **`1.00×`** |
| **`dist/kss_c`** | Matched C (`clang -O3 -mcpu=native`) | `243.93 ms` (`241.53–247.40`) | **`2.21×`** | `246.82 ms` | **`2.18×`** |
| **`kss_oracle.py`** | Python (`scipy.sparse.linalg` `cg` + `splu`) | `335.27 ms` (`334.59–336.48`) | **`3.04×`** | `456.19 ms` | **`4.03×`** |

### Exact 17-Digit Parity Verification — **Parity Class A** (`< 1e-10`)

| Quantity | `dist/kss_arm64` | `dist/kss_c` (`clang -O3`) | Python `scipy.sparse.linalg` | Max Abs Error (vs Python) | Max Rel Error (vs Python) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `n_cc / n_loo / w_loo / f_loo` | `63462 / 56044 / 28022 / 1684` | `63462 / 56044 / 28022 / 1684` | `63462 / 56044 / 28022 / 1684` | `0` | `0` |
| `loo_iters / pcg_iters` | `1 / 110` | `1 / 110` | `1 / 110` | `0` | `0` |
| `var_y` | `0.12450368574632904` | `0.12450368574632903` | `0.12450368574633051` | `1.47e-15` | `1.18e-14` |
| `var_psi_pi` | `0.01982140811096881` | `0.01982140811097568` | `0.01982140811097031` | `1.50e-15` | `7.58e-14` |
| `cov_ap_pi` | `-0.00390911495207851` | `-0.00390911495207855` | `-0.00390911495206863` | `9.89e-15` | `2.53e-12` |
| `var_psi_kss` | `0.01028877415150311` | `0.01028877415150993` | `0.01028877415150579` | `2.67e-15` | `2.60e-13` |
| `var_alpha_kss` | `0.08534603051988690` | `0.08534603051988687` | `0.08534603051991173` | `2.48e-14` | `2.91e-13` |
| `cov_ap_kss` | `0.00455831936197502` | `0.00455831936197503` | `0.00455831936196442` | `1.06e-14` | `2.32e-12` |
| `corr_ap_kss` | `0.15382653897936535` | `0.15382653897931475` | `0.15382653897896545` | `4.00e-13` | `2.60e-12` |
| `pii_max` | `0.9085281661103501` | `0.9085281661103501` | `0.9085281661103499` | `2.22e-16` | `2.44e-16` |
| `pii_sum` (`== rank 29,705`) | `29705.000000000124` | `29705.000000000044` | `29705.000000000000` | `1.24e-10` | `4.16e-15` |
| **All 56,044 exact `P_ii`** | 56,044 FP64 values | vs C: `1.91e-14` max abs | vs Python: `5.31e-14` max abs | **`5.31e-14`** | **`6.70e-14`** |

Additional unbalanced stress test (`tests/test_parity.py`, $T_w \in \{1, 2, 3, 4\}$ with singletons, bridge movers, and disconnected islands) also passes Parity Class A (`max |ΔP_ii| = 3.89e-16` vs Python, `1.11e-16` vs C).

---

## Raw Machine-Code Disassembly (`otool -tvj dist/kss_arm64`)

`dist/kss_arm64` contains **2,704 raw ARM64 instructions** (`10,816` code bytes + `536` rodata bytes = **`16,630` bytes total** Mach-O with inline SHA-256 `LC_CODE_SIGNATURE`), including **94 128-bit NEON `.2d` SIMD instructions** (`fmla.2d`, `fmls.2d`, `fmul.2d`, `fadd.2d`, `fsub.2d`, `faddp.2d`, `dup.2d`).

### Entry Prologue, Direct XNU Syscalls & Hardware Timer (`CNTVCT_EL0`)

| Address | Raw Hex Word | ARM64 Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100001000` | `aa0003f3` | `mov x19, x0` | Save `argc` (clean prologue, zero `mov x*, sp`) |
| `0x100001004` | `aa0103f4` | `mov x20, x1` | Save `argv` |
| `0x100001034` | `d28018b0` | `mov x16, #0xc5` | XNU `SYS_mmap` (197) for state block |
| `0x100001038` | `d4001001` | `svc #0x80` | Direct kernel trap (zero `libc` `malloc`) |
| `0x1000010a0` | `d53be040` | `mrs x0, CNTVCT_EL0` | Start monotonic Apple Silicon cycle counter |
| `0x1000010a8` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read counter frequency (Hz) |

### 2×4 Register-Tiled 128-bit NEON Microkernel (`Q = W W'`, 32 FP64 FMAs / iter)

Why `dist/kss_arm64` beats `clang -O3 -mcpu=native` by **2.21×**: under strict IEEE-754 semantics (without `-ffast-math`), `clang` cannot reassociate FP64 inner-product reductions into SIMD vectors and emits scalar `fmadd` chains limited by 4-cycle FMA latency. Our hand-emitted 2×4 NEON microkernel keeps **8 independent 128-bit FP64 accumulators (`v8–v15`)** in flight simultaneously with paired 256-bit `ldp q*, q*, [x*], #0x20` loads:

| Address | Raw Hex Word | ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100003350` | `acc11464` | `ldp q4, q5, [x3], #0x20` | Load 4× FP64 from `W[j+0, k..k+3]` |
| `0x100003354` | `acc11c86` | `ldp q6, q7, [x4], #0x20` | Load 4× FP64 from `W[j+1, k..k+3]` |
| `0x100003358` | `acc144b0` | `ldp q16, q17, [x5], #0x20` | Load 4× FP64 from `W[j+2, k..k+3]` |
| `0x10000335c` | `acc14cd2` | `ldp q18, q19, [x6], #0x20` | Load 4× FP64 from `W[j+3, k..k+3]` |
| `0x100003360` | `4e64cc08` | `fmla.2d v8, v0, v4` | `Q[i+0, j+0] += W[i+0, k..k+1] * W[j+0, k..k+1]` |
| `0x100003364` | `4e66cc09` | `fmla.2d v9, v0, v6` | `Q[i+0, j+1] += W[i+0, k..k+1] * W[j+1, k..k+1]` |
| `0x100003368` | `4e70cc0a` | `fmla.2d v10, v0, v16` | `Q[i+0, j+2] += W[i+0, k..k+1] * W[j+2, k..k+1]` |
| `0x10000336c` | `4e72cc0b` | `fmla.2d v11, v0, v18` | `Q[i+0, j+3] += W[i+0, k..k+1] * W[j+3, k..k+1]` |
| `0x100003370` | `4e64cc4c` | `fmla.2d v12, v2, v4` | `Q[i+1, j+0] += W[i+1, k..k+1] * W[j+0, k..k+1]` |
| `0x10000339c` | `4e73cc6f` | `fmla.2d v15, v3, v19` | `Q[i+1, j+3] += W[i+1, k+2..k+3] * W[j+3, k+2..k+3]` |

---

## Primary-Source Dataset & Provenance

* **Dataset:** Veneto matched employer–employee log daily wage sample (`1999` & `2001`), packaged as `data/test.csv` in Raffaele Saggio's official [`rsaggio87/LeaveOutTwoWay`](https://github.com/rsaggio87/LeaveOutTwoWay) companion repository to Kline, Saggio & Sølvsten (2020).
* **Source URL:** `https://raw.githubusercontent.com/rsaggio87/LeaveOutTwoWay/master/data/test.csv`
* **Exact Checksums (verified in `data/manifest.json`):**
  * `data/kss_test.csv` (`4,156,928` bytes): SHA-256 `93e57a413a8cfccdcb043c5d793105a67b2dc9ebd27d5d3a4f1800abf89a2241`
  * `data/kss_veneto.bin` (`1,145,872` bytes): SHA-256 `ee5e00efeb0a8e846dc09a5574ecefb7a3e5a852288793433503a4165373480e`

### Academic Citations
1. Abowd, J. M., Kramarz, F., & Margolis, D. N. (1999). *High Wage Workers and High Wage Firms*. **Econometrica**, 67(2), 251–333.
2. Andrews, M. J., Gill, L., Schank, T., & Upward, R. (2008). *High wage workers and low wage firms: negative assortative matching or limited mobility bias?* **Journal of the Royal Statistical Society: Series A**, 171(3), 673–697.
3. Kline, P., Saggio, R., & Sølvsten, M. (2020). *Leave-Out Estimation of Variance Components*. **Econometrica**, 88(5), 1859–1898.

---

## Quick Reproduction

```bash
# 1. Build raw ARM64+NEON binary (zero compiler/libc) & matched C baseline
python3 silicon/build_kss.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/kss_c.c -o dist/kss_c

# 2. Run directly on the Veneto panel (17-digit FP64 output + cntvct_el0 compute_ms)
./dist/kss_arm64 data/kss_veneto.bin

# 3. Run full 6-gate local verification suite (build, ruff, binary hygiene, Parity Class A, visuals, cost guard)
./scripts/verify.sh

# 4. Re-run multi-run benchmarks & regenerate figure
uv run --with numpy --with scipy python3 scripts/benchmark.py
uv run --with numpy --with matplotlib python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

* **Exact Schur Inverse Scales as $O(F_0^3)$ ($F_0 = F_{\text{loo}} - 1$):** Computing the exact inverse $Q = L_0^{-1}$ eliminates all Monte Carlo / Johnson–Lindenstrauss (JLL) approximation noise and is very fast for panels up to $F \approx 5{,}000$ firms (`110.4 ms` for $F = 1{,}684$). For administrative panels with $F > 20{,}000$ firms (e.g., national social-security registers like full Brazilian RAIS or US LEHD), dense $O(F^2)$ memory and $O(F^3)$ factorization become prohibitive; there, stochastic JLL random projections with a combinatorial multigrid (CMG) or AMG preconditioner (`LeaveOutTwoWay` / `pytwoway`) will win decisively in both memory and runtime.
* **Single-Core vs. Multi-Core BLAS/Accelerate:** `dist/kss_arm64` runs single-threaded on one Apple Silicon P-core with zero external library calls. Against multi-threaded Apple Accelerate AMX/BLAS (`cblas_dsyrk` / `dpotrf` across 8+ cores), a multi-core AMX library would outperform our single-core NEON `Q = W W'` kernel on larger $F$.
* **Observation-Level Leave-One-Out (No Additional Covariates $X$):** Our kernel estimates the canonical two-way fixed effects model $y_{it} = \alpha_i + \psi_{J(i,t)} + \varepsilon_{it}$ with observation-level leave-one-out ($\hat{\sigma}_i^2 = y_i \hat{e}_i / (1 - P_{ii})$) on the articulation-point-pruned LOO connected set (`pruning_unbal_v3` + singleton removal). Time-varying covariates $X_{it}$ should be partialled out beforehand (as in KSS Section 5 / `leave_out_KSS` residualization), and match-level leave-out (`leave_out_level = 'matches'` for multi-year stayer spells) requires block-leverage $(I - P_{\text{spell}})^{-1}$ inversions not implemented here.
* **Platform Specificity:** `dist/kss_arm64` targets macOS Apple Silicon (ARM64 Mach-O + XNU `svc #0x80` ABI). Cross-platform reproduction is provided via the matched C baseline (`baselines/c/kss_c.c`) and Python oracle (`baselines/python/kss_oracle.py`).

## License

MIT — see [LICENSE](LICENSE).
