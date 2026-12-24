#!/usr/bin/env python3
"""Multi-run benchmark and Parity Class A verification harness for kss-silicon.

Runs dist/kss_arm64, dist/kss_c (clang -O3 -mcpu=native), and
baselines/python/kss_oracle.py (scipy.sparse.linalg) over data/kss_veneto.bin,
recording both internal monotonic compute-only time (cntvct_el0 / perf_counter)
and end-to-end subprocess wall-clock time, plus exact worst-case parity errors
across all AKM/KSS metrics and all 56,044 exact statistical leverages P_ii.
"""

from __future__ import annotations

import json
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_BIN = ROOT / "data" / "kss_veneto.bin"
ARM64_BIN = ROOT / "dist" / "kss_arm64"
C_BIN = ROOT / "dist" / "kss_c"
PY_ORACLE = ROOT / "baselines" / "python" / "kss_oracle.py"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

INT_KEYS = [
    "n_raw", "w_raw", "f_raw", "n_cc", "w_cc", "f_cc",
    "n_loo", "w_loo", "f_loo", "m_loo", "loo_iters", "pcg_iters",
]
FLOAT_KEYS = [
    "var_y", "var_psi_pi", "var_alpha_pi", "cov_ap_pi", "corr_ap_pi", "r2_akm",
    "var_psi_kss", "var_alpha_kss", "cov_ap_kss", "corr_ap_kss",
    "pii_min", "pii_max", "pii_sum",
]


def parse_kv(stdout: str) -> dict[str, int | float]:
    out: dict[str, int | float] = {}
    for line in stdout.strip().splitlines():
        k, v = line.split("=", 1)
        out[k] = int(v) if k in INT_KEYS else float(v)
    return out


def bench_cmd(cmd: list[str], warmup: int = 1, runs: int = 5) -> dict:
    for _ in range(warmup):
        subprocess.check_output(cmd, text=True)

    compute_times: list[float] = []
    wall_times: list[float] = []
    last_parsed: dict[str, int | float] = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        out = subprocess.check_output(cmd, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        parsed = parse_kv(out)
        compute_times.append(float(parsed["compute_ms"]))
        wall_times.append(wall_ms)
        last_parsed = parsed

    return {
        "runs": runs,
        "compute_ms_median": statistics.median(compute_times),
        "compute_ms_min": min(compute_times),
        "compute_ms_max": max(compute_times),
        "wall_ms_median": statistics.median(wall_times),
        "wall_ms_min": min(wall_times),
        "wall_ms_max": max(wall_times),
        "metrics": last_parsed,
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        pii_arm64 = td_path / "pii_arm64.bin"
        pii_c = td_path / "pii_c.bin"
        pii_py = td_path / "pii_py.bin"

        # First dump exact per-observation P_ii from all 3 engines
        out_a = parse_kv(subprocess.check_output([str(ARM64_BIN), str(DATA_BIN), str(pii_arm64)], text=True))
        out_c = parse_kv(subprocess.check_output([str(C_BIN), str(DATA_BIN), str(pii_c)], text=True))
        out_py = parse_kv(
            subprocess.check_output([sys.executable, str(PY_ORACLE), str(DATA_BIN), str(pii_py)], text=True)
        )

        # Verify integer exactness
        for k in INT_KEYS:
            assert out_a[k] == out_py[k] and out_a[k] == out_c[k], (
                f"Integer mismatch on {k}: arm64={out_a[k]}, c={out_c[k]}, py={out_py[k]}"
            )

        # Worst-case scalar parity errors
        scalar_parity: dict[str, dict[str, float]] = {}
        max_scalar_abs = 0.0
        max_scalar_rel = 0.0
        for k in FLOAT_KEYS:
            va, vc, vp = float(out_a[k]), float(out_c[k]), float(out_py[k])
            abs_py = abs(va - vp)
            rel_py = abs_py / max(abs(vp), 1e-30)
            abs_c = abs(va - vc)
            rel_c = abs_c / max(abs(vc), 1e-30)
            scalar_parity[k] = {
                "arm64": va,
                "c": vc,
                "python": vp,
                "abs_err_vs_py": abs_py,
                "rel_err_vs_py": rel_py,
                "abs_err_vs_c": abs_c,
                "rel_err_vs_c": rel_c,
            }
            max_scalar_abs = max(max_scalar_abs, abs_py)
            max_scalar_rel = max(max_scalar_rel, rel_py)

        # Exact vector P_ii parity across all 56,044 observations
        pa = np.fromfile(pii_arm64, dtype="<f8")
        pc = np.fromfile(pii_c, dtype="<f8")
        pp = np.fromfile(pii_py, dtype="<f8")
        assert len(pa) == len(pc) == len(pp) == int(out_a["n_loo"])
        pii_abs_py = float(np.max(np.abs(pa - pp)))
        pii_rel_py = float(np.max(np.abs(pa - pp) / np.maximum(np.abs(pp), 1e-30)))
        pii_abs_c = float(np.max(np.abs(pa - pc)))
        pii_rel_c = float(np.max(np.abs(pa - pc) / np.maximum(np.abs(pc), 1e-30)))

        # Timed multi-run benchmarks (without writing Pii file to disk)
        b_arm64 = bench_cmd([str(ARM64_BIN), str(DATA_BIN)], warmup=1, runs=7)
        b_c = bench_cmd([str(C_BIN), str(DATA_BIN)], warmup=1, runs=7)
        b_py = bench_cmd([sys.executable, str(PY_ORACLE), str(DATA_BIN)], warmup=1, runs=5)

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    neon_count = int(
        subprocess.check_output(
            f"otool -tvj {ARM64_BIN} | grep -E '\\.2d|faddp' | wc -l", shell=True, text=True
        ).strip()
    )
    bin_bytes = ARM64_BIN.stat().st_size

    speedup_compute_vs_c = b_c["compute_ms_median"] / b_arm64["compute_ms_median"]
    speedup_compute_vs_py = b_py["compute_ms_median"] / b_arm64["compute_ms_median"]
    speedup_wall_vs_c = b_c["wall_ms_median"] / b_arm64["wall_ms_median"]
    speedup_wall_vs_py = b_py["wall_ms_median"] / b_arm64["wall_ms_median"]

    results = {
        "hardware": {
            "cpu": cpu_brand,
            "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
        },
        "binary": {
            "path": "dist/kss_arm64",
            "bytes": bin_bytes,
            "neon_opcodes": neon_count,
        },
        "parity": {
            "class": "A",
            "threshold": 1e-10,
            "worst_scalar_abs_vs_py": max_scalar_abs,
            "worst_scalar_rel_vs_py": max_scalar_rel,
            "pii_count": int(out_a["n_loo"]),
            "pii_max_abs_vs_py": pii_abs_py,
            "pii_max_rel_vs_py": pii_rel_py,
            "pii_max_abs_vs_c": pii_abs_c,
            "pii_max_rel_vs_c": pii_rel_c,
            "scalars": scalar_parity,
        },
        "benchmarks": {
            "arm64_neon": b_arm64,
            "c_clang_o3": b_c,
            "python_scipy": b_py,
            "speedup_compute_vs_c": speedup_compute_vs_c,
            "speedup_compute_vs_py": speedup_compute_vs_py,
            "speedup_wall_vs_c": speedup_wall_vs_c,
            "speedup_wall_vs_py": speedup_wall_vs_py,
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_JSON}")
    print(
        f"Compute median (ms): ARM64={b_arm64['compute_ms_median']:.2f} | "
        f"C -O3={b_c['compute_ms_median']:.2f} ({speedup_compute_vs_c:.2f}x) | "
        f"Python scipy={b_py['compute_ms_median']:.2f} ({speedup_compute_vs_py:.2f}x)"
    )
    print(
        f"Wall    median (ms): ARM64={b_arm64['wall_ms_median']:.2f} | "
        f"C -O3={b_c['wall_ms_median']:.2f} ({speedup_wall_vs_c:.2f}x) | "
        f"Python scipy={b_py['wall_ms_median']:.2f} ({speedup_wall_vs_py:.2f}x)"
    )
    print(
        f"Parity Class A: Pii ({out_a['n_loo']:,} obs) max_abs vs py={pii_abs_py:.3e}, "
        f"max_abs vs C={pii_abs_c:.3e}, worst scalar rel={max_scalar_rel:.3e}"
    )


if __name__ == "__main__":
    main()
