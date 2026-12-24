#!/usr/bin/env python3
"""Interleaved multi-run benchmark and dynamic Parity Class A verification harness for kss-silicon.

Runs four engines over data/kss_veneto.bin:
  1. dist/kss_arm64   — Raw ARM64 + 128-bit NEON (2x4 tiled, 0 libc)
  2. dist/kss_c_simd  — Matched 2x4 NEON-intrinsics C (clang -O3 -mcpu=native + <arm_neon.h>)
  3. dist/kss_c       — 1x4 Strict-IEEE C (clang -O3 -mcpu=native)
  4. kss_oracle.py    — Independent Python oracle (scipy.sparse.csgraph + cg + splu)

Native engines and Python are interleaved round-robin to prevent thermal drift bias.
Parity Class A is dynamically enforced (asserting relative error < 1e-10 across ALL
scalars and all 56,044 leverages P_ii, plus absolute error < 1e-10 on all unit-scale
scalars and P_ii).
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
sys.path.insert(0, str(ROOT))

from baselines.python.kss_oracle import largest_connected_component, load_kss_bin

DATA_BIN = ROOT / "data" / "kss_veneto.bin"
ARM64_BIN = ROOT / "dist" / "kss_arm64"
C_SIMD_BIN = ROOT / "dist" / "kss_c_simd"
C_BIN = ROOT / "dist" / "kss_c"
PY_ORACLE = ROOT / "baselines" / "python" / "kss_oracle.py"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

PARITY_REL_TOL = 1e-10
PARITY_ABS_TOL = 1e-10

INT_KEYS = [
    "n_raw", "w_raw", "f_raw", "n_cc", "w_cc", "f_cc",
    "n_loo", "w_loo", "f_loo", "m_loo", "loo_iters", "pcg_iters",
]
UNIT_SCALE_FLOAT_KEYS = [
    "var_y", "var_psi_pi", "var_alpha_pi", "cov_ap_pi", "corr_ap_pi", "r2_akm",
    "var_psi_kss", "var_alpha_kss", "cov_ap_kss", "corr_ap_kss",
    "pii_min", "pii_max",
]
ALL_FLOAT_KEYS = [*UNIT_SCALE_FLOAT_KEYS, "pii_sum"]


def parse_kv(stdout: str) -> dict[str, int | float]:
    out: dict[str, int | float] = {}
    for line in stdout.strip().splitlines():
        k, v = line.split("=", 1)
        out[k] = int(v) if k in INT_KEYS else float(v)
    return out


def count_pass1_bridge_movers(path: pathlib.Path) -> int:
    """Independently compute the exact number of Tarjan articulation-point bridge movers in pass 1."""
    w_raw, f_raw, y_raw, _, _, _ = load_kss_bin(path)
    w, f, _, W, F = largest_connected_component(w_raw, f_raw, y_raw)
    pairs = np.unique(np.column_stack([w, f]), axis=0)
    w_deg = np.bincount(pairs[:, 0], minlength=W)
    mover_mask = w_deg > 1
    mover_pairs = pairs[mover_mask[pairs[:, 0]]]
    movers = np.unique(mover_pairs[:, 0])
    M = len(movers)
    m_map = np.full(W, -1, dtype=np.int64)
    m_map[movers] = np.arange(M)
    NV = M + F
    adj: list[list[int]] = [[] for _ in range(NV)]
    for u, v in zip(m_map[mover_pairs[:, 0]].tolist(), (M + mover_pairs[:, 1]).tolist()):
        adj[u].append(v)
        adj[v].append(u)

    disc = [-1] * NV
    low = [0] * NV
    parent = [-1] * NV
    is_ap = [False] * NV
    timer = 0
    for start in range(NV):
        if disc[start] != -1 or not adj[start]:
            continue
        stack = [(start, 0)]
        disc[start] = low[start] = timer
        timer += 1
        root_children = 0
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, idx + 1)
                v = adj[u][idx]
                if disc[v] == -1:
                    parent[v] = u
                    if u == start:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, 0))
                elif v != parent[u] and disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                par = parent[u]
                if par != -1:
                    low[par] = min(low[par], low[u])
                    if par != start and low[u] >= disc[par]:
                        is_ap[par] = True
        if root_children > 1:
            is_ap[start] = True
    return sum(1 for m_idx in range(M) if is_ap[m_idx])


def run_once(cmd: list[str]) -> tuple[float, float, dict[str, int | float]]:
    t0 = time.perf_counter()
    out = subprocess.check_output(cmd, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    parsed = parse_kv(out)
    return float(parsed["compute_ms"]), wall_ms, parsed


def bench_interleaved(
    cmds: dict[str, list[str]],
    rounds_by_key: dict[str, int],
    warmup: int = 1,
) -> dict[str, dict]:
    """Run all engines in interleaved round-robin order to eliminate thermal drift."""
    keys = list(cmds.keys())
    for _ in range(warmup):
        for k in keys:
            subprocess.check_output(cmds[k], text=True)

    comp: dict[str, list[float]] = {k: [] for k in keys}
    wall: dict[str, list[float]] = {k: [] for k in keys}
    last_parsed: dict[str, dict[str, int | float]] = {}

    max_rounds = max(rounds_by_key.values())
    for r in range(max_rounds):
        for k in keys:
            if r < rounds_by_key[k]:
                c_ms, w_ms, parsed = run_once(cmds[k])
                comp[k].append(c_ms)
                wall[k].append(w_ms)
                last_parsed[k] = parsed

    return {
        k: {
            "runs": len(comp[k]),
            "compute_ms_median": statistics.median(comp[k]),
            "compute_ms_min": min(comp[k]),
            "compute_ms_max": max(comp[k]),
            "wall_ms_median": statistics.median(wall[k]),
            "wall_ms_min": min(wall[k]),
            "wall_ms_max": max(wall[k]),
            "metrics": last_parsed[k],
        }
        for k in keys
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        pii_arm64 = td_path / "pii_arm64.bin"
        pii_c_simd = td_path / "pii_c_simd.bin"
        pii_c = td_path / "pii_c.bin"
        pii_py = td_path / "pii_py.bin"

        # Exact per-observation P_ii dump from all 4 engines
        out_a = parse_kv(subprocess.check_output([str(ARM64_BIN), str(DATA_BIN), str(pii_arm64)], text=True))
        out_cs = parse_kv(subprocess.check_output([str(C_SIMD_BIN), str(DATA_BIN), str(pii_c_simd)], text=True))
        out_c = parse_kv(subprocess.check_output([str(C_BIN), str(DATA_BIN), str(pii_c)], text=True))
        out_py = parse_kv(
            subprocess.check_output([sys.executable, str(PY_ORACLE), str(DATA_BIN), str(pii_py)], text=True)
        )

        # Dynamic integer exactness across all 4 engines
        for k in INT_KEYS:
            assert out_a[k] == out_py[k] == out_c[k] == out_cs[k], (
                f"Integer mismatch on {k}: arm64={out_a[k]}, c_simd={out_cs[k]}, c={out_c[k]}, py={out_py[k]}"
            )

        # Dynamic scalar parity checks (enforcing relative < 1e-10 on all scalars + abs < 1e-10 on unit-scale)
        scalar_parity: dict[str, dict[str, float]] = {}
        max_unit_abs_py = 0.0
        max_all_rel_py = 0.0
        max_all_rel_cs = 0.0
        max_all_rel_c = 0.0
        for k in ALL_FLOAT_KEYS:
            va, vcs, vc, vp = float(out_a[k]), float(out_cs[k]), float(out_c[k]), float(out_py[k])
            abs_py = abs(va - vp)
            rel_py = abs_py / max(abs(vp), 1e-30)
            abs_cs = abs(va - vcs)
            rel_cs = abs_cs / max(abs(vcs), 1e-30)
            abs_c = abs(va - vc)
            rel_c = abs_c / max(abs(vc), 1e-30)
            cs_rel_py = abs(vcs - vp) / max(abs(vp), 1e-30)
            c_rel_py = abs(vc - vp) / max(abs(vp), 1e-30)

            assert rel_py < PARITY_REL_TOL, f"Parity Class A FAIL (arm64 vs py rel) on {k}: {rel_py:.3e}"
            assert cs_rel_py < PARITY_REL_TOL, f"Parity Class A FAIL (c_simd vs py rel) on {k}: {cs_rel_py:.3e}"
            assert c_rel_py < PARITY_REL_TOL, f"Parity Class A FAIL (c vs py rel) on {k}: {c_rel_py:.3e}"
            if k in UNIT_SCALE_FLOAT_KEYS:
                assert abs_py < PARITY_ABS_TOL, f"Parity Class A FAIL (arm64 vs py abs) on {k}: {abs_py:.3e}"
                assert abs(vcs - vp) < PARITY_ABS_TOL, f"Parity Class A FAIL (c_simd vs py abs) on {k}"
                assert abs(vc - vp) < PARITY_ABS_TOL, f"Parity Class A FAIL (c vs py abs) on {k}"
                max_unit_abs_py = max(max_unit_abs_py, abs_py)

            scalar_parity[k] = {
                "arm64": va,
                "c_simd": vcs,
                "c": vc,
                "python": vp,
                "abs_err_vs_py": abs_py,
                "rel_err_vs_py": rel_py,
                "abs_err_vs_c_simd": abs_cs,
                "rel_err_vs_c_simd": rel_cs,
                "abs_err_vs_c": abs_c,
                "rel_err_vs_c": rel_c,
            }
            max_all_rel_py = max(max_all_rel_py, rel_py)
            max_all_rel_cs = max(max_all_rel_cs, rel_cs)
            max_all_rel_c = max(max_all_rel_c, rel_c)

        # Dynamic trace identity check
        rank = float(int(out_a["w_loo"]) + int(out_a["f_loo"]) - 1)
        assert abs(float(out_a["pii_sum"]) - rank) / rank < 1e-12

        # Exact vector P_ii parity across all 56,044 observations for all 4 engines
        pa = np.fromfile(pii_arm64, dtype="<f8")
        pcs = np.fromfile(pii_c_simd, dtype="<f8")
        pc = np.fromfile(pii_c, dtype="<f8")
        pp = np.fromfile(pii_py, dtype="<f8")
        assert len(pa) == len(pcs) == len(pc) == len(pp) == int(out_a["n_loo"])

        pii_abs_py = float(np.max(np.abs(pa - pp)))
        pii_rel_py = float(np.max(np.abs(pa - pp) / np.maximum(np.abs(pp), 1e-30)))
        pii_abs_cs = float(np.max(np.abs(pa - pcs)))
        pii_rel_cs = float(np.max(np.abs(pa - pcs) / np.maximum(np.abs(pcs), 1e-30)))
        pii_abs_c = float(np.max(np.abs(pa - pc)))
        pii_rel_c = float(np.max(np.abs(pa - pc) / np.maximum(np.abs(pc), 1e-30)))
        assert pii_abs_py < PARITY_ABS_TOL and pii_rel_py < PARITY_REL_TOL
        assert pii_abs_cs < PARITY_ABS_TOL and pii_rel_cs < PARITY_REL_TOL
        assert pii_abs_c < PARITY_ABS_TOL and pii_rel_c < PARITY_REL_TOL

        # Interleaved multi-run timing across all 4 engines
        benches = bench_interleaved(
            cmds={
                "arm64_neon": [str(ARM64_BIN), str(DATA_BIN)],
                "c_neon_simd": [str(C_SIMD_BIN), str(DATA_BIN)],
                "c_clang_o3": [str(C_BIN), str(DATA_BIN)],
                "python_scipy": [sys.executable, str(PY_ORACLE), str(DATA_BIN)],
            },
            rounds_by_key={
                "arm64_neon": 7,
                "c_neon_simd": 7,
                "c_clang_o3": 7,
                "python_scipy": 5,
            },
            warmup=1,
        )

    b_arm64 = benches["arm64_neon"]
    b_csimd = benches["c_neon_simd"]
    b_c = benches["c_clang_o3"]
    b_py = benches["python_scipy"]

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    neon_count = int(
        subprocess.check_output(
            f"otool -tvj {ARM64_BIN} | grep -E '\\.2d|faddp' | wc -l", shell=True, text=True
        ).strip()
    )
    bin_bytes = ARM64_BIN.stat().st_size
    bridge_movers_pruned = count_pass1_bridge_movers(DATA_BIN)

    sp_comp_cs = b_csimd["compute_ms_median"] / b_arm64["compute_ms_median"]
    sp_comp_c = b_c["compute_ms_median"] / b_arm64["compute_ms_median"]
    sp_comp_py = b_py["compute_ms_median"] / b_arm64["compute_ms_median"]
    sp_wall_cs = b_csimd["wall_ms_median"] / b_arm64["wall_ms_median"]
    sp_wall_c = b_c["wall_ms_median"] / b_arm64["wall_ms_median"]
    sp_wall_py = b_py["wall_ms_median"] / b_arm64["wall_ms_median"]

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
        "panel_receipt": {
            "source_csv": "data/kss_test.csv",
            "bridge_movers_pruned_pass1": bridge_movers_pruned,
        },
        "parity": {
            "class": "A",
            "verified": True,
            "criterion": "relative < 1e-10 across all scalars & P_ii (and absolute < 1e-10 on unit-scale scalars & P_ii)",
            "rel_threshold": PARITY_REL_TOL,
            "unit_abs_threshold": PARITY_ABS_TOL,
            "worst_unit_scalar_abs_vs_py": max_unit_abs_py,
            "worst_scalar_rel_vs_py": max_all_rel_py,
            "worst_scalar_rel_vs_c_simd": max_all_rel_cs,
            "worst_scalar_rel_vs_c": max_all_rel_c,
            "pii_count": int(out_a["n_loo"]),
            "pii_max_abs_vs_py": pii_abs_py,
            "pii_max_rel_vs_py": pii_rel_py,
            "pii_max_abs_vs_c_simd": pii_abs_cs,
            "pii_max_rel_vs_c_simd": pii_rel_cs,
            "pii_max_abs_vs_c": pii_abs_c,
            "pii_max_rel_vs_c": pii_rel_c,
            "scalars": scalar_parity,
        },
        "benchmarks": {
            "schedule": "interleaved round-robin (1 warmup round; 7 native rounds, 5 Python rounds)",
            "arm64_neon": b_arm64,
            "c_neon_simd": b_csimd,
            "c_clang_o3": b_c,
            "python_scipy": b_py,
            "speedup_compute_vs_c_simd": sp_comp_cs,
            "speedup_compute_vs_c": sp_comp_c,
            "speedup_compute_vs_py": sp_comp_py,
            "speedup_wall_vs_c_simd": sp_wall_cs,
            "speedup_wall_vs_c": sp_wall_c,
            "speedup_wall_vs_py": sp_wall_py,
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_JSON} (bridge_movers_pruned_pass1={bridge_movers_pruned})")
    print(
        f"Compute median (ms): ARM64={b_arm64['compute_ms_median']:.2f} | "
        f"2x4 NEON-C={b_csimd['compute_ms_median']:.2f} ({sp_comp_cs:.2f}x) | "
        f"1x4 C -O3={b_c['compute_ms_median']:.2f} ({sp_comp_c:.2f}x) | "
        f"Python scipy={b_py['compute_ms_median']:.2f} ({sp_comp_py:.2f}x)"
    )
    print(
        f"Wall    median (ms): ARM64={b_arm64['wall_ms_median']:.2f} | "
        f"2x4 NEON-C={b_csimd['wall_ms_median']:.2f} ({sp_wall_cs:.2f}x) | "
        f"1x4 C -O3={b_c['wall_ms_median']:.2f} ({sp_wall_c:.2f}x) | "
        f"Python scipy={b_py['wall_ms_median']:.2f} ({sp_wall_py:.2f}x)"
    )
    print(
        f"Parity Class A VERIFIED (rel < 1e-10): Pii ({out_a['n_loo']:,} obs) max_abs vs py={pii_abs_py:.3e}, "
        f"vs NEON-C={pii_abs_cs:.3e}, vs 1x4 C={pii_abs_c:.3e}, worst scalar rel={max_all_rel_py:.3e}"
    )


if __name__ == "__main__":
    main()
