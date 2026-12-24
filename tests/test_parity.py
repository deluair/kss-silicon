"""Gate 4: Exact Parity Class A (< 1e-10) verification across ARM64+NEON, C -O3, and Python scipy.sparse."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_data import pack_bipartite_bin

DATA_BIN = ROOT / "data" / "kss_veneto.bin"
MANIFEST = ROOT / "data" / "manifest.json"
ARM64_BIN = ROOT / "dist" / "kss_arm64"
C_BIN = ROOT / "dist" / "kss_c"
PY_ORACLE = ROOT / "baselines" / "python" / "kss_oracle.py"

INT_KEYS = [
    "n_raw", "w_raw", "f_raw", "n_cc", "w_cc", "f_cc",
    "n_loo", "w_loo", "f_loo", "m_loo", "loo_iters", "pcg_iters",
]
UNIT_SCALE_FLOAT_KEYS = [
    "var_y", "var_psi_pi", "var_alpha_pi", "cov_ap_pi", "corr_ap_pi", "r2_akm",
    "var_psi_kss", "var_alpha_kss", "cov_ap_kss", "corr_ap_kss",
    "pii_min", "pii_max",
]


def _parse_kv(stdout: str) -> dict[str, int | float]:
    out: dict[str, int | float] = {}
    for line in stdout.strip().splitlines():
        k, v = line.split("=", 1)
        out[k] = int(v) if k in INT_KEYS else float(v)
    return out


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_manifest_checksums() -> None:
    manifest = json.loads(MANIFEST.read_text())
    for rel_path, meta in manifest["files"].items():
        p = ROOT / rel_path
        assert p.exists(), f"Missing data file listed in manifest: {rel_path}"
        assert p.stat().st_size == meta["bytes"] and _sha256(p) == meta["sha256"], (
            f"Checksum/size mismatch for {rel_path}"
        )


def test_veneto_exact_parity_class_a() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        p_arm = tdp / "pii_arm64.bin"
        p_c = tdp / "pii_c.bin"
        p_py = tdp / "pii_py.bin"

        da = _parse_kv(subprocess.check_output([str(ARM64_BIN), str(DATA_BIN), str(p_arm)], text=True))
        dc = _parse_kv(subprocess.check_output([str(C_BIN), str(DATA_BIN), str(p_c)], text=True))
        dp = _parse_kv(subprocess.check_output([sys.executable, str(PY_ORACLE), str(DATA_BIN), str(p_py)], text=True))

        # Exact integer match across connected set, LOO pruning, and PCG iterations
        for k in INT_KEYS:
            assert da[k] == dp[k] and da[k] == dc[k], f"Mismatch on {k}: arm64={da[k]} c={dc[k]} py={dp[k]}"

        # Verify strictly P_ii < 1 on the LOO connected set and economic sign flip
        assert float(da["pii_max"]) < 1.0 and float(da["pii_min"]) >= 0.5
        assert float(da["cov_ap_pi"]) < 0.0 and float(da["cov_ap_kss"]) > 0.0
        assert float(da["var_psi_kss"]) < float(da["var_psi_pi"])

        # Strict Parity Class A (< 1e-10 abs AND rel) on all variance/covariance/leverage metrics
        for k in UNIT_SCALE_FLOAT_KEYS:
            va, vc, vp = float(da[k]), float(dc[k]), float(dp[k])
            abs_py = abs(va - vp)
            rel_py = abs_py / max(abs(vp), 1e-30)
            abs_c = abs(va - vc)
            rel_c = abs_c / max(abs(vc), 1e-30)
            assert abs_py < 1e-10 and rel_py < 1e-10, f"ARM64 vs Python parity fail on {k}: abs={abs_py} rel={rel_py}"
            assert abs_c < 1e-10 and rel_c < 1e-10, f"ARM64 vs C parity fail on {k}: abs={abs_c} rel={rel_c}"

        # Exact trace identity: sum(P_ii) == rank(X) == W_loo + F_loo - 1
        rank = float(int(da["w_loo"]) + int(da["f_loo"]) - 1)
        rel_trace = abs(float(da["pii_sum"]) - rank) / rank
        assert rel_trace < 1e-12 and abs(float(da["pii_sum"]) - float(dp["pii_sum"])) / rank < 1e-12

        # Exact element-wise leverage parity across all 56,044 observations
        pa = np.fromfile(p_arm, dtype="<f8")
        pc = np.fromfile(p_c, dtype="<f8")
        pp = np.fromfile(p_py, dtype="<f8")
        assert len(pa) == len(pc) and len(pa) == len(pp) and len(pa) == int(da["n_loo"])
        max_abs_py = float(np.max(np.abs(pa - pp)))
        max_rel_py = float(np.max(np.abs(pa - pp) / np.maximum(np.abs(pp), 1e-30)))
        max_abs_c = float(np.max(np.abs(pa - pc)))
        max_rel_c = float(np.max(np.abs(pa - pc) / np.maximum(np.abs(pc), 1e-30)))
        assert max_abs_py < 1e-10 and max_rel_py < 1e-10, f"P_ii vs Python fail: abs={max_abs_py} rel={max_rel_py}"
        assert max_abs_c < 1e-10 and max_rel_c < 1e-10, f"P_ii vs C fail: abs={max_abs_c} rel={max_rel_c}"


def test_general_unbalanced_panel_parity() -> None:
    """Verify general Tw in {1, 2, 3, 4} with singletons, bridges, and disconnected islands."""
    rng = np.random.default_rng(2026)
    workers: list[int] = []
    firms: list[int] = []
    ys: list[float] = []
    w_id = 0

    for f in range(12):
        for tw in (2, 3, 4):
            for _ in range(tw):
                workers.append(w_id)
                firms.append(f)
                ys.append(float(4.0 + 0.1 * f + rng.normal(0.0, 0.2)))
            w_id += 1
    for f in range(4):
        workers.append(w_id)
        firms.append(f)
        ys.append(5.0)
        w_id += 1
    for f in range(12):
        for _ in range(2):
            workers.append(w_id)
            firms.append(f)
            ys.append(float(4.2 + 0.1 * f + rng.normal(0.0, 0.2)))
            workers.append(w_id)
            firms.append((f + 1) % 12)
            ys.append(float(4.2 + 0.1 * ((f + 1) % 12) + rng.normal(0.0, 0.2)))
            w_id += 1
        for fk in (f, (f + 2) % 12, (f + 5) % 12):
            workers.append(w_id)
            firms.append(fk)
            ys.append(float(4.5 + 0.1 * fk + rng.normal(0.0, 0.2)))
        w_id += 1
        for fk in (f, f, (f + 1) % 12, (f + 3) % 12):
            workers.append(w_id)
            firms.append(fk)
            ys.append(float(4.1 + 0.1 * fk + rng.normal(0.0, 0.2)))
        w_id += 1
    # Articulation-point bridge mover + leaf stayer + disconnected island
    workers.extend([w_id, w_id])
    firms.extend([0, 12])
    ys.extend([4.0, 4.8])
    w_id += 1
    workers.extend([w_id, w_id])
    firms.extend([12, 12])
    ys.extend([4.7, 4.9])
    w_id += 1
    for _ in range(3):
        workers.extend([w_id, w_id])
        firms.extend([14, 15])
        ys.extend([3.0, 3.5])
        w_id += 1

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        binp = tdp / "unbal.bin"
        pack_bipartite_bin(workers, firms, ys, binp)
        p_arm, p_c, p_py = tdp / "a.bin", tdp / "c.bin", tdp / "p.bin"
        da = _parse_kv(subprocess.check_output([str(ARM64_BIN), str(binp), str(p_arm)], text=True))
        dc = _parse_kv(subprocess.check_output([str(C_BIN), str(binp), str(p_c)], text=True))
        dp = _parse_kv(subprocess.check_output([sys.executable, str(PY_ORACLE), str(binp), str(p_py)], text=True))

        for k in INT_KEYS:
            assert da[k] == dp[k] and da[k] == dc[k], f"Unbalanced mismatch on {k}"
        for k in UNIT_SCALE_FLOAT_KEYS:
            va, vc, vp = float(da[k]), float(dc[k]), float(dp[k])
            assert abs(va - vp) < 1e-12 and abs(va - vc) < 1e-12, f"Unbalanced float fail on {k}"
        pa, pc, pp = np.fromfile(p_arm, "<f8"), np.fromfile(p_c, "<f8"), np.fromfile(p_py, "<f8")
        assert float(np.max(np.abs(pa - pp))) < 1e-12 and float(np.max(np.abs(pa - pc))) < 1e-12
