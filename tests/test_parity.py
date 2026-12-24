"""Gate 4: Exact Parity Class A (rel < 1e-10) + dense hat-matrix, NaN/negative-variance, and malformed/degenerate input tests."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_data import MAGIC, pack_bipartite_bin

DATA_BIN = ROOT / "data" / "kss_veneto.bin"
MANIFEST = ROOT / "data" / "manifest.json"
ARM64_BIN = ROOT / "dist" / "kss_arm64"
C_SIMD_BIN = ROOT / "dist" / "kss_c_simd"
C_BIN = ROOT / "dist" / "kss_c"
PY_ORACLE = ROOT / "baselines" / "python" / "kss_oracle.py"

NATIVE_BINS = [ARM64_BIN, C_SIMD_BIN, C_BIN]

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


def test_leaveouttwoway_panel_exact_parity_class_a() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        p_arm = tdp / "pii_arm64.bin"
        p_cs = tdp / "pii_c_simd.bin"
        p_c = tdp / "pii_c.bin"
        p_py = tdp / "pii_py.bin"

        da = _parse_kv(subprocess.check_output([str(ARM64_BIN), str(DATA_BIN), str(p_arm)], text=True))
        dcs = _parse_kv(subprocess.check_output([str(C_SIMD_BIN), str(DATA_BIN), str(p_cs)], text=True))
        dc = _parse_kv(subprocess.check_output([str(C_BIN), str(DATA_BIN), str(p_c)], text=True))
        dp = _parse_kv(subprocess.check_output([sys.executable, str(PY_ORACLE), str(DATA_BIN), str(p_py)], text=True))

        for k in INT_KEYS:
            assert da[k] == dp[k] == dc[k] == dcs[k], (
                f"Mismatch on {k}: arm64={da[k]} c_simd={dcs[k]} c={dc[k]} py={dp[k]}"
            )

        assert float(da["pii_max"]) < 1.0 and float(da["pii_min"]) >= 0.5
        assert float(da["cov_ap_pi"]) < 0.0 and float(da["cov_ap_kss"]) > 0.0
        assert float(da["var_psi_kss"]) < float(da["var_psi_pi"])

        for k in UNIT_SCALE_FLOAT_KEYS:
            va, vcs, vc, vp = float(da[k]), float(dcs[k]), float(dc[k]), float(dp[k])
            for name, v in (("arm64", va), ("c_simd", vcs), ("c", vc)):
                abs_py = abs(v - vp)
                rel_py = abs_py / max(abs(vp), 1e-30)
                assert abs_py < 1e-10 and rel_py < 1e-10, f"{name} vs Python parity fail on {k}: abs={abs_py} rel={rel_py}"
            assert abs(va - vcs) < 1e-10 and abs(va - vc) < 1e-10

        rank = float(int(da["w_loo"]) + int(da["f_loo"]) - 1)
        for name, d in (("arm64", da), ("c_simd", dcs), ("c", dc), ("py", dp)):
            assert abs(float(d["pii_sum"]) - rank) / rank < 1e-12, f"Trace identity fail on {name}"

        pa = np.fromfile(p_arm, dtype="<f8")
        pcs = np.fromfile(p_cs, dtype="<f8")
        pc = np.fromfile(p_c, dtype="<f8")
        pp = np.fromfile(p_py, dtype="<f8")
        assert len(pa) == len(pcs) == len(pc) == len(pp) == int(da["n_loo"])
        for name, vec in (("arm64", pa), ("c_simd", pcs), ("c", pc)):
            max_abs = float(np.max(np.abs(vec - pp)))
            max_rel = float(np.max(np.abs(vec - pp) / np.maximum(np.abs(pp), 1e-30)))
            assert max_abs < 1e-10 and max_rel < 1e-10, f"{name} P_ii vs Python fail: abs={max_abs} rel={max_rel}"


def test_general_unbalanced_panel_parity() -> None:
    """Verify general Tw in {1, 2, 3, 4} with singletons, bridges, disconnected islands, trace, and rel+abs parity."""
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
        p_arm, p_cs, p_c, p_py = tdp / "a.bin", tdp / "cs.bin", tdp / "c.bin", tdp / "p.bin"
        da = _parse_kv(subprocess.check_output([str(ARM64_BIN), str(binp), str(p_arm)], text=True))
        dcs = _parse_kv(subprocess.check_output([str(C_SIMD_BIN), str(binp), str(p_cs)], text=True))
        dc = _parse_kv(subprocess.check_output([str(C_BIN), str(binp), str(p_c)], text=True))
        dp = _parse_kv(subprocess.check_output([sys.executable, str(PY_ORACLE), str(binp), str(p_py)], text=True))

        for k in INT_KEYS:
            assert da[k] == dp[k] == dc[k] == dcs[k], f"Unbalanced mismatch on {k}"
        assert int(da["loo_iters"]) >= 1, "Expected >= 1 LOO pruning pass on bridge/singleton stress panel"
        assert 0.0 < float(da["pii_min"]) <= float(da["pii_max"]) < 1.0

        rank = float(int(da["w_loo"]) + int(da["f_loo"]) - 1)
        assert abs(float(da["pii_sum"]) - rank) / rank < 1e-12

        for k in UNIT_SCALE_FLOAT_KEYS:
            va, vcs, vc, vp = float(da[k]), float(dcs[k]), float(dc[k]), float(dp[k])
            for name, v in (("arm64", va), ("c_simd", vcs), ("c", vc)):
                abs_e = abs(v - vp)
                rel_e = abs_e / max(abs(vp), 1e-30)
                assert abs_e < 1e-12 and rel_e < 1e-11, f"Unbalanced {name} fail on {k}: abs={abs_e} rel={rel_e}"

        pa = np.fromfile(p_arm, "<f8")
        pcs = np.fromfile(p_cs, "<f8")
        pc = np.fromfile(p_c, "<f8")
        pp = np.fromfile(p_py, "<f8")
        for name, vec in (("arm64", pa), ("c_simd", pcs), ("c", pc)):
            max_abs = float(np.max(np.abs(vec - pp)))
            max_rel = float(np.max(np.abs(vec - pp) / np.maximum(np.abs(pp), 1e-30)))
            assert max_abs < 1e-12 and max_rel < 1e-12, f"Unbalanced {name} P_ii fail: abs={max_abs} rel={max_rel}"


def test_dense_hat_matrix_small_panel_exact() -> None:
    """Independently verify exact P = X (X'X)^+ X' and brute-force KSS quadratic forms on a small unbalanced panel."""
    rng = np.random.default_rng(7)
    # 5 firms in a 2-edge-connected cycle + chords, 15 workers (Tw in {2, 3, 4}), zero pruning needed
    workers: list[int] = []
    firms: list[int] = []
    ys: list[float] = []
    w_id = 0
    F = 5
    # 5 stayers (one per firm, Tw = 2 or 3)
    for f in range(F):
        tw = 2 if f % 2 == 0 else 3
        alpha_w = rng.normal(0.0, 0.5)
        for _ in range(tw):
            workers.append(w_id)
            firms.append(f)
            ys.append(float(3.0 + alpha_w + 0.35 * f + rng.normal(0.0, 0.15)))
        w_id += 1
    # 10 movers (two per edge of cycle + 3-firm movers so LOO-connected with Tw in {2, 3, 4})
    for f in range(F):
        for _ in range(2):
            alpha_w = rng.normal(0.0, 0.5)
            for fk in (f, (f + 1) % F):
                workers.append(w_id)
                firms.append(fk)
                ys.append(float(3.0 + alpha_w + 0.35 * fk + rng.normal(0.0, 0.15)))
            w_id += 1
        alpha_w = rng.normal(0.0, 0.5)
        for fk in (f, (f + 1) % F, (f + 2) % F):
            workers.append(w_id)
            firms.append(fk)
            ys.append(float(3.0 + alpha_w + 0.35 * fk + rng.normal(0.0, 0.15)))
        w_id += 1

    N = len(ys)
    W = w_id
    w_arr = np.array(workers, dtype=np.int64)
    f_arr = np.array(firms, dtype=np.int64)
    y_arr = np.array(ys, dtype=np.float64)

    # Brute-force dense design matrix X = [D, F0] and hat matrix P = X (X'X)^-1 X'
    D = np.zeros((N, W), dtype=np.float64)
    D[np.arange(N), w_arr] = 1.0
    F0_mat = np.zeros((N, F - 1), dtype=np.float64)
    for k in range(N):
        if f_arr[k] < F - 1:
            F0_mat[k, f_arr[k]] = 1.0
    X = np.hstack([D, F0_mat])
    XtX_inv = np.linalg.inv(X.T @ X)
    P = X @ XtX_inv @ X.T
    Pii_dense = np.diag(P)
    beta = XtX_inv @ (X.T @ y_arr)
    alpha_hat = beta[:W]
    psi_hat = np.append(beta[W:], 0.0)
    pe = alpha_hat[w_arr]
    fe = psi_hat[f_arr]
    resid = y_arr - pe - fe

    # Brute-force KSS quadratic form matrices A_fe, A_pe, A_cov in observation space (N x N)
    M_c = np.eye(N) - np.ones((N, N)) / N  # centering matrix
    # Linear maps from y to pe and fe: pe = L_pe @ y, fe = L_fe @ y
    S_pe = D @ XtX_inv[:W, :] @ X.T
    S_fe = F0_mat @ XtX_inv[W:, :] @ X.T
    A_fe = (S_fe.T @ M_c @ S_fe) / (N - 1)
    A_pe = (S_pe.T @ M_c @ S_pe) / (N - 1)
    A_cov = 0.5 * (S_pe.T @ M_c @ S_fe + S_fe.T @ M_c @ S_pe) / (N - 1)

    sig2 = y_arr * resid / (1.0 - Pii_dense)
    var_psi_pi_ref = float(y_arr @ A_fe @ y_arr)
    var_alpha_pi_ref = float(y_arr @ A_pe @ y_arr)
    cov_ap_pi_ref = float(y_arr @ A_cov @ y_arr)
    var_psi_kss_ref = float(var_psi_pi_ref - np.sum(np.diag(A_fe) * sig2))
    var_alpha_kss_ref = float(var_alpha_pi_ref - np.sum(np.diag(A_pe) * sig2))
    cov_ap_kss_ref = float(cov_ap_pi_ref - np.sum(np.diag(A_cov) * sig2))

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        binp = tdp / "small.bin"
        pack_bipartite_bin(workers, firms, ys, binp)
        for name, cmd_base in (
            ("arm64", [str(ARM64_BIN)]),
            ("c_simd", [str(C_SIMD_BIN)]),
            ("c", [str(C_BIN)]),
            ("py", [sys.executable, str(PY_ORACLE)]),
        ):
            pii_p = tdp / f"pii_{name}.bin"
            d = _parse_kv(subprocess.check_output([*cmd_base, str(binp), str(pii_p)], text=True))
            pii_got = np.fromfile(pii_p, dtype="<f8")
            assert float(np.max(np.abs(pii_got - Pii_dense))) < 1e-12, f"Dense P_ii mismatch on {name}"
            assert abs(float(d["var_psi_pi"]) - var_psi_pi_ref) < 1e-12, f"Dense var_psi_pi mismatch on {name}"
            assert abs(float(d["var_alpha_pi"]) - var_alpha_pi_ref) < 1e-12, f"Dense var_alpha_pi mismatch on {name}"
            assert abs(float(d["cov_ap_pi"]) - cov_ap_pi_ref) < 1e-12, f"Dense cov_ap_pi mismatch on {name}"
            assert abs(float(d["var_psi_kss"]) - var_psi_kss_ref) < 1e-12, f"Dense var_psi_kss mismatch on {name}"
            assert abs(float(d["var_alpha_kss"]) - var_alpha_kss_ref) < 1e-12, f"Dense var_alpha_kss mismatch on {name}"
            assert abs(float(d["cov_ap_kss"]) - cov_ap_kss_ref) < 1e-12, f"Dense cov_ap_kss mismatch on {name}"


def test_negative_kss_variance_prints_nan_without_hanging() -> None:
    """Economically valid panel with var_psi_kss <= 0 MUST emit corr_ap_kss=nan cleanly and NEVER hang."""
    # Pure noise panel (true firm effect = 0, small sample with 2 movers per cycle edge):
    # find a deterministic seed where var_psi_kss < 0!
    workers: list[int] = []
    firms: list[int] = []
    w_id = 0
    F = 8
    for f in range(F):
        for _ in range(2):
            workers.extend([w_id, w_id])
            firms.extend([f, (f + 1) % F])
            w_id += 1
        workers.extend([w_id, w_id])
        firms.extend([f, f])
        w_id += 1

    # Search deterministically for a pure-noise draw with var_psi_kss < 0
    neg_ys: list[float] | None = None
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        binp = tdp / "neg_var.bin"
        for seed in range(50):
            rng = np.random.default_rng(1000 + seed)
            cand_ys = rng.normal(5.0, 1.0, size=len(workers)).tolist()
            pack_bipartite_bin(workers, firms, cand_ys, binp)
            dp = _parse_kv(subprocess.check_output([sys.executable, str(PY_ORACLE), str(binp)], text=True))
            if float(dp["var_psi_kss"]) < -1e-4:
                neg_ys = cand_ys
                break
        assert neg_ys is not None, "Failed to construct negative-KSS-variance test fixture"

        # Now run ALL 4 engines with a strict 5-second timeout (proves printer NEVER hangs on NaN!)
        outs = {}
        for name, cmd in (
            ("arm64", [str(ARM64_BIN), str(binp)]),
            ("c_simd", [str(C_SIMD_BIN), str(binp)]),
            ("c", [str(C_BIN), str(binp)]),
            ("py", [sys.executable, str(PY_ORACLE), str(binp)]),
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            assert proc.returncode == 0, f"{name} failed on negative-KSS-variance fixture:\n{proc.stderr}"
            outs[name] = _parse_kv(proc.stdout)

        for name, d in outs.items():
            assert float(d["var_psi_kss"]) < 0.0, f"{name} expected var_psi_kss < 0"
            assert math.isnan(float(d["corr_ap_kss"])), f"{name} expected corr_ap_kss=nan, got {d['corr_ap_kss']}"
            assert abs(float(d["var_psi_kss"]) - float(outs["py"]["var_psi_kss"])) < 1e-10
            assert abs(float(d["var_alpha_kss"]) - float(outs["py"]["var_alpha_kss"])) < 1e-10
            assert abs(float(d["cov_ap_kss"]) - float(outs["py"]["cov_ap_kss"])) < 1e-10


def test_malformed_and_oob_inputs_fail_cleanly() -> None:
    """Truncated files, bad magic, overflow headers, OOB worker/firm IDs, and NaN y must exit code 2 cleanly."""
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        cases: dict[str, bytes] = {
            "trunc_hdr": b"KSS1\x00\x00\x00\x00\x04\x00\x00\x00",
            "bad_magic": struct.pack("<QQQQ", 0xDEADBEEF, 2, 1, 2) + b"\x00" * 64,
            "zero_dims": struct.pack("<QQQQ", MAGIC, 0, 0, 0),
            "overflow_n": struct.pack("<QQQQ", MAGIC, 0x20000000, 10, 10) + b"\x00" * 64,
            "trunc_payload": struct.pack("<QQQQ", MAGIC, 100, 10, 10) + b"\x00" * 64,
        }
        # OOB worker_id (>= W)
        hdr = struct.pack("<QQQQ", MAGIC, 4, 2, 2)
        w_oob = struct.pack("<4I", 0, 0, 99, 1)
        f_ok = struct.pack("<4I", 0, 1, 0, 1)
        y_ok = struct.pack("<4d", 1.0, 2.0, 3.0, 4.0)
        cases["oob_worker"] = hdr + w_oob + f_ok + y_ok
        # OOB firm_id (>= F)
        w_ok = struct.pack("<4I", 0, 0, 1, 1)
        f_oob = struct.pack("<4I", 0, 1, 0, 42)
        cases["oob_firm"] = hdr + w_ok + f_oob + y_ok
        # NaN in y
        y_nan = struct.pack("<4d", 1.0, float("nan"), 3.0, 4.0)
        cases["nan_y"] = hdr + w_ok + f_ok + y_nan

        for cname, payload in cases.items():
            fp = tdp / f"{cname}.bin"
            fp.write_bytes(payload)
            for b in NATIVE_BINS:
                proc = subprocess.run([str(b), str(fp)], capture_output=True, text=True, timeout=5, check=False)
                assert proc.returncode == 2, f"{b.name} on {cname}: expected exit 2, got {proc.returncode}"


def test_degenerate_graphs_fail_cleanly() -> None:
    """Single-firm panel (F=1) and bridge-only graph (empty LOO set) must exit code 6 without underflow or hang."""
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)

        # Case 1: Single firm (F = 1, 5 stayer workers)
        p_one_firm = tdp / "one_firm.bin"
        pack_bipartite_bin([0, 0, 1, 1, 2, 2], [0, 0, 0, 0, 0, 0], [1.0, 1.2, 2.0, 2.1, 3.0, 3.3], p_one_firm)

        # Case 2: Bridge-only chain (every mover is an articulation point -> empty LOO set!)
        p_empty_loo = tdp / "empty_loo.bin"
        pack_bipartite_bin(
            [0, 0, 1, 1, 2, 2],
            [0, 1, 1, 2, 2, 3],
            [1.0, 2.0, 2.1, 3.0, 3.1, 4.0],
            p_empty_loo,
        )

        for cname, fp in (("one_firm", p_one_firm), ("empty_loo", p_empty_loo)):
            for b in NATIVE_BINS:
                proc = subprocess.run([str(b), str(fp)], capture_output=True, text=True, timeout=5, check=False)
                assert proc.returncode == 6, f"{b.name} on {cname}: expected exit 6, got {proc.returncode}"
            proc_py = subprocess.run(
                [sys.executable, str(PY_ORACLE), str(fp)], capture_output=True, text=True, timeout=5, check=False
            )
            assert proc_py.returncode != 0, f"Python oracle on {cname} should fail non-zero"
