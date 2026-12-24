#!/usr/bin/env python3
"""Independent Python scipy.sparse.linalg reference oracle for AKM & KSS (2020).

Uses scipy.sparse.csgraph.connected_components, iterative Tarjan articulation-point
pruning (matching rsaggio87/LeaveOutTwoWay pruning_unbal_v3.m), scipy.sparse.linalg.cg
(Jacobi-PCG) for AKM two-way normal equations, and scipy.sparse.linalg.splu for exact
Schur-complement leverages P_ii and exact KSS (2020) bias-corrected variance components.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, splu

MAGIC = 0x000000003153534B


def load_kss_bin(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    raw = path.read_bytes()
    if len(raw) < 32:
        raise ValueError(f"Truncated KSS1 header ({len(raw)} bytes)")
    magic, n, w, f = struct.unpack_from("<QQQQ", raw, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid KSS1 magic: {magic:#x}")
    if n == 0 or w == 0 or f == 0 or n > 0x0FFFFFFF or w > 0x0FFFFFFF or f > 0x0FFFFFFF:
        raise ValueError(f"Invalid KSS1 dimensions: N={n}, W={w}, F={f}")
    w_bytes = (n * 4 + 15) & ~15
    f_bytes = (n * 4 + 15) & ~15
    req_bytes = 32 + w_bytes + f_bytes + n * 8
    if len(raw) < req_bytes:
        raise ValueError(f"Truncated KSS1 payload: {len(raw)} < {req_bytes}")
    worker = np.frombuffer(raw, dtype="<u4", count=n, offset=32).astype(np.int64, copy=True)
    firm = np.frombuffer(raw, dtype="<u4", count=n, offset=32 + w_bytes).astype(np.int64, copy=True)
    y = np.frombuffer(raw, dtype="<f8", count=n, offset=32 + w_bytes + f_bytes).copy()
    if np.any(worker >= w) or np.any(firm >= f) or not np.all(np.isfinite(y)):
        raise ValueError("Out-of-bounds worker/firm ID or non-finite y in KSS1 input")
    return worker, firm, y, int(n), int(w), int(f)


def _relabel_first_seen(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Densely relabel integer IDs in order of first appearance."""
    seen: dict[int, int] = {}
    out = np.empty_like(arr)
    nxt = 0
    for idx, val in enumerate(arr.tolist()):
        m = seen.get(val)
        if m is None:
            m = nxt
            seen[val] = m
            nxt += 1
        out[idx] = m
    return out, nxt


def largest_connected_component(
    w: np.ndarray, f: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    wi, W = _relabel_first_seen(w)
    fi, F = _relabel_first_seen(f)
    B = sparse.coo_matrix((np.ones(len(y)), (wi, fi)), shape=(W, F)).tocsr()
    A = (B.T @ B).tocsr()
    _, labels = connected_components(A, directed=False)
    obs_comp = labels[fi]
    counts = np.bincount(obs_comp)
    best = int(counts.argmax())
    mask = obs_comp == best
    w2, W2 = _relabel_first_seen(wi[mask])
    f2, F2 = _relabel_first_seen(fi[mask])
    return w2, f2, y[mask].copy(), W2, F2


def run_kss_oracle(path: pathlib.Path, pii_out: pathlib.Path | None = None) -> dict[str, float | int]:
    w_raw, f_raw, y_raw, n_raw, W_raw, F_raw = load_kss_bin(path)

    t0 = time.perf_counter()

    # Phase 1: Largest bipartite connected component
    w, f, y, W_cc, F_cc = largest_connected_component(w_raw, f_raw, y_raw)
    N_cc = len(y)
    if N_cc < 2 or W_cc == 0 or F_cc < 2:
        raise RuntimeError(f"Degenerate connected component (N={N_cc}, W={W_cc}, F={F_cc})")

    # Phase 2: Iterative Tarjan articulation-point mover pruning + singleton removal
    loo_iters = 0
    W, F = W_cc, F_cc
    M_final = 0
    while True:
        N = len(y)
        Tw_int = np.bincount(w, minlength=W)
        bad_w = Tw_int <= 1

        pairs = np.unique(np.column_stack([w, f]), axis=0)
        w_deg = np.bincount(pairs[:, 0], minlength=W)
        mover_mask = w_deg > 1
        mover_pairs = pairs[mover_mask[pairs[:, 0]]]
        movers = np.unique(mover_pairs[:, 0])
        M = len(movers)
        M_final = M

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

        for m_idx in range(M):
            if is_ap[m_idx]:
                bad_w[movers[m_idx]] = True

        if not np.any(bad_w):
            break
        loo_iters += 1
        keep = ~bad_w[w]
        if not np.any(keep):
            raise RuntimeError("Empty LOO connected set after pruning")
        w, f, y, W, F = largest_connected_component(w[keep], f[keep], y[keep])
        if len(y) < 2 or W == 0 or F < 2:
            raise RuntimeError(f"Degenerate LOO set after pruning (N={len(y)}, W={W}, F={F})")

    N = len(y)
    if N < 2 or W == 0 or F < 2:
        raise RuntimeError(f"Degenerate LOO set (N={N}, W={W}, F={F})")
    F0 = F - 1

    # Phase 3: Sparse Schur-complement Laplacian L0 + Jacobi-PCG AKM solve
    D = sparse.csc_matrix((np.ones(N), (np.arange(N), w)), shape=(N, W))
    F_mat = sparse.csc_matrix((np.ones(N), (np.arange(N), f)), shape=(N, F))
    F0_mat = F_mat[:, :F0]
    Tw = np.bincount(w, minlength=W).astype(np.float64)
    nf = np.bincount(f, minlength=F)[:F0].astype(np.float64)

    F0D = F0_mat.T @ D
    L0 = (F0_mat.T @ F0_mat - F0D @ sparse.diags(1.0 / Tw) @ F0D.T).tocsc()
    rhs = np.asarray(F0_mat.T @ y - F0D @ ((D.T @ y) / Tw)).ravel()

    pcg_iters = [0]

    def _cb(_xk: np.ndarray) -> None:
        pcg_iters[0] += 1

    M_jac = sparse.diags(1.0 / L0.diagonal())
    psi0, info = cg(L0, rhs, rtol=1e-13, atol=0.0, M=M_jac, maxiter=5000, callback=_cb)
    if info != 0:
        raise RuntimeError(f"scipy cg failed with info={info}")

    psi = np.append(psi0, 0.0)
    alpha = (D.T @ (y - psi[f])) / Tw
    pe = alpha[w]
    fe = psi[f]
    resid = y - pe - fe

    dof = float(N - 1)
    var_y = float(np.var(y, ddof=1))
    var_psi_pi = float(np.var(fe, ddof=1))
    var_alpha_pi = float(np.var(pe, ddof=1))
    cov_ap_pi = float(np.cov(pe, fe, ddof=1)[0, 1])
    corr_ap_pi = (
        float(cov_ap_pi / np.sqrt(var_alpha_pi * var_psi_pi))
        if (var_alpha_pi > 0.0 and var_psi_pi > 0.0)
        else float("nan")
    )
    ss_y_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_akm = float(1.0 - np.sum(resid * resid) / ss_y_tot) if ss_y_tot > 0.0 else float("nan")

    # Phase 4: Exact KSS (2020) leverages P_ii and bias-corrected variance components via splu
    lu = splu(L0)
    Q_core = lu.solve(np.eye(F0))
    Qp = np.zeros((F, F), dtype=np.float64)
    Qp[:F0, :F0] = Q_core
    qm = np.zeros(F, dtype=np.float64)
    qm[:F0] = (Q_core @ nf) / float(N)

    # Group observations by worker
    order = np.argsort(w, kind="stable")
    w_s = w[order]
    f_s = f[order]
    y_s = y[order]
    r_s = resid[order]
    splits = np.flatnonzero(np.diff(w_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [N]))

    Pii_s = np.empty(N, dtype=np.float64)
    bias_fe = 0.0
    bias_cov = 0.0
    bias_pe = 0.0
    invN = 1.0 / float(N)

    # Vectorized fast path when all workers have Tw == 2
    if np.all((ends - starts) == 2):
        f1 = f_s[0::2]
        f2 = f_s[1::2]
        is_mover = f1 != f2

        # Stayers
        s_idx = np.flatnonzero(~is_mover)
        Pii_s[2 * s_idx] = 0.5
        Pii_s[2 * s_idx + 1] = 0.5
        sig_s0 = y_s[2 * s_idx] * r_s[2 * s_idx] * 2.0
        sig_s1 = y_s[2 * s_idx + 1] * r_s[2 * s_idx + 1] * 2.0
        bias_pe += float((0.5 - invN) * np.sum(sig_s0 + sig_s1))

        # Movers
        m_idx = np.flatnonzero(is_mover)
        j1 = f1[m_idx]
        j2 = f2[m_idx]
        reff = Qp[j1, j1] + Qp[j2, j2] - 2.0 * Qp[j1, j2]
        p_m = 0.5 + 0.25 * reff
        diff_Q = Qp[j1, :F0] - Qp[j2, :F0]
        s1_v = diff_Q @ nf
        s2_v = (diff_Q * diff_Q) @ nf
        b_fe = 0.25 * (s2_v - (s1_v * s1_v) * invN)
        lin0 = 0.25 * (Qp[j1, j1] - Qp[j2, j2]) - 0.5 * (qm[j1] - qm[j2])
        lin1 = -lin0
        dp = p_m - 0.5

        Pii_s[2 * m_idx] = p_m
        Pii_s[2 * m_idx + 1] = p_m
        inv_1mp = 1.0 / (1.0 - p_m)
        sig0 = y_s[2 * m_idx] * r_s[2 * m_idx] * inv_1mp
        sig1 = y_s[2 * m_idx + 1] * r_s[2 * m_idx + 1] * inv_1mp

        bias_fe += float(np.sum(b_fe * (sig0 + sig1)))
        bias_cov += float(np.sum((lin0 - b_fe + dp) * sig0 + (lin1 - b_fe + dp) * sig1))
        bias_pe += float(
            np.sum(((0.5 - invN) - 2.0 * lin0 + b_fe - dp) * sig0 + ((0.5 - invN) - 2.0 * lin1 + b_fe - dp) * sig1)
        )
    else:
        for s, e in zip(starts.tolist(), ends.tolist()):
            tw = e - s
            inv_tw = 1.0 / float(tw)
            fs = f_s[s:e]
            if np.all(fs == fs[0]):
                p_val = inv_tw
                Pii_s[s:e] = p_val
                sig2 = y_s[s:e] * r_s[s:e] / (1.0 - p_val)
                bias_pe += float((inv_tw - invN) * np.sum(sig2))
            else:
                qbar = np.mean(Qp[fs, :F0], axis=0)
                for pos in range(s, e):
                    fk = int(f_s[pos])
                    pt = Qp[fk, :F0] - qbar
                    s1_val = float(pt @ nf)
                    s2_val = float((pt * pt) @ nf)
                    fbar_dot = float(np.mean([pt[fm] if fm < F0 else 0.0 for fm in fs.tolist()]))
                    pt_fk = float(pt[fk]) if fk < F0 else 0.0
                    p_val = inv_tw + pt_fk - fbar_dot
                    b_fe = s2_val - (s1_val * s1_val) * invN
                    lin = fbar_dot - s1_val * invN
                    dp = p_val - inv_tw
                    b_cov = lin - b_fe + dp
                    b_pe = (inv_tw - invN) - 2.0 * lin + b_fe - dp
                    Pii_s[pos] = p_val
                    sig2 = float(y_s[pos] * r_s[pos] / (1.0 - p_val))
                    bias_fe += b_fe * sig2
                    bias_cov += b_cov * sig2
                    bias_pe += b_pe * sig2

    # Unsort Pii back to original LOO observation order
    Pii = np.empty(N, dtype=np.float64)
    Pii[order] = Pii_s
    if np.any(1.0 - Pii <= 1e-12):
        raise RuntimeError(f"Leverage P_ii too close to 1.0 (max={float(Pii.max())})")

    var_psi_kss = float(var_psi_pi - bias_fe / dof)
    cov_ap_kss = float(cov_ap_pi - bias_cov / dof)
    var_alpha_kss = float(var_alpha_pi - bias_pe / dof)
    corr_ap_kss = (
        float(cov_ap_kss / np.sqrt(var_alpha_kss * var_psi_kss))
        if (var_alpha_kss > 0.0 and var_psi_kss > 0.0)
        else float("nan")
    )

    compute_ms = (time.perf_counter() - t0) * 1000.0

    if pii_out is not None:
        pii_out.write_bytes(Pii.astype("<f8").tobytes())

    return {
        "n_raw": n_raw,
        "w_raw": W_raw,
        "f_raw": F_raw,
        "n_cc": N_cc,
        "w_cc": W_cc,
        "f_cc": F_cc,
        "n_loo": N,
        "w_loo": W,
        "f_loo": F,
        "m_loo": M_final,
        "loo_iters": loo_iters,
        "pcg_iters": pcg_iters[0],
        "var_y": var_y,
        "var_psi_pi": var_psi_pi,
        "var_alpha_pi": var_alpha_pi,
        "cov_ap_pi": cov_ap_pi,
        "corr_ap_pi": corr_ap_pi,
        "r2_akm": r2_akm,
        "var_psi_kss": var_psi_kss,
        "var_alpha_kss": var_alpha_kss,
        "cov_ap_kss": cov_ap_kss,
        "corr_ap_kss": corr_ap_kss,
        "pii_min": float(Pii.min()),
        "pii_max": float(Pii.max()),
        "pii_sum": float(Pii.sum()),
        "compute_ms": compute_ms,
    }


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(f"Usage: {sys.argv[0]} <input.bin> [pii_out.bin]")
    in_path = pathlib.Path(sys.argv[1])
    pii_out = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 else None
    res = run_kss_oracle(in_path, pii_out)
    for k, v in res.items():
        if isinstance(v, int):
            print(f"{k}={v}")
        else:
            print(f"{k}={v:.17g}")


if __name__ == "__main__":
    main()
