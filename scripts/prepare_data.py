#!/usr/bin/env python3
"""Prepare the official Kline-Saggio-Solvsten (2020) LeaveOutTwoWay bipartite test panel.

Reads `data/kss_test.csv` (official `data/test.csv` matched worker-firm log-wage test
panel, 1999 & 2001, from rsaggio87/LeaveOutTwoWay), writes a compact little-endian
binary tensor `data/kss_veneto.bin` shared identically by the ARM64 NEON binary,
the clang -O3 C baselines, and the Python scipy.sparse oracle, and emits
`data/manifest.json` with exact SHA-256 checksums, source provenance, and citations.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import struct

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "kss_test.csv"
BIN_PATH = ROOT / "data" / "kss_veneto.bin"
MANIFEST_PATH = ROOT / "data" / "manifest.json"

MAGIC = 0x000000003153534B  # "KSS1\0\0\0\0" little-endian
SOURCE_URL = "https://raw.githubusercontent.com/rsaggio87/LeaveOutTwoWay/master/data/test.csv"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_bipartite_bin(
    workers: list[int],
    firms: list[int],
    y_vals: list[float],
    out_path: pathlib.Path,
) -> dict[str, int]:
    """Pack (worker_id, firm_id, y) into 16-byte-aligned KSS1 binary format."""
    n = len(y_vals)
    assert len(workers) == n and len(firms) == n

    # Deterministic dense 0-based IDs in order of first appearance (matches original ordering)
    w_map: dict[int, int] = {}
    f_map: dict[int, int] = {}
    w_dense: list[int] = []
    f_dense: list[int] = []
    for w_raw, f_raw in zip(workers, firms):
        wi = w_map.get(w_raw)
        if wi is None:
            wi = len(w_map)
            w_map[w_raw] = wi
        fi = f_map.get(f_raw)
        if fi is None:
            fi = len(f_map)
            f_map[f_raw] = fi
        w_dense.append(wi)
        f_dense.append(fi)

    n_workers = len(w_map)
    n_firms = len(f_map)

    # 32-byte header: magic (u64), N (u64), W (u64), F (u64)
    # Arrays padded to 16-byte boundaries for aligned 128-bit NEON loads:
    #   worker_id[N] (uint32) + pad16
    #   firm_id[N]   (uint32) + pad16
    #   y[N]         (float64)
    hdr = struct.pack("<QQQQ", MAGIC, n, n_workers, n_firms)
    w_bytes = struct.pack(f"<{n}I", *w_dense)
    w_pad = b"\x00" * ((16 - (len(w_bytes) % 16)) % 16)
    f_bytes = struct.pack(f"<{n}I", *f_dense)
    f_pad = b"\x00" * ((16 - (len(f_bytes) % 16)) % 16)
    y_bytes = struct.pack(f"<{n}d", *y_vals)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hdr + w_bytes + w_pad + f_bytes + f_pad + y_bytes)
    return {
        "N": n,
        "W": n_workers,
        "F": n_firms,
        "bytes": out_path.stat().st_size,
    }


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing primary source CSV: {CSV_PATH}")

    workers: list[int] = []
    firms: list[int] = []
    years: set[int] = set()
    y_vals: list[float] = []
    worker_firms: dict[int, set[int]] = {}
    spells: set[tuple[int, int]] = set()

    with CSV_PATH.open("r", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            w = int(row[0])
            fm = int(row[1])
            yr = int(row[2])
            y = float(row[3])
            workers.append(w)
            firms.append(fm)
            years.add(yr)
            y_vals.append(y)
            worker_firms.setdefault(w, set()).add(fm)
            spells.add((w, fm))

    meta = pack_bipartite_bin(workers, firms, y_vals, BIN_PATH)
    n_movers = sum(1 for fs in worker_firms.values() if len(fs) > 1)
    n_stayers = len(worker_firms) - n_movers

    manifest = {
        "dataset": "LeaveOutTwoWay Official Matched Worker-Firm Test Panel (data/test.csv, 1999 & 2001)",
        "source_repository": "https://github.com/rsaggio87/LeaveOutTwoWay",
        "source_url": SOURCE_URL,
        "vignette_reference": "https://github.com/rsaggio87/LeaveOutTwoWay/blob/master/doc/VIGNETTE.tex",
        "schema": {
            "csv_columns": [
                "col1: worker_id (int)",
                "col2: firm_id (int)",
                "col3: year (1999 or 2001)",
                "col4: y (log wage, float64)",
                "col5-col10: auxiliary covariates from LeaveOutTwoWay vignette",
            ],
            "binary_format": {
                "magic": "KSS1\\0\\0\\0\\0 (0x000000003153534B)",
                "header_bytes": 32,
                "layout": "u64 magic, u64 N, u64 W, u64 F; u32 worker_id[N] (16B aligned); u32 firm_id[N] (16B aligned); f64 y[N]",
            },
        },
        "counts": {
            "raw_observations": meta["N"],
            "raw_workers": meta["W"],
            "raw_firms": meta["F"],
            "raw_unique_matches": len(spells),
            "raw_movers": n_movers,
            "raw_stayers": n_stayers,
            "years": sorted(years),
        },
        "files": {
            "data/kss_test.csv": {
                "bytes": CSV_PATH.stat().st_size,
                "sha256": sha256_file(CSV_PATH),
            },
            "data/kss_veneto.bin": {
                "bytes": BIN_PATH.stat().st_size,
                "sha256": sha256_file(BIN_PATH),
            },
        },
        "citations": [
            "Abowd, J. M., Kramarz, F., & Margolis, D. N. (1999). High Wage Workers and High Wage Firms. Econometrica, 67(2), 251-333.",
            "Andrews, M. J., Gill, L., Schank, T., & Upward, R. (2008). High wage workers and low wage firms: negative assortative matching or limited mobility bias? Journal of the Royal Statistical Society: Series A, 171(3), 673-697.",
            "Kline, P., Saggio, R., & Solvsten, M. (2020). Leave-Out Estimation of Variance Components. Econometrica, 88(5), 1859-1898.",
        ],
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {BIN_PATH} ({meta['bytes']:,} bytes) and {MANIFEST_PATH}")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
