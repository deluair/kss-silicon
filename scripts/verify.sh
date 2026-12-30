#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/6] Build raw ARM64+NEON binary, 1x4 Strict-IEEE C & matched 2x4 NEON-C baselines ==="
python3 silicon/build_kss.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/kss_c.c -o dist/kss_c
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/kss_c_simd.c -o dist/kss_c_simd
ls -lh dist/kss_arm64 dist/kss_c dist/kss_c_simd

echo "=== [Gate 2/6] Lint Python sources (ruff) ==="
uv run --with ruff ruff check silicon scripts baselines/python tests

echo "=== [Gate 3/6] Binary hygiene, codesign, full-disasm NEON & privacy scan ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "=== [Gate 4/6] Exact Parity Class A (rel <1e-10) + dense hat-matrix, NaN/neg-var & edge-case tests ==="
uv run --with pytest --with numpy --with scipy pytest -q tests/test_parity.py

echo "=== [Gate 5/6] Verify visuals (headers/dimensions), manifest & Parity Class A benchmark JSON ==="
python3 - <<'PY'
import json, pathlib, struct

root = pathlib.Path(".")
hdr_jpg = (root / "assets/header.jpg").read_bytes()
assert hdr_jpg[:3] == b"\xff\xd8\xff", "assets/header.jpg is not a valid JPEG"

png = (root / "assets/kss_benchmark.png").read_bytes()
assert png[:8] == b"\x89PNG\r\n\x1a\n", "assets/kss_benchmark.png is not a valid PNG"
w, h = struct.unpack(">II", png[16:24])
assert w >= 1200 and h >= 600, f"Unexpected chart dimensions: {w}x{h}"

manifest = json.loads((root / "data/manifest.json").read_text())
assert "files" in manifest and "data/kss_test.csv" in manifest["files"]

bench = json.loads((root / "data/benchmark_results.json").read_text())
assert bench["parity"]["class"] == "A" and bench["parity"]["verified"] is True
assert bench["parity"]["worst_scalar_rel_vs_py"] < 1e-10
assert bench["parity"]["pii_max_rel_vs_py"] < 1e-10
for eng in ("arm64_neon", "c_neon_simd", "c_clang_o3", "python_scipy"):
    assert eng in bench["benchmarks"], f"Missing benchmark engine {eng}"

assert (root / "README.md").stat().st_size > 2000
print(f"Verified header.jpg ({len(hdr_jpg):,} B), kss_benchmark.png ({w}x{h}, {len(png):,} B), manifest.json, benchmark_results.json (4 engines, Class A).")
PY

echo "=== [Gate 6/6] GitHub Actions cost guard (local CI only, zero hosted workflows) ==="
if [ -d .github/workflows ]; then
    echo "ERROR: .github/workflows must not exist!" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
    echo "BILLABLE: none (zero .github/workflows verified)"
fi

echo "=== ALL 6 VERIFICATION GATES PASSED ==="
