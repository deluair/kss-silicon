#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/6] Build raw ARM64+NEON binary & matched clang -O3 C baseline ==="
python3 silicon/build_kss.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/kss_c.c -o dist/kss_c
ls -lh dist/kss_arm64 dist/kss_c

echo "=== [Gate 2/6] Lint Python sources (ruff) ==="
uv run --with ruff ruff check silicon scripts baselines/python tests

echo "=== [Gate 3/6] Binary hygiene, codesign, NEON opcodes & privacy scan ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "=== [Gate 4/6] Exact Parity Class A (<1e-10) on Veneto (56,044 obs) & unbalanced panel ==="
uv run --with pytest --with numpy --with scipy pytest -q tests/test_parity.py

echo "=== [Gate 5/6] Verify visuals, manifest & benchmark artifacts ==="
test -s assets/header.jpg
test -s assets/kss_benchmark.png
test -s data/manifest.json
test -s data/benchmark_results.json
test -s README.md
echo "All required visuals and artifacts present."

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
