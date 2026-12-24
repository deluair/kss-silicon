"""Gate 3: Binary hygiene, Mach-O signature, NEON SIMD verification, and privacy/CI scan."""

from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "kss_arm64"
PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml"}


def test_binary_exists_and_size_limit() -> None:
    assert ARM64_BIN.exists(), f"Missing binary: {ARM64_BIN}"
    size = ARM64_BIN.stat().st_size
    assert 0 < size <= 65_536, f"Binary size {size} exceeds 65,536 byte ceiling"


def test_zero_external_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    # `nm -u` on a stripped/zero-symtab raw Mach-O outputs nothing on stdout
    assert proc.stdout.strip() == "", f"Unexpected external symbols:\n{proc.stdout}"


def test_valid_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"codesign -vvv failed:\n{proc.stdout}\n{proc.stderr}"


def test_neon_opcodes_and_clean_entry_prologue() -> None:
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    instr_lines = [ln for ln in disasm.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(instr_lines) > 100, "Disassembly unexpectedly short"

    # Entry prologue must NEVER contain `mov x*, sp` (bug guard for XZR/SP reg-31 aliasing)
    prologue = instr_lines[:16]
    bad_mov_sp = [ln for ln in prologue if re.search(r"\bmov\s+x\d+,\s*sp\b", ln)]
    assert bad_mov_sp == [], f"Found forbidden `mov x*, sp` in entry prologue:\n{bad_mov_sp}"

    # Verify genuine 128-bit NEON FP64 SIMD opcodes are present
    neon_lines = [ln for ln in instr_lines if re.search(r"\b(fmla|fmls|fmul|fadd|fsub|faddp|dup)\.2d\b", ln)]
    assert len(neon_lines) >= 20, f"Expected >= 20 NEON .2d opcodes, found {len(neon_lines)}"
    assert any("fmla.2d" in ln for ln in neon_lines), "Missing fmla.2d NEON opcode"
    assert any("faddp.2d" in ln for ln in neon_lines), "Missing faddp.2d NEON opcode"


def test_no_private_paths_and_no_hosted_workflows() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), "Forbidden .github/workflows directory present"

    leaks: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {".git", "dist", "assets", "__pycache__", ".pytest_cache"}:
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            # Ignore this test file's own regex pattern definition
            if path.name == "test_binary_hygiene.py" and "PRIVATE_PATH_RE" in line:
                continue
            m = PRIVATE_PATH_RE.search(line)
            if m:
                leaks.append(f"{rel}:{lineno}: {m.group(0)}")
    assert leaks == [], "Private local paths leaked in repo files:\n" + "\n".join(leaks)
