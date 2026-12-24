#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON machine-code builder for kss-silicon (`dist/kss_arm64`).

Zero compiler, zero assembler, zero linker, zero libc/libm:
Emits raw 32-bit little-endian AArch64 + NEON FP64 SIMD machine instructions directly
into a standalone ad-hoc SHA-256 signed macOS Mach-O executable (<= 65,536 bytes).

Implements the exact full AKM (1999) + KSS (2020) econometric pipeline:
  1. Bipartite Largest Connected Component Extraction (Union-Find w/ path compression)
  2. Iterative Tarjan Articulation-Point Mover Pruning + Singleton Removal (LOO Set)
  3. Schur-Complement Firm Laplacian L0 + 128-bit NEON Jacobi-PCG AKM Solver
  4. 2-Pass Reverse-BFS Bandwidth Ordering + Envelope-Tracked NEON Cholesky L0 = C*C'
     + Zero-Skip NEON Triangular Inverse U = C^-1 + 2x4 Register-Tiled NEON Q = W*W'
     + Exact Per-Observation Leverages P_ii and Exact KSS Bias-Corrected Var/Cov.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

KSS_MAGIC = 0x000000003153534B

# Global state block offsets (base pointer in x28, 4 KiB page-aligned mmap)
S_ARGC = 0
S_ARGV = 8
S_RAW = 16
S_TSTART = 24
S_FREQ = 32
S_N_RAW = 40
S_W_RAW = 48
S_F_RAW = 56
S_N_CC = 64
S_W_CC = 72
S_F_CC = 80
S_N = 88
S_W = 96
S_F = 104
S_M = 112
S_LOO_ITERS = 120
S_PCG_ITERS = 128
S_F0 = 136
S_LD = 144
S_NNZ = 152

S_PW = 160
S_PF = 168
S_PY = 176

S_UF_PAR = 184
S_UF_SZ = 192
S_COMP_CNT = 200
S_WMAP = 208
S_FMAP = 216

S_WOFF = 224
S_WCUR = 232
S_WOBS = 240
S_BADW = 248
S_WOFM = 256
S_ADJ_OFF = 264
S_ADJ_CUR = 272
S_ADJ_TO = 280
S_EDGE_U = 288
S_EDGE_V = 296
S_DISC = 304
S_LOW = 312
S_TPAR = 320
S_TITER = 328
S_TSTACK = 336
S_ISAP = 344
S_FSEEN = 352

S_L0 = 360
S_RHS = 368
S_NF_ORIG = 376
S_YBARW = 384
S_CSR_ROW = 392
S_CSR_COL = 400
S_CSR_VAL = 408
S_INV_DIAG = 416
S_PSI = 424
S_RVEC = 432
S_ZVEC = 440
S_PVEC = 448
S_APVEC = 456
S_ALPHA = 464
S_RESID = 472

S_VIS = 480
S_Q1 = 488
S_Q2 = 496
S_INV_PERM = 504
S_FNZ = 512
S_NF = 520
S_U = 528
S_Q = 536
S_QM = 544
S_PII = 552
S_QBAR = 560
S_PTILDE = 568

S_VAR_Y = 576
S_VAR_PSI_PI = 584
S_VAR_ALPHA_PI = 592
S_COV_AP_PI = 600
S_CORR_AP_PI = 608
S_R2_AKM = 616
S_VAR_PSI_KSS = 624
S_VAR_ALPHA_KSS = 632
S_COV_AP_KSS = 640
S_CORR_AP_KSS = 648
S_PII_MIN = 656
S_PII_MAX = 664
S_PII_SUM = 672
S_COMPUTE_MS = 680
S_FILE_SIZE = 688

# Helper to load/store 64-bit integer from state block (x28)
def ld_s(asm: Arm64Asm, rt: int, off: int) -> None:
    asm.ldr(rt, 28, off)


def st_s(asm: Arm64Asm, rt: int, off: int) -> None:
    asm.str(rt, 28, off)


def ld_sd(asm: Arm64Asm, dt: int, off: int) -> None:
    asm.ldr_d(dt, 28, off)


def st_sd(asm: Arm64Asm, dt: int, off: int) -> None:
    asm.str_d(dt, 28, off)


def emit_bump_alloc(asm: Arm64Asm, arena_reg: int, size_reg: int, dst_slot: int) -> None:
    """Align size_reg up to 32 bytes, store current arena_reg into dst_slot, advance arena_reg."""
    st_s(asm, arena_reg, dst_slot)
    asm.add_imm(size_reg, size_reg, 31)
    asm.lsr_imm(size_reg, size_reg, 5)
    asm.lsl_imm(size_reg, size_reg, 5)
    asm.add(arena_reg, arena_reg, size_reg)


def emit_zero_bytes_subroutine(asm: Arm64Asm) -> None:
    """_zero_bytes(x0 = ptr, x1 = nbytes): zero memory in 32-byte NEON chunks + byte tail.
    Preserves x19-x28, FP, LR. Clobbers x0-x3, v0.
    """
    asm.label("_zero_bytes")
    asm.eor_v16b(0, 0, 0)
    asm.label("_zb_32")
    asm.cmp_imm(1, 32)
    asm.b_cond("lo", "_zb_8")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 32)
    asm.b("_zb_32")
    asm.label("_zb_8")
    asm.cmp_imm(1, 8)
    asm.b_cond("lo", "_zb_1")
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(1, 1, 8)
    asm.b("_zb_8")
    asm.label("_zb_1")
    asm.cbz(1, "_zb_done")
    asm.movz(2, 0)
    asm.strb_post(2, 0, 1)
    asm.sub_imm(1, 1, 1)
    asm.b("_zb_1")
    asm.label("_zb_done")
    asm.ret()


def emit_print_f64_17_subroutine(asm: Arm64Asm) -> None:
    """Emit raw ARM64 subroutine `_print_f64_17`: prints D0 with 17 significant digits
    in scientific notation `[-]d.dddddddddddddddde±dd` (zero libc, zero snprintf).
    Preserves x19-x28, FP, LR.
    """
    # Exact FP64 powers of 10 constants
    asm.add_f64_const("_f17_1e16", 1e16)
    asm.add_f64_const("_f17_1e8", 1e8)
    asm.add_f64_const("_f17_1e4", 1e4)
    asm.add_f64_const("_f17_1e2", 1e2)
    asm.add_f64_const("_f17_10", 10.0)
    asm.add_f64_const("_f17_1", 1.0)
    asm.add_f64_const("_f17_0p1", 0.1)
    asm.add_f64_const("_f17_1e_3", 1e-3)
    asm.add_f64_const("_f17_1e_7", 1e-7)
    asm.add_f64_const("_f17_1e_15", 1e-15)
    asm.add_f64_const("_f17_half", 0.5)
    asm.add_rodata("_f17_zero_str", b"0.0000000000000000e+00", align=4)
    asm.add_rodata("_f17_nan_str", b"nan", align=4)
    asm.add_rodata("_f17_inf_str", b"inf", align=4)
    asm.add_rodata("_f17_ninf_str", b"-inf", align=4)

    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard IEEE-754 NaN / +Inf / -Inf (exponent == 0x7FF) so scaling loops can NEVER hang
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_f17_finite")
    asm.lsl_imm(11, 9, 12)  # mantissa bits; zero iff +/-Inf
    asm.cbz(11, "_f17_is_inf")
    asm.adr(1, "_f17_nan_str")
    asm.movz(2, 3)
    asm.b("_f17_special_write")
    asm.label("_f17_is_inf")
    asm.tbnz(9, 63, "_f17_is_ninf")
    asm.adr(1, "_f17_inf_str")
    asm.movz(2, 3)
    asm.b("_f17_special_write")
    asm.label("_f17_is_ninf")
    asm.adr(1, "_f17_ninf_str")
    asm.movz(2, 4)
    asm.label("_f17_special_write")
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_f17_finite")
    # Check exact zero
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_f17_nonzero")
    asm.movz(0, 1)
    asm.adr(1, "_f17_zero_str")
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_f17_nonzero")
    # x9 = is_neg, make d0 positive
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_f17_pos")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label("_f17_pos")

    # x10 = exp10 = 0
    asm.movz(10, 0)

    # Scale down if >= 10.0 using exact FP64 powers of 10
    asm.ldr_d_lit(1, "_f17_1e16")
    asm.label("_f17_dn16")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn8")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 16)
    asm.b("_f17_dn16")

    asm.label("_f17_dn8")
    asm.ldr_d_lit(1, "_f17_1e8")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn4")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 8)

    asm.label("_f17_dn4")
    asm.ldr_d_lit(1, "_f17_1e4")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn2")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 4)

    asm.label("_f17_dn2")
    asm.ldr_d_lit(1, "_f17_1e2")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn1")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 2)

    asm.label("_f17_dn1")
    asm.ldr_d_lit(1, "_f17_10")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_up16")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)

    # Scale up if < 1.0 using exact FP64 powers of 10
    asm.label("_f17_up16")
    asm.ldr_d_lit(1, "_f17_1e_15")
    asm.ldr_d_lit(2, "_f17_1e16")
    asm.label("_f17_up16_loop")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up8")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 16)
    asm.b("_f17_up16_loop")

    asm.label("_f17_up8")
    asm.ldr_d_lit(1, "_f17_1e_7")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up4")
    asm.ldr_d_lit(2, "_f17_1e8")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 8)

    asm.label("_f17_up4")
    asm.ldr_d_lit(1, "_f17_1e_3")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up2")
    asm.ldr_d_lit(2, "_f17_1e4")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 4)

    asm.label("_f17_up2")
    asm.ldr_d_lit(1, "_f17_0p1")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up1")
    asm.ldr_d_lit(2, "_f17_1e2")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 2)

    asm.label("_f17_up1")
    asm.ldr_d_lit(1, "_f17_1")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_guard")
    asm.ldr_d_lit(2, "_f17_10")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 1)

    asm.label("_f17_guard")
    asm.ldr_d_lit(1, "_f17_10")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_split")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)

    # Split d0 in [1.0, 10.0) into hi (9 digits) and lo (8 digits) with zero precision loss
    asm.label("_f17_split")
    asm.ldr_d_lit(1, "_f17_1e8")
    asm.fmul_d(2, 0, 1)  # d2 = d0 * 1e8 in [1e8, 1e9)
    asm.fcvtms_x_d(11, 2)  # x11 = hi = floor(d0 * 1e8)
    asm.scvtf_d_x(3, 11)  # d3 = (double)hi
    asm.fsub_d(2, 2, 3)  # d2 = rem in [0, 1)
    asm.ldr_d_lit(4, "_f17_half")
    asm.fmadd_d(2, 2, 1, 4)  # d2 = rem * 1e8 + 0.5
    asm.fcvtms_x_d(12, 2)  # x12 = lo in [0, 1e8]

    asm.mov_imm64(13, 100_000_000)
    asm.cmp(12, 13)
    asm.b_cond("lt", "_f17_no_carry_lo")
    asm.movz(12, 0)
    asm.add_imm(11, 11, 1)
    asm.label("_f17_no_carry_lo")

    asm.mov_imm64(14, 1_000_000_000)
    asm.cmp(11, 14)
    asm.b_cond("lt", "_f17_no_carry_hi")
    asm.mov(11, 13)  # hi = 1e8
    asm.add_imm(10, 10, 1)
    asm.label("_f17_no_carry_hi")

    # Format into SP[0..31] forward/backward cleanly:
    # cursor x14 starts at SP
    asm.mov(14, SP)
    asm.cbz(9, "_f17_skip_sign")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.label("_f17_skip_sign")

    # Leading digit = hi / 1e8; hi_rem = hi % 1e8
    asm.udiv(6, 11, 13)
    asm.msub(11, 6, 13, 11)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.movz(7, 46)  # '.'
    asm.strb_post(7, 14, 1)

    # Emit 8 digits of hi_rem into x14[0..7] backwards
    asm.add_imm(5, 14, 8)
    asm.movz(15, 10)
    asm.movz(8, 8)
    asm.label("_f17_hi_loop")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(5, 5, 1)
    asm.strb(7, 5, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_f17_hi_loop")
    asm.add_imm(14, 14, 8)

    # Emit 8 digits of lo into x14[0..7] backwards
    asm.add_imm(5, 14, 8)
    asm.movz(8, 8)
    asm.label("_f17_lo_loop")
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(5, 5, 1)
    asm.strb(7, 5, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_f17_lo_loop")
    asm.add_imm(14, 14, 8)

    # Emit 'e', '+' or '-', and 2 (or 3) exponent digits
    asm.movz(7, 101)  # 'e'
    asm.strb_post(7, 14, 1)
    asm.movz(7, 43)  # '+'
    asm.cmp_imm(10, 0)
    asm.b_cond("ge", "_f17_exp_pos")
    asm.movz(7, 45)  # '-'
    asm.neg(10, 10)
    asm.label("_f17_exp_pos")
    asm.strb_post(7, 14, 1)

    # If exp >= 100 emit 3 digits, else 2 digits
    asm.cmp_imm(10, 100)
    asm.b_cond("lt", "_f17_exp2")
    asm.movz(15, 100)
    asm.udiv(6, 10, 15)
    asm.msub(10, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label("_f17_exp2")
    asm.movz(15, 10)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # SYS_write(1, SP, x14 - SP)
    asm.mov(1, SP)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_uf_find_subroutine(asm: Arm64Asm) -> None:
    """_uf_find(x0 = uf_parent, x1 = x) -> x0 = root (with path compression).
    Clobbers x0-x4.
    """
    asm.label("_uf_find")
    asm.mov(2, 1)  # r = x
    asm.label("_uff_up")
    asm.ldr_w_reg_lsl2(3, 0, 2)  # p = parent[r]
    asm.cmp(3, 2)
    asm.b_cond("eq", "_uff_comp")
    asm.mov(2, 3)
    asm.b("_uff_up")
    asm.label("_uff_comp")
    asm.ldr_w_reg_lsl2(3, 0, 1)  # nxt = parent[x]
    asm.cmp(3, 2)
    asm.b_cond("eq", "_uff_ret")
    asm.str_w_reg_lsl2(2, 0, 1)  # parent[x] = r
    asm.mov(1, 3)
    asm.b("_uff_comp")
    asm.label("_uff_ret")
    asm.mov(0, 2)
    asm.ret()


def emit_extract_cc_subroutine(asm: Arm64Asm) -> None:
    """_extract_cc(): extracts largest bipartite connected component in-place on panel in STATE.
    Updates S_N, S_W, S_F and compacts S_PW, S_PF, S_PY.
    Preserves x19-x28, FP, LR.
    """
    asm.label("_extract_cc")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)

    ld_s(asm, 19, S_N)  # N
    ld_s(asm, 20, S_W)  # W
    ld_s(asm, 21, S_F)  # F
    asm.add(22, 20, 21)  # NV = W + F
    ld_s(asm, 23, S_UF_PAR)
    ld_s(asm, 24, S_UF_SZ)
    ld_s(asm, 25, S_COMP_CNT)

    # Init uf_parent[i] = i, uf_sz[i] = 1, comp_cnt[i] = 0
    asm.movz(0, 0)
    asm.movz(1, 1)
    asm.movz(2, 0)
    asm.label("_ecc_init")
    asm.cmp(0, 22)
    asm.b_cond("hs", "_ecc_union")
    asm.str_w_reg_lsl2(0, 23, 0)
    asm.str_w_reg_lsl2(1, 24, 0)
    asm.str_w_reg_lsl2(2, 25, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_ecc_init")

    # Union(p_w[k], W + p_f[k]) for k = 0..N-1
    asm.label("_ecc_union")
    ld_s(asm, 26, S_PW)
    ld_s(asm, 15, S_PF)
    asm.movz(9, 0)  # k = 0
    asm.label("_ecc_uloop")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_ecc_count")
    asm.ldr_w_reg_lsl2(1, 26, 9)  # a = p_w[k]
    asm.mov(0, 23)
    asm.bl("_uf_find")
    asm.mov(10, 0)  # ra
    asm.ldr_w_reg_lsl2(1, 15, 9)  # f = p_f[k]
    asm.add(1, 1, 20)  # b = W + f
    asm.mov(0, 23)
    asm.bl("_uf_find")
    asm.mov(11, 0)  # rb
    asm.cmp(10, 11)
    asm.b_cond("eq", "_ecc_unext")
    asm.ldr_w_reg_lsl2(12, 24, 10)  # sz[ra]
    asm.ldr_w_reg_lsl2(13, 24, 11)  # sz[rb]
    asm.cmp(12, 13)
    asm.b_cond("hs", "_ecc_noswap")
    asm.mov(14, 10)
    asm.mov(10, 11)
    asm.mov(11, 14)
    asm.mov(14, 12)
    asm.mov(12, 13)
    asm.mov(13, 14)
    asm.label("_ecc_noswap")
    asm.str_w_reg_lsl2(10, 23, 11)  # parent[rb] = ra
    asm.add(12, 12, 13)
    asm.str_w_reg_lsl2(12, 24, 10)  # sz[ra] += sz[rb]
    asm.label("_ecc_unext")
    asm.add_imm(9, 9, 1)
    asm.b("_ecc_uloop")

    # Count obs per root and find best_root (x10), best_cnt (x11)
    asm.label("_ecc_count")
    asm.movz(10, 0)  # best_root
    asm.movz(11, 0)  # best_cnt
    asm.movz(9, 0)  # k = 0
    asm.label("_ecc_cloop")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_ecc_init_maps")
    asm.ldr_w_reg_lsl2(1, 26, 9)
    asm.mov(0, 23)
    asm.bl("_uf_find")  # x0 = r
    asm.ldr_w_reg_lsl2(12, 25, 0)
    asm.add_imm(12, 12, 1)
    asm.str_w_reg_lsl2(12, 25, 0)
    asm.cmp(12, 11)
    asm.b_cond("hi", "_ecc_newbest")
    asm.b_cond("lo", "_ecc_cnext")
    asm.cmp(0, 10)
    asm.b_cond("hs", "_ecc_cnext")
    asm.label("_ecc_newbest")
    asm.mov(11, 12)
    asm.mov(10, 0)
    asm.label("_ecc_cnext")
    asm.add_imm(9, 9, 1)
    asm.b("_ecc_cloop")

    # Init w_map[0..W-1] = -1, f_map[0..F-1] = -1
    asm.label("_ecc_init_maps")
    ld_s(asm, 24, S_WMAP)
    ld_s(asm, 25, S_FMAP)
    asm.movn(12, 0)  # -1
    asm.movz(9, 0)
    asm.label("_ecc_wm")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_ecc_fm_init")
    asm.str_w_reg_lsl2(12, 24, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_ecc_wm")

    asm.label("_ecc_fm_init")
    asm.movz(9, 0)
    asm.label("_ecc_fm")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ecc_filter")
    asm.str_w_reg_lsl2(12, 25, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_ecc_fm")

    # Compact obs where uf_find(p_w[k]) == best_root (x10)
    asm.label("_ecc_filter")
    ld_s(asm, 15, S_PF)
    ld_s(asm, 16, S_PY)
    asm.movz(20, 0)  # newN
    asm.movz(21, 0)  # newW
    asm.movz(22, 0)  # newF
    asm.movz(9, 0)  # k
    asm.label("_ecc_floop")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_ecc_done")
    asm.ldr_w_reg_lsl2(11, 26, 9)  # ow = p_w[k]
    asm.mov(0, 23)
    asm.mov(1, 11)
    asm.bl("_uf_find")
    asm.cmp(0, 10)
    asm.b_cond("ne", "_ecc_fnext")
    asm.ldr_w_reg_lsl2(12, 15, 9)  # of = p_f[k]
    asm.ldrsw_reg_lsl2(13, 24, 11)  # w_map[ow]
    asm.cmp_imm(13, 0)
    asm.b_cond("ge", "_ecc_w_ok")
    asm.mov(13, 21)
    asm.str_w_reg_lsl2(13, 24, 11)
    asm.add_imm(21, 21, 1)
    asm.label("_ecc_w_ok")
    asm.ldrsw_reg_lsl2(14, 25, 12)  # f_map[of]
    asm.cmp_imm(14, 0)
    asm.b_cond("ge", "_ecc_f_ok")
    asm.mov(14, 22)
    asm.str_w_reg_lsl2(14, 25, 12)
    asm.add_imm(22, 22, 1)
    asm.label("_ecc_f_ok")
    asm.str_w_reg_lsl2(13, 26, 20)
    asm.str_w_reg_lsl2(14, 15, 20)
    asm.ldr_d_reg_lsl3(0, 16, 9)
    asm.str_d_reg_lsl3(0, 16, 20)
    asm.add_imm(20, 20, 1)
    asm.label("_ecc_fnext")
    asm.add_imm(9, 9, 1)
    asm.b("_ecc_floop")

    asm.label("_ecc_done")
    st_s(asm, 20, S_N)
    st_s(asm, 21, S_W)
    st_s(asm, 22, S_F)

    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_tarjan_loo_subroutine(asm: Arm64Asm) -> None:
    """_tarjan_loo(): Iterative Tarjan articulation-point mover pruning + singleton removal.
    Leaves S_WOFF, S_WOBS built for the final converged LOO connected set, and stores S_M, S_LOO_ITERS.
    """
    asm.label("_tarjan_loo")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)

    asm.movz(0, 0)
    st_s(asm, 0, S_LOO_ITERS)

    asm.label("_tloo_outer")
    ld_s(asm, 19, S_N)  # N
    ld_s(asm, 20, S_W)  # W
    ld_s(asm, 21, S_F)  # F

    # 1. Build worker CSR: w_off[0..W], w_obs[0..N-1]
    ld_s(asm, 0, S_WOFF)
    asm.add_imm(1, 20, 1)
    asm.lsl_imm(1, 1, 2)
    asm.bl("_zero_bytes")

    ld_s(asm, 22, S_WOFF)
    ld_s(asm, 23, S_WCUR)
    ld_s(asm, 24, S_WOBS)
    ld_s(asm, 25, S_PW)
    ld_s(asm, 26, S_PF)

    # Count obs per worker
    asm.movz(9, 0)
    asm.label("_tloo_wcnt")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_tloo_wpref")
    asm.ldr_w_reg_lsl2(10, 25, 9)
    asm.add_imm(10, 10, 1)
    asm.ldr_w_reg_lsl2(11, 22, 10)
    asm.add_imm(11, 11, 1)
    asm.str_w_reg_lsl2(11, 22, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_wcnt")

    # Prefix sum w_off, copy to w_cur
    asm.label("_tloo_wpref")
    asm.movz(9, 0)
    asm.label("_tloo_wpref_l")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_tloo_wfill")
    asm.ldr_w_reg_lsl2(10, 22, 9)  # w_off[w]
    asm.str_w_reg_lsl2(10, 23, 9)  # w_cur[w] = w_off[w]
    asm.add_imm(11, 9, 1)
    asm.ldr_w_reg_lsl2(12, 22, 11)
    asm.add(12, 12, 10)
    asm.str_w_reg_lsl2(12, 22, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_wpref_l")

    # Scatter k into w_obs
    asm.label("_tloo_wfill")
    asm.movz(9, 0)
    asm.label("_tloo_wfill_l")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_tloo_movers")
    asm.ldr_w_reg_lsl2(10, 25, 9)  # w = p_w[k]
    asm.ldr_w_reg_lsl2(11, 23, 10)  # pos = w_cur[w]
    asm.str_w_reg_lsl2(9, 24, 11)  # w_obs[pos] = k
    asm.add_imm(11, 11, 1)
    asm.str_w_reg_lsl2(11, 23, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_wfill_l")

    # 2. Identify singletons, movers, and unique (mover, firm) edges
    asm.label("_tloo_movers")
    ld_s(asm, 0, S_BADW)
    asm.mov(1, 20)
    asm.bl("_zero_bytes")

    # Init firm_seen[0..F-1] = -1
    ld_s(asm, 15, S_FSEEN)
    asm.movn(12, 0)
    asm.movz(9, 0)
    asm.label("_tloo_fs_init")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_tloo_mscan")
    asm.str_w_reg_lsl2(12, 15, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_fs_init")

    asm.label("_tloo_mscan")
    ld_s(asm, 16, S_BADW)
    ld_s(asm, 17, S_WOFM)
    ld_s(asm, 23, S_EDGE_U)  # reuse x23 = edge_u
    ld_s(asm, 25, S_EDGE_V)  # reuse x25 = edge_v
    asm.movz(0, 0)  # M = 0
    asm.movz(1, 0)  # E = 0
    asm.movz(9, 0)  # w = 0
    asm.label("_tloo_wloop")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_tloo_adj")
    asm.ldr_w_reg_lsl2(2, 22, 9)  # s = w_off[w]
    asm.add_imm(3, 9, 1)
    asm.ldr_w_reg_lsl2(3, 22, 3)  # e = w_off[w+1]
    asm.sub(4, 3, 2)  # tw = e - s
    asm.cmp_imm(4, 1)
    asm.b_cond("hi", "_tloo_not_sing")
    asm.movz(5, 1)
    asm.strb_reg(5, 16, 9)  # bad_w[w] = 1
    asm.b("_tloo_wnext")

    asm.label("_tloo_not_sing")
    asm.cmp_imm(4, 2)
    asm.b_cond("ne", "_tloo_tw_gt2")
    # Fast path Tw == 2
    asm.ldr_w_reg_lsl2(5, 24, 2)  # obs0
    asm.ldr_w_reg_lsl2(6, 26, 5)  # f0
    asm.add_imm(7, 2, 1)
    asm.ldr_w_reg_lsl2(5, 24, 7)  # obs1
    asm.ldr_w_reg_lsl2(7, 26, 5)  # f1
    asm.cmp(6, 7)
    asm.b_cond("eq", "_tloo_wnext")
    # Mover!
    asm.str_w_reg_lsl2(9, 17, 0)  # w_of_m[M] = w
    asm.str_w_reg_lsl2(0, 23, 1)
    asm.str_w_reg_lsl2(6, 25, 1)
    asm.add_imm(1, 1, 1)
    asm.str_w_reg_lsl2(0, 23, 1)
    asm.str_w_reg_lsl2(7, 25, 1)
    asm.add_imm(1, 1, 1)
    asm.add_imm(0, 0, 1)  # M++
    asm.b("_tloo_wnext")

    # General Tw > 2
    asm.label("_tloo_tw_gt2")
    asm.ldr_w_reg_lsl2(5, 24, 2)
    asm.ldr_w_reg_lsl2(6, 26, 5)  # f0
    asm.add_imm(7, 2, 1)  # idx = s + 1
    asm.movz(8, 0)  # is_m = 0
    asm.label("_tloo_chk_m")
    asm.cmp(7, 3)
    asm.b_cond("hs", "_tloo_chk_m_done")
    asm.ldr_w_reg_lsl2(5, 24, 7)
    asm.ldr_w_reg_lsl2(10, 26, 5)
    asm.cmp(10, 6)
    asm.b_cond("eq", "_tloo_chk_m_nxt")
    asm.movz(8, 1)
    asm.b("_tloo_chk_m_done")
    asm.label("_tloo_chk_m_nxt")
    asm.add_imm(7, 7, 1)
    asm.b("_tloo_chk_m")

    asm.label("_tloo_chk_m_done")
    asm.cbz(8, "_tloo_wnext")
    asm.str_w_reg_lsl2(9, 17, 0)  # w_of_m[M] = w
    asm.mov(7, 2)  # idx = s
    asm.label("_tloo_dedup")
    asm.cmp(7, 3)
    asm.b_cond("hs", "_tloo_dedup_done")
    asm.ldr_w_reg_lsl2(5, 24, 7)
    asm.ldr_w_reg_lsl2(10, 26, 5)  # fj
    asm.ldrsw_reg_lsl2(11, 15, 10)  # firm_seen[fj]
    asm.cmp(11, 9)
    asm.b_cond("eq", "_tloo_dedup_nxt")
    asm.str_w_reg_lsl2(9, 15, 10)
    asm.str_w_reg_lsl2(0, 23, 1)
    asm.str_w_reg_lsl2(10, 25, 1)
    asm.add_imm(1, 1, 1)
    asm.label("_tloo_dedup_nxt")
    asm.add_imm(7, 7, 1)
    asm.b("_tloo_dedup")
    asm.label("_tloo_dedup_done")
    asm.add_imm(0, 0, 1)  # M++

    asm.label("_tloo_wnext")
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_wloop")

    # 3. Build undirected bipartite CSR adjacency on NV = M + F
    asm.label("_tloo_adj")
    st_s(asm, 0, S_M)
    asm.mov(19, 0)  # x19 = M
    asm.mov(20, 1)  # x20 = E
    asm.add(21, 19, 21)  # x21 = NV = M + F

    ld_s(asm, 0, S_ADJ_OFF)
    asm.add_imm(1, 21, 1)
    asm.lsl_imm(1, 1, 2)
    asm.bl("_zero_bytes")

    ld_s(asm, 22, S_ADJ_OFF)
    ld_s(asm, 24, S_ADJ_CUR)
    ld_s(asm, 26, S_ADJ_TO)
    # x23 = edge_u, x25 = edge_v still valid!

    asm.movz(9, 0)
    asm.label("_tloo_acnt")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_tloo_apref")
    asm.ldr_w_reg_lsl2(10, 23, 9)  # u
    asm.add_imm(10, 10, 1)
    asm.ldr_w_reg_lsl2(11, 22, 10)
    asm.add_imm(11, 11, 1)
    asm.str_w_reg_lsl2(11, 22, 10)
    asm.ldr_w_reg_lsl2(10, 25, 9)  # f
    asm.add(10, 10, 19)  # M + f
    asm.add_imm(10, 10, 1)
    asm.ldr_w_reg_lsl2(11, 22, 10)
    asm.add_imm(11, 11, 1)
    asm.str_w_reg_lsl2(11, 22, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_acnt")

    asm.label("_tloo_apref")
    asm.movz(9, 0)
    asm.label("_tloo_apref_l")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_tloo_afill")
    asm.ldr_w_reg_lsl2(10, 22, 9)
    asm.str_w_reg_lsl2(10, 24, 9)
    asm.add_imm(11, 9, 1)
    asm.ldr_w_reg_lsl2(12, 22, 11)
    asm.add(12, 12, 10)
    asm.str_w_reg_lsl2(12, 22, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_apref_l")

    asm.label("_tloo_afill")
    asm.movz(9, 0)
    asm.label("_tloo_afill_l")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_tloo_tarjan")
    asm.ldr_w_reg_lsl2(10, 23, 9)  # u
    asm.ldr_w_reg_lsl2(11, 25, 9)
    asm.add(11, 11, 19)  # v = M + f
    asm.ldr_w_reg_lsl2(12, 24, 10)
    asm.str_w_reg_lsl2(11, 26, 12)
    asm.add_imm(12, 12, 1)
    asm.str_w_reg_lsl2(12, 24, 10)
    asm.ldr_w_reg_lsl2(12, 24, 11)
    asm.str_w_reg_lsl2(10, 26, 12)
    asm.add_imm(12, 12, 1)
    asm.str_w_reg_lsl2(12, 24, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_afill_l")

    # 4. Iterative Tarjan articulation points on NV (x21)
    asm.label("_tloo_tarjan")
    ld_s(asm, 23, S_DISC)
    ld_s(asm, 24, S_LOW)
    ld_s(asm, 25, S_TPAR)
    ld_s(asm, 15, S_TITER)
    ld_s(asm, 16, S_TSTACK)
    ld_s(asm, 17, S_ISAP)

    asm.movn(12, 0)  # -1
    asm.movz(13, 0)
    asm.movz(9, 0)
    asm.label("_tloo_tinit")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_tloo_tdfs")
    asm.str_w_reg_lsl2(12, 23, 9)  # disc[v] = -1
    asm.str_w_reg_lsl2(12, 25, 9)  # t_parent[v] = -1
    asm.strb_reg(13, 17, 9)  # is_ap[v] = 0
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_tinit")

    asm.label("_tloo_tdfs")
    asm.movz(0, 0)  # timer = 0
    asm.movz(9, 0)  # start = 0
    asm.label("_tloo_tstart")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_tloo_collect")
    asm.ldrsw_reg_lsl2(1, 23, 9)  # disc[start]
    asm.cmp_imm(1, 0)
    asm.b_cond("ge", "_tloo_tsnext")
    asm.ldr_w_reg_lsl2(2, 22, 9)  # adj_off[start]
    asm.add_imm(3, 9, 1)
    asm.ldr_w_reg_lsl2(3, 22, 3)  # adj_off[start+1]
    asm.cmp(2, 3)
    asm.b_cond("eq", "_tloo_tsnext")

    # Push start: sp (x4) = 1, root_children (x5) = 0
    asm.movz(4, 0)
    asm.str_w_reg_lsl2(9, 16, 4)  # t_stack[0] = start
    asm.add_imm(4, 4, 1)
    asm.str_w_reg_lsl2(2, 15, 9)  # t_iter[start] = adj_off[start]
    asm.str_w_reg_lsl2(0, 23, 9)  # disc[start] = timer
    asm.str_w_reg_lsl2(0, 24, 9)  # low[start] = timer
    asm.add_imm(0, 0, 1)  # timer++
    asm.movz(5, 0)  # root_children = 0

    asm.label("_tloo_twhile")
    asm.cbz(4, "_tloo_troot")
    asm.sub_imm(6, 4, 1)
    asm.ldr_w_reg_lsl2(6, 16, 6)  # u = t_stack[sp-1]
    asm.ldr_w_reg_lsl2(7, 15, 6)  # idx = t_iter[u]
    asm.add_imm(8, 6, 1)
    asm.ldr_w_reg_lsl2(8, 22, 8)  # adj_off[u+1]
    asm.cmp(7, 8)
    asm.b_cond("hs", "_tloo_tpop")

    asm.add_imm(10, 7, 1)
    asm.str_w_reg_lsl2(10, 15, 6)  # t_iter[u] = idx + 1
    asm.ldr_w_reg_lsl2(10, 26, 7)  # v = adj_to[idx]
    asm.ldrsw_reg_lsl2(11, 23, 10)  # disc[v]
    asm.cmp_imm(11, 0)
    asm.b_cond("ge", "_tloo_tback")

    # Tree edge u -> v
    asm.str_w_reg_lsl2(6, 25, 10)  # t_parent[v] = u
    asm.cmp(6, 9)
    asm.b_cond("ne", "_tloo_not_rc")
    asm.add_imm(5, 5, 1)
    asm.label("_tloo_not_rc")
    asm.str_w_reg_lsl2(0, 23, 10)  # disc[v] = timer
    asm.str_w_reg_lsl2(0, 24, 10)  # low[v] = timer
    asm.add_imm(0, 0, 1)
    asm.ldr_w_reg_lsl2(12, 22, 10)  # adj_off[v]
    asm.str_w_reg_lsl2(12, 15, 10)  # t_iter[v] = adj_off[v]
    asm.str_w_reg_lsl2(10, 16, 4)  # t_stack[sp++] = v
    asm.add_imm(4, 4, 1)
    asm.b("_tloo_twhile")

    # Back edge u -> v
    asm.label("_tloo_tback")
    asm.ldrsw_reg_lsl2(12, 25, 6)  # t_parent[u]
    asm.cmp(10, 12)
    asm.b_cond("eq", "_tloo_twhile")
    asm.ldrsw_reg_lsl2(13, 24, 6)  # low[u]
    asm.cmp(11, 13)  # disc[v] < low[u]
    asm.b_cond("ge", "_tloo_twhile")
    asm.str_w_reg_lsl2(11, 24, 6)  # low[u] = disc[v]
    asm.b("_tloo_twhile")

    # Pop u
    asm.label("_tloo_tpop")
    asm.sub_imm(4, 4, 1)
    asm.ldrsw_reg_lsl2(10, 25, 6)  # par = t_parent[u]
    asm.cmp_imm(10, 0)
    asm.b_cond("lt", "_tloo_twhile")
    asm.ldrsw_reg_lsl2(11, 24, 6)  # low[u]
    asm.ldrsw_reg_lsl2(12, 24, 10)  # low[par]
    asm.cmp(11, 12)
    asm.b_cond("ge", "_tloo_chk_ap")
    asm.str_w_reg_lsl2(11, 24, 10)  # low[par] = low[u]
    asm.label("_tloo_chk_ap")
    asm.cmp(10, 9)  # par != start
    asm.b_cond("eq", "_tloo_twhile")
    asm.ldrsw_reg_lsl2(13, 23, 10)  # disc[par]
    asm.cmp(11, 13)  # low[u] >= disc[par]
    asm.b_cond("lt", "_tloo_twhile")
    asm.movz(14, 1)
    asm.strb_reg(14, 17, 10)  # is_ap[par] = 1
    asm.b("_tloo_twhile")

    asm.label("_tloo_troot")
    asm.cmp_imm(5, 1)
    asm.b_cond("ls", "_tloo_tsnext")
    asm.movz(14, 1)
    asm.strb_reg(14, 17, 9)  # is_ap[start] = 1

    asm.label("_tloo_tsnext")
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_tstart")

    # 5. Mark bad workers from is_ap[0..M-1], count total bad_w
    asm.label("_tloo_collect")
    ld_s(asm, 15, S_BADW)
    ld_s(asm, 16, S_WOFM)
    asm.movz(9, 0)
    asm.movz(14, 1)
    asm.label("_tloo_mark_ap")
    asm.cmp(9, 19)  # M
    asm.b_cond("hs", "_tloo_cnt_bad")
    asm.ldrb_reg(10, 17, 9)
    asm.cbz(10, "_tloo_mark_nxt")
    asm.ldr_w_reg_lsl2(11, 16, 9)  # w_of_m[m]
    asm.strb_reg(14, 15, 11)
    asm.label("_tloo_mark_nxt")
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_mark_ap")

    asm.label("_tloo_cnt_bad")
    ld_s(asm, 20, S_W)
    asm.movz(11, 0)  # n_bad
    asm.movz(9, 0)
    asm.label("_tloo_cbad_l")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_tloo_chk_done")
    asm.ldrb_reg(10, 15, 9)
    asm.add(11, 11, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_cbad_l")

    asm.label("_tloo_chk_done")
    asm.cbz(11, "_tloo_finished")

    # Increment loo_iters, filter out bad_w, relabel, and run _extract_cc
    ld_s(asm, 12, S_LOO_ITERS)
    asm.add_imm(12, 12, 1)
    st_s(asm, 12, S_LOO_ITERS)

    ld_s(asm, 19, S_N)
    ld_s(asm, 21, S_F)
    ld_s(asm, 22, S_WMAP)
    ld_s(asm, 23, S_FMAP)
    asm.movn(12, 0)
    asm.movz(9, 0)
    asm.label("_tloo_rwm")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_tloo_rfm_i")
    asm.str_w_reg_lsl2(12, 22, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_rwm")
    asm.label("_tloo_rfm_i")
    asm.movz(9, 0)
    asm.label("_tloo_rfm")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_tloo_rfilt")
    asm.str_w_reg_lsl2(12, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_rfm")

    asm.label("_tloo_rfilt")
    ld_s(asm, 24, S_PW)
    ld_s(asm, 25, S_PF)
    ld_s(asm, 26, S_PY)
    asm.movz(0, 0)  # newN
    asm.movz(1, 0)  # newW
    asm.movz(2, 0)  # newF
    asm.movz(9, 0)  # k
    asm.label("_tloo_rfl")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_tloo_recc")
    asm.ldr_w_reg_lsl2(10, 24, 9)  # ow
    asm.ldrb_reg(11, 15, 10)  # bad_w[ow]
    asm.cbnz(11, "_tloo_rfnxt")
    asm.ldr_w_reg_lsl2(12, 25, 9)  # of
    asm.ldrsw_reg_lsl2(13, 22, 10)
    asm.cmp_imm(13, 0)
    asm.b_cond("ge", "_tloo_rw_ok")
    asm.mov(13, 1)
    asm.str_w_reg_lsl2(13, 22, 10)
    asm.add_imm(1, 1, 1)
    asm.label("_tloo_rw_ok")
    asm.ldrsw_reg_lsl2(14, 23, 12)
    asm.cmp_imm(14, 0)
    asm.b_cond("ge", "_tloo_rf_ok")
    asm.mov(14, 2)
    asm.str_w_reg_lsl2(14, 23, 12)
    asm.add_imm(2, 2, 1)
    asm.label("_tloo_rf_ok")
    asm.str_w_reg_lsl2(13, 24, 0)
    asm.str_w_reg_lsl2(14, 25, 0)
    asm.ldr_d_reg_lsl3(0, 26, 9)
    asm.str_d_reg_lsl3(0, 26, 0)
    asm.add_imm(0, 0, 1)
    asm.label("_tloo_rfnxt")
    asm.add_imm(9, 9, 1)
    asm.b("_tloo_rfl")

    asm.label("_tloo_recc")
    st_s(asm, 0, S_N)
    st_s(asm, 1, S_W)
    st_s(asm, 2, S_F)
    asm.bl("_extract_cc")
    # Guard against empty or single-firm LOO graph after pruning
    ld_s(asm, 0, S_N)
    asm.cmp_imm(0, 2)
    asm.b_cond("lo", "_tloo_degen")
    ld_s(asm, 0, S_W)
    asm.cbz(0, "_tloo_degen")
    ld_s(asm, 0, S_F)
    asm.cmp_imm(0, 2)
    asm.b_cond("lo", "_tloo_degen")
    asm.b("_tloo_outer")

    asm.label("_tloo_degen")
    emit_exit(asm, 6)

    asm.label("_tloo_finished")
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_bfs_order_subroutine(asm: Arm64Asm) -> None:
    """_bfs_order(x0 = start, x1 = out_queue): BFS traversal over CSR graph of L0 (size F0).
    Uses S_CSR_ROW, S_CSR_COL, S_VIS, S_F0. Preserves x19-x28, FP, LR.
    """
    asm.label("_bfs_order")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.mov(19, 0)  # seed = start
    asm.mov(20, 1)  # queue = out_queue
    ld_s(asm, 21, S_F0)
    ld_s(asm, 22, S_CSR_ROW)
    ld_s(asm, 23, S_CSR_COL)
    ld_s(asm, 24, S_VIS)

    asm.mov(0, 24)
    asm.mov(1, 21)
    asm.bl("_zero_bytes")

    asm.movz(9, 0)  # tail = 0
    asm.movz(10, 0)  # pass = 0
    asm.movz(14, 1)
    asm.label("_bfs_pass")
    asm.cmp(10, 21)
    asm.b_cond("hi", "_bfs_done")
    asm.cbnz(10, "_bfs_not0")
    asm.mov(11, 19)  # s = seed
    asm.b("_bfs_chks")
    asm.label("_bfs_not0")
    asm.sub_imm(11, 10, 1)  # s = pass - 1
    asm.label("_bfs_chks")
    asm.cmp(11, 21)
    asm.b_cond("hs", "_bfs_pnext")
    asm.ldrb_reg(12, 24, 11)
    asm.cbnz(12, "_bfs_pnext")

    asm.strb_reg(14, 24, 11)  # vis[s] = 1
    asm.mov(13, 9)  # head = tail
    asm.str_w_reg_lsl2(11, 20, 9)  # queue[tail++] = s
    asm.add_imm(9, 9, 1)

    asm.label("_bfs_qloop")
    asm.cmp(13, 9)
    asm.b_cond("hs", "_bfs_pnext")
    asm.ldr_w_reg_lsl2(0, 20, 13)  # u = queue[head++]
    asm.add_imm(13, 13, 1)
    asm.ldr_w_reg_lsl2(1, 22, 0)  # rs = csr_row[u]
    asm.add_imm(2, 0, 1)
    asm.ldr_w_reg_lsl2(2, 22, 2)  # re = csr_row[u+1]
    asm.label("_bfs_nbr")
    asm.cmp(1, 2)
    asm.b_cond("hs", "_bfs_qloop")
    asm.ldr_w_reg_lsl2(3, 23, 1)  # v = csr_col[idx]
    asm.ldrb_reg(4, 24, 3)
    asm.cbnz(4, "_bfs_nnxt")
    asm.strb_reg(14, 24, 3)
    asm.str_w_reg_lsl2(3, 20, 9)
    asm.add_imm(9, 9, 1)
    asm.label("_bfs_nnxt")
    asm.add_imm(1, 1, 1)
    asm.b("_bfs_nbr")

    asm.label("_bfs_pnext")
    asm.add_imm(10, 10, 1)
    asm.b("_bfs_pass")

    asm.label("_bfs_done")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_phase3_akm_pcg_subroutine(asm: Arm64Asm) -> None:
    """_phase3_akm(): Build dense+CSR L0 & RHS, run 128-bit NEON Jacobi-PCG AKM solver,
    recover worker effects alpha_w, residuals, and plug-in variance decomposition.
    """
    asm.add_f64_const("_c_one", 1.0)
    asm.add_f64_const("_c_tol2", 1e-26)
    asm.add_f64_const("_c_eps_piv", 1e-14)
    asm.add_u64_const("_c_qnan", 0x7FF8000000000000)

    asm.label("_phase3_akm")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)

    ld_s(asm, 19, S_N)
    ld_s(asm, 20, S_W)
    ld_s(asm, 21, S_F0)
    ld_s(asm, 22, S_LD)
    ld_s(asm, 23, S_L0)
    ld_s(asm, 24, S_RHS)
    ld_s(asm, 25, S_NF_ORIG)
    ld_s(asm, 26, S_PF)

    # 1. nf_orig[f[k]] += 1.0
    asm.ldr_d_lit(1, "_c_one")
    asm.movz(9, 0)
    asm.label("_p3_nf")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p3_wlap")
    asm.ldr_w_reg_lsl2(10, 26, 9)
    asm.cmp(10, 21)
    asm.b_cond("hs", "_p3_nf_nxt")
    asm.ldr_d_reg_lsl3(0, 25, 10)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 25, 10)
    asm.label("_p3_nf_nxt")
    asm.add_imm(9, 9, 1)
    asm.b("_p3_nf")

    # 2. Build L0 (dense) and rhs + y_bar_w by looping over workers
    asm.label("_p3_wlap")
    ld_s(asm, 15, S_WOFF)
    ld_s(asm, 16, S_WOBS)
    ld_s(asm, 17, S_PY)
    ld_s(asm, 14, S_YBARW)

    asm.movz(9, 0)  # w = 0
    asm.label("_p3_wl")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_p3_csr")
    asm.ldr_w_reg_lsl2(0, 15, 9)  # s
    asm.add_imm(1, 9, 1)
    asm.ldr_w_reg_lsl2(1, 15, 1)  # e
    asm.sub(2, 1, 0)  # tw = e - s
    asm.ucvtf_d_x(2, 2)  # d2 = (double)tw
    asm.ldr_d_lit(3, "_c_one")
    asm.fdiv_d(2, 3, 2)  # d2 = inv_tw

    # sum_y
    asm.eor_v16b(4, 4, 4)  # d4 = 0.0
    asm.mov(3, 0)
    asm.label("_p3_sy")
    asm.cmp(3, 1)
    asm.b_cond("hs", "_p3_sy_done")
    asm.ldr_w_reg_lsl2(4, 16, 3)  # k
    asm.ldr_d_reg_lsl3(5, 17, 4)  # y[k]
    asm.fadd_d(4, 4, 5)
    asm.add_imm(3, 3, 1)
    asm.b("_p3_sy")
    asm.label("_p3_sy_done")
    asm.fmul_d(4, 4, 2)  # d4 = ybar
    asm.str_d_reg_lsl3(4, 14, 9)  # y_bar_w[w] = ybar

    # rhs[fi] += y[k] - ybar; L0[fi*ld + fi] += 1.0
    asm.mov(3, 0)
    asm.label("_p3_diag")
    asm.cmp(3, 1)
    asm.b_cond("hs", "_p3_pairs")
    asm.ldr_w_reg_lsl2(4, 16, 3)  # k
    asm.ldr_w_reg_lsl2(5, 26, 4)  # fi
    asm.cmp(5, 21)
    asm.b_cond("hs", "_p3_diag_nxt")
    asm.ldr_d_reg_lsl3(5, 17, 4)  # y[k]
    asm.fsub_d(5, 5, 4)  # y[k] - ybar
    asm.ldr_d_reg_lsl3(6, 24, 5)  # rhs[fi]
    asm.fadd_d(6, 6, 5)
    asm.str_d_reg_lsl3(6, 24, 5)
    asm.mul(6, 5, 22)  # fi * ld
    asm.add(6, 6, 5)  # fi * ld + fi
    asm.ldr_d_reg_lsl3(6, 23, 6)
    asm.fadd_d(6, 6, 3)  # +1.0
    asm.str_d_reg_lsl3(6, 23, 6)
    asm.label("_p3_diag_nxt")
    asm.add_imm(3, 3, 1)
    asm.b("_p3_diag")

    # Pairs (a, b): L0[fa*ld + fb] -= inv_tw
    asm.label("_p3_pairs")
    asm.mov(3, 0)  # a
    asm.label("_p3_pa")
    asm.cmp(3, 1)
    asm.b_cond("hs", "_p3_wnxt")
    asm.ldr_w_reg_lsl2(4, 16, 3)
    asm.ldr_w_reg_lsl2(5, 26, 4)  # fa
    asm.cmp(5, 21)
    asm.b_cond("hs", "_p3_pa_nxt")
    asm.mul(6, 5, 22)
    asm.add(6, 23, 6, shift_lsl=3)  # row = L0 + fa*ld*8
    asm.mov(7, 0)  # b
    asm.label("_p3_pb")
    asm.cmp(7, 1)
    asm.b_cond("hs", "_p3_pa_nxt")
    asm.ldr_w_reg_lsl2(8, 16, 7)
    asm.ldr_w_reg_lsl2(10, 26, 8)  # fb
    asm.cmp(10, 21)
    asm.b_cond("hs", "_p3_pb_nxt")
    asm.ldr_d_reg_lsl3(6, 6, 10)
    asm.fsub_d(6, 6, 2)  # -= inv_tw
    asm.str_d_reg_lsl3(6, 6, 10)
    asm.label("_p3_pb_nxt")
    asm.add_imm(7, 7, 1)
    asm.b("_p3_pb")
    asm.label("_p3_pa_nxt")
    asm.add_imm(3, 3, 1)
    asm.b("_p3_pa")

    asm.label("_p3_wnxt")
    asm.add_imm(9, 9, 1)
    asm.b("_p3_wl")

    # 3. Extract sparse CSR of L0 + inv_diag[F0]
    asm.label("_p3_csr")
    ld_s(asm, 14, S_CSR_ROW)
    ld_s(asm, 15, S_CSR_COL)
    ld_s(asm, 16, S_CSR_VAL)
    ld_s(asm, 17, S_INV_DIAG)
    asm.ldr_d_lit(3, "_c_one")

    asm.movz(0, 0)  # nnz
    asm.movz(9, 0)  # i
    asm.label("_p3_csri")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_p3_csr_done")
    asm.str_w_reg_lsl2(0, 14, 9)  # csr_row[i] = nnz
    asm.mul(1, 9, 22)
    asm.add(1, 23, 1, shift_lsl=3)  # row = L0 + i*ld*8
    # inv_diag[i] = 1.0 / row[i] (require positive pivot > 1e-14)
    asm.ldr_d_reg_lsl3(0, 1, 9)
    asm.ldr_d_lit(1, "_c_eps_piv")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_p3_fail")
    asm.fdiv_d(0, 3, 0)
    asm.str_d_reg_lsl3(0, 17, 9)
    asm.movz(10, 0)  # j
    asm.label("_p3_csrj")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_p3_csri_nxt")
    asm.ldr_d_reg_lsl3(0, 1, 10)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_p3_csrj_nxt")
    asm.str_w_reg_lsl2(10, 15, 0)
    asm.str_d_reg_lsl3(0, 16, 0)
    asm.add_imm(0, 0, 1)
    asm.label("_p3_csrj_nxt")
    asm.add_imm(10, 10, 1)
    asm.b("_p3_csrj")
    asm.label("_p3_csri_nxt")
    asm.add_imm(9, 9, 1)
    asm.b("_p3_csri")

    asm.label("_p3_csr_done")
    asm.str_w_reg_lsl2(0, 14, 21)
    st_s(asm, 0, S_NNZ)

    # 4. Jacobi-Preconditioned Conjugate Gradient (128-bit NEON vectorized!)
    # r_vec = rhs, z_vec = inv_diag * r, p_vec = z_vec, r0_norm2 = dot(r, r), rz = dot(r, z)
    ld_s(asm, 10, S_RVEC)
    ld_s(asm, 11, S_ZVEC)
    ld_s(asm, 12, S_PVEC)
    ld_s(asm, 13, S_PSI)
    # x24 = rhs, x17 = inv_diag, x22 = ld (multiple of 4, zero-padded!)
    asm.eor_v16b(8, 8, 8)  # v8 = r0_norm2 (2D)
    asm.eor_v16b(9, 9, 9)  # v9 = rz (2D)
    asm.movz(9, 0)  # byte offset = 0
    asm.lsl_imm(8, 22, 3)  # ld_bytes = ld * 8
    asm.label("_pcg_init_l")
    asm.cmp(9, 8)
    asm.b_cond("hs", "_pcg_init_done")
    asm.add(0, 24, 9)
    asm.ldr_q(0, 0, 0)  # v0 = rhs[i..i+1]
    asm.add(1, 17, 9)
    asm.ldr_q(1, 1, 0)  # v1 = inv_diag[i..i+1]
    asm.add(2, 10, 9)
    asm.str_q(0, 2, 0)  # r_vec = rhs
    asm.fmul_2d(2, 1, 0)  # z = inv_diag * r
    asm.add(3, 11, 9)
    asm.str_q(2, 3, 0)  # z_vec = z
    asm.add(4, 12, 9)
    asm.str_q(2, 4, 0)  # p_vec = z
    asm.fmla_2d(8, 0, 0)  # r0_norm2 += r*r
    asm.fmla_2d(9, 0, 2)  # rz += r*z
    asm.add_imm(9, 9, 16)
    asm.b("_pcg_init_l")

    asm.label("_pcg_init_done")
    asm.faddp_d(8, 8)  # d8 = r0_norm2
    asm.faddp_d(9, 9)  # d9 = rz
    asm.fcmp_d(8, 8)
    asm.b_cond("vs", "_p3_fail")
    asm.fcmp_d(9, 9)
    asm.b_cond("vs", "_p3_fail")
    asm.ldr_d_lit(10, "_c_tol2")
    asm.fmul_d(10, 8, 10)  # d10 = tol2 = 1e-26 * r0_norm2

    ld_s(asm, 23, S_APVEC)  # x23 = ap_vec
    asm.movz(24, 0)  # x24 = pcg_iters = 0
    asm.mov_imm64(25, 5000)  # maxiter

    # Main PCG loop: x10=r, x11=z, x12=p, x13=psi, x14=csr_row, x15=csr_col, x16=csr_val, x17=inv_diag, x23=ap
    asm.label("_pcg_loop")

    # r_norm2 = dot(r, r) via 128-bit NEON
    asm.eor_v16b(11, 11, 11)
    asm.eor_v16b(12, 12, 12)
    asm.mov(0, 10)
    asm.add(1, 10, 8)  # r_end (ld is mult of 4 -> mult of 32 bytes!)
    asm.label("_pcg_rn2")
    asm.cmp(0, 1)
    asm.b_cond("hs", "_pcg_rn2_d")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.fmla_2d(11, 0, 0)
    asm.fmla_2d(12, 1, 1)
    asm.b("_pcg_rn2")
    asm.label("_pcg_rn2_d")
    asm.fadd_2d(11, 11, 12)
    asm.faddp_d(11, 11)
    asm.fcmp_d(11, 10)  # r_norm2 <= tol2 (strictly ordered!)
    asm.b_cond("vs", "_p3_fail")
    asm.b_cond("ls", "_pcg_done")
    asm.cmp(24, 25)  # non-convergence at maxiter -> exit 6
    asm.b_cond("hs", "_p3_fail")

    asm.add_imm(24, 24, 1)  # pcg_iters++

    # Sparse CSR SpMV: ap = L0 * p and pAp = dot(p, ap)
    asm.eor_v16b(13, 13, 13)  # d13 = pAp = 0
    asm.movz(0, 0)  # i = 0
    asm.label("_pcg_spmv_i")
    asm.cmp(0, 21)
    asm.b_cond("hs", "_pcg_upd")
    asm.ldr_w_reg_lsl2(1, 14, 0)  # rs
    asm.add_imm(2, 0, 1)
    asm.ldr_w_reg_lsl2(2, 14, 2)  # re
    asm.eor_v16b(0, 0, 0)  # s = 0.0
    asm.label("_pcg_spmv_j")
    asm.cmp(1, 2)
    asm.b_cond("hs", "_pcg_spmv_store")
    asm.ldr_w_reg_lsl2(3, 15, 1)  # col
    asm.ldr_d_reg_lsl3(1, 16, 1)  # val
    asm.ldr_d_reg_lsl3(2, 12, 3)  # p[col]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(1, 1, 1)
    asm.b("_pcg_spmv_j")
    asm.label("_pcg_spmv_store")
    asm.str_d_reg_lsl3(0, 23, 0)  # ap[i] = s
    asm.ldr_d_reg_lsl3(1, 12, 0)  # p[i]
    asm.fmadd_d(13, 1, 0, 13)  # pAp += p[i]*s
    asm.add_imm(0, 0, 1)
    asm.b("_pcg_spmv_i")

    # Fused 128-bit NEON update: psi += a*p; r -= a*ap; z = inv_diag*r; rz_new = dot(r, z)
    asm.label("_pcg_upd")
    asm.fcmp_d_zero(13)  # guard pAp > 0 (breakdown/indefinite)
    asm.b_cond("le", "_p3_fail")
    asm.fcmp_d_zero(9)  # guard rz > 0
    asm.b_cond("le", "_p3_fail")
    asm.fdiv_d(14, 9, 13)  # d14 = alpha_cg = rz / pAp
    asm.dup_2d_elem0(14, 14)  # v14.2d = {alpha_cg, alpha_cg}
    asm.eor_v16b(15, 15, 15)  # v15 = rz_new (2D)
    asm.movz(9, 0)
    asm.label("_pcg_upd_l")
    asm.cmp(9, 8)
    asm.b_cond("hs", "_pcg_beta")
    asm.add(0, 13, 9)  # &psi[i]
    asm.add(1, 12, 9)  # &p[i]
    asm.add(2, 10, 9)  # &r[i]
    asm.add(3, 23, 9)  # &ap[i]
    asm.add(4, 17, 9)  # &inv_diag[i]
    asm.add(5, 11, 9)  # &z[i]
    asm.ldr_q(0, 0, 0)  # psi
    asm.ldr_q(1, 1, 0)  # p
    asm.ldr_q(2, 2, 0)  # r
    asm.ldr_q(3, 3, 0)  # ap
    asm.ldr_q(4, 4, 0)  # inv_diag
    asm.fmla_2d(0, 1, 14)  # psi += alpha * p
    asm.fmls_2d(2, 3, 14)  # r -= alpha * ap
    asm.fmul_2d(5, 4, 2)  # z = inv_diag * r
    asm.fmla_2d(15, 2, 5)  # rz_new += r * z
    asm.str_q(0, 0, 0)
    asm.str_q(2, 2, 0)
    asm.str_q(5, 5, 0)
    asm.add_imm(9, 9, 16)
    asm.b("_pcg_upd_l")

    asm.label("_pcg_beta")
    asm.faddp_d(15, 15)  # d15 = rz_new
    asm.fcmp_d(15, 15)
    asm.b_cond("vs", "_p3_fail")
    asm.fdiv_d(16, 15, 9)  # d16 = beta_cg = rz_new / rz
    asm.fmov_d(9, 15)  # rz = rz_new
    asm.dup_2d_elem0(16, 16)  # v16.2d = {beta_cg, beta_cg}
    asm.movz(9, 0)
    asm.label("_pcg_ploop")
    asm.cmp(9, 8)
    asm.b_cond("hs", "_pcg_loop")
    asm.add(0, 11, 9)  # &z[i]
    asm.add(1, 12, 9)  # &p[i]
    asm.ldr_q(0, 0, 0)  # z
    asm.ldr_q(1, 1, 0)  # p
    asm.fmla_2d(0, 1, 16)  # z + beta * p
    asm.str_q(0, 1, 0)  # p = z + beta * p
    asm.add_imm(9, 9, 16)
    asm.b("_pcg_ploop")

    asm.label("_pcg_done")
    st_s(asm, 24, S_PCG_ITERS)
    asm.eor_v16b(0, 0, 0)
    asm.str_d_reg_lsl3(0, 13, 21)  # psi[F0] = 0.0

    # 5. Recover alpha[w] = y_bar_w[w] - (1/Tw) * sum psi[f[k]]
    ld_s(asm, 14, S_ALPHA)
    ld_s(asm, 15, S_WOFF)
    ld_s(asm, 16, S_WOBS)
    ld_s(asm, 17, S_YBARW)
    # x13 = psi, x26 = p_f, x20 = W
    asm.movz(9, 0)
    asm.label("_p3_al")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_p3_moments")
    asm.ldr_w_reg_lsl2(0, 15, 9)  # s
    asm.add_imm(1, 9, 1)
    asm.ldr_w_reg_lsl2(1, 15, 1)  # e
    asm.sub(2, 1, 0)  # tw
    asm.ucvtf_d_x(2, 2)
    asm.eor_v16b(0, 0, 0)
    asm.label("_p3_al_in")
    asm.cmp(0, 1)
    asm.b_cond("hs", "_p3_al_st")
    asm.ldr_w_reg_lsl2(3, 16, 0)  # k
    asm.ldr_w_reg_lsl2(4, 26, 3)  # f[k]
    asm.ldr_d_reg_lsl3(1, 13, 4)  # psi[f[k]]
    asm.fadd_d(0, 0, 1)
    asm.add_imm(0, 0, 1)
    asm.b("_p3_al_in")
    asm.label("_p3_al_st")
    asm.fdiv_d(0, 0, 2)
    asm.ldr_d_reg_lsl3(3, 17, 9)  # y_bar_w[w]
    asm.fsub_d(3, 3, 0)
    asm.str_d_reg_lsl3(3, 14, 9)  # alpha[w]
    asm.add_imm(9, 9, 1)
    asm.b("_p3_al")

    # 6. Compute residuals, means, and plug-in variance decomposition
    asm.label("_p3_moments")
    ld_s(asm, 15, S_PW)
    ld_s(asm, 16, S_PY)
    ld_s(asm, 17, S_RESID)
    # x13 = psi, x14 = alpha, x26 = p_f, x19 = N
    asm.eor_v16b(8, 8, 8)  # mean_y
    asm.eor_v16b(9, 9, 9)  # mean_pe
    asm.eor_v16b(10, 10, 10)  # mean_fe
    asm.movz(9, 0)
    asm.label("_p3_m1")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p3_m1_d")
    asm.ldr_d_reg_lsl3(0, 16, 9)  # yk
    asm.ldr_w_reg_lsl2(0, 15, 9)  # wk
    asm.ldr_d_reg_lsl3(1, 14, 0)  # pek
    asm.ldr_w_reg_lsl2(1, 26, 9)  # fk
    asm.ldr_d_reg_lsl3(2, 13, 1)  # fek
    asm.fadd_d(8, 8, 0)
    asm.fadd_d(9, 9, 1)
    asm.fadd_d(10, 10, 2)
    asm.fsub_d(3, 0, 1)
    asm.fsub_d(3, 3, 2)
    asm.str_d_reg_lsl3(3, 17, 9)  # resid[k]
    asm.add_imm(9, 9, 1)
    asm.b("_p3_m1")

    asm.label("_p3_m1_d")
    asm.ucvtf_d_x(11, 19)  # d11 = (double)N
    asm.fdiv_d(8, 8, 11)
    asm.fdiv_d(9, 9, 11)
    asm.fdiv_d(10, 10, 11)

    asm.eor_v16b(12, 12, 12)  # ss_y
    asm.eor_v16b(13, 13, 13)  # ss_pe
    asm.eor_v16b(14, 14, 14)  # ss_fe
    asm.eor_v16b(15, 15, 15)  # ss_ap
    asm.eor_v16b(16, 16, 16)  # ss_e
    asm.movz(9, 0)
    asm.label("_p3_m2")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p3_m2_d")
    asm.ldr_d_reg_lsl3(0, 16, 9)
    asm.fsub_d(0, 0, 8)  # dy
    asm.ldr_w_reg_lsl2(0, 15, 9)
    asm.ldr_d_reg_lsl3(1, 14, 0)
    asm.fsub_d(1, 1, 9)  # da
    asm.ldr_w_reg_lsl2(1, 26, 9)
    asm.ldr_d_reg_lsl3(2, 13, 1)
    asm.fsub_d(2, 2, 10)  # dp
    asm.ldr_d_reg_lsl3(3, 17, 9)  # ek
    asm.fmadd_d(12, 0, 0, 12)
    asm.fmadd_d(13, 1, 1, 13)
    asm.fmadd_d(14, 2, 2, 14)
    asm.fmadd_d(15, 1, 2, 15)
    asm.fmadd_d(16, 3, 3, 16)
    asm.add_imm(9, 9, 1)
    asm.b("_p3_m2")

    asm.label("_p3_m2_d")
    asm.sub_imm(0, 19, 1)
    asm.ucvtf_d_x(0, 0)  # d0 = dof = N - 1
    asm.fdiv_d(1, 12, 0)  # var_y
    asm.fdiv_d(2, 13, 0)  # var_alpha_pi
    asm.fdiv_d(3, 14, 0)  # var_psi_pi
    asm.fdiv_d(4, 15, 0)  # cov_ap_pi
    asm.fcmp_d_zero(2)
    asm.b_cond("le", "_p3_corr_nan")
    asm.fcmp_d_zero(3)
    asm.b_cond("le", "_p3_corr_nan")
    asm.fmul_d(5, 2, 3)
    asm.fsqrt_d(5, 5)
    asm.fdiv_d(5, 4, 5)  # corr_ap_pi
    asm.b("_p3_corr_ok")
    asm.label("_p3_corr_nan")
    asm.ldr_d_lit(5, "_c_qnan")
    asm.label("_p3_corr_ok")
    asm.fcmp_d_zero(12)
    asm.b_cond("le", "_p3_r2_nan")
    asm.ldr_d_lit(6, "_c_one")
    asm.fdiv_d(7, 16, 12)
    asm.fsub_d(6, 6, 7)  # r2_akm
    asm.b("_p3_r2_ok")
    asm.label("_p3_r2_nan")
    asm.ldr_d_lit(6, "_c_qnan")
    asm.label("_p3_r2_ok")

    st_sd(asm, 1, S_VAR_Y)
    st_sd(asm, 2, S_VAR_ALPHA_PI)
    st_sd(asm, 3, S_VAR_PSI_PI)
    st_sd(asm, 4, S_COV_AP_PI)
    st_sd(asm, 5, S_CORR_AP_PI)
    st_sd(asm, 6, S_R2_AKM)

    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_p3_fail")
    emit_exit(asm, 6)


def emit_phase4_kss_neon_subroutine(asm: Arm64Asm) -> None:
    """_phase4_kss_neon():
      4a. 2-pass Reverse-BFS ordering of L0 + permuted L0 lower triangle + first_nz + permuted nf
      4b. Envelope-tracked 128-bit NEON Cholesky L0 = C * C'
      4c. Zero-skip 128-bit NEON lower-triangular inverse U = C^-1
      4d. Transpose W = U' and 2x4 register-blocked 128-bit NEON symmetric Q = W * W'
      4e. Exact per-observation leverages P_ii and KSS bias-corrected variance decomposition
    """
    asm.add_f64_const("_k4_one", 1.0)
    asm.add_f64_const("_k4_half", 0.5)
    asm.add_f64_const("_k4_qtr", 0.25)
    asm.add_f64_const("_k4_two", 2.0)
    asm.add_f64_const("_k4_eps_piv", 1e-14)
    asm.add_f64_const("_k4_eps_1mp", 1e-12)

    asm.label("_phase4_kss_neon")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)

    ld_s(asm, 19, S_F0)
    ld_s(asm, 20, S_LD)
    ld_s(asm, 21, S_CSR_ROW)
    ld_s(asm, 22, S_CSR_COL)
    ld_s(asm, 23, S_CSR_VAL)

    # ---- 4a: 2-pass Reverse-BFS ordering ----
    asm.movz(0, 0)  # u0
    asm.movn(1, 0)  # min_deg = max u64
    asm.movz(9, 0)
    asm.label("_p4_mindeg")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_bfs")
    asm.ldr_w_reg_lsl2(2, 21, 9)
    asm.add_imm(3, 9, 1)
    asm.ldr_w_reg_lsl2(3, 21, 3)
    asm.sub(3, 3, 2)
    asm.cmp(3, 1)
    asm.b_cond("hs", "_p4_md_nxt")
    asm.mov(1, 3)
    asm.mov(0, 9)
    asm.label("_p4_md_nxt")
    asm.add_imm(9, 9, 1)
    asm.b("_p4_mindeg")

    asm.label("_p4_bfs")
    ld_s(asm, 1, S_Q1)
    asm.bl("_bfs_order")
    ld_s(asm, 2, S_Q1)
    asm.sub_imm(3, 19, 1)
    asm.ldr_w_reg_lsl2(0, 2, 3)  # q1[F0-1]
    ld_s(asm, 1, S_Q2)
    asm.bl("_bfs_order")

    # Build inv_perm[q2[F0-1-i]] = i; inv_perm[F0] = F0
    ld_s(asm, 24, S_Q2)
    ld_s(asm, 25, S_INV_PERM)
    asm.movz(9, 0)
    asm.label("_p4_ip")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_ip_done")
    asm.sub(10, 19, 9)
    asm.sub_imm(10, 10, 1)
    asm.ldr_w_reg_lsl2(11, 24, 10)  # orig = q2[F0-1-i]
    asm.str_w_reg_lsl2(9, 25, 11)  # inv_perm[orig] = i
    asm.add_imm(9, 9, 1)
    asm.b("_p4_ip")
    asm.label("_p4_ip_done")
    asm.str_w_reg_lsl2(19, 25, 19)  # inv_perm[F0] = F0

    # Zero L0 (F0 * ld * 8 bytes), init first_nz[i] = i, scatter permuted L0 lower triangle & nf
    ld_s(asm, 0, S_L0)
    asm.mul(1, 19, 20)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_bytes")

    ld_s(asm, 24, S_FNZ)
    asm.movz(9, 0)
    asm.label("_p4_fnz_init")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_perm_l0")
    asm.str_w_reg_lsl2(9, 24, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_p4_fnz_init")

    asm.label("_p4_perm_l0")
    ld_s(asm, 26, S_L0)
    ld_s(asm, 14, S_NF_ORIG)
    ld_s(asm, 15, S_NF)
    asm.movz(9, 0)  # orig_r
    asm.label("_p4_pl_r")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_chol")
    asm.ldr_w_reg_lsl2(10, 25, 9)  # pr = inv_perm[orig_r]
    asm.ldr_d_reg_lsl3(0, 14, 9)
    asm.str_d_reg_lsl3(0, 15, 10)  # nf[pr] = nf_orig[orig_r]
    asm.mul(11, 10, 20)
    asm.add(11, 26, 11, shift_lsl=3)  # &L0[pr * ld]
    asm.ldr_w_reg_lsl2(12, 21, 9)  # rs
    asm.add_imm(13, 9, 1)
    asm.ldr_w_reg_lsl2(13, 21, 13)  # re
    asm.label("_p4_pl_c")
    asm.cmp(12, 13)
    asm.b_cond("hs", "_p4_pl_rnxt")
    asm.ldr_w_reg_lsl2(0, 22, 12)  # orig_c
    asm.ldr_w_reg_lsl2(0, 25, 0)  # pc = inv_perm[orig_c]
    asm.cmp(0, 10)
    asm.b_cond("hi", "_p4_pl_cnxt")
    asm.ldr_d_reg_lsl3(0, 23, 12)  # val
    asm.str_d_reg_lsl3(0, 11, 0)  # L0[pr, pc] = val
    asm.ldr_w_reg_lsl2(1, 24, 10)  # first_nz[pr]
    asm.cmp(0, 1)
    asm.b_cond("hs", "_p4_pl_cnxt")
    asm.str_w_reg_lsl2(0, 24, 10)
    asm.label("_p4_pl_cnxt")
    asm.add_imm(12, 12, 1)
    asm.b("_p4_pl_c")
    asm.label("_p4_pl_rnxt")
    asm.add_imm(9, 9, 1)
    asm.b("_p4_pl_r")

    # ---- 4b: Envelope-Tracked 128-bit NEON Cholesky L0 = C * C' ----
    # x19 = F0, x20 = ld, x24 = first_nz, x26 = L0
    asm.label("_p4_chol")
    asm.lsl_imm(21, 20, 3)  # x21 = ld_bytes = ld * 8
    asm.movz(9, 0)  # i = 0
    asm.label("_chol_i")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_trtri")
    asm.mul(10, 9, 21)
    asm.add(10, 26, 10)  # x10 = ci = L0 + i * ld_bytes
    asm.ldr_w_reg_lsl2(11, 24, 9)  # x11 = fi_nz = first_nz[i]

    asm.mov(12, 11)  # j = fi_nz
    asm.label("_chol_j")
    asm.cmp(12, 9)
    asm.b_cond("hs", "_chol_diag")
    asm.mul(13, 12, 21)
    asm.add(13, 26, 13)  # x13 = cj = L0 + j * ld_bytes
    asm.ldr_w_reg_lsl2(14, 24, 12)  # first_nz[j]
    asm.cmp(14, 11)
    asm.csel(14, 14, 11, "hi")  # k0 = max(fi_nz, first_nz[j])

    # 4-wide NEON dot product: sum_{k=k0}^{j-1} ci[k] * cj[k]
    asm.eor_v16b(4, 4, 4)  # acc0 (2D)
    asm.eor_v16b(5, 5, 5)  # acc1 (2D)
    asm.add(0, 10, 14, shift_lsl=3)  # ptr_ci = &ci[k0]
    asm.add(1, 13, 14, shift_lsl=3)  # ptr_cj = &cj[k0]
    asm.sub(2, 12, 14)  # rem = j - k0 (signed, could be <=0? No, k0 <= j since first_nz[j] <= j and fi_nz <= j!)
    asm.label("_chol_k4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_chol_k2")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fmla_2d(4, 0, 2)
    asm.fmla_2d(5, 1, 3)
    asm.sub_imm(2, 2, 4)
    asm.b("_chol_k4")

    asm.label("_chol_k2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_chol_k1")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(2, 1, 16)
    asm.fmla_2d(4, 0, 2)
    asm.sub_imm(2, 2, 2)

    asm.label("_chol_k1")
    asm.fadd_2d(4, 4, 5)
    asm.faddp_d(4, 4)  # d4 = s
    asm.cbz(2, "_chol_j_st")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(4, 0, 2, 4)

    asm.label("_chol_j_st")
    asm.ldr_d_reg_lsl3(0, 10, 12)  # ci[j]
    asm.fsub_d(0, 0, 4)
    asm.ldr_d_reg_lsl3(1, 13, 12)  # cj[j]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 10, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_chol_j")

    # Diagonal: ci[i] = sqrt(ci[i] - sum_{k=fi_nz}^{i-1} ci[k]^2)
    asm.label("_chol_diag")
    asm.eor_v16b(4, 4, 4)
    asm.eor_v16b(5, 5, 5)
    asm.add(0, 10, 11, shift_lsl=3)
    asm.sub(2, 9, 11)  # rem = i - fi_nz
    asm.label("_chol_d4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_chol_d2")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.fmla_2d(4, 0, 0)
    asm.fmla_2d(5, 1, 1)
    asm.sub_imm(2, 2, 4)
    asm.b("_chol_d4")
    asm.label("_chol_d2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_chol_d1")
    asm.ldr_q_post(0, 0, 16)
    asm.fmla_2d(4, 0, 0)
    asm.sub_imm(2, 2, 2)
    asm.label("_chol_d1")
    asm.fadd_2d(4, 4, 5)
    asm.faddp_d(4, 4)
    asm.cbz(2, "_chol_dst")
    asm.ldr_d(0, 0, 0)
    asm.fmadd_d(4, 0, 0, 4)
    asm.label("_chol_dst")
    asm.ldr_d_reg_lsl3(0, 10, 9)
    asm.fsub_d(0, 0, 4)
    asm.ldr_d_lit(1, "_k4_eps_piv")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_k4_fail")  # require positive Cholesky pivot > 1e-14
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 10, 9)

    asm.add_imm(9, 9, 1)
    asm.b("_chol_i")

    # ---- 4c: Zero-Skip 128-bit NEON Lower-Triangular Inverse U = C^-1 ----
    # x19 = F0, x20 = ld, x21 = ld_bytes, x24 = first_nz, x26 = L0 (C)
    asm.label("_p4_trtri")
    ld_s(asm, 25, S_U)  # x25 = U (already zero from mmap)
    asm.ldr_d_lit(7, "_k4_one")
    asm.movz(9, 0)  # i = 0
    asm.label("_tri_i")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_trans")
    asm.mul(10, 9, 21)
    asm.add(11, 26, 10)  # ci = C + i*ld_bytes
    asm.add(12, 25, 10)  # ui = U + i*ld_bytes
    asm.ldr_d_reg_lsl3(6, 11, 9)  # ci[i]
    asm.fdiv_d(6, 7, 6)  # d6 = inv_d = 1.0 / ci[i]
    asm.str_d_reg_lsl3(6, 12, 9)  # ui[i] = inv_d

    asm.ldr_w_reg_lsl2(13, 24, 9)  # m = first_nz[i]
    asm.label("_tri_m")
    asm.cmp(13, 9)
    asm.b_cond("hs", "_tri_inxt")
    asm.ldr_d_reg_lsl3(5, 11, 13)  # cim = ci[m]
    asm.fcmp_d_zero(5)
    asm.b_cond("eq", "_tri_mnxt")  # exact zero-skip!
    asm.fneg_d(5, 5)
    asm.fmul_d(5, 5, 6)  # scale = -cim * inv_d
    asm.dup_2d_elem0(5, 5)  # v5.2d = {scale, scale}
    asm.mul(14, 13, 21)
    asm.add(0, 25, 14)  # ptr_um = U + m*ld_bytes
    asm.mov(1, 12)  # ptr_ui = ui
    asm.add_imm(2, 13, 1)  # count = m + 1
    asm.label("_tri_j4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_tri_j2")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q(2, 3, 1, 0)
    asm.fmla_2d(2, 0, 5)
    asm.fmla_2d(3, 1, 5)
    asm.stp_q_post(2, 3, 1, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_tri_j4")
    asm.label("_tri_j2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_tri_j1")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q(2, 1, 0)
    asm.fmla_2d(2, 0, 5)
    asm.str_q_post(2, 1, 16)
    asm.sub_imm(2, 2, 2)
    asm.label("_tri_j1")
    asm.cbz(2, "_tri_mnxt")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(2, 0, 5, 2)
    asm.str_d(2, 1, 0)

    asm.label("_tri_mnxt")
    asm.add_imm(13, 13, 1)
    asm.b("_tri_m")
    asm.label("_tri_inxt")
    asm.add_imm(9, 9, 1)
    asm.b("_tri_i")

    # ---- 4d: Transpose W = U' (into L0 buffer) & 2x4 Register-Tiled NEON Q = W * W' ----
    asm.label("_p4_trans")
    asm.mov(0, 26)  # L0 buffer -> W_mat
    asm.mul(1, 19, 21)
    asm.bl("_zero_bytes")

    asm.movz(9, 0)  # i = 0
    asm.label("_tr_i")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_symq")
    asm.mul(10, 9, 21)
    asm.add(10, 25, 10)  # ui = U + i*ld_bytes
    asm.movz(11, 0)  # j = 0
    asm.label("_tr_j")
    asm.cmp(11, 9)
    asm.b_cond("hi", "_tr_inxt")
    asm.ldr_d_reg_lsl3(0, 10, 11)  # ui[j]
    asm.mul(12, 11, 21)
    asm.add(12, 26, 12)  # W[j]
    asm.str_d_reg_lsl3(0, 12, 9)  # W[j, i] = ui[j]
    asm.add_imm(11, 11, 1)
    asm.b("_tr_j")
    asm.label("_tr_inxt")
    asm.add_imm(9, 9, 1)
    asm.b("_tr_i")

    # L2-cache-blocked (jb += 64) 2x4 Register-Tiled 128-bit NEON Q = W * W'
    # x19 = F0, x20 = ld (mult of 4), x21 = ld_bytes, x26 = W_mat, x25 = Q
    asm.label("_p4_symq")
    ld_s(asm, 25, S_Q)
    asm.movz(22, 0)  # x22 = jb = 0

    asm.label("_sq_jb")
    asm.cmp(22, 19)
    asm.b_cond("hs", "_p4_qm")
    asm.add_imm(23, 22, 64)  # x23 = j_end = min(jb + 64, F0)
    asm.cmp(23, 19)
    asm.csel(23, 23, 19, "lo")

    # Process rows i in pairs (i, i+1) up to j_end
    asm.movz(9, 0)  # i = 0
    asm.label("_sq_i2")
    asm.add_imm(10, 9, 1)
    asm.cmp(10, 23)
    asm.b_cond("hs", "_sq_i1_rem")

    asm.mul(11, 9, 21)
    asm.add(12, 26, 11)  # x12 = W[i]
    asm.add(13, 12, 21)  # x13 = W[i+1]
    asm.add(14, 25, 11)  # x14 = Q[i]
    asm.add(15, 14, 21)  # x15 = Q[i+1]

    # Diagonal Q[i, i] only when i >= jb (computed once!)
    asm.cmp(9, 22)
    asm.b_cond("lo", "_sq_skip_dii")
    asm.lsr_imm(0, 9, 1)
    asm.lsl_imm(0, 0, 4)  # k_off = (i & ~1) * 8
    asm.add(1, 12, 0)
    asm.add(2, 12, 21)
    asm.eor_v16b(8, 8, 8)
    asm.label("_sq_dii")
    asm.cmp(1, 2)
    asm.b_cond("hs", "_sq_dii_d")
    asm.ldr_q_post(0, 1, 16)
    asm.fmla_2d(8, 0, 0)
    asm.b("_sq_dii")
    asm.label("_sq_dii_d")
    asm.faddp_d(8, 8)
    asm.str_d_reg_lsl3(8, 14, 9)

    asm.label("_sq_skip_dii")
    # j_start = max(jb, i + 1)
    asm.add_imm(16, 9, 1)
    asm.cmp(16, 22)
    asm.csel(16, 16, 22, "hi")

    # Columns j in blocks of 4 up to j_end (with 2x k-unrolled ldp_q_post!)
    asm.label("_sq_j4")
    asm.add_imm(0, 16, 3)
    asm.cmp(0, 23)
    asm.b_cond("hs", "_sq_j1")

    asm.lsr_imm(0, 16, 1)
    asm.lsl_imm(0, 0, 4)  # k_off = (j & ~1) * 8 (16-byte aligned)
    asm.add(1, 12, 0)  # ptr_wi0
    asm.add(2, 13, 0)  # ptr_wi1
    asm.mul(3, 16, 21)
    asm.add(3, 26, 3)
    asm.add(3, 3, 0)  # ptr_wj0
    asm.add(4, 3, 21)  # ptr_wj1
    asm.add(5, 4, 21)  # ptr_wj2
    asm.add(6, 5, 21)  # ptr_wj3
    asm.sub(7, 21, 0)  # rem_bytes (multiple of 16)

    asm.eor_v16b(8, 8, 8)
    asm.eor_v16b(9, 9, 9)
    asm.eor_v16b(10, 10, 10)
    asm.eor_v16b(11, 11, 11)
    asm.eor_v16b(12, 12, 12)
    asm.eor_v16b(13, 13, 13)
    asm.eor_v16b(14, 14, 14)
    asm.eor_v16b(15, 15, 15)

    # 2x4 NEON microkernel unrolled k += 4 (32 bytes per row, 16 fmla.2d = 32 FP64 FMAs/iter!)
    asm.label("_sq_k2x4_u2")
    asm.cmp_imm(7, 32)
    asm.b_cond("lo", "_sq_k2x4")
    asm.ldp_q_post(0, 1, 1, 32)  # W[i, k..k+3]
    asm.ldp_q_post(2, 3, 2, 32)  # W[i+1, k..k+3]
    asm.ldp_q_post(4, 5, 3, 32)  # W[j+0, k..k+3]
    asm.ldp_q_post(6, 7, 4, 32)  # W[j+1, k..k+3]
    asm.ldp_q_post(16, 17, 5, 32)  # W[j+2, k..k+3]
    asm.ldp_q_post(18, 19, 6, 32)  # W[j+3, k..k+3]
    asm.fmla_2d(8, 0, 4)
    asm.fmla_2d(9, 0, 6)
    asm.fmla_2d(10, 0, 16)
    asm.fmla_2d(11, 0, 18)
    asm.fmla_2d(12, 2, 4)
    asm.fmla_2d(13, 2, 6)
    asm.fmla_2d(14, 2, 16)
    asm.fmla_2d(15, 2, 18)
    asm.fmla_2d(8, 1, 5)
    asm.fmla_2d(9, 1, 7)
    asm.fmla_2d(10, 1, 17)
    asm.fmla_2d(11, 1, 19)
    asm.fmla_2d(12, 3, 5)
    asm.fmla_2d(13, 3, 7)
    asm.fmla_2d(14, 3, 17)
    asm.fmla_2d(15, 3, 19)
    asm.sub_imm(7, 7, 32)
    asm.b("_sq_k2x4_u2")

    asm.label("_sq_k2x4")
    asm.cbz(7, "_sq_k2x4_d")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 3, 16)
    asm.ldr_q_post(3, 4, 16)
    asm.ldr_q_post(4, 5, 16)
    asm.ldr_q_post(5, 6, 16)
    asm.fmla_2d(8, 0, 2)
    asm.fmla_2d(9, 0, 3)
    asm.fmla_2d(10, 0, 4)
    asm.fmla_2d(11, 0, 5)
    asm.fmla_2d(12, 1, 2)
    asm.fmla_2d(13, 1, 3)
    asm.fmla_2d(14, 1, 4)
    asm.fmla_2d(15, 1, 5)

    asm.label("_sq_k2x4_d")
    asm.faddp_d(8, 8)
    asm.faddp_d(9, 9)
    asm.faddp_d(10, 10)
    asm.faddp_d(11, 11)
    asm.faddp_d(12, 12)
    asm.faddp_d(13, 13)
    asm.faddp_d(14, 14)
    asm.faddp_d(15, 15)

    asm.add(0, 14, 16, shift_lsl=3)
    asm.stp_d(8, 9, 0, 0)
    asm.stp_d(10, 11, 0, 16)
    asm.add(0, 15, 16, shift_lsl=3)
    asm.stp_d(12, 13, 0, 0)
    asm.stp_d(14, 15, 0, 16)

    asm.mul(1, 16, 21)
    asm.add(1, 25, 1)
    asm.add(1, 1, 9, shift_lsl=3)
    asm.stp_d(8, 12, 1, 0)
    asm.add(1, 1, 21)
    asm.stp_d(9, 13, 1, 0)
    asm.add(1, 1, 21)
    asm.stp_d(10, 14, 1, 0)
    asm.add(1, 1, 21)
    asm.stp_d(11, 15, 1, 0)

    asm.add_imm(16, 16, 4)
    asm.b("_sq_j4")

    # Tail columns j < j_end
    asm.label("_sq_j1")
    asm.cmp(16, 23)
    asm.b_cond("hs", "_sq_i2_nxt")
    asm.lsr_imm(0, 16, 1)
    asm.lsl_imm(0, 0, 4)
    asm.add(1, 12, 0)
    asm.add(2, 13, 0)
    asm.mul(3, 16, 21)
    asm.add(3, 26, 3)
    asm.add(3, 3, 0)
    asm.sub(7, 21, 0)
    asm.eor_v16b(8, 8, 8)
    asm.eor_v16b(12, 12, 12)
    asm.label("_sq_k2x1")
    asm.cbz(7, "_sq_k2x1_d")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 3, 16)
    asm.fmla_2d(8, 0, 2)
    asm.fmla_2d(12, 1, 2)
    asm.sub_imm(7, 7, 16)
    asm.b("_sq_k2x1")
    asm.label("_sq_k2x1_d")
    asm.faddp_d(8, 8)
    asm.faddp_d(12, 12)
    asm.str_d_reg_lsl3(8, 14, 16)
    asm.str_d_reg_lsl3(12, 15, 16)
    asm.mul(1, 16, 21)
    asm.add(1, 25, 1)
    asm.add(1, 1, 9, shift_lsl=3)
    asm.stp_d(8, 12, 1, 0)
    asm.add_imm(16, 16, 1)
    asm.b("_sq_j1")

    asm.label("_sq_i2_nxt")
    asm.add_imm(9, 9, 2)
    asm.b("_sq_i2")

    # Last odd row i == j_end - 1 (only possible when j_end is odd, i.e., j_end == F0 and F0 is odd!)
    asm.label("_sq_i1_rem")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_sq_jb_nxt")
    asm.mul(11, 9, 21)
    asm.add(12, 26, 11)
    asm.add(14, 25, 11)
    asm.ldr_d_reg_lsl3(0, 12, 9)
    asm.fmul_d(0, 0, 0)
    asm.str_d_reg_lsl3(0, 14, 9)

    asm.label("_sq_jb_nxt")
    asm.add_imm(22, 22, 64)
    asm.b("_sq_jb")

    # ---- 4e: Exact qm[i] = (1/N) * dot(Q[i], nf), P_ii, and KSS bias sums ----
    asm.label("_p4_qm")
    ld_s(asm, 22, S_NF)
    ld_s(asm, 23, S_QM)
    ld_s(asm, 24, S_N)
    asm.ucvtf_d_x(15, 24)  # d15 = (double)N
    asm.ldr_d_lit(14, "_k4_one")
    asm.fdiv_d(14, 14, 15)  # d14 = invN

    # qm[i] via 4-wide NEON dot product (ld is mult of 4, nf padded with 0)
    asm.movz(9, 0)
    asm.label("_qm_i")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p4_workers")
    asm.mul(0, 9, 21)
    asm.add(0, 25, 0)  # Q[i]
    asm.mov(1, 22)  # nf
    asm.mov(2, 21)  # rem_bytes = ld_bytes
    asm.eor_v16b(4, 4, 4)
    asm.eor_v16b(5, 5, 5)
    asm.label("_qm_j")
    asm.cbz(2, "_qm_jd")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fmla_2d(4, 0, 2)
    asm.fmla_2d(5, 1, 3)
    asm.sub_imm(2, 2, 32)
    asm.b("_qm_j")
    asm.label("_qm_jd")
    asm.fadd_2d(4, 4, 5)
    asm.faddp_d(4, 4)
    asm.fmul_d(4, 4, 14)  # * invN
    asm.str_d_reg_lsl3(4, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_qm_i")

    # Worker loop for exact P_ii, B_fe, B_cov, B_pe
    asm.label("_p4_workers")
    # Callee-saved scalar accumulators in FP registers d16-d23 (preserved across our own loop, no bl!)
    # d14 = invN
    asm.eor_v16b(16, 16, 16)  # d16 = bias_fe
    asm.eor_v16b(17, 17, 17)  # d17 = bias_cov
    asm.eor_v16b(18, 18, 18)  # d18 = bias_pe
    asm.ldr_d_lit(19, "_k4_one")  # d19 = pii_min = 1.0
    asm.eor_v16b(20, 20, 20)  # d20 = pii_max = 0.0
    asm.eor_v16b(21, 21, 21)  # d21 = pii_sum = 0.0

    # Registers during worker loop:
    # x19 = F0, x20 = W, x21 = ld_bytes, x22 = nf, x23 = qm, x24 = inv_perm, x25 = Q, x26 = p_f
    ld_s(asm, 20, S_W)
    ld_s(asm, 24, S_INV_PERM)
    ld_s(asm, 26, S_PF)
    ld_s(asm, 14, S_WOFF)
    ld_s(asm, 15, S_WOBS)
    ld_s(asm, 16, S_PY)
    ld_s(asm, 17, S_RESID)
    ld_s(asm, 13, S_PII)

    asm.movz(9, 0)  # w = 0
    asm.label("_kw_loop")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_kw_done")
    asm.ldr_w_reg_lsl2(0, 14, 9)  # s
    asm.add_imm(1, 9, 1)
    asm.ldr_w_reg_lsl2(1, 14, 1)  # e
    asm.sub(2, 1, 0)  # tw = e - s

    # Check if stayer (all f equal to f0)
    asm.ldr_w_reg_lsl2(3, 15, 0)  # k0
    asm.ldr_w_reg_lsl2(4, 26, 3)  # f0
    asm.add_imm(5, 0, 1)
    asm.movz(6, 0)  # is_mover
    asm.label("_kw_chk")
    asm.cmp(5, 1)
    asm.b_cond("hs", "_kw_chkd")
    asm.ldr_w_reg_lsl2(7, 15, 5)
    asm.ldr_w_reg_lsl2(8, 26, 7)
    asm.cmp(8, 4)
    asm.b_cond("eq", "_kw_chkn")
    asm.movz(6, 1)
    asm.b("_kw_chkd")
    asm.label("_kw_chkn")
    asm.add_imm(5, 5, 1)
    asm.b("_kw_chk")

    asm.label("_kw_chkd")
    asm.cbnz(6, "_kw_mover")

    # ---- Stayer fast path ----
    asm.ucvtf_d_x(0, 2)
    asm.ldr_d_lit(1, "_k4_one")
    asm.fdiv_d(0, 1, 0)  # d0 = p_val = inv_tw
    asm.fsub_d(2, 0, 14)  # d2 = b_pe_val = inv_tw - invN
    asm.fsub_d(3, 1, 0)
    asm.ldr_d_lit(4, "_k4_eps_1mp")
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_k4_fail")  # require 1 - P_ii > 1e-12
    asm.fdiv_d(3, 1, 3)  # d3 = 1 / (1 - p_val)

    asm.fcmp_d(0, 19)
    asm.fcsel_d(19, 0, 19, "lt")
    asm.fcmp_d(0, 20)
    asm.fcsel_d(20, 0, 20, "gt")

    asm.mov(5, 0)
    asm.label("_kw_stay_l")
    asm.cmp(5, 1)
    asm.b_cond("hs", "_kw_next")
    asm.ldr_w_reg_lsl2(7, 15, 5)  # k
    asm.str_d_reg_lsl3(0, 13, 7)  # Pii[k] = p_val
    asm.fadd_d(21, 21, 0)  # pii_sum += p_val
    asm.ldr_d_reg_lsl3(4, 16, 7)  # y[k]
    asm.ldr_d_reg_lsl3(5, 17, 7)  # resid[k]
    asm.fmul_d(4, 4, 5)
    asm.fmul_d(4, 4, 3)  # sig2
    asm.fmadd_d(18, 2, 4, 18)  # bias_pe += b_pe_val * sig2
    asm.add_imm(5, 5, 1)
    asm.b("_kw_stay_l")

    # ---- Mover path ----
    asm.label("_kw_mover")
    asm.cmp_imm(2, 2)
    asm.b_cond("ne", "_kw_tw_gt2")

    # ---- Mover Tw == 2 (128-bit NEON exact contraction!) ----
    # x3 = k0, x0 = s
    asm.add_imm(5, 0, 1)
    asm.ldr_w_reg_lsl2(5, 15, 5)  # x5 = k1
    asm.ldr_w_reg_lsl2(6, 26, 3)
    asm.ldr_w_reg_lsl2(6, 24, 6)  # x6 = j1 = inv_perm[f[k0]]
    asm.ldr_w_reg_lsl2(7, 26, 5)
    asm.ldr_w_reg_lsl2(7, 24, 7)  # x7 = j2 = inv_perm[f[k1]]

    asm.mul(8, 6, 21)
    asm.add(8, 25, 8)  # x8 = q1 = Q[j1]
    asm.mul(10, 7, 21)
    asm.add(10, 25, 10)  # x10 = q2 = Q[j2]

    # q11 (d0), q22 (d1), q12 (d2) — note row F0 of Q is zero, and Q[j, F0] might be out of F0 so guard j < F0!
    asm.eor_v16b(0, 0, 0)
    asm.cmp(6, 19)
    asm.b_cond("hs", "_kw_q11_d")
    asm.ldr_d_reg_lsl3(0, 8, 6)
    asm.label("_kw_q11_d")
    asm.eor_v16b(1, 1, 1)
    asm.cmp(7, 19)
    asm.b_cond("hs", "_kw_q22_d")
    asm.ldr_d_reg_lsl3(1, 10, 7)
    asm.label("_kw_q22_d")
    asm.eor_v16b(2, 2, 2)
    asm.cmp(6, 19)
    asm.b_cond("hs", "_kw_q12_d")
    asm.cmp(7, 19)
    asm.b_cond("hs", "_kw_q12_d")
    asm.ldr_d_reg_lsl3(2, 8, 7)
    asm.label("_kw_q12_d")

    # reff = q11 + q22 - 2*q12; dp = 0.25 * reff; p_val = 0.5 + dp
    asm.fadd_d(3, 0, 1)
    asm.ldr_d_lit(4, "_k4_two")
    asm.fmsub_d(3, 4, 2, 3)  # d3 = reff
    asm.ldr_d_lit(4, "_k4_qtr")
    asm.fmul_d(5, 3, 4)  # d5 = dp = 0.25 * reff
    asm.ldr_d_lit(6, "_k4_half")
    asm.fadd_d(6, 6, 5)  # d6 = p_val = 0.5 + dp

    # lin0 = 0.25*(q11 - q22) - 0.5*(qm[j1] - qm[j2]) -> d7
    asm.fsub_d(7, 0, 1)
    asm.fmul_d(7, 7, 4)
    asm.ldr_d_reg_lsl3(8, 23, 6)  # qm[j1]
    asm.ldr_d_reg_lsl3(9, 23, 7)  # qm[j2]
    asm.fsub_d(8, 8, 9)
    asm.ldr_d_lit(9, "_k4_half")
    asm.fmsub_d(7, 9, 8, 7)  # d7 = lin0

    # 128-bit NEON 4-wide contraction over j = 0 .. ld-1:
    # s1 = sum nf[j]*(q1[j]-q2[j]), s2 = sum nf[j]*(q1[j]-q2[j])^2
    asm.mov(0, 8)  # ptr_q1
    asm.mov(1, 10)  # ptr_q2
    asm.mov(2, 22)  # ptr_nf
    asm.mov(11, 21)  # rem_bytes = ld_bytes (mult of 32!)
    asm.eor_v16b(8, 8, 8)  # s1_a
    asm.eor_v16b(9, 9, 9)  # s2_a
    asm.eor_v16b(10, 10, 10)  # s1_b
    asm.eor_v16b(11, 11, 11)  # s2_b

    asm.label("_kw_neon")
    asm.cbz(11, "_kw_neon_d")
    asm.ldp_q_post(0, 1, 0, 32)  # q1[0..3]
    asm.ldp_q_post(2, 3, 1, 32)  # q2[0..3]
    asm.ldp_q_post(12, 13, 2, 32)  # nf[0..3]
    asm.fsub_2d(0, 0, 2)  # diff_a
    asm.fsub_2d(1, 1, 3)  # diff_b
    asm.fmul_2d(2, 12, 0)  # nd_a
    asm.fmul_2d(3, 13, 1)  # nd_b
    asm.fadd_2d(8, 8, 2)  # s1_a += nd_a
    asm.fadd_2d(10, 10, 3)  # s1_b += nd_b
    asm.fmla_2d(9, 2, 0)  # s2_a += nd_a * diff_a
    asm.fmla_2d(11, 3, 1)  # s2_b += nd_b * diff_b
    asm.sub_imm(11, 11, 32)
    asm.b("_kw_neon")

    asm.label("_kw_neon_d")
    asm.fadd_2d(8, 8, 10)
    asm.faddp_d(8, 8)  # d8 = s1
    asm.fadd_2d(9, 9, 11)
    asm.faddp_d(9, 9)  # d9 = s2

    # b_fe = 0.25 * (s2 - s1*s1*invN) -> d8
    asm.fmul_d(0, 8, 8)
    asm.fmsub_d(9, 0, 14, 9)
    asm.ldr_d_lit(4, "_k4_qtr")
    asm.fmul_d(8, 9, 4)  # d8 = b_fe

    # Update pii_min, pii_max, pii_sum, store Pii[k0], Pii[k1]
    asm.fcmp_d(6, 19)
    asm.fcsel_d(19, 6, 19, "lt")
    asm.fcmp_d(6, 20)
    asm.fcsel_d(20, 6, 20, "gt")
    asm.str_d_reg_lsl3(6, 13, 3)
    asm.str_d_reg_lsl3(6, 13, 5)
    asm.fadd_d(21, 21, 6)
    asm.fadd_d(21, 21, 6)

    # sig0, sig1 (require 1 - P_ii > 1e-12)
    asm.ldr_d_lit(0, "_k4_one")
    asm.fsub_d(1, 0, 6)
    asm.ldr_d_lit(2, "_k4_eps_1mp")
    asm.fcmp_d(1, 2)
    asm.b_cond("le", "_k4_fail")
    asm.fdiv_d(1, 0, 1)  # d1 = 1 / (1 - p_val)
    asm.ldr_d_reg_lsl3(2, 16, 3)
    asm.ldr_d_reg_lsl3(3, 17, 3)
    asm.fmul_d(2, 2, 3)
    asm.fmul_d(2, 2, 1)  # d2 = sig0
    asm.ldr_d_reg_lsl3(3, 16, 5)
    asm.ldr_d_reg_lsl3(4, 17, 5)
    asm.fmul_d(3, 3, 4)
    asm.fmul_d(3, 3, 1)  # d3 = sig1

    # bias_fe += b_fe * (sig0 + sig1)
    asm.fadd_d(4, 2, 3)  # d4 = sig0 + sig1
    asm.fmadd_d(16, 8, 4, 16)

    # bias_cov += (lin0 - b_fe + dp)*sig0 + (-lin0 - b_fe + dp)*sig1
    #           = (-b_fe + dp)*(sig0 + sig1) + lin0*(sig0 - sig1)
    asm.fsub_d(9, 2, 3)  # d9 = sig0 - sig1
    asm.fsub_d(10, 5, 8)  # d10 = dp - b_fe
    asm.fmadd_d(17, 10, 4, 17)
    asm.fmadd_d(17, 7, 9, 17)

    # bias_pe += (0.5 - invN + b_fe - dp)*(sig0 + sig1) - 2*lin0*(sig0 - sig1)
    asm.ldr_d_lit(11, "_k4_half")
    asm.fsub_d(11, 11, 14)  # 0.5 - invN
    asm.fsub_d(11, 11, 10)  # (0.5 - invN) + b_fe - dp
    asm.fmadd_d(18, 11, 4, 18)
    asm.fadd_d(12, 7, 7)  # 2*lin0
    asm.fmsub_d(18, 12, 9, 18)
    asm.b("_kw_next")

    # ---- General unbalanced mover Tw > 2 ----
    asm.label("_kw_tw_gt2")
    # Save s(x0), e(x1), tw(x2) in stack
    asm.stp_pre(0, 1, SP, -16)
    asm.stp_pre(2, 9, SP, -16)
    ld_s(asm, 3, S_QBAR)
    ld_s(asm, 4, S_PTILDE)

    # Zero qbar[0..ld-1]
    asm.eor_v16b(0, 0, 0)
    asm.mov(5, 3)
    asm.add(6, 3, 21)
    asm.label("_gt2_zq")
    asm.cmp(5, 6)
    asm.b_cond("hs", "_gt2_sumq")
    asm.stp_q_post(0, 0, 5, 32)
    asm.b("_gt2_zq")

    # Sum Q[inv_perm[f[k]], :] into qbar
    asm.label("_gt2_sumq")
    asm.mov(5, 0)  # idx = s
    asm.label("_gt2_sq_l")
    asm.cmp(5, 1)
    asm.b_cond("hs", "_gt2_scaleq")
    asm.ldr_w_reg_lsl2(6, 15, 5)  # k
    asm.ldr_w_reg_lsl2(6, 26, 6)  # f[k]
    asm.ldr_w_reg_lsl2(6, 24, 6)  # pf
    asm.mul(6, 6, 21)
    asm.add(6, 25, 6)  # Q[pf]
    asm.mov(7, 3)  # qbar
    asm.mov(8, 21)
    asm.label("_gt2_sq_in")
    asm.cbz(8, "_gt2_sq_nxt")
    asm.ldr_q_post(0, 6, 16)
    asm.ldr_q(1, 7, 0)
    asm.fadd_2d(1, 1, 0)
    asm.str_q_post(1, 7, 16)
    asm.sub_imm(8, 8, 16)
    asm.b("_gt2_sq_in")
    asm.label("_gt2_sq_nxt")
    asm.add_imm(5, 5, 1)
    asm.b("_gt2_sq_l")

    asm.label("_gt2_scaleq")
    asm.ucvtf_d_x(22, 2)
    asm.ldr_d_lit(0, "_k4_one")
    asm.fdiv_d(22, 0, 22)  # d22 = inv_tw
    asm.dup_2d_elem0(2, 22)
    asm.mov(7, 3)
    asm.mov(8, 21)
    asm.label("_gt2_sc_l")
    asm.cbz(8, "_gt2_obs")
    asm.ldr_q(0, 7, 0)
    asm.fmul_2d(0, 0, 2)
    asm.str_q_post(0, 7, 16)
    asm.sub_imm(8, 8, 16)
    asm.b("_gt2_sc_l")

    # Per-observation loop idx = s..e-1
    asm.label("_gt2_obs")
    asm.mov(5, 0)  # idx = s
    asm.label("_gt2_ol")
    asm.cmp(5, 1)
    asm.b_cond("hs", "_gt2_done")
    asm.ldr_w_reg_lsl2(6, 15, 5)  # k
    asm.ldr_w_reg_lsl2(7, 26, 6)
    asm.ldr_w_reg_lsl2(7, 24, 7)  # fk = inv_perm[f[k]]
    asm.mul(8, 7, 21)
    asm.add(8, 25, 8)  # qf = Q[fk]

    # ptilde = qf - qbar; s1 = dot(nf, ptilde); s2 = dot(nf, ptilde^2)
    asm.mov(9, 3)  # qbar
    asm.mov(10, 4)  # ptilde
    asm.mov(11, 22)  # nf
    asm.mov(12, 21)  # rem_bytes
    asm.eor_v16b(8, 8, 8)  # s1
    asm.eor_v16b(9, 9, 9)  # s2
    asm.label("_gt2_pt_l")
    asm.cbz(12, "_gt2_pt_d")
    asm.ldr_q_post(0, 8, 16)
    asm.ldr_q_post(1, 9, 16)
    asm.ldr_q_post(2, 11, 16)
    asm.fsub_2d(0, 0, 1)  # pt
    asm.str_q_post(0, 10, 16)
    asm.fmul_2d(3, 2, 0)  # nd
    asm.fadd_2d(8, 8, 3)
    asm.fmla_2d(9, 3, 0)
    asm.sub_imm(12, 12, 16)
    asm.b("_gt2_pt_l")

    asm.label("_gt2_pt_d")
    asm.faddp_d(8, 8)  # d8 = s1
    asm.faddp_d(9, 9)  # d9 = s2

    # fbar_dot = inv_tw * sum_{m=s..e-1} (fm < F0 ? ptilde[fm] : 0)
    asm.eor_v16b(10, 10, 10)  # fbar_dot
    asm.mov(9, 0)  # m = s
    asm.label("_gt2_fb")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_gt2_fb_d")
    asm.ldr_w_reg_lsl2(10, 15, 9)
    asm.ldr_w_reg_lsl2(10, 26, 10)
    asm.ldr_w_reg_lsl2(10, 24, 10)  # fm
    asm.cmp(10, 19)
    asm.b_cond("hs", "_gt2_fb_n")
    asm.ldr_d_reg_lsl3(0, 4, 10)
    asm.fadd_d(10, 10, 0)
    asm.label("_gt2_fb_n")
    asm.add_imm(9, 9, 1)
    asm.b("_gt2_fb")
    asm.label("_gt2_fb_d")
    asm.fmul_d(10, 10, 22)  # d10 = fbar_dot

    asm.eor_v16b(0, 0, 0)  # pt_fk
    asm.cmp(7, 19)
    asm.b_cond("hs", "_gt2_ptfk_d")
    asm.ldr_d_reg_lsl3(0, 4, 7)
    asm.label("_gt2_ptfk_d")

    asm.fsub_d(11, 0, 10)  # d11 = dp = pt_fk - fbar_dot
    asm.fadd_d(12, 22, 11)  # d12 = p_val = inv_tw + dp

    # b_fe = s2 - s1*s1*invN -> d9
    asm.fmul_d(1, 8, 8)
    asm.fmsub_d(9, 1, 14, 9)
    # lin = fbar_dot - s1*invN -> d10
    asm.fmsub_d(10, 8, 14, 10)
    # b_cov = lin - b_fe + dp -> d1
    asm.fsub_d(1, 10, 9)
    asm.fadd_d(1, 1, 11)
    # b_pe = (inv_tw - invN) - 2*lin + b_fe - dp -> d2
    asm.fsub_d(2, 22, 14)
    asm.fsub_d(2, 2, 10)
    asm.fsub_d(2, 2, 10)
    asm.fadd_d(2, 2, 9)
    asm.fsub_d(2, 2, 11)

    asm.fcmp_d(12, 19)
    asm.fcsel_d(19, 12, 19, "lt")
    asm.fcmp_d(12, 20)
    asm.fcsel_d(20, 12, 20, "gt")
    asm.str_d_reg_lsl3(12, 13, 6)
    asm.fadd_d(21, 21, 12)

    asm.ldr_d_lit(3, "_k4_one")
    asm.fsub_d(3, 3, 12)
    asm.ldr_d_lit(4, "_k4_eps_1mp")
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_k4_fail")  # require 1 - P_ii > 1e-12
    asm.ldr_d_reg_lsl3(4, 16, 6)
    asm.ldr_d_reg_lsl3(5, 17, 6)
    asm.fmul_d(4, 4, 5)
    asm.fdiv_d(4, 4, 3)  # sig2
    asm.fmadd_d(16, 9, 4, 16)
    asm.fmadd_d(17, 1, 4, 17)
    asm.fmadd_d(18, 2, 4, 18)

    asm.add_imm(5, 5, 1)
    asm.b("_gt2_ol")

    asm.label("_gt2_done")
    asm.ldp_post(2, 9, SP, 16)
    asm.ldp_post(0, 1, SP, 16)

    asm.label("_kw_next")
    asm.add_imm(9, 9, 1)
    asm.b("_kw_loop")

    # ---- Finalize KSS bias-corrected variance components ----
    asm.label("_kw_done")
    ld_s(asm, 0, S_N)
    asm.sub_imm(0, 0, 1)
    asm.ucvtf_d_x(0, 0)  # d0 = dof = N - 1

    ld_sd(asm, 1, S_VAR_PSI_PI)
    asm.fdiv_d(2, 16, 0)
    asm.fsub_d(1, 1, 2)  # var_psi_kss
    st_sd(asm, 1, S_VAR_PSI_KSS)

    ld_sd(asm, 3, S_COV_AP_PI)
    asm.fdiv_d(4, 17, 0)
    asm.fsub_d(3, 3, 4)  # cov_ap_kss
    st_sd(asm, 3, S_COV_AP_KSS)

    ld_sd(asm, 5, S_VAR_ALPHA_PI)
    asm.fdiv_d(6, 18, 0)
    asm.fsub_d(5, 5, 6)  # var_alpha_kss
    st_sd(asm, 5, S_VAR_ALPHA_KSS)

    # Guard corr_ap_kss when either KSS variance estimate is <= 0 (economically valid!)
    asm.fcmp_d_zero(5)
    asm.b_cond("le", "_k4_corr_nan")
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_k4_corr_nan")
    asm.fmul_d(7, 5, 1)
    asm.fsqrt_d(7, 7)
    asm.fdiv_d(7, 3, 7)  # corr_ap_kss
    asm.b("_k4_corr_ok")
    asm.label("_k4_corr_nan")
    asm.ldr_d_lit(7, "_c_qnan")
    asm.label("_k4_corr_ok")
    st_sd(asm, 7, S_CORR_AP_KSS)

    st_sd(asm, 19, S_PII_MIN)
    st_sd(asm, 20, S_PII_MAX)
    st_sd(asm, 21, S_PII_SUM)

    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_k4_fail")
    emit_exit(asm, 6)


def build_kss_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    asm.add_f64_const("_c_1000", 1000.0)

    # ---------------- Entry Point (_main, LC_MAIN) ----------------
    # macOS LC_MAIN passes argc in x0, argv in x1.
    # Zero `mov x*, sp` in entry prologue!
    asm.label("_main")
    asm.mov(19, 0)  # argc
    asm.mov(20, 1)  # argv
    asm.cmp_imm(19, 2)
    asm.b_cond("hs", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    # Allocate 4 KiB state block in x28 via SYS_mmap(MAP_ANON)
    asm.movz(1, 4096)
    emit_mmap_anon(asm, 1, 28)
    st_s(asm, 19, S_ARGC)
    st_s(asm, 20, S_ARGV)

    # Open & mmap input KSS1 binary (argv[1])
    asm.ldr(0, 20, 8)
    asm.movz(1, 32)
    asm.bl("_open_mmap_ro")
    st_s(asm, 0, S_RAW)
    st_s(asm, 1, S_FILE_SIZE)
    asm.mov(21, 0)  # raw_ptr

    # Verify magic == KSS_MAGIC
    asm.ldr(2, 21, 0)
    asm.mov_imm64(3, KSS_MAGIC)
    asm.cmp(2, 3)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 2)

    asm.label("_magic_ok")
    asm.ldr(22, 21, 8)  # N_raw
    asm.ldr(23, 21, 16)  # W_raw
    asm.ldr(24, 21, 24)  # F_raw

    # Overflow-safe bounds checks on N_raw, W_raw, F_raw and mapped file length
    asm.cbz(22, "_bad_input")
    asm.cbz(23, "_bad_input")
    asm.cbz(24, "_bad_input")
    asm.mov_imm64(2, 0x0FFFFFFF)
    asm.cmp(22, 2)
    asm.b_cond("hi", "_bad_input")
    asm.cmp(23, 2)
    asm.b_cond("hi", "_bad_input")
    asm.cmp(24, 2)
    asm.b_cond("hi", "_bad_input")

    # req_bytes = 32 + 2 * (((N_raw * 4) + 15) & ~15) + N_raw * 8
    asm.lsl_imm(0, 22, 2)
    asm.add_imm(0, 0, 15)
    asm.lsr_imm(0, 0, 4)
    asm.lsl_imm(0, 0, 4)  # w_bytes_aligned
    asm.lsl_imm(1, 0, 1)  # 2 * w_bytes_aligned
    asm.add_imm(1, 1, 32)
    asm.add(1, 1, 22, shift_lsl=3)  # + N_raw * 8
    ld_s(asm, 2, S_FILE_SIZE)
    asm.cmp(2, 1)
    asm.b_cond("lo", "_bad_input")

    st_s(asm, 22, S_N_RAW)
    st_s(asm, 23, S_W_RAW)
    st_s(asm, 24, S_F_RAW)
    st_s(asm, 22, S_N)
    st_s(asm, 23, S_W)
    st_s(asm, 24, S_F)

    # Start monotonic compute-only hardware timer (CNTVCT_EL0 / CNTFRQ_EL0)
    asm.mrs_cntvct_el0(0)
    st_s(asm, 0, S_TSTART)
    asm.mrs_cntfrq_el0(0)
    st_s(asm, 0, S_FREQ)

    # Allocate Arena 1 (panel + graph + UF + Tarjan workspace) via SYS_mmap(MAP_ANON)
    # Upper-bound size: 48 * N_raw + 64 * (W_raw + F_raw) + 65536
    asm.add(1, 23, 24)  # NV_raw = W_raw + F_raw
    asm.lsl_imm(1, 1, 6)  # 64 * NV_raw
    asm.movz(2, 48)
    asm.madd(1, 22, 2, 1)  # + 48 * N_raw
    asm.mov_imm64(2, 65536)
    asm.add(1, 1, 2)
    emit_mmap_anon(asm, 1, 25)  # x25 = arena1 cursor

    # Bump-allocate Arena 1 arrays
    asm.lsl_imm(0, 22, 2)
    emit_bump_alloc(asm, 25, 0, S_PW)
    asm.lsl_imm(0, 22, 2)
    emit_bump_alloc(asm, 25, 0, S_PF)
    asm.lsl_imm(0, 22, 3)
    emit_bump_alloc(asm, 25, 0, S_PY)

    asm.add(26, 23, 24)  # NV_raw
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_UF_PAR)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_UF_SZ)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_COMP_CNT)
    asm.lsl_imm(0, 23, 2)
    emit_bump_alloc(asm, 25, 0, S_WMAP)
    asm.lsl_imm(0, 24, 2)
    emit_bump_alloc(asm, 25, 0, S_FMAP)

    # Copy w_in, f_in, y_in from mmap'd file into working p_w, p_f, p_y
    asm.lsl_imm(0, 22, 2)
    asm.add_imm(0, 0, 15)
    asm.lsr_imm(0, 0, 4)
    asm.lsl_imm(0, 0, 4)  # w_bytes_aligned
    asm.add_imm(1, 21, 32)  # w_in
    asm.add(2, 1, 0)  # f_in
    asm.add(3, 2, 0)  # y_in
    ld_s(asm, 4, S_PW)
    ld_s(asm, 5, S_PF)
    ld_s(asm, 6, S_PY)
    asm.movz(9, 0)
    asm.label("_copy_in")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_run_p1")
    asm.ldr_w_reg_lsl2(7, 1, 9)
    asm.cmp(7, 23)  # require 0 <= worker_id[i] < W_raw
    asm.b_cond("hs", "_bad_input")
    asm.str_w_reg_lsl2(7, 4, 9)
    asm.ldr_w_reg_lsl2(7, 2, 9)
    asm.cmp(7, 24)  # require 0 <= firm_id[i] < F_raw
    asm.b_cond("hs", "_bad_input")
    asm.str_w_reg_lsl2(7, 5, 9)
    asm.ldr_d_reg_lsl3(0, 3, 9)
    asm.fmov_x_d(8, 0)
    asm.ubfx(8, 8, 52, 11)
    asm.cmp_imm(8, 0x7FF)  # require finite y[i]
    asm.b_cond("eq", "_bad_input")
    asm.str_d_reg_lsl3(0, 6, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_copy_in")

    # ---- Phase 1: Largest Bipartite Connected Component ----
    asm.label("_run_p1")
    asm.bl("_extract_cc")
    ld_s(asm, 22, S_N)  # N_cc
    ld_s(asm, 23, S_W)  # W_cc
    ld_s(asm, 24, S_F)  # F_cc
    asm.cmp_imm(22, 2)
    asm.b_cond("lo", "_degen_exit")
    asm.cbz(23, "_degen_exit")
    asm.cmp_imm(24, 2)
    asm.b_cond("lo", "_degen_exit")
    st_s(asm, 22, S_N_CC)
    st_s(asm, 23, S_W_CC)
    st_s(asm, 24, S_F_CC)

    # Allocate Tarjan/LOO workspace in Arena 1
    asm.add_imm(0, 23, 1)
    asm.lsl_imm(0, 0, 2)
    emit_bump_alloc(asm, 25, 0, S_WOFF)
    asm.lsl_imm(0, 23, 2)
    emit_bump_alloc(asm, 25, 0, S_WCUR)
    asm.lsl_imm(0, 22, 2)
    emit_bump_alloc(asm, 25, 0, S_WOBS)
    asm.mov(0, 23)
    emit_bump_alloc(asm, 25, 0, S_BADW)
    asm.lsl_imm(0, 23, 2)
    emit_bump_alloc(asm, 25, 0, S_WOFM)

    asm.add(26, 23, 24)  # W_cc + F_cc
    asm.add_imm(0, 26, 1)
    asm.lsl_imm(0, 0, 2)
    emit_bump_alloc(asm, 25, 0, S_ADJ_OFF)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_ADJ_CUR)
    asm.lsl_imm(0, 22, 3)  # 2 * N_cc * 4
    emit_bump_alloc(asm, 25, 0, S_ADJ_TO)
    asm.lsl_imm(0, 22, 2)
    emit_bump_alloc(asm, 25, 0, S_EDGE_U)
    asm.lsl_imm(0, 22, 2)
    emit_bump_alloc(asm, 25, 0, S_EDGE_V)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_DISC)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_LOW)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_TPAR)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_TITER)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_TSTACK)
    asm.mov(0, 26)
    emit_bump_alloc(asm, 25, 0, S_ISAP)
    asm.lsl_imm(0, 24, 2)
    emit_bump_alloc(asm, 25, 0, S_FSEEN)

    # ---- Phase 2: Iterative Tarjan Articulation-Point Pruning (LOO Set) ----
    asm.bl("_tarjan_loo")

    # ---- Allocate Arena 2 for Phase 3 & Phase 4 (exact F0, ld) ----
    ld_s(asm, 22, S_N)  # N_loo
    ld_s(asm, 23, S_W)  # W_loo
    ld_s(asm, 24, S_F)  # F_loo
    asm.cmp_imm(22, 2)
    asm.b_cond("lo", "_degen_exit")
    asm.cbz(23, "_degen_exit")
    asm.cmp_imm(24, 2)
    asm.b_cond("lo", "_degen_exit")
    asm.sub_imm(19, 24, 1)  # F0 = F_loo - 1
    st_s(asm, 19, S_F0)
    asm.add_imm(20, 19, 3)
    asm.lsr_imm(20, 20, 2)
    asm.lsl_imm(20, 20, 2)  # ld = (F0 + 3) & ~3
    st_s(asm, 20, S_LD)

    # Arena 2 size:
    #   L0: F0*ld*8, U: F0*ld*8, Q: F*ld*8, CSR: (F0*F0)*12 (upper bound: min(F0*F0, 4*N_loo + F0) -> use 8*N_loo + 2*F0?
    #   Actually max nnz of L0 is at most F0 + 2*N_loo (for Tw=2) or F0*F0; safe upper bound: F0*ld*12 is huge,
    #   let's use 3*(F*ld*8) + 12*(F0*F0) -> wait for F0=1683, 12*F0*F0 = 34MB, totally fine on 16GB M4,
    #   or even cleaner: 3*F*ld*8 + (F0*ld)*12 + 24*N_loo + 16*W_loo + 256*ld + 65536 (~105 MB virtual, only touched pages resident!).
    asm.mul(1, 24, 20)  # F * ld
    asm.lsl_imm(1, 1, 3)  # F * ld * 8 (one matrix)
    asm.movz(2, 5)
    asm.mul(1, 1, 2)  # 5 * F * ld * 8 (covers L0, U, Q, CSR_COL+CSR_VAL even if dense!)
    asm.movz(2, 32)
    asm.madd(1, 22, 2, 1)  # + 32 * N_loo
    asm.movz(2, 32)
    asm.madd(1, 23, 2, 1)  # + 32 * W_loo
    asm.movz(2, 256)
    asm.madd(1, 20, 2, 1)  # + 256 * ld
    asm.mov_imm64(2, 65536)
    asm.add(1, 1, 2)
    emit_mmap_anon(asm, 1, 25)  # x25 = arena2 cursor

    asm.mul(26, 19, 20)  # F0 * ld
    asm.lsl_imm(0, 26, 3)
    emit_bump_alloc(asm, 25, 0, S_L0)
    asm.lsl_imm(0, 26, 3)
    emit_bump_alloc(asm, 25, 0, S_U)
    asm.mul(0, 24, 20)  # F * ld (extra zero row F0 for reference firm!)
    asm.lsl_imm(0, 0, 3)
    emit_bump_alloc(asm, 25, 0, S_Q)

    # CSR buffers (capacity = F0 * ld entries, exact upper bound)
    asm.add_imm(0, 19, 1)
    asm.lsl_imm(0, 0, 2)
    emit_bump_alloc(asm, 25, 0, S_CSR_ROW)
    asm.lsl_imm(0, 26, 2)
    emit_bump_alloc(asm, 25, 0, S_CSR_COL)
    asm.lsl_imm(0, 26, 3)
    emit_bump_alloc(asm, 25, 0, S_CSR_VAL)

    # Vector buffers (ld doubles each)
    for slot in (
        S_RHS, S_NF_ORIG, S_INV_DIAG, S_PSI, S_RVEC, S_ZVEC, S_PVEC, S_APVEC, S_NF, S_QBAR, S_PTILDE
    ):
        asm.add_imm(0, 20, 4)
        asm.lsl_imm(0, 0, 3)
        emit_bump_alloc(asm, 25, 0, slot)

    asm.add_imm(0, 24, 1)
    asm.lsl_imm(0, 0, 3)
    emit_bump_alloc(asm, 25, 0, S_QM)
    asm.lsl_imm(0, 23, 3)
    emit_bump_alloc(asm, 25, 0, S_YBARW)
    asm.lsl_imm(0, 23, 3)
    emit_bump_alloc(asm, 25, 0, S_ALPHA)
    asm.lsl_imm(0, 22, 3)
    emit_bump_alloc(asm, 25, 0, S_RESID)
    asm.lsl_imm(0, 22, 3)
    emit_bump_alloc(asm, 25, 0, S_PII)

    asm.mov(0, 19)
    emit_bump_alloc(asm, 25, 0, S_VIS)
    asm.lsl_imm(0, 19, 2)
    emit_bump_alloc(asm, 25, 0, S_Q1)
    asm.lsl_imm(0, 19, 2)
    emit_bump_alloc(asm, 25, 0, S_Q2)
    asm.add_imm(0, 24, 1)
    asm.lsl_imm(0, 0, 2)
    emit_bump_alloc(asm, 25, 0, S_INV_PERM)
    asm.lsl_imm(0, 19, 2)
    emit_bump_alloc(asm, 25, 0, S_FNZ)

    # ---- Phase 3: AKM Schur-Complement + NEON PCG ----
    asm.bl("_phase3_akm")

    # ---- Phase 4: Exact KSS (2020) Leverages & Bias-Corrected Variance Decomposition ----
    asm.bl("_phase4_kss_neon")

    # Stop monotonic compute-only hardware timer
    asm.mrs_cntvct_el0(0)
    ld_s(asm, 1, S_TSTART)
    asm.sub(0, 0, 1)
    ld_s(asm, 2, S_FREQ)
    asm.ucvtf_d_x(0, 0)
    asm.ucvtf_d_x(1, 2)
    asm.ldr_d_lit(2, "_c_1000")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(0, 0, 1)
    st_sd(asm, 0, S_COMPUTE_MS)

    # Optional argv[2]: write exact Pii[0..N_loo-1] FP64 vector to disk
    ld_s(asm, 19, S_ARGC)
    asm.cmp_imm(19, 3)
    asm.b_cond("lo", "_skip_pii_out")
    ld_s(asm, 20, S_ARGV)
    asm.ldr(0, 20, 16)  # argv[2]
    ld_s(asm, 1, S_PII)
    ld_s(asm, 2, S_N)
    asm.lsl_imm(2, 2, 3)  # N * 8 bytes
    asm.bl("_write_file")

    asm.label("_skip_pii_out")
    # Print structured 17-digit key=value metrics to stdout
    int_fields = [
        ("n_raw=", S_N_RAW),
        ("w_raw=", S_W_RAW),
        ("f_raw=", S_F_RAW),
        ("n_cc=", S_N_CC),
        ("w_cc=", S_W_CC),
        ("f_cc=", S_F_CC),
        ("n_loo=", S_N),
        ("w_loo=", S_W),
        ("f_loo=", S_F),
        ("m_loo=", S_M),
        ("loo_iters=", S_LOO_ITERS),
        ("pcg_iters=", S_PCG_ITERS),
    ]
    for idx, (label_txt, slot) in enumerate(int_fields):
        emit_write_literal(asm, f"_lbl_i{idx}", label_txt.encode("ascii"))
        ld_s(asm, 0, slot)
        asm.bl("_print_u64")
        emit_write_literal(asm, f"_nl_i{idx}", b"\n")

    f64_fields = [
        ("var_y=", S_VAR_Y),
        ("var_psi_pi=", S_VAR_PSI_PI),
        ("var_alpha_pi=", S_VAR_ALPHA_PI),
        ("cov_ap_pi=", S_COV_AP_PI),
        ("corr_ap_pi=", S_CORR_AP_PI),
        ("r2_akm=", S_R2_AKM),
        ("var_psi_kss=", S_VAR_PSI_KSS),
        ("var_alpha_kss=", S_VAR_ALPHA_KSS),
        ("cov_ap_kss=", S_COV_AP_KSS),
        ("corr_ap_kss=", S_CORR_AP_KSS),
        ("pii_min=", S_PII_MIN),
        ("pii_max=", S_PII_MAX),
        ("pii_sum=", S_PII_SUM),
        ("compute_ms=", S_COMPUTE_MS),
    ]
    for idx, (label_txt, slot) in enumerate(f64_fields):
        emit_write_literal(asm, f"_lbl_f{idx}", label_txt.encode("ascii"))
        ld_sd(asm, 0, slot)
        asm.bl("_print_f64_17")
        emit_write_literal(asm, f"_nl_f{idx}", b"\n")

    emit_exit(asm, 0)

    asm.label("_bad_input")
    emit_exit(asm, 2)

    asm.label("_degen_exit")
    emit_exit(asm, 6)

    # ---------------- Subroutines ----------------
    emit_zero_bytes_subroutine(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_print_f64_17_subroutine(asm)
    emit_uf_find_subroutine(asm)
    emit_extract_cc_subroutine(asm)
    emit_tarjan_loo_subroutine(asm)
    emit_bfs_order_subroutine(asm)
    emit_phase3_akm_pcg_subroutine(asm)
    emit_phase4_kss_neon_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="kss_arm64")


def main() -> None:
    out_path = ROOT / "dist" / "kss_arm64"
    info = build_kss_binary(out_path)
    print(f"Built {info['binary']}:")
    print(f"  total_bytes       = {info['total_bytes']:,} (limit <= 65,536)")
    print(f"  code_bytes        = {info['code_bytes']:,} ({info['instruction_count']:,} ARM64 instructions)")
    print(f"  rodata_bytes      = {info['rodata_bytes']:,}")
    print(f"  sha256            = {info['sha256']}")


if __name__ == "__main__":
    main()
