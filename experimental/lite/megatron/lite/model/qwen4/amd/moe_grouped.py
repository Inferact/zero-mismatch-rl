"""Deterministic grouped GEMMs for the Qwen4 MoE trainer backward (FP32, gfx950).

Layout: the (token, choice) slots are sorted by expert (stable) and each expert's segment is padded to a multiple of BM rows,
so a row block never straddles experts. Pad rows are zero.
  gmm(A[P,K], B[E,..], blk_e)      -> C[P,N] = A_blk @ B[e]   (B as [N,K] "nt" or [K,N] "nn"); one program per output tile
  wgrad(G[P,N], A[P,K], seg)       -> D[E,N,K] = sum over the expert's row blocks, in order, of G_blk^T @ A_blk
Every tile has one owner and a fixed K / row-block loop order: no atomics, no split-K -> bitwise run to run.
Products are FP32-accurate: FP32 IEEE dots, or BF16 MFMA when an operand is exact BF16 (weights, x) with the other operand
split into 3 BF16 pieces (hi + r1 + r2 = its FP32 value). enable_fp_fusion=False, pinned tiles.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BM = 64  # row block = expert segment padding
PIN = {"enable_fp_fusion": False, "matrix_instr_nonkdim": 16, "kpack": 1}
# tile configs (any fixed config is deterministic; changing one changes the bits, not the run-to-run reproducibility)
CFG_GMM = {"BN": 64, "BK": 32, "num_warps": 4, "num_stages": 1}
CFG_WG = {"BN": 64, "BK": 32, "num_warps": 4, "num_stages": 1}
# per call site, tuned on gfx950 at T=4096 real routing (tune_grouped.py; all 2-run bitwise)
CFG = {
    "gmm_h_nt": {"BN": 256, "BK": 64, "num_warps": 4, "num_stages": 1},
    "gmm_y_nt": {"BN": 256, "BK": 64, "num_warps": 4, "num_stages": 2},
    "gmm_ga_nn": {"BN": 256, "BK": 64, "num_warps": 4, "num_stages": 2},
    "gmm_gx_nn": {"BN": 256, "BK": 64, "num_warps": 4, "num_stages": 2},
    "wg_w2": {"BN": 64, "BK": 64, "num_warps": 4, "num_stages": 2},
    "wg_w13": {"BN": 128, "BK": 128, "num_warps": 4, "num_stages": 2},
}
# operand precision per call site: (A, B) with 0 = FP32 IEEE, 1 = exact BF16, 3 = FP32 split into 3 BF16 pieces
MODE = {"gmm_h_nt": (1, 1), "gmm_y_nt": (3, 1), "gmm_ga_nn": (3, 1), "gmm_gx_nn": (3, 1),
        "wg_w2": (3, 3), "wg_w13": (3, 1)}


@triton.jit
def _xdot(acc, a, b, MODE_A: tl.constexpr, MODE_B: tl.constexpr):
    """acc += a @ b in a fixed order. MODE 0: FP32 IEEE dot (both operands FP32). MODE 1: the operand is exact BF16.
    MODE 3: FP32 operand split into 3 BF16 pieces (hi + r1 + r2 = the FP32 value), each piece times the other (exact BF16)
    operand is exact in the FP32-accumulated BF16 MFMA; pieces are added smallest first."""
    if MODE_A == 0 or MODE_B == 0:
        acc += tl.dot(a, b, input_precision="ieee")
    elif MODE_A == 3 and MODE_B == 3:
        # both FP32: 3 BF16 pieces each, the 6 products down to 2^-16 relative order (dropped terms ~2^-24), smallest first
        a0 = a.to(tl.bfloat16)
        ra = a - a0.to(tl.float32)
        a1 = ra.to(tl.bfloat16)
        a2 = (ra - a1.to(tl.float32)).to(tl.bfloat16)
        b0 = b.to(tl.bfloat16)
        rb = b - b0.to(tl.float32)
        b1 = rb.to(tl.bfloat16)
        b2 = (rb - b1.to(tl.float32)).to(tl.bfloat16)
        acc += tl.dot(a2, b0)
        acc += tl.dot(a0, b2)
        acc += tl.dot(a1, b1)
        acc += tl.dot(a1, b0)
        acc += tl.dot(a0, b1)
        acc += tl.dot(a0, b0)
    elif MODE_A == 3:
        bb = b.to(tl.bfloat16)
        a0 = a.to(tl.bfloat16)
        r = a - a0.to(tl.float32)
        a1 = r.to(tl.bfloat16)
        a2 = (r - a1.to(tl.float32)).to(tl.bfloat16)
        acc += tl.dot(a2, bb)
        acc += tl.dot(a1, bb)
        acc += tl.dot(a0, bb)
    elif MODE_B == 3:
        aa = a.to(tl.bfloat16)
        b0 = b.to(tl.bfloat16)
        r = b - b0.to(tl.float32)
        b1 = r.to(tl.bfloat16)
        b2 = (r - b1.to(tl.float32)).to(tl.bfloat16)
        acc += tl.dot(aa, b2)
        acc += tl.dot(aa, b1)
        acc += tl.dot(aa, b0)
    else:
        acc += tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
    return acc


@triton.jit
def _gmm_kernel(a_ptr, b_ptr, c_ptr, blk_e_ptr, N, K,
                s_am, s_ak, s_be, s_bn, s_bk, s_cm, s_cn,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MODE_A: tl.constexpr, MODE_B: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(blk_e_ptr + pid_m).to(tl.int64)
    rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        a = tl.load(a_ptr + rm[:, None] * s_am + kk[None, :] * s_ak, mask=kk[None, :] < K, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + e * s_be + rn[None, :] * s_bn + kk[:, None] * s_bk,
                    mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0).to(tl.float32)
        acc = _xdot(acc, a, b, MODE_A, MODE_B)
    tl.store(c_ptr + rm[:, None] * s_cm + rn[None, :] * s_cn, acc, mask=rn[None, :] < N)


@triton.jit
def _wgrad_kernel(g_ptr, a_ptr, d_ptr, seg_blk_ptr, seg_nblk_ptr, N, K,
                  s_gm, s_gn, s_am, s_ak, s_de, s_dn, s_dk,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MODE_A: tl.constexpr, MODE_B: tl.constexpr):
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = pid_k * BK + tl.arange(0, BK)
    rm = tl.arange(0, BM)
    start = tl.load(seg_blk_ptr + e)
    nb = tl.load(seg_nblk_ptr + e)
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    for b in range(0, nb):
        rows = ((start + b) * BM + rm).to(tl.int64)
        g = tl.load(g_ptr + rows[:, None] * s_gm + rn[None, :] * s_gn, mask=rn[None, :] < N, other=0.0).to(tl.float32)
        a = tl.load(a_ptr + rows[:, None] * s_am + rk[None, :] * s_ak, mask=rk[None, :] < K, other=0.0).to(tl.float32)
        acc = _xdot(acc, tl.trans(g), a, MODE_A, MODE_B)
    tl.store(d_ptr + e.to(tl.int64) * s_de + rn[:, None] * s_dn + rk[None, :] * s_dk, acc,
             mask=(rn[:, None] < N) & (rk[None, :] < K))


class Plan:
    """Expert-sorted, BM-padded slot layout for idx [T, k] over E experts."""

    def __init__(self, idx, E):
        T, k = idx.shape
        dev = idx.device
        flat = idx.reshape(-1).long()
        order = torch.sort(flat, stable=True).indices
        counts = torch.bincount(flat, minlength=E)
        padded = (counts + BM - 1) // BM * BM
        seg_off = torch.cumsum(padded, 0) - padded
        cnt_off = torch.cumsum(counts, 0) - counts
        P = int(padded.sum().item())
        se = flat[order]
        pos = seg_off[se] + torch.arange(order.numel(), device=dev) - cnt_off[se]
        rows = torch.full((P,), -1, dtype=torch.long, device=dev)
        rows[pos] = order  # unique targets
        self.T, self.k, self.E, self.P = T, k, E, P
        self.rows = rows
        self.valid = rows >= 0
        self.slot = torch.where(self.valid, rows, torch.zeros_like(rows))
        self.pos = pos            # padded position of each sorted slot
        self.order = order        # slot id of each sorted slot
        self.blk_e = torch.repeat_interleave(torch.arange(E, device=dev, dtype=torch.int32), (padded // BM).int(),
                                             output_size=P // BM)
        self.seg_blk = (seg_off // BM).int()
        self.seg_nblk = (padded // BM).int()

    def gather(self, src_slots):
        """[T*k, D] per-slot rows -> [P, D] padded (zero pads)."""
        out = src_slots.index_select(0, self.slot)
        return out * self.valid.unsqueeze(1).to(out.dtype)

    def gather_tokens(self, x):
        """[T, D] token rows -> [P, D] padded (zero pads)."""
        out = x.index_select(0, self.slot // self.k)
        return out * self.valid.unsqueeze(1).to(out.dtype)

    def scatter(self, padded, D):
        """[P, D] padded -> [T*k, D] per slot (unique targets)."""
        out = torch.empty((self.T * self.k, D), dtype=padded.dtype, device=padded.device)
        out[self.order] = padded.index_select(0, self.pos)
        return out


def gmm(a, b, plan, transpose_b, cfg=None, mode=(0, 0)):
    """a [P, K] @ (b[e].T if transpose_b else b[e]) -> [P, N] fp32. b: [E, N, K] (transpose_b) or [E, K, N]."""
    P, K = a.shape
    N = b.shape[1] if transpose_b else b.shape[2]
    c = torch.empty((P, N), dtype=torch.float32, device=a.device)
    if P == 0:
        return c
    s_bn, s_bk = (b.stride(1), b.stride(2)) if transpose_b else (b.stride(2), b.stride(1))
    cfg = cfg or CFG_GMM
    _gmm_kernel[(P // BM, triton.cdiv(N, cfg["BN"]))](
        a, b, c, plan.blk_e, N, K, a.stride(0), a.stride(1), b.stride(0), s_bn, s_bk, c.stride(0), c.stride(1),
        BM=BM, BN=cfg["BN"], BK=cfg["BK"], MODE_A=mode[0], MODE_B=mode[1], num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"], **PIN)
    return c


def wgrad(g, a, plan, cfg=None, mode=(0, 0)):
    """sum over each expert's rows of g^T a -> [E, N, K] fp32 (zeros for experts with no rows)."""
    N, K = g.shape[1], a.shape[1]
    d = torch.empty((plan.E, N, K), dtype=torch.float32, device=g.device)
    cfg = cfg or CFG_WG
    _wgrad_kernel[(plan.E, triton.cdiv(N, cfg["BN"]), triton.cdiv(K, cfg["BK"]))](
        g, a, d, plan.seg_blk, plan.seg_nblk, N, K, g.stride(0), g.stride(1), a.stride(0), a.stride(1),
        d.stride(0), d.stride(1), d.stride(2), BM=BM, BN=cfg["BN"], BK=cfg["BK"], MODE_A=mode[0], MODE_B=mode[1],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"], **PIN)
    return d
