"""Double-single refinement for the opt-in float64 eigensolver on Gaudi2.

The eigensolver starts from float32 Jacobi vectors. It computes the residual and
Rayleigh quotients with pairs of float32 values. Gaudi2 rounds both returned
tensors to float32 precision even though their PyTorch dtype is float64.
"""
import functools
import os

import torch

# One float32 tensor of all pairwise products occupies at most 4 MiB.
_MAX_TREE_ELEMENTS = 1 << 20


def two_sum(a, b):
    """Knuth's error-free transformation: (s, e) with s + e == a + b exactly (float32)."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def ds_add(ah, al, bh, bl):
    s, e = two_sum(ah, bh)
    e = e + (al + bl)
    hi = s + e
    lo = e - (hi - s)
    return hi, lo


def ds_mul(ah, al, bh, bl):
    """Dekker product (Veltkamp split; float32 has a 24-bit mantissa, split at 2**12 + 1)."""
    p = ah * bh
    ca, cb = 8193.0 * ah, 8193.0 * bh
    ahh = ca - (ca - ah)
    ahl = ah - ahh
    bhh = cb - (cb - bh)
    bhl = bh - bhh
    e = ((ahh * bhh - p) + ahh * bhl + ahl * bhh) + ahl * bhl
    e = e + (ah * bl + al * bh)
    hi = p + e
    lo = e - (hi - p)
    return hi, lo


def _tree_matmul(ah, al, bh, bl):
    """Form all Dekker products as (..., k, m, n) and sum adjacent pairs at each level."""
    hi, lo = ds_mul(ah.mT.unsqueeze(-1), al.mT.unsqueeze(-1), bh.unsqueeze(-2), bl.unsqueeze(-2))
    k = hi.size(-3)
    while k > 1:
        end = k - k % 2
        pair_hi, pair_lo = ds_add(hi[..., :end:2, :, :], lo[..., :end:2, :, :],
                                  hi[..., 1:end:2, :, :], lo[..., 1:end:2, :, :])
        if k % 2:
            pair_hi = torch.cat((pair_hi, hi[..., -1:, :, :]), dim=-3)
            pair_lo = torch.cat((pair_lo, lo[..., -1:, :, :]), dim=-3)
        hi, lo = pair_hi, pair_lo
        k = (k + 1) // 2
    return hi.squeeze(-3), lo.squeeze(-3)


def ds_matmul(ah, al, bh, bl):
    """DS matmul with compensated products and sums. Use a tree for small products
    and stream the contraction one output-sized slice at a time for larger ones."""
    m, k, n = ah.size(-2), ah.size(-1), bh.size(-1)
    batch = torch.broadcast_shapes(ah.shape[:-2], bh.shape[:-2])
    product_elements = batch.numel() * m * k * n
    if 0 < product_elements <= _MAX_TREE_ELEMENTS:
        return _tree_matmul(ah, al, bh, bl)
    hi = ah.new_zeros((*batch, m, n))
    lo = torch.zeros_like(hi)
    for i in range(k):
        ph, pl = ds_mul(ah[..., :, i : i + 1], al[..., :, i : i + 1],
                        bh[..., i : i + 1, :], bl[..., i : i + 1, :])
        hi, lo = ds_add(hi, lo, ph, pl)
    return hi, lo


def ds_split(x):
    """Split a float64 tensor into its float32 (hi, lo) pair."""
    hi = x.float()
    lo = (x.double() - hi.double()).float()
    return hi, lo


def _matrix_parts(A):
    if A.device.type == "hpu":
        hi = A.float()  # Gaudi2 already rounded the input to float32 on transfer.
        return hi, torch.zeros_like(hi)
    return ds_split(A)


def _rayleigh(ah, al, V):
    """Columnwise (v.T A v) / (v.T v) in DS, including the norm of the stored vector."""
    zero = torch.zeros_like(V)
    avh, avl = ds_matmul(ah, al, V, zero)
    rows = V.mT.unsqueeze(-2)
    zeros = torch.zeros_like(rows)
    nh, nl = ds_matmul(rows, zeros, avh.mT.unsqueeze(-1), avl.mT.unsqueeze(-1))
    dh, dl = ds_matmul(rows, zeros, rows.mT, zeros.mT)
    hi, lo = ds_div(nh, nl, dh, dl)
    value = hi + lo if V.device.type == "hpu" else hi.double() + lo.double()
    return value.squeeze(-1).squeeze(-1)


def ds_eigh_refine(A, w, V):
    """Normalized DS Rayleigh quotients of the supplied float32 eigenvectors."""
    if A.numel() == 0:
        return w.double()
    return _rayleigh(*_matrix_parts(A), V.float()).double()


def ds_div(ah, al, bh, bl):
    """DS division: fp32 quotient plus one residual correction."""
    q1 = ah / bh
    # residual a - q1 * b in DS
    ph, pl = ds_mul(q1, torch.zeros_like(q1), bh, bl)
    rh, rl = ds_add(ah, al, -ph, -pl)
    q2 = rh / bh
    hi = q1 + q2
    lo = q2 - (hi - q1)
    return hi, lo


def ds_sqrt(ah, al):
    """DS square root: fp32 root plus two Newton corrections in DS."""
    y = torch.sqrt(ah)
    for _ in range(2):
        qh, ql = ds_div(ah, al, y, torch.zeros_like(y))
        hi, lo = ds_add(y, torch.zeros_like(y), qh, ql)
        y = 0.5 * hi + 0.5 * lo
    return y, torch.zeros_like(y)


def _refine_vectors(A, w, V):
    """Refine the Jacobi vectors using their projected residual and return DS Rayleigh quotients."""
    if A.numel() == 0:
        return w.double(), V
    # Exact power-of-two scaling keeps the split products in range even for large matrices.
    peak = A.float().abs().amax((-2, -1), keepdim=True)
    scale = peak.clamp_min(torch.finfo(torch.float32).tiny).log2().floor().clamp(-126, 126).exp2()
    ah, al = _matrix_parts(A / scale)
    V = V.float()
    w = w.float() / scale.squeeze(-1)
    zero = torch.zeros_like(V)
    avh, avl = ds_matmul(ah, al, V, zero)
    vh, vl = ds_mul(V, zero, w.unsqueeze(-2), zero)
    rh, rl = ds_add(avh, avl, -vh, -vl)

    # First-order eigenvector correction in the Jacobi basis. Keep the basis within unresolved clusters.
    gap = w.unsqueeze(-2) - w.unsqueeze(-1)
    threshold = torch.finfo(V.dtype).eps ** 0.5 * w.abs().amax(-1, keepdim=True).unsqueeze(-1)
    separated = gap.abs() > threshold
    residual = V.mT @ (rh + rl)
    correction = torch.where(separated, residual / torch.where(separated, gap, 1.0), 0.0)
    V = V + V @ correction
    eye = torch.eye(V.shape[-1], device=V.device, dtype=V.dtype)
    V = V @ (1.5 * eye - 0.5 * (V.mT @ V))  # one Newton–Schulz orthogonalization
    return _rayleigh(ah, al, V) * scale.squeeze(-1), V


@functools.cache
def _compiled_refinement():
    # Importing hpu-ops also works before the HPU backend is registered and on CPU-only builds.
    return torch.compile(_refine_vectors, backend="hpu_backend", dynamic=False)


def ds_refine_vectors(A, w, V):
    """Refine the Jacobi vectors and Rayleigh quotients, optionally fusing the bounded tree on eager HPU."""
    if A.device.type == "hpu" and os.environ.get("HPU_OPS_EIGH_DS") == "fused":
        from . import tpc

        # Above the tree limit the streaming matrix product loops over the contraction dimension.
        # Tracing that path would expand each slice of the product into the compiled graph.
        if 0 < A.numel() * A.shape[-1] <= _MAX_TREE_ELEMENTS and not tpc.lazy_mode():
            return _compiled_refinement()(A, w, V)
    return _refine_vectors(A, w, V)


def ds_enabled():
    return os.environ.get("HPU_OPS_EIGH_DS") in ("1", "fused")
