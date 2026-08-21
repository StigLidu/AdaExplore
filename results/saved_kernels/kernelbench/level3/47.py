import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
import torch as th

# Fused Triton kernel: per-row L2 normalization with optional per-sample scaling.
# This implementation uses a fast-path when BLOCK >= L (load whole row once) and
# processes multiple rows per program to maximize occupancy on A6000.
@triton.jit
def _l2_row_norm_kernel(
    x_ptr,           # pointer to input (flat)
    out_ptr,         # pointer to output (flat)
    num_rows,        # number of rows (runtime)
    L,               # length of each row (runtime)
    eps,             # small epsilon to avoid div by zero
    sample_scale,    # runtime scalar to apply after intra-normalization (1.0 / sqrt(K))
    ROWS_PER_PROG: tl.constexpr,  # how many rows each program handles
    BLOCK: tl.constexpr,          # tile size for processing chunks of the vector
):
    pid = tl.program_id(0)
    base_row = pid * ROWS_PER_PROG

    rows = base_row + tl.arange(0, ROWS_PER_PROG)       # (ROWS_PER_PROG,)
    row_mask = rows < num_rows                          # which rows are valid
    row_base = rows * L                                 # base offset per row in flattened buffer

    # Fast-path: if BLOCK >= L, load padded row once and compute everything in-register.
    if BLOCK >= L:
        offs = tl.arange(0, BLOCK)                      # (BLOCK,)
        idxs = row_base[:, None] + offs[None, :]        # (ROWS_PER_PROG, BLOCK)
        mask_cols = offs < L
        mask = row_mask[:, None] & mask_cols[None, :]
        vals = tl.load(x_ptr + idxs, mask=mask, other=0.0)  # (ROWS_PER_PROG, BLOCK)
        # compute per-row sumsq using the loaded tile
        sumsq = tl.sum(vals * vals, axis=1)               # (ROWS_PER_PROG,)
        inv_norm = 1.0 / tl.sqrt(sumsq + eps)             # (ROWS_PER_PROG,)
        out_vals = vals * inv_norm[:, None] * sample_scale
        tl.store(out_ptr + idxs, out_vals, mask=mask)
        return

    # General case: tile across L with full tiles (no column mask) except final partial tile.
    sumsq = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)
    off = 0
    # process full BLOCK tiles
    while off + BLOCK <= L:
        offs = tl.arange(0, BLOCK)
        idxs = row_base[:, None] + off + offs[None, :]
        mask = row_mask[:, None]
        vals = tl.load(x_ptr + idxs, mask=mask, other=0.0)
        sumsq = sumsq + tl.sum(vals * vals, axis=1)
        off += BLOCK

    # final partial tile (masked)
    if off < L:
        offs = tl.arange(0, BLOCK)
        idxs = row_base[:, None] + off + offs[None, :]
        mask_cols = (off + offs) < L
        mask = row_mask[:, None] & mask_cols[None, :]
        vals = tl.load(x_ptr + idxs, mask=mask, other=0.0)
        sumsq = sumsq + tl.sum(vals * vals, axis=1)

    inv_norm = 1.0 / tl.sqrt(sumsq + eps)

    # second pass: write normalized values back
    off = 0
    while off + BLOCK <= L:
        offs = tl.arange(0, BLOCK)
        idxs = row_base[:, None] + off + offs[None, :]
        mask = row_mask[:, None]
        vals = tl.load(x_ptr + idxs, mask=mask, other=0.0)
        out_vals = vals * inv_norm[:, None] * sample_scale
        tl.store(out_ptr + idxs, out_vals, mask=mask)
        off += BLOCK

    if off < L:
        offs = tl.arange(0, BLOCK)
        idxs = row_base[:, None] + off + offs[None, :]
        mask_cols = (off + offs) < L
        mask = row_mask[:, None] & mask_cols[None, :]
        vals = tl.load(x_ptr + idxs, mask=mask, other=0.0)
        out_vals = vals * inv_norm[:, None] * sample_scale
        tl.store(out_ptr + idxs, out_vals, mask=mask)


def triton_l2_normalize_rows(x: torch.Tensor, K: int = None, eps: float = 1e-12,
                             BLOCK: int = 512, ROWS_PER_PROG: int = 32, out: torch.Tensor = None):
    """
    Normalize each row of x (2D tensor) to unit L2 norm, and apply an optional sample-level scalar
    equal to 1.0 / sqrt(K) if K is provided. The kernel operates row-wise and writes results to out
    (in-place if out is None and x is contiguous).

    Args:
        x: Tensor of shape (num_rows, L), CUDA float32
        K: if provided, sample_scale = 1.0 / sqrt(K)
        BLOCK: tile size (constexpr) (kept for API compatibility, but tuning may override)
        ROWS_PER_PROG: how many rows each Triton program processes (constexpr) (kept for API compatibility)
        out: optional output tensor (must have same shape and dtype)
    Returns:
        out tensor (same device/dtype as x)
    """
    assert x.is_cuda, "Input must be on CUDA"
    assert x.dtype == torch.float32, "Only float32 supported"

    # Avoid unnecessary copy if already contiguous
    if not x.is_contiguous():
        x_contig = x.contiguous()
    else:
        x_contig = x
    num_rows, L = x_contig.shape

    if out is None:
        out_contig = x_contig
    else:
        if not out.is_cuda:
            raise ValueError("out must be a CUDA tensor")
        if out.dtype != torch.float32:
            raise ValueError("out must be float32")
        if out.shape != x_contig.shape:
            raise ValueError("out must have same shape as x")
        out_contig = out if out.is_contiguous() else out.contiguous()

    sample_scale = 1.0
    if K is not None:
        sample_scale = 1.0 / math.sqrt(float(K))

    # Manual autotune over a small candidate set and cache best config per feature length L.
    # This autotune runs during warm-up and is cached to avoid repeated benchmarking.
    global _L2_NORM_TUNED
    try:
        _L2_NORM_TUNED
    except NameError:
        _L2_NORM_TUNED = {}

    best_cfg = _L2_NORM_TUNED.get(L, None)
    if best_cfg is None:
        candidates = []
        for blk in (128, 256, 512):
            for rpp in (4, 8, 16, 32):
                candidates.append((blk, rpp))

        import time
        best_time = float('inf')
        # Quick benchmark for each candidate configuration
        for blk, rpp in candidates:
            grid = ((num_rows + rpp - 1) // rpp,)
            # small warm-up runs
            for _ in range(2):
                _l2_row_norm_kernel[grid](
                    x_contig, out_contig,
                    num_rows, L, eps, sample_scale,
                    ROWS_PER_PROG=rpp,
                    BLOCK=blk
                )
            torch.cuda.synchronize()
            # timed runs (small number to keep tuning quick)
            iters = 5
            t0 = time.perf_counter()
            for _ in range(iters):
                _l2_row_norm_kernel[grid](
                    x_contig, out_contig,
                    num_rows, L, eps, sample_scale,
                    ROWS_PER_PROG=rpp,
                    BLOCK=blk
                )
            torch.cuda.synchronize()
            t = (time.perf_counter() - t0) / float(iters)
            if t < best_time:
                best_time = t
                best_cfg = (blk, rpp)
        # Fallback in case tuning failed to choose
        if best_cfg is None:
            best_cfg = (BLOCK, ROWS_PER_PROG)
        _L2_NORM_TUNED[L] = best_cfg

    blk, rpp = best_cfg
    grid = ((num_rows + rpp - 1) // rpp,)

    # Final run using the selected configuration
    _l2_row_norm_kernel[grid](
        x_contig, out_contig,
        num_rows, L, eps, sample_scale,
        ROWS_PER_PROG=rpp,
        BLOCK=blk
    )
    return out_contig


class ModelNew(nn.Module):
    def __init__(self, cluster_size, feature_size, ghost_clusters):
        super(ModelNew, self).__init__()

        self.feature_size = feature_size
        self.cluster_size = cluster_size
        self.ghost_clusters = ghost_clusters

        init_sc = (1 / math.sqrt(feature_size))
        clusters = cluster_size + ghost_clusters

        # The `clusters` weights are the linear projection (D x (K+G))
        self.clusters = nn.Parameter(init_sc * th.randn(feature_size, clusters))
        # Keep PyTorch BatchNorm (training/eval semantics preserved)
        self.batch_norm = nn.BatchNorm1d(clusters)
        # Store clusters2 as (K, D) for efficient broadcasting and fewer transposes later
        self.clusters2 = nn.Parameter(init_sc * th.randn(cluster_size, feature_size))
        self.out_dim = self.cluster_size * feature_size

    def forward(self, x, mask=None):
        """
        Aggregates feature maps into a fixed size representation.  In the following
        notation, B = batch_size, N = num_features, K = num_clusters, D = feature_size.

        Args:
            x (th.Tensor): B x N x D

        Returns:
            (th.Tensor): B x DK
        """
        if x.dim() != 3:
            raise ValueError("Input must be 3D B x N x D")

        B, N, D = x.shape
        K = self.cluster_size

        # Flatten features for projection
        x_contig = x.contiguous()
        x_flat = x_contig.view(-1, self.feature_size)  # (B*N) x D

        if x_flat.device != self.clusters.device:
            msg = f"x.device {x_flat.device} != cluster.device {self.clusters.device}"
            raise ValueError(msg)

        # Compute assignments: linear projection + batchnorm + softmax
        # (BN x D) @ (D x (K+G)) -> BN x (K+G)
        assignment = th.matmul(x_flat, self.clusters)
        assignment = self.batch_norm(assignment)
        assignment = F.softmax(assignment, dim=1)
        # remove ghost assignments
        assignment = assignment[:, :self.cluster_size]
        assignment = assignment.view(B, N, K)  # -> B x N x K

        # a_sum: B x 1 x K
        a_sum = th.sum(assignment, dim=1, keepdim=True)  # B x 1 x K

        # Prepare clusters2 as K x D and compute 'a' as B x K x D
        clusters2_kd = self.clusters2  # (K, D)
        a = a_sum.squeeze(1).unsqueeze(2) * clusters2_kd.unsqueeze(0)  # B x K x D

        # Compute vlad via batched matmul: (B x K x N) @ (B x N x D) -> B x K x D
        assignment_t = assignment.transpose(1, 2)  # B x K x N
        x_reshaped = x_flat.view(B, N, D)          # B x N x D
        vlad = th.matmul(assignment_t, x_reshaped)  # B x K x D

        # Subtract a
        vlad = vlad - a  # B x K x D

        # Intra-normalize each (B,K) vector across D and scale by 1/sqrt(K) so that
        # flattened vectors are normalized without a separate final reduction.
        vlad_rows = vlad.contiguous().view(-1, self.feature_size)  # (B*K) x D

        # Use Triton fused kernel with BLOCK tuned to feature_size (512) and many rows per program (32)
        # to capitalize on Ampere characteristics and reduce global memory traffic (fast-path).
        vlad_rows = triton_l2_normalize_rows(vlad_rows, K=K, eps=1e-12, BLOCK=512, ROWS_PER_PROG=32)

        # Reshape back to (B, K, D) and flatten to (B, K*D)
        vlad = vlad_rows.view(B, K, D)
        vlad_flat = vlad.reshape(B, K * D)  # B x DK

        return vlad_flat  # B x DK


# Keep the original input generation utilities for compatibility
batch_size = 2048
num_features = 100
num_clusters = 32
feature_size = 512
ghost_clusters = 0

def get_inputs():
    return [torch.rand(batch_size, num_features, feature_size).cuda()]

def get_init_inputs():
    return [num_clusters, feature_size, ghost_clusters]