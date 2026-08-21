import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import triton
import triton.language as tl

# Improved autotune configs targeted for NVIDIA A6000 (Ampere)
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_COL": 8},   num_warps=2, num_stages=2),
    triton.Config({"BLOCK_COL": 16},  num_warps=2, num_stages=2),
    triton.Config({"BLOCK_COL": 32},  num_warps=4, num_stages=2),
    triton.Config({"BLOCK_COL": 64},  num_warps=8, num_stages=3),
    triton.Config({"BLOCK_COL": 128}, num_warps=8, num_stages=3),
]

@triton.autotune(configs=AUTOTUNE_CONFIGS, key=["T", "M"])
@triton.jit
def _segsum_from_cumsum_kernel(
    cumsum_ptr,       # pointer to cumsum matrix (M, T)
    out_ptr,          # pointer to output (M, T, T)
    M,                # number of flattened leading entries
    T,                # sequence length (last dimension)
    BLOCK_COL: tl.constexpr,  # number of columns handled per program
):
    """
    Kernel that builds the pairwise segment-sum matrix:
      out[m, i, j] = cumsum[m, i] - cumsum[m, j] for j <= i, else -inf
    Inputs must be contiguous:
      cumsum shape: (M, T)
      out shape: (M, T, T)
    Grid layout:
      grid = (M, n_col_blocks, T)
      pid0 -> m (0..M-1)
      pid1 -> column block index
      pid2 -> row i (0..T-1)
    """
    m = tl.program_id(0)            # which flattened row (from leading dims)
    col_block = tl.program_id(1)    # which block of columns
    i = tl.program_id(2)            # row index

    col_offsets = col_block * BLOCK_COL + tl.arange(0, BLOCK_COL)   # j positions
    col_mask = col_offsets < T

    # Base addresses for this m in cumsum and out
    cumsum_base = m * T
    out_base = m * (T * T) + i * T   # out[m, i, 0] offset

    # Load cumsum_j for this block of columns (vectorized)
    cumsum_j = tl.load(cumsum_ptr + cumsum_base + col_offsets, mask=col_mask, other=0.0)

    # Load cumsum_i and broadcast across BLOCK_COL entries by using zero-strided offsets
    i_offsets = cumsum_base + i + tl.arange(0, BLOCK_COL) * 0
    cumsum_i_vec = tl.load(cumsum_ptr + i_offsets, mask=col_mask, other=0.0)

    # Compute difference: cumsum_i - cumsum_j
    diff = cumsum_i_vec - cumsum_j

    # Apply triangular mask: keep entries where j <= i, otherwise -inf
    neg_inf = -1e20
    tri_mask = col_offsets <= i
    val = tl.where(tri_mask & col_mask, diff, neg_inf)

    # Store result into out at positions (m, i, col_offsets)
    tl.store(out_ptr + out_base + col_offsets, val, mask=col_mask)


def triton_segsum_from_cumsum(x_cumsum: torch.Tensor):
    """
    Wrapper that calls the Triton kernel to compute the pairwise segment-sum matrix
    from an inclusive cumsum along the last dimension.

    Input:
      x_cumsum: tensor of shape (..., T), contiguous or will be made contiguous.
    Output:
      tensor of shape (..., T, T) where out[..., i, j] = cumsum[..., i] - cumsum[..., j] for j <= i,
      and -inf elsewhere.
    """
    assert x_cumsum.is_cuda, "Input must be on CUDA"
    assert x_cumsum.dtype == torch.float32, "Only float32 supported"

    original_shape = x_cumsum.shape[:-1]
    T = x_cumsum.shape[-1]
    M = int(x_cumsum.numel() // T)

    # Ensure contiguous and flatten leading dims into M
    x_flat = x_cumsum.contiguous().view(M, T)
    out_flat = torch.empty((M, T, T), device=x_flat.device, dtype=x_flat.dtype)

    # Grid: (M, n_col_blocks, T)
    grid = lambda meta: (M, (T + meta["BLOCK_COL"] - 1) // meta["BLOCK_COL"], T)

    # Launch kernel (autotuned)
    _segsum_from_cumsum_kernel[grid](x_flat, out_flat, M, T)
    out = out_flat.view(*original_shape, T, T)
    return out


class ModelNew(nn.Module):
    """
    ModelNew: Optimized variant of the original Model that accelerates the heavy
    segment-sum construction using a Triton kernel. The implementation also
    ensures tensors are contiguous and reduces temporary allocations where possible.

    Note: The overall algorithm is kept identical to the original for correctness.
    """
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        super(ModelNew, self).__init__()

        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"

        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len

        # Parameters same as original model
        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))

    def segsum(self, x):
        """
        Compute the segment-sum matrix using Triton-accelerated kernel.
        x: tensor of shape (..., T)
        Returns tensor of shape (..., T, T) where out[..., i, j] = cumsum[..., i] - cumsum[..., j]
        for j <= i and -inf elsewhere (matching original behavior).
        """
        # Compute inclusive cumsum using PyTorch (fast) and then offload pairwise matrix construction to Triton
        x_cumsum = torch.cumsum(x, dim=-1)
        out = triton_segsum_from_cumsum(x_cumsum)
        return out

    def forward(self, X, initial_states=None):
        """
        Forward pass implementing the SSD operation, using Triton-accelerated segsum.
        X: (batch, length, n_heads, d_head)
        """
        # Rearrange into blocks/chunks
        X_blocks, A_blocks, B_blocks, C_blocks = [
            rearrange(t, "b (c l) ... -> b c l ...", l=self.block_len)
            for t in (X, self.A, self.B, self.C)
        ]

        # Reorder A_blocks to (b, h, c, l)
        A_blocks = rearrange(A_blocks, "b c l h -> b h c l")

        # Compute cumsum along time within blocks for A and keep contiguous
        A_cumsum = torch.cumsum(A_blocks, dim=-1).contiguous()

        # 1. Compute diagonal block outputs
        # L is exp(segsum(A_blocks)) -> segsum returns (b, h, c, l, l)
        # We call segsum on the last dimension; segsum expects shape (..., T)
        # Provide contiguous input to segsum for performance
        L = torch.exp(self.segsum(A_blocks.contiguous()))
        # Ensure contiguous tensors for einsum to be efficient
        Cb = C_blocks.contiguous()
        Bb = B_blocks.contiguous()
        Xb = X_blocks.contiguous()
        # Y_diag: sum over state dim (n) and over positions within a block (s)
        # einsum kept in PyTorch; contiguous inputs help speed
        Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp",
                             Cb, Bb, L, Xb)

        # 2. Compute intra-chunk states
        decay_states = torch.exp((A_cumsum[:, :, :, -1:] - A_cumsum))
        # states: (b, c, h, p, n) per original einsum result ordering
        states = torch.einsum("bclhn,bhcl,bclhp->bchpn",
                             Bb, decay_states, Xb)

        # 3. Compute inter-chunk recurrence
        if initial_states is None:
            # match shape of states[:, :1]
            initial_states = torch.zeros_like(states[:, :1])

        states = torch.cat([initial_states, states], dim=1)

        # decay_chunk uses segsum on the padded last-cumsum per chunk
        last_cumsum = A_cumsum[:, :, :, -1]  # (b, h, c)
        # Pad left with one zero for the recurrence matrix (matching original code)
        # F.pad expects (pad_left, pad_right) on last dimension; last_cumsum has shape (b,h,c)
        padded = F.pad(last_cumsum, (1, 0))  # (b, h, c+1)
        # compute segment sums on the padded vector -> returns (b, h, c+1, c+1)
        decay_chunk = torch.exp(self.segsum(padded))
        # Multiply decay_chunk with states for inter-chunk recurrence
        new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
        # Drop the appended initial column to match original behavior
        states = new_states[:, :-1]

        # 4. Compute state-to-output conversion
        state_decay_out = torch.exp(A_cumsum)
        Y_off = torch.einsum('bclhn,bchpn,bhcl->bclhp',
                            Cb, states, state_decay_out)

        # Combine diagonal and off-diagonal terms and reshape back
        Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")

        return Y