import torch
import torch.nn as nn
import triton
import triton.language as tl

# Autotune configs for the single-matmul-with-bias kernel (used for h2o)
AUTOTUNE_MATMUL = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
]

# Autotune configs for the double-matmul (A1@B1 + A2@B2 + bias) kernel (used for fused i2h computation)
AUTOTUNE_MATMUL2 = [
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K1": 32, "BLOCK_K2": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K1": 32, "BLOCK_K2": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K1": 32, "BLOCK_K2": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K1": 32, "BLOCK_K2": 32}, num_warps=8, num_stages=3),
]


@triton.autotune(
    configs=AUTOTUNE_MATMUL,
    key=["M", "N", "K"],
)
@triton.jit
def _matmul_bias_kernel(
    A_ptr,  # (M, K)
    B_ptr,  # (K, N)
    C_ptr,  # (M, N)
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    bias_ptr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k = 0
    while k < K:
        a_ptrs = A_ptr + offs_m[:, None] * stride_am + (k + k_offsets)[None, :] * stride_ak
        b_ptrs = B_ptr + (k + k_offsets)[:, None] * stride_bk + offs_n[None, :] * stride_bn

        mask_a = (offs_m[:, None] < M) & ((k + k_offsets)[None, :] < K)
        mask_b = ((k + k_offsets)[:, None] < K) & (offs_n[None, :] < N)

        a_block = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b_block = tl.load(b_ptrs, mask=mask_b, other=0.0)

        prod = a_block[:, :, None] * b_block[None, :, :]
        acc += tl.sum(prod, axis=1)

        k += BLOCK_K

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask_c)


def triton_matmul_bias(A: torch.Tensor, B: torch.Tensor, bias: torch.Tensor = None):
    """
    Compute A @ B + bias where:
      A: (M, K) contiguous float32 CUDA
      B: (K, N) contiguous float32 CUDA
    Returns C: (M, N) float32 CUDA
    """
    assert A.is_cuda and B.is_cuda
    assert A.dtype == torch.float32 and B.dtype == torch.float32

    A = A.contiguous()
    B = B.contiguous()
    M, K = A.shape
    Kb, N = B.shape
    assert K == Kb

    if bias is None:
        bias_t = torch.zeros((N,), dtype=torch.float32, device=A.device)
    else:
        bias_t = bias.contiguous()

    C = torch.empty((M, N), dtype=torch.float32, device=A.device)

    stride_am = A.stride(0)
    stride_ak = A.stride(1)
    stride_bk = B.stride(0)
    stride_bn = B.stride(1)
    stride_cm = C.stride(0)
    stride_cn = C.stride(1)

    def grid(meta):
        return ((M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"],
                (N + meta["BLOCK_N"] - 1) // meta["BLOCK_N"])

    _matmul_bias_kernel[grid](
        A, B, C,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        bias_t
    )
    return C


# Double-matmul kernel: computes C = A1@B1 + A2@B2 + bias
@triton.autotune(
    configs=AUTOTUNE_MATMUL2,
    key=["M", "N", "K1", "K2"],
)
@triton.jit
def _matmul2_bias_kernel(
    A1_ptr,  # (M, K1)
    B1_ptr,  # (K1, N)
    A2_ptr,  # (M, K2)
    B2_ptr,  # (K2, N)
    C_ptr,   # (M, N)
    M, N, K1, K2,
    stride_a1m, stride_a1k,
    stride_b1k, stride_b1n,
    stride_a2m, stride_a2k,
    stride_b2k, stride_b2n,
    stride_cm, stride_cn,
    bias_ptr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K1: tl.constexpr, BLOCK_K2: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # loop over K1
    k = 0
    k_offsets1 = tl.arange(0, BLOCK_K1)
    while k < K1:
        a1_ptrs = A1_ptr + offs_m[:, None] * stride_a1m + (k + k_offsets1)[None, :] * stride_a1k
        b1_ptrs = B1_ptr + (k + k_offsets1)[:, None] * stride_b1k + offs_n[None, :] * stride_b1n

        mask_a1 = (offs_m[:, None] < M) & ((k + k_offsets1)[None, :] < K1)
        mask_b1 = ((k + k_offsets1)[:, None] < K1) & (offs_n[None, :] < N)

        a1_block = tl.load(a1_ptrs, mask=mask_a1, other=0.0)
        b1_block = tl.load(b1_ptrs, mask=mask_b1, other=0.0)

        prod1 = a1_block[:, :, None] * b1_block[None, :, :]
        acc += tl.sum(prod1, axis=1)

        k += BLOCK_K1

    # loop over K2
    k = 0
    k_offsets2 = tl.arange(0, BLOCK_K2)
    while k < K2:
        a2_ptrs = A2_ptr + offs_m[:, None] * stride_a2m + (k + k_offsets2)[None, :] * stride_a2k
        b2_ptrs = B2_ptr + (k + k_offsets2)[:, None] * stride_b2k + offs_n[None, :] * stride_b2n

        mask_a2 = (offs_m[:, None] < M) & ((k + k_offsets2)[None, :] < K2)
        mask_b2 = ((k + k_offsets2)[:, None] < K2) & (offs_n[None, :] < N)

        a2_block = tl.load(a2_ptrs, mask=mask_a2, other=0.0)
        b2_block = tl.load(b2_ptrs, mask=mask_b2, other=0.0)

        prod2 = a2_block[:, :, None] * b2_block[None, :, :]
        acc += tl.sum(prod2, axis=1)

        k += BLOCK_K2

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask_c)


def triton_matmul2_bias(A1: torch.Tensor, B1: torch.Tensor, A2: torch.Tensor, B2: torch.Tensor, bias: torch.Tensor = None):
    """
    Compute A1@B1 + A2@B2 + bias where:
      A1: (M, K1)
      B1: (K1, N)
      A2: (M, K2)
      B2: (K2, N)
    All tensors must be float32 CUDA. Returns (M, N).
    """
    assert A1.is_cuda and B1.is_cuda and A2.is_cuda and B2.is_cuda
    assert A1.dtype == torch.float32 and B1.dtype == torch.float32 and A2.dtype == torch.float32 and B2.dtype == torch.float32

    A1 = A1.contiguous()
    B1 = B1.contiguous()
    A2 = A2.contiguous()
    B2 = B2.contiguous()

    M, K1 = A1.shape
    K1b, N = B1.shape
    M2, K2 = A2.shape
    K2b, N2 = B2.shape

    assert K1 == K1b and M == M2 and K2 == K2b and N == N2

    if bias is None:
        bias_t = torch.zeros((N,), dtype=torch.float32, device=A1.device)
    else:
        bias_t = bias.contiguous()

    C = torch.empty((M, N), dtype=torch.float32, device=A1.device)

    stride_a1m = A1.stride(0)
    stride_a1k = A1.stride(1)
    stride_b1k = B1.stride(0)
    stride_b1n = B1.stride(1)

    stride_a2m = A2.stride(0)
    stride_a2k = A2.stride(1)
    stride_b2k = B2.stride(0)
    stride_b2n = B2.stride(1)

    stride_cm = C.stride(0)
    stride_cn = C.stride(1)

    def grid(meta):
        return ((M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"],
                (N + meta["BLOCK_N"] - 1) // meta["BLOCK_N"])

    _matmul2_bias_kernel[grid](
        A1, B1, A2, B2, C,
        M, N, K1, K2,
        stride_a1m, stride_a1k,
        stride_b1k, stride_b1n,
        stride_a2m, stride_a2k,
        stride_b2k, stride_b2n,
        stride_cm, stride_cn,
        bias_t
    )
    return C


class ModelNew(nn.Module):
    """
    Optimized Vanilla RNN:
      - Fuses the input->hidden computation as A1@B1 + A2@B2 + bias:
          x @ W_x.T  +  hidden_prev @ W_h.T  + bias  -> tanh
      - Uses a Triton single-matmul kernel for hidden->output.
      - Avoids re-transposing weights each forward by keeping transposed buffers and copying parameter data into them.
    This reduces memory allocations and kernel launch overhead and improves memory access patterns.
    """
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Keep linear layers as parameters for optimizer compatibility
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size, bias=True)
        self.h2o = nn.Linear(hidden_size, output_size, bias=True)

        # Create buffers to hold transposed weight slices to avoid reallocating transposes each forward.
        # These buffers will be moved together with the module during .to(device) or .cuda().
        # Initialize buffers from current parameter data shapes.
        Wx_t = self.i2h.weight.data[:, :input_size].t().contiguous()
        Wh_t = self.i2h.weight.data[:, input_size:].t().contiguous()
        Wout_t = self.h2o.weight.data.t().contiguous()

        self.register_buffer("W_i2h_x_t", Wx_t)
        self.register_buffer("W_i2h_h_t", Wh_t)
        self.register_buffer("W_h2o_t", Wout_t)

    def forward(self, x: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        """
        x: (seq_len, batch_size, input_size)
        h0: (batch_size, hidden_size)
        returns: (seq_len, batch_size, output_size)
        """
        assert x.dim() == 3
        seq_len, batch_size, input_size = x.shape
        assert input_size == self.input_size

        device = x.device
        # Ensure transposed weight buffers are on correct device and up-to-date.
        # Use copy_ to avoid reallocations when possible.
        # Note: .data is used to get raw parameter tensor even in training mode; this keeps buffers synced each forward.
        w_i2h = self.i2h.weight.data
        # slice shapes: (hidden, input) and (hidden, hidden) -> transpose -> (input, hidden) and (hidden, hidden)
        with torch.no_grad():
            # Resize/copy into buffers if shapes are same
            self.W_i2h_x_t = self.W_i2h_x_t.to(device)
            self.W_i2h_h_t = self.W_i2h_h_t.to(device)
            self.W_h2o_t = self.W_h2o_t.to(device)

            # Copy current parameter values into buffers (avoids reallocation)
            self.W_i2h_x_t.copy_(w_i2h[:, :self.input_size].t().contiguous())
            self.W_i2h_h_t.copy_(w_i2h[:, self.input_size:].t().contiguous())
            self.W_h2o_t.copy_(self.h2o.weight.data.t().contiguous())

        b_i2h = self.i2h.bias.to(device) if self.i2h.bias is not None else None
        b_h2o = self.h2o.bias.to(device) if self.h2o.bias is not None else None

        hidden = h0.to(device).contiguous()
        outputs = []

        # For each time step, compute:
        # hidden_lin = x_t @ Wx.T + hidden_prev @ Wh.T + bias  (fused in one Triton kernel)
        # hidden = tanh(hidden_lin)
        # out = hidden @ W_h2o.T + b_h2o
        # Batch the expensive input projection across the whole sequence:
        # x_flat: (seq_len*batch, input)  ;  W_i2h_x_t: (input, hidden)  -> produces (seq_len*batch, hidden)
        x_flat = x.contiguous().view(seq_len * batch_size, input_size)
        x_proj_flat = triton_matmul_bias(x_flat, self.W_i2h_x_t, b_i2h)  # bias incorporated here if present
        x_proj = x_proj_flat.view(seq_len, batch_size, self.hidden_size)

        # Recurrent loop: only do the small hidden @ Wh.T per step (Wh_t is (hidden, hidden)).
        # Using torch.matmul here avoids launching an extra Triton kernel for the small matmul.
        for t in range(seq_len):
            hidden_lin = x_proj[t] + hidden.matmul(self.W_i2h_h_t)
            hidden = torch.tanh(hidden_lin)
            # store hidden states; we'll project them to outputs in one batched call below
            outputs.append(hidden)

        # Batch the output projection for all timesteps at once to avoid seq_len small launches.
        hidden_all = torch.stack(outputs, dim=0)  # (seq_len, batch, hidden)
        hidden_flat = hidden_all.contiguous().view(seq_len * batch_size, self.hidden_size)
        out_flat = triton_matmul_bias(hidden_flat, self.W_h2o_t, b_h2o)  # (seq_len*batch, output)
        out = out_flat.view(seq_len, batch_size, self.output_size)
        return out