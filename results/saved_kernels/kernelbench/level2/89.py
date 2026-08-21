import torch
import torch.nn as nn
import triton
import triton.language as tl

# Triton kernel to fuse:
# - softmax over channels (dim=1)
# - subtract per-channel bias
# - swish activation (sigmoid(x) * x)
# - reduce max over channels
#
# Assumptions:
# - Input tensor layout is contiguous N, C, D, H, W
# - C (channels) is small and known (we pass it as constexpr BLOCK_C)
# - The kernel launches one program per (n, block_of_spatial_positions)
#
# Kernel args:
# x_ptr: pointer to input (N, C, D, H, W) contiguous
# s_ptr: pointer to subtract vector length C
# out_ptr: pointer to output (N, D, H, W)
# B: batch size
# C: channels (must equal BLOCK_C at launch time)
# spatial: D*H*W
@triton.jit
def _fused_softmax_sub_swish_max_kernel(
    x_ptr,       # *fp32
    s_ptr,       # *fp32
    out_ptr,     # *fp32
    B,           # int32
    C,           # int32
    spatial,     # int32 (D*H*W)
    blocks_per_sample,  # int32: number of BLOCK_SPATIAL blocks per sample (computed on host)
    BLOCK_C: tl.constexpr,
    BLOCK_SPATIAL: tl.constexpr,
):
    pid = tl.program_id(0)  # program per (n, block_idx)
    # Compute which batch element and which spatial block this program handles
    n = pid // blocks_per_sample
    block = pid - n * blocks_per_sample
    start = block * BLOCK_SPATIAL  # starting spatial index for this block

    # Base pointer to channel 0 at this (n, start)
    # Layout: linear index for (n, c, d, h, w) is ((n*C + c)*spatial + spatial_idx)
    base_ptr = x_ptr + (n * C) * spatial + start

    offs_c = tl.arange(0, BLOCK_C)               # [0, 1, ..., BLOCK_C-1]
    offs_l = tl.arange(0, BLOCK_SPATIAL)         # [0, 1, ..., BLOCK_SPATIAL-1]

    # validity mask for spatial tail
    valid_l = (start + offs_l) < spatial         # shape (BLOCK_SPATIAL,)
    mask = valid_l[None, :]                      # broadcast to (BLOCK_C, BLOCK_SPATIAL) when loading ptrs

    # Build pointer matrix for a (BLOCK_C x BLOCK_SPATIAL) tile:
    # ptrs[i, j] points to channel i and spatial index start + j
    ptrs = base_ptr + offs_c[:, None] * spatial + offs_l[None, :]

    # Load tile of input values: shape (BLOCK_C, BLOCK_SPATIAL)
    # Use masked loads so tails are handled safely. Use a very negative 'other' so invalid entries
    # do not affect the softmax max computation (they act like -inf -> exp = 0).
    x_vals = tl.load(ptrs, mask=mask, other=-1e30)

    # Numerically stable softmax across channels for each spatial column
    max_x = tl.max(x_vals, 0)                 # shape (BLOCK_SPATIAL,)
    exp_vals = tl.exp(x_vals - max_x[None, :])  # broadcast subtract per-column max
    sum_exp = tl.sum(exp_vals, 0)             # shape (BLOCK_SPATIAL,)
    soft = exp_vals / sum_exp[None, :]        # shape (BLOCK_C, BLOCK_SPATIAL)

    # Load subtract vector (per-channel) once and reuse across the BLOCK_SPATIAL columns
    s_ptrs = s_ptr + offs_c
    s_vals = tl.load(s_ptrs)  # shape (BLOCK_C,)

    # Apply subtract, swish, then compute max across channels for each spatial column
    sub = soft - s_vals[:, None]              # broadcast subtract per-channel
    sig = 1.0 / (1.0 + tl.exp(-sub))
    val = sig * sub                           # shape (BLOCK_C, BLOCK_SPATIAL)

    out_vals = tl.max(val, 0)                 # shape (BLOCK_SPATIAL,)

    # Store the BLOCK_SPATIAL outputs for this (n, block)
    out_ptrs = out_ptr + n * spatial + start + offs_l
    tl.store(out_ptrs, out_vals, mask=valid_l)


@triton.jit
def _fused_softmax_sub_swish_max_kernel_fp16(
    x_ptr,       # *fp16 memory expected for inputs
    s_ptr,       # *fp16 memory expected for subtract
    out_ptr,     # *fp32 output
    B,           # int32
    C,           # int32
    spatial,     # int32 (D*H*W)
    blocks_per_sample,  # int32
    BLOCK_C: tl.constexpr,
    BLOCK_SPATIAL: tl.constexpr,
):
    """
    FP16 input variant:
      - loads inputs as fp16 (lower memory bandwidth)
      - casts to fp32 for reductions (max, exp, sum) for numeric stability
      - performs remaining arithmetic in fp32 and writes fp32 outputs
      - uses masked loads/stores for spatial tails
    """
    pid = tl.program_id(0)
    n = pid // blocks_per_sample
    block = pid - n * blocks_per_sample
    start = block * BLOCK_SPATIAL

    base_ptr = x_ptr + (n * C) * spatial + start

    offs_c = tl.arange(0, BLOCK_C)
    offs_l = tl.arange(0, BLOCK_SPATIAL)

    valid_l = (start + offs_l) < spatial
    mask = valid_l[None, :]

    ptrs = base_ptr + offs_c[:, None] * spatial + offs_l[None, :]

    # Load inputs as fp16 and promote to fp32 for reductions. Provide a large negative 'other' so masked
    # entries become very negative after casting and won't affect max/exp (they'll produce exp ~ 0).
    x_vals_f16 = tl.load(ptrs, mask=mask, other=-1e4, dtype=tl.float16)
    x_vals = tl.cast(x_vals_f16, tl.float32)  # shape (BLOCK_C, BLOCK_SPATIAL) in fp32

    # Numerically-stable softmax in fp32
    max_x = tl.max(x_vals, 0)                 # shape (BLOCK_SPATIAL,)
    exp_vals = tl.exp(x_vals - max_x[None, :])
    sum_exp = tl.sum(exp_vals, 0)
    soft = exp_vals / sum_exp[None, :]        # shape (BLOCK_C, BLOCK_SPATIAL) in fp32

    # Load subtract vector as fp16 and cast to fp32
    s_ptrs = s_ptr + offs_c
    s_vals_f16 = tl.load(s_ptrs, dtype=tl.float16)
    s_vals = tl.cast(s_vals_f16, tl.float32)  # shape (BLOCK_C,)

    # Apply subtract, swish, and reduce max in fp32
    sub = soft - s_vals[:, None]
    sig = 1.0 / (1.0 + tl.exp(-sub))
    val = sig * sub  # fp32

    out_vals = tl.max(val, 0)  # fp32 outputs

    out_ptrs = out_ptr + n * spatial + start + offs_l
    tl.store(out_ptrs, out_vals, mask=valid_l)


def triton_fused_softmax_sub_swish_max(x: torch.Tensor, subtract: torch.Tensor, use_fp16: bool = False) -> torch.Tensor:
    """
    Wrapper that launches the Triton kernel.

    Inputs:
      x: (B, C, D, H, W) contiguous CUDA tensor (float32 expected by default)
      subtract: (C,) CUDA tensor

    Keyword:
      use_fp16: if True, cast inputs to float16 and launch the fp16-optimized kernel
                (computes reductions in fp32 for stability). Output is returned as float32.

    Output:
      out: (B, D, H, W) CUDA float32 tensor
    """
    assert x.is_cuda and subtract.is_cuda, "Inputs must be CUDA tensors"
    B, C, D, H, W = x.shape
    spatial = D * H * W

    # Prepare tensors for kernel launch. If using fp16 path, cast inputs to half to reduce memory bandwidth.
    if use_fp16:
        x_launch = x.contiguous().half()
        subtract_launch = subtract.contiguous().half()
    else:
        assert x.dtype == torch.float32 and subtract.dtype == torch.float32, "Only float32 supported by the fp32 path"
        x_launch = x.contiguous()
        subtract_launch = subtract.contiguous()

    # Output is kept in float32 (so the rest of the model remains unchanged)
    out = torch.empty((B, D, H, W), device=x.device, dtype=torch.float32)

    # Increase spatial tile size for better coalescing; use masking in the kernel to handle tails safely.
    BLOCK_SPATIAL = 128
    blocks_per_sample = (spatial + BLOCK_SPATIAL - 1) // BLOCK_SPATIAL

    # Grid: one program per (n, spatial_block)
    grid = lambda meta: (B * blocks_per_sample,)

    # Launch the chosen kernel variant with BLOCK_C = C and BLOCK_SPATIAL as constexpr
    if use_fp16:
        _fused_softmax_sub_swish_max_kernel_fp16[grid](
            x_launch, subtract_launch, out,
            B, C, spatial, blocks_per_sample,
            BLOCK_C=C,
            BLOCK_SPATIAL=BLOCK_SPATIAL
        )
    else:
        _fused_softmax_sub_swish_max_kernel[grid](
            x_launch, subtract_launch, out,
            B, C, spatial, blocks_per_sample,
            BLOCK_C=C,
            BLOCK_SPATIAL=BLOCK_SPATIAL
        )
    return out


class ModelNew(nn.Module):
    """
    Optimized Model using Triton to fuse:
      - softmax (over channels) -> subtract per-channel -> swish -> max over channels
    The ConvTranspose3d and MaxPool3d are left as standard PyTorch ops.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        # subtraction parameter per channel (out_channels)
        self.subtract = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        # x: (B, C, D, H, W)
        # fused Triton kernel computes the remainder:
        # softmax across channels, subtract per-channel, swish, then max across channels
        return triton_fused_softmax_sub_swish_max(x, self.subtract)


# Recreate the original helper functions for inputs (kept for compatibility)
batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
pool_kernel_size = 2
pool_stride = 2
pool_padding = 0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding]