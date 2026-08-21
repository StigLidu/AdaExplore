import torch
import torch.nn as nn
import triton
import triton.language as tl

# Autotune configurations chosen for common block sizes on Ampere GPUs
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 2048}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 4096}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK": 8192}, num_warps=8, num_stages=3),
]


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=['N', 'HW', 'C'])
@triton.jit
def _min_double_tanh_kernel(x_ptr, out_ptr, N, C, H, W, HW, BLOCK: tl.constexpr):
    """
    For each (n, h, w) position, compute the minimum across channels and then apply
    tanh(tanh(min_val)) in-kernel to avoid extra CUDA kernel launches / memory traffic.

    x_ptr: pointer to flattened input tensor with layout (N, C, H, W)
    out_ptr: pointer to flattened output tensor with layout (N, 1, H, W)
    HW = H * W
    Each program handles a contiguous block of up to BLOCK spatial positions for one batch sample.
    Grid is (N, ceil(HW/BLOCK))
    """
    pid_n = tl.program_id(0)           # batch sample index
    pid_block = tl.program_id(1)       # which block of HW this program handles

    block_start = pid_block * BLOCK
    offs = block_start + tl.arange(0, BLOCK)
    mask = offs < HW

    # base pointer to start of this sample's data (channel-major blocks)
    base_x = x_ptr + pid_n * (C * HW)

    # initialize min with channel 0
    min_vals = tl.load(base_x + offs, mask=mask, other=1e9)

    # reduce over remaining channels
    c = 1
    while c < C:
        vals = tl.load(base_x + c * HW + offs, mask=mask, other=1e9)
        min_vals = tl.minimum(min_vals, vals)
        c += 1

    # Numerically-stable tanh using exp (inlined to avoid nested function):
    # tanh(x) = sign(x) * (1 - exp(-2*|x|)) / (1 + exp(-2*|x|))
    ax = tl.abs(min_vals)
    e = tl.exp(-2.0 * ax)
    y = (1.0 - e) / (1.0 + e)
    t1 = tl.where(min_vals >= 0.0, y, -y)

    # apply tanh again to t1
    ax2 = tl.abs(t1)
    e2 = tl.exp(-2.0 * ax2)
    y2 = (1.0 - e2) / (1.0 + e2)
    t2 = tl.where(t1 >= 0.0, y2, -y2)

    # store result into output (layout (N, HW) flattened, with an implicit channel of size 1)
    base_out = out_ptr + pid_n * HW
    tl.store(base_out + offs, t2, mask=mask)


def triton_min_double_tanh(x: torch.Tensor) -> torch.Tensor:
    """
    Wrapper that computes min over channels and applies tanh(tanh(.)) using Triton.
    Input: x (N, C, H, W), float32, CUDA
    Output: (N, 1, H, W), float32, CUDA
    """
    assert x.is_cuda, "Input must be on CUDA"
    assert x.dtype == torch.float32, "Only float32 is supported"

    x = x.contiguous()
    N, C, H, W = x.shape
    HW = H * W

    out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)

    x_flat = x.view(-1)
    out_flat = out.view(-1)

    def grid(meta):
        return (N, (HW + meta['BLOCK'] - 1) // meta['BLOCK'])

    _min_double_tanh_kernel[grid](x_flat, out_flat, N, C, H, W, HW)
    return out


class ModelNew(nn.Module):
    """
    Optimized model:
      - Use PyTorch's Conv2d for convolution (cuDNN-optimized).
      - Use a Triton kernel to compute min over channels and apply tanh twice in-kernel.
      - This fusion reduces intermediate memory traffic and kernel launches.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_out = self.conv(x)                          # (N, C, H, W)
        reduced = triton_min_double_tanh(conv_out)       # (N, 1, H, W)
        return reduced


# Keep helper functions/constants for compatibility with harness
batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda().float()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]