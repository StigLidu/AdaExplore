import torch
import torch.nn as nn
import triton
import triton.language as tl

# Autotune configurations for the reduction kernel
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK": 256}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 512}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=2),
]


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=['S'])
@triton.jit
def gelu_avg_kernel(x_ptr, out_ptr, B, C, S, BLOCK: tl.constexpr):
    """
    For each pair (b, c) identified by program id pid in [0, B*C):
      - read the S spatial elements for that (b,c) from the flattened input
      - apply a fast GELU approximation: x * sigmoid(1.702 * x)
      - accumulate the sum over spatial elements
      - write the mean (sum / S) into out_ptr[pid]
    Arguments:
      x_ptr: pointer to flattened input tensor of size B*C*S (fp32)
      out_ptr: pointer to output tensor of size B*C (fp32)
      B, C, S: ints
      BLOCK: compile-time block size for the inner loop
    """
    pid = tl.program_id(0)  # one program per (b,c)
    # base offset in the flattened tensor for this (b,c)
    base = pid * S

    offs = tl.arange(0, BLOCK)
    acc = 0.0  # accumulator (scalar)

    # loop over spatial dimension in chunks of BLOCK
    for start in range(0, S, BLOCK):
        idx = base + start + offs  # indices into flattened x
        mask = (start + offs) < S
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # fast GELU approximation: x * sigmoid(1.702 * x)
        neg = -1.702 * vals
        exp = tl.exp(neg)
        sig = 1.0 / (1.0 + exp)
        outv = vals * sig
        acc += tl.sum(outv, axis=0)

    mean = acc / S
    tl.store(out_ptr + pid, mean)


def triton_gelu_global_avg(x: torch.Tensor):
    """
    x: tensor of shape (B, C, H, W), dtype float32, CUDA
    returns: tensor of shape (B, C), dtype float32 on same device
    """
    assert x.is_cuda, "Input must be on CUDA"
    assert x.dtype == torch.float32, "Only fp32 supported"
    B, C, H, W = x.shape
    S = H * W
    # flatten input to 1D contiguous tensor
    x_flat = x.contiguous().view(-1)

    out = torch.empty(B * C, device=x.device, dtype=x.dtype)

    grid = lambda meta: (B * C,)

    gelu_avg_kernel[grid](x_flat, out, B, C, S)
    return out.view(B, C)


class ModelNew(nn.Module):
    """
    New model that uses the native nn.Conv2d for the convolution,
    and a fused Triton kernel to compute GELU followed by global average pooling.
    This avoids creating a large intermediate tensor for the GELU result.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # x: (B, in_channels, H, W)
        x = self.conv(x)  # (B, out_channels, H_out, W_out)
        # fused GELU + global average over spatial dims
        x = triton_gelu_global_avg(x)  # (B, out_channels)
        return x


# keep helper functions matching original interface
batch_size = 128
in_channels = 8
out_channels = 64
height, width = 256, 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda().float()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]