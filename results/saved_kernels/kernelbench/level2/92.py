import torch
import torch.nn as nn
import triton
import triton.language as tl

# Improved Triton-based implementation that fuses GroupNorm statistics computation
# and the post-normalization pipeline (tanh -> hardswish -> residual add -> logsumexp).
# Tuned for NVIDIA A6000 (Ampere). Uses larger spatial tiles for the moments kernel and
# processes all channels in one block in the fused kernel when C is small (here C=64).
#
# Notes:
#  - All kernel launches expect contiguous NCHW tensors on CUDA.
#  - Uses a rational approximation for tanh (fast and numerically stable for this workload).
#  - Keeps GroupNorm's affine parameters in the PyTorch module to preserve training behavior.

@triton.jit
def _group_moments_kernel(
    x_ptr,            # pointer to conv output (N,C,H,W) flattened
    mean_ptr,         # pointer to output means (N * groups)
    invstd_ptr,       # pointer to output invstds (N * groups)
    N, C, H, W, groups, C_per_group, eps,
    BLOCK_HW: tl.constexpr,   # spatial tile size (HW)
    BLOCK_C: tl.constexpr     # channel inner tile
):
    # One program per (n, g)
    pid = tl.program_id(0)
    n = pid // groups
    g = pid % groups

    HW = H * W
    c_start = g * C_per_group

    # scalar accumulators in fp32
    s = tl.zeros([], dtype=tl.float32)
    ss = tl.zeros([], dtype=tl.float32)

    offs_hw = tl.arange(0, BLOCK_HW)  # [BLOCK_HW]
    offs_c = tl.arange(0, BLOCK_C)    # [BLOCK_C]

    # Iterate over spatial tiles (over HW) and channel sub-blocks within the group
    for hw_start in range(0, HW, BLOCK_HW):
        hw_idx = hw_start + offs_hw               # [BLOCK_HW]
        mask_hw = hw_idx < HW                      # [BLOCK_HW]

        for c_local_start in range(0, C_per_group, BLOCK_C):
            c_idx = c_start + c_local_start + offs_c   # [BLOCK_C]
            mask_c = c_idx < (c_start + C_per_group)   # [BLOCK_C]

            # offsets: n*C*HW + c_idx[:,None]*HW + hw_idx[None,:]
            offsets = n * (C * HW) + c_idx[:, None] * HW + hw_idx[None, :]
            mask = mask_c[:, None] & mask_hw[None, :]

            vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)  # [BLOCK_C, BLOCK_HW]
            # accumulate sums in fp32
            block_sum = tl.sum(vals)
            block_sumsq = tl.sum(vals * vals)
            s += block_sum
            ss += block_sumsq

    count_inv = 1.0 / (C_per_group * HW)
    mean = s * count_inv
    var = ss * count_inv - mean * mean
    invstd = 1.0 / tl.sqrt(var + eps)

    idx = n * groups + g
    tl.store(mean_ptr + idx, mean)
    tl.store(invstd_ptr + idx, invstd)


@triton.jit
def _fused_norm_tanh_hswish_res_logsumexp(
    x_conv_ptr,         # pointer to conv output (N,C,H,W) flattened
    mean_ptr,           # pointer to per-(N,groups) mean (N*groups)
    invstd_ptr,         # pointer to per-(N,groups) invstd (N*groups)
    channel2group_ptr,  # pointer to int32 array mapping channel -> group (C)
    weight_ptr,         # pointer to per-channel affine weight (C)
    bias_ptr,           # pointer to per-channel affine bias (C)
    out_ptr,            # pointer to output (N,1,H,W) flattened
    N, C, H, W, groups, C_per_group,
    BLOCK_C: tl.constexpr,  # channels per block
    BLOCK_W: tl.constexpr   # spatial width tile
):
    pid = tl.program_id(0)
    HW = H * W
    Wblocks = (W + BLOCK_W - 1) // BLOCK_W

    # decode pid -> (n, h, w_block)
    n = pid // (H * Wblocks)
    rem = pid % (H * Wblocks)
    h = rem // Wblocks
    w_block = rem % Wblocks
    w = w_block * BLOCK_W  # base w index

    offs_c = tl.arange(0, BLOCK_C)          # [BLOCK_C]
    offs_w = tl.arange(0, BLOCK_W)          # [BLOCK_W]
    w_idx = w + offs_w                       # [BLOCK_W]

    neg_inf = tl.full((BLOCK_W,), -1e20, dtype=tl.float32)
    cur_max = neg_inf                          # [BLOCK_W]
    sum_exp = tl.zeros((BLOCK_W,), dtype=tl.float32)

    # Iterate over channel blocks
    for c_start in range(0, C, BLOCK_C):
        c_idx = c_start + offs_c               # [BLOCK_C]
        mask_c = c_idx < C                     # [BLOCK_C]
        mask_w = w_idx < W                     # [BLOCK_W]
        mask = mask_c[:, None] & mask_w[None, :]  # [BLOCK_C, BLOCK_W]

        offsets = n * (C * HW) + c_idx[:, None] * HW + (h * W + w_idx)[None, :]

        # load conv values
        x_vals = tl.load(x_conv_ptr + offsets, mask=mask, other=0.0)  # [BLOCK_C, BLOCK_W]

        # load group indices and per-(n,group) stats
        group_idx = tl.load(channel2group_ptr + c_idx, mask=mask_c, other=0)  # [BLOCK_C] int32
        base = n * groups
        mean_ch = tl.load(mean_ptr + base + group_idx, mask=mask_c, other=0.0)   # [BLOCK_C]
        invstd_ch = tl.load(invstd_ptr + base + group_idx, mask=mask_c, other=1.0)  # [BLOCK_C]

        # affine params
        w_ch = tl.load(weight_ptr + c_idx, mask=mask_c, other=1.0)  # [BLOCK_C]
        b_ch = tl.load(bias_ptr + c_idx, mask=mask_c, other=0.0)    # [BLOCK_C]

        # per-(n,c) scale & shift
        scale_ch = invstd_ch * w_ch
        shift_ch = b_ch - mean_ch * scale_ch

        # broadcast
        scale_vals = scale_ch[:, None]
        shift_vals = shift_ch[:, None]

        # apply normalization (affine): x * scale + shift
        x_aff = x_vals * scale_vals + shift_vals

        # tanh rational approximation:
        # approx: tanh(x) ≈ x * (x^2 + 27) / (9*x^2 + 27)
        x2 = x_aff * x_aff
        approx = x_aff * (x2 + 27.0) / (9.0 * x2 + 27.0)
        t = tl.where(x_aff > 5.0, 1.0, tl.where(x_aff < -5.0, -1.0, approx))

        # Hardswish: x * relu6(x + 3) / 6
        z = t
        z_p3 = z + 3.0
        relu6 = tl.where(z_p3 <= 0.0, 0.0, tl.where(z_p3 >= 6.0, 6.0, z_p3))
        hsw = z * (relu6 / 6.0)

        # residual add
        res = x_vals + hsw  # [BLOCK_C, BLOCK_W]

        # mask invalid lanes as -inf for max computation
        res_masked = tl.where(mask, res, neg_inf)
        block_max = tl.max(res_masked, 0)  # [BLOCK_W]

        # compute exp(res - block_max) masked
        expv = tl.exp(res - block_max)
        expv = tl.where(mask, expv, 0.0)
        block_sum = tl.sum(expv, 0)  # [BLOCK_W]

        # numerically stable update
        new_max = tl.where(block_max > cur_max, block_max, cur_max)
        sum_exp = sum_exp * tl.exp(cur_max - new_max) + block_sum * tl.exp(block_max - new_max)
        cur_max = new_max

    out_val = cur_max + tl.log(sum_exp + 1e-20)  # [BLOCK_W]

    out_offsets = n * HW + h * W + w_idx  # [BLOCK_W]
    mask_w = w_idx < W
    tl.store(out_ptr + out_offsets, out_val, mask=mask_w)


# Python wrappers
def triton_compute_group_moments(x_conv: torch.Tensor, groups: int, eps: float):
    assert x_conv.is_cuda, "Input must be a CUDA tensor"
    x = x_conv.contiguous()
    N, C, H, W = x.shape
    C_per_group = C // groups

    mean = torch.empty((N * groups,), dtype=torch.float32, device=x.device)
    invstd = torch.empty((N * groups,), dtype=torch.float32, device=x.device)

    grid = (N * groups,)

    # Larger spatial tile to reduce iterations over HW; tuned for A6000.
    BLOCK_HW = 1024 if (H * W) >= 1024 else 512
    # inner channel tile: keep it moderate to utilize vector lanes without wasting
    BLOCK_C = C_per_group if C_per_group <= 64 else 64

    _group_moments_kernel[grid](
        x, mean, invstd,
        N, C, H, W, groups, C_per_group, eps,
        BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C
    )
    mean = mean.view(N, groups)
    invstd = invstd.view(N, groups)
    return mean, invstd


def triton_fused_postnorm_logsumexp(x_conv: torch.Tensor, mean: torch.Tensor, invstd: torch.Tensor,
                                    channel2group: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    assert x_conv.is_cuda and mean.is_cuda and invstd.is_cuda
    x = x_conv.contiguous()
    N, C, H, W = x.shape
    groups = mean.shape[1]
    C_per_group = C // groups

    out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)

    mean_flat = mean.contiguous().view(-1)
    invstd_flat = invstd.contiguous().view(-1)

    ch2g = channel2group.contiguous().to(torch.int32)
    w = weight.contiguous() if weight is not None else torch.ones((C,), device=x.device, dtype=torch.float32)
    b = bias.contiguous() if bias is not None else torch.zeros((C,), device=x.device, dtype=torch.float32)

    # Tiling tuned for small-to-medium channel dimensions (C=64 in this task).
    BLOCK_C = C if C <= 128 else 128
    # Spatial tile smaller than previous to improve latency/parallelism with many W blocks
    BLOCK_W = 16

    Wblocks = (W + BLOCK_W - 1) // BLOCK_W
    grid = (N * H * Wblocks,)

    _fused_norm_tanh_hswish_res_logsumexp[grid](
        x, mean_flat, invstd_flat, ch2g, w, b, out,
        N, C, H, W, groups, C_per_group,
        BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W
    )
    return out


class ModelNew(nn.Module):
    """
    Optimized Model:
      - Uses PyTorch Conv2d for convolution.
      - Uses Triton to compute GroupNorm moments (mean & invstd) with larger spatial tiles.
      - Uses a fused Triton kernel to apply normalization (with GroupNorm affine params),
        tanh -> hardswish -> residual add -> logsumexp across channel dimension.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Keep GroupNorm module parameters (weight & bias) but we will compute normalization manually.
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.groups = groups
        self.eps = eps
        # Precompute channel->group mapping buffer (int32)
        C_per_group = out_channels // groups
        ch2g = (torch.arange(out_channels, dtype=torch.int32) // C_per_group)
        # store on the module as a buffer (non-persistent)
        self.register_buffer("_channel2group_cpu", ch2g, persistent=False)

    def forward(self, x):
        # Convolution (PyTorch)
        x_conv = self.conv(x)  # (N, C, H, W)

        # Compute group-wise moments via Triton kernel
        mean, invstd = triton_compute_group_moments(x_conv, self.groups, self.eps)

        # Prepare per-channel mapping and affine params on device
        channel2group = self._channel2group_cpu.to(x_conv.device)
        weight = self.group_norm.weight if self.group_norm.weight is not None else torch.ones(x_conv.shape[1], device=x_conv.device, dtype=torch.float32)
        bias = self.group_norm.bias if self.group_norm.bias is not None else torch.zeros(x_conv.shape[1], device=x_conv.device, dtype=torch.float32)

        # Fused post-normalization kernel
        out = triton_fused_postnorm_logsumexp(x_conv, mean, invstd, channel2group, weight, bias)
        return out