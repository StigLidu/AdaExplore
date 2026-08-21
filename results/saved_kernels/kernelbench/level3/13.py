import torch
import torch.nn as nn
import triton
import triton.language as tl

# Autotune configs for different block sizes
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_C": 32, "BLOCK_P": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_C": 32, "BLOCK_P": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_C": 16, "BLOCK_P": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_C": 16, "BLOCK_P": 256}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_C": 8, "BLOCK_P": 256}, num_warps=4, num_stages=2),
]


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=["N", "C", "H", "W", "OH", "OW"])
@triton.jit
def _bn_relu_avgpool_kernel(
    x_ptr,               # input pointer (N, C, H, W)
    gamma_ptr,           # scale (C,)
    beta_ptr,            # bias (C,)
    mean_ptr,            # mean (C,)
    var_ptr,             # var (C,)
    out_ptr,             # output pointer (N, C, OH, OW)
    N, C, H, W, OH, OW,  # sizes
    eps: tl.constexpr,   # eps for BN
    BLOCK_C: tl.constexpr, BLOCK_P: tl.constexpr
):
    # program ids
    pid_nc = tl.program_id(0)  # handles BLOCK_C combined (n,c) entries
    pid_p = tl.program_id(1)   # handles BLOCK_P output pixels

    # compute flattened (n * C + c) indices handled by this program
    base_nc = pid_nc * BLOCK_C
    offs_c = base_nc + tl.arange(0, BLOCK_C)  # shape [BLOCK_C]
    mask_nc = offs_c < (N * C)

    # derive n and c from flattened indices
    n_idx = offs_c // C          # shape [BLOCK_C]
    c_idx = offs_c % C           # shape [BLOCK_C]

    # load BN params for channels in this block
    gamma = tl.load(gamma_ptr + c_idx, mask=mask_nc, other=0.0)  # [BLOCK_C]
    beta = tl.load(beta_ptr + c_idx, mask=mask_nc, other=0.0)
    mean = tl.load(mean_ptr + c_idx, mask=mask_nc, other=0.0)
    var = tl.load(var_ptr + c_idx, mask=mask_nc, other=1.0)
    invstd = 1.0 / tl.sqrt(var + eps)  # [BLOCK_C]

    # spatial output positions
    base_p = pid_p * BLOCK_P
    offs_p = base_p + tl.arange(0, BLOCK_P)  # shape [BLOCK_P]
    mask_p = offs_p < (OH * OW)

    # compute oh, ow
    oh = offs_p // OW   # [BLOCK_P]
    ow = offs_p % OW    # [BLOCK_P]

    # broadcast to [BLOCK_C, BLOCK_P]
    n_idx_b = n_idx[:, None]     # [BC,1]
    c_idx_b = c_idx[:, None]     # [BC,1]
    oh_b = oh[None, :]           # [1,BP]
    ow_b = ow[None, :]           # [1,BP]

    # compute addresses for the 4 input positions corresponding to each output
    y0 = 2 * oh_b                # [BC, BP]
    y1 = y0 + 1
    x0 = 2 * ow_b
    x1 = x0 + 1

    # compute flat input indices: (((n*C + c) * H + y) * W + x)
    base_in = (n_idx_b * C + c_idx_b) * H  # [BC,1] * int -> [BC,1] but will broadcast
    addr00 = ((base_in + y0) * W + x0).to(tl.int32)   # [BC,BP]
    addr01 = ((base_in + y0) * W + x1).to(tl.int32)
    addr10 = ((base_in + y1) * W + x0).to(tl.int32)
    addr11 = ((base_in + y1) * W + x1).to(tl.int32)

    # mask for valid elements: channel valid and pixel valid and spatial bounds (y < H, x < W)
    mask_c_b = mask_nc[:, None]  # [BC,1]
    mask_p_b = mask_p[None, :]   # [1,BP]
    mask_xy = (y0 < H) & (x0 < W)  # inherently ensures y1,x1 also in bounds for even dims; still check
    mask_xy = mask_xy & (y1 < H) & (x1 < W)
    mask = mask_c_b & mask_p_b & mask_xy  # [BC,BP]

    # load input values (use other=0.0 for out-of-bounds)
    x00 = tl.load(x_ptr + addr00, mask=mask, other=0.0)
    x01 = tl.load(x_ptr + addr01, mask=mask, other=0.0)
    x10 = tl.load(x_ptr + addr10, mask=mask, other=0.0)
    x11 = tl.load(x_ptr + addr11, mask=mask, other=0.0)

    # apply BN: (x - mean) * invstd * gamma + beta
    mean_b = mean[:, None]
    invstd_b = invstd[:, None]
    gamma_b = gamma[:, None]
    beta_b = beta[:, None]

    v00 = (x00 - mean_b) * invstd_b * gamma_b + beta_b
    v01 = (x01 - mean_b) * invstd_b * gamma_b + beta_b
    v10 = (x10 - mean_b) * invstd_b * gamma_b + beta_b
    v11 = (x11 - mean_b) * invstd_b * gamma_b + beta_b

    # ReLU
    v00 = tl.maximum(v00, 0.0)
    v01 = tl.maximum(v01, 0.0)
    v10 = tl.maximum(v10, 0.0)
    v11 = tl.maximum(v11, 0.0)

    # average over 2x2
    out_val = (v00 + v01 + v10 + v11) * 0.25

    # compute output addresses: (((n*C + c) * OH + oh) * OW + ow)
    base_out = (n_idx_b * C + c_idx_b) * OH
    out_addr = ((base_out + oh_b) * OW + ow_b).to(tl.int32)  # [BC,BP]

    # store
    tl.store(out_ptr + out_addr, out_val, mask=mask)


def triton_bn_relu_avgpool(x: torch.Tensor, bn: nn.BatchNorm2d, eps: float):
    """
    Compute pooled = avgpool2x2(ReLU(BN(x))) using a Triton kernel.
    x: (N, C, H, W)
    returns pooled: (N, C, H//2, W//2)
    """
    assert x.is_cuda, "Input must be CUDA tensor"
    assert x.dtype == torch.float32, "Only float32 supported"
    N, C, H, W = x.shape
    assert H % 2 == 0 and W % 2 == 0, "H and W must be even"
    OH, OW = H // 2, W // 2

    x_contig = x.contiguous()

    # choose stats depending on bn.training
    if bn.training:
        # compute batch statistics
        mean = x_contig.mean(dim=(0, 2, 3)).contiguous()
        # unbiased=False to match PyTorch's BatchNorm running var computation for training stats
        var = x_contig.var(dim=(0, 2, 3), unbiased=False).contiguous()
    else:
        mean = bn.running_mean.contiguous()
        var = bn.running_var.contiguous()

    gamma = bn.weight.contiguous() if bn.weight is not None else torch.ones(C, device=x.device, dtype=x.dtype)
    beta = bn.bias.contiguous() if bn.bias is not None else torch.zeros(C, device=x.device, dtype=x.dtype)

    out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

    # Prepare grid
    # BLOCK_C and BLOCK_P are selected by autotuner; grid dims depend on them via meta in kernel launch
    grid = lambda meta: (
        (N * C + meta["BLOCK_C"] - 1) // meta["BLOCK_C"],
        (OH * OW + meta["BLOCK_P"] - 1) // meta["BLOCK_P"],
    )

    # Launch kernel
    _bn_relu_avgpool_kernel[grid](
        x_contig, gamma, beta, mean, var, out,
        N, C, H, W, OH, OW, eps
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        super(ModelNew, self).__init__()
        # Keep BN and Conv modules registered so parameters are in the state_dict
        self.bn = nn.BatchNorm2d(num_input_features)
        # We won't use nn.ReLU since ReLU is fused into the Triton kernel
        self.conv = nn.Conv2d(num_input_features, num_output_features, kernel_size=1, bias=False)

    def forward(self, x):
        # Fuse BatchNorm + ReLU + AvgPool(2) into Triton kernel to produce a reduced activation map,
        # then apply 1x1 convolution on the smaller tensor.
        pooled = triton_bn_relu_avgpool(x, self.bn, eps=self.bn.eps)
        out = self.conv(pooled)
        return out