import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# Autotune configurations expanded for Ampere (A6000) with additional warp choices
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK": 128},  num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 128},  num_warps=8, num_stages=2),
    triton.Config({"BLOCK": 256},  num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 256},  num_warps=8, num_stages=2),
    triton.Config({"BLOCK": 512},  num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 512},  num_warps=8, num_stages=2),
    triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=3),
]

@triton.autotune(configs=AUTOTUNE_CONFIGS, key=['n_elems', 'C_in', 'Kh', 'Kw'])
@triton.jit
def _conv_relu_maxpool_kernel(
    inp_ptr,        # input pointer (flattened N*C_in*H_pad*W_pad), padded on host
    weight_ptr,     # weight pointer (flattened C_out*C_in*Kh*Kw)
    bias_ptr,       # bias pointer (C_out) (use dummy tensor when no bias)
    out_ptr,        # output pointer (flattened N*C_out*Hp*Wp)
    N, C_in, H_pad, W_pad,  # input sizes AFTER padding
    C_out,                  # output channels
    Kh, Kw,                 # conv kernel size (expected 5,5)
    Hp, Wp,                 # pooled output spatial sizes
    n_elems,                # total number of output elements: N * C_out * Hp * Wp
    has_bias,               # int flag (0/1) indicating whether bias is valid
    BLOCK: tl.constexpr,
):
    """
    Fused convolution (valid, stride=1) + 2x2 max-pool (stride=2) + ReLU.
    Input tensor is padded on the host so per-access bounds checks are unnecessary.
    Each program computes BLOCK output elements (flattened index over N, C_out, Hp, Wp).
    We use a small tile over input channels (tile size = 8) to reuse loaded inputs/weights.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK
    offs = block_start + tl.arange(0, BLOCK)
    mask = offs < n_elems  # mask for valid outputs (used only for store/load of outputs/bias)

    # decode flattened output index -> n, c_out, hp, wp
    wp = offs % Wp
    tmp = offs // Wp
    hp = tmp % Hp
    tmp = tmp // Hp
    c_out = tmp % C_out
    n = tmp // C_out

    # compute top-left conv coordinates corresponding to pooled output
    h_conv_base = hp * 2
    w_conv_base = wp * 2

    # accumulators for each of the four pooled positions
    acc00 = tl.zeros([BLOCK], dtype=tl.float32)
    acc01 = tl.zeros([BLOCK], dtype=tl.float32)
    acc10 = tl.zeros([BLOCK], dtype=tl.float32)
    acc11 = tl.zeros([BLOCK], dtype=tl.float32)

    # Tile size for input channels - larger to improve reuse and reduce loop overhead
    TILE_C = 16

    # Iterate input-channel tiles outermost to amortize loop overhead and improve reuse
    ci0 = 0
    while ci0 < C_in:
        ci1 = ci0 + TILE_C
        if ci1 > C_in:
            ci1 = C_in
        # For each kernel spatial position, consume the current ci tile
        for kh in range(0, Kh):
            for kw in range(0, Kw):
                # compute input spatial coords base for this kernel offset (after padding, these are valid)
                h00 = h_conv_base + kh
                w00 = w_conv_base + kw
                h01 = h00
                w01 = w_conv_base + 1 + kw
                h10 = h_conv_base + 1 + kh
                w10 = w_conv_base + kw
                h11 = h_conv_base + 1 + kh
                w11 = w_conv_base + 1 + kw

                # For each ci in this tile, load inputs (coalesced across lanes) and weights
                for ci in range(ci0, ci1):
                    # weight index for current (c_out, ci, kh, kw):
                    # weight layout contiguous as (C_out, C_in, Kh, Kw)
                    widx = ((c_out * C_in + ci) * Kh + kh) * Kw + kw
                    w_val = tl.load(weight_ptr + widx, mask=mask, other=0.0)

                    # compute input index for this ci (padded input ensures valid loads)
                    base_ci = ((n * C_in + ci) * H_pad)
                    ind00 = (base_ci + h00) * W_pad + w00
                    ind01 = (base_ci + h01) * W_pad + w01
                    ind10 = (base_ci + h10) * W_pad + w10
                    ind11 = (base_ci + h11) * W_pad + w11

                    # Load inputs (host padding makes these accesses valid)
                    in00 = tl.load(inp_ptr + ind00, mask=mask, other=0.0)
                    in01 = tl.load(inp_ptr + ind01, mask=mask, other=0.0)
                    in10 = tl.load(inp_ptr + ind10, mask=mask, other=0.0)
                    in11 = tl.load(inp_ptr + ind11, mask=mask, other=0.0)

                    # accumulate
                    acc00 += in00 * w_val
                    acc01 += in01 * w_val
                    acc10 += in10 * w_val
                    acc11 += in11 * w_val

        ci0 = ci1

    # Add bias if present (bias is per c_out; tl.load masked by output mask)
    if has_bias != 0:
        b = tl.load(bias_ptr + c_out, mask=mask, other=0.0)
        acc00 += b
        acc01 += b
        acc10 += b
        acc11 += b

    # pairwise max reductions across 4 positions
    m0 = tl.where(acc00 > acc01, acc00, acc01)
    m1 = tl.where(acc10 > acc11, acc10, acc11)
    mout = tl.where(m0 > m1, m0, m1)

    # ReLU
    zero = tl.zeros_like(mout)
    mout_relu = tl.where(mout > 0.0, mout, zero)

    # Store results (masked to n_elems)
    tl.store(out_ptr + offs, mout_relu, mask=mask)


def triton_conv_relu_maxpool(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor = None):
    """
    Wrapper to call the Triton kernel implementing fused conv (valid, stride=1) +
    2x2 max-pool (stride=2) + ReLU.

    x: (N, C_in, H, W)
    weight: (C_out, C_in, Kh, Kw)
    bias: (C_out,) or None
    """
    assert x.is_cuda and x.dtype == torch.float32, "Input must be CUDA float32"
    assert weight.is_cuda and weight.dtype == torch.float32, "Weight must be CUDA float32"
    if bias is not None:
        assert bias.is_cuda and bias.dtype == torch.float32, "Bias must be CUDA float32"

    x = x.contiguous()
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()
        bias_ptr = bias
        has_bias = 1
    else:
        bias_ptr = torch.zeros(1, device=x.device, dtype=x.dtype)
        has_bias = 0

    N, C_in, H, W = x.shape
    C_out, C_in_w, Kh, Kw = weight.shape
    assert C_in == C_in_w, "Input channel mismatch"

    # conv output (valid) spatial dims
    Hc = H - Kh + 1
    Wc = W - Kw + 1
    # pooled spatial dims (2x2 kernel, stride 2)
    Hp = Hc // 2
    Wp = Wc // 2
    out = torch.empty((N, C_out, Hp, Wp), device=x.device, dtype=x.dtype)

    # Pad the input on the host so that all accesses used by the kernel are in-range.
    # We pad bottom by Kh and right by Kw to safely allow +1 offsets used by pooling and kernel edges.
    # This lets kernel loads be unmasked (except the final output mask).
    pad_right = Kw
    pad_bottom = Kh
    # F.pad takes (left, right, top, bottom) for the last two dims
    x_padded = F.pad(x, (0, pad_right, 0, pad_bottom))
    H_pad = H + pad_bottom
    W_pad = W + pad_right

    n_elems = N * C_out * Hp * Wp

    # Keep grid mapping so that the fastest varying offset corresponds to contiguous wp (already true)
    grid = lambda meta: ((n_elems + meta["BLOCK"] - 1) // meta["BLOCK"],)

    _conv_relu_maxpool_kernel[grid](
        x_padded, weight, bias_ptr, out,
        N, C_in, H_pad, W_pad,
        C_out,
        Kh, Kw,
        Hp, Wp,
        n_elems,
        has_bias,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        """
        LeNet-5 optimized: convolution + 2x2 maxpool + ReLU fused via Triton kernels.
        Linear layers kept as PyTorch modules to leverage cuBLAS.
        """
        super(ModelNew, self).__init__()
        # keep modules so parameters are registered
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)

        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes)

    def forward(self, x):
        # fused conv1 (conv -> 2x2 pool -> ReLU)
        x = triton_conv_relu_maxpool(x, self.conv1.weight, self.conv1.bias)
        # fused conv2
        x = triton_conv_relu_maxpool(x, self.conv2.weight, self.conv2.bias)

        # Flatten and fully connected layers
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# Keep helper functions to match original interface
batch_size = 4096
num_classes = 20

def get_inputs():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return [torch.rand(batch_size, 1, 32, 32, device=device, dtype=torch.float32)]

def get_init_inputs():
    return [num_classes]