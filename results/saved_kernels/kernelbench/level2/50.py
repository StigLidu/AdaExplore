import torch
import torch.nn as nn
import triton
import triton.language as tl

# Fused Triton kernel that computes ConvTranspose3d (stride=2, generic padding and kernel size),
# followed by elementwise scale1 (applied before pooling), 3D AvgPool with kernel=2 (stride=2),
# add per-channel bias (post-pool), and final scale2.
#
# This kernel computes outputs at the pooled resolution directly (i.e., it computes the average
# of the 2x2x2 high-resolution conv-transpose outputs without materializing the high-res tensor),
# thereby reducing memory traffic.
#
# Assumptions / Notes:
# - stride is assumed to be 2 (as in the provided model). The kernel uses bit tests for divisibility.
# - weight layout: (Cin, Cout, Kd, Kh, Kw) as in nn.ConvTranspose3d
# - conv_bias is the bias of the ConvTranspose3d (can be None; pass a tensor or None accordingly).
# - post_bias is the Model.bias parameter (shape [Cout] or [Cout,1,1,1] flattened to [Cout])
#
# Kernel parameters that are constexpr must be known at compile-time (BLOCK).
# Many loop bounds are small (kernel_size=3, stride=2), so inner loops are unrolled.

@triton.jit
def _trconv3d_pool_fused_kernel(
    x_ptr,           # input tensor pointer (N, Cin, D_in, H_in, W_in)
    w_ptr,           # weight pointer (Cin, Cout, Kd, Kh, Kw) contiguous
    conv_b_ptr,      # conv transpose bias pointer (length Cout) or 0 ptr if none (use has_conv_bias flag)
    out_ptr,         # output pointer (N, Cout, D_out_p, H_out_p, W_out_p)
    scale1_ptr,      # 0-dim tensor pointer (scale1)
    scale2_ptr,      # 0-dim tensor pointer (scale2)
    post_bias_ptr,   # per-output-channel bias pointer (length Cout)
    N, Cin, D_in, H_in, W_in,
    Cout, Kd, Kh, Kw,
    pad_d, pad_h, pad_w,
    stride,          # assumed 2
    D_out_conv, H_out_conv, W_out_conv,   # high-res conv-transpose output dims
    D_out_p, H_out_p, W_out_p,            # pooled output dims (floor(D_out_conv/2) etc)
    has_conv_bias,   # 1 if conv_bias exists else 0
    BLOCK: tl.constexpr
):
    pid_n = tl.program_id(0)   # batch index
    pid_cout = tl.program_id(1)  # output channel index
    blk = tl.program_id(2)     # block index over pooled spatial locations

    # offsets within this block (0..BLOCK-1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    spatial_size = D_out_p * H_out_p * W_out_p
    mask_spatial = offs < spatial_size  # valid pooled output positions

    # compute pooled coordinates (d_p, h_p, w_p) for each offset
    hw_p = H_out_p * W_out_p
    d_p = offs // hw_p
    rem = offs - d_p * hw_p
    h_p = rem // W_out_p
    w_p = rem - h_p * W_out_p

    # We'll accumulate the sum of conv inputs contributions for each pooled output element.
    acc = tl.zeros([BLOCK], dtype=tl.float32)

    # Precompute some stride multipliers for index arithmetic
    HW_in = H_in * W_in
    DHW_in = D_in * HW_in
    DHW_out_conv = H_out_conv * W_out_conv  # for conv output indexing if needed

    # For per-input-channel base offsets dependent on n and in_c
    # We'll iterate over input channels and kernel positions. For each combination,
    # handle the 8 high-res positions (t_d,t_h,t_w in {0,1}) that compose a pooled voxel.
    inv8 = 1.0 / 8.0

    # Convert small ints to Python ints for loops (Triton supports loops over Python ints)
    kd_max = Kd
    kh_max = Kh
    kw_max = Kw
    cin_max = Cin

    # For indexing into weight: linear index formula:
    # idx_w = (((in_c * Cout + pid_cout) * Kd + kd) * Kh + kh) * Kw + kw
    # We'll compute base per in_c: base_w_ic = (in_c * Cout + pid_cout) * Kd * Kh * Kw
    k_block = Kd * Kh * Kw

    for in_c in range(cin_max):
        # base offsets
        base_input_nc = (pid_n * Cin + in_c) * D_in * HW_in  # scalar
        base_w_ic = (in_c * Cout + pid_cout) * k_block

        for kd in range(kd_max):
            for kh in range(kh_max):
                for kw in range(kw_max):
                    # weight scalar for this in_c -> pid_cout and kernel pos
                    w_idx = base_w_ic + (kd * Kh + kh) * Kw + kw
                    w_val = tl.load(w_ptr + w_idx)  # scalar broadcastable

                    # iterate over the 8 high-res offsets (t_d, t_h, t_w)
                    # Unroll manually
                    # t = (0,0,0)
                    od = d_p * 2 + 0
                    oh = h_p * 2 + 0
                    ow = w_p * 2 + 0
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    # check divisibility by stride (stride==2) and bounds
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

                    # t = (0,0,1)
                    od = d_p * 2 + 0
                    oh = h_p * 2 + 0
                    ow = w_p * 2 + 1
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

                    # t = (0,1,0)
                    od = d_p * 2 + 0
                    oh = h_p * 2 + 1
                    ow = w_p * 2 + 0
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

                    # t = (0,1,1)
                    od = d_p * 2 + 0
                    oh = h_p * 2 + 1
                    ow = w_p * 2 + 1
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

                    # t = (1,0,0)
                    od = d_p * 2 + 1
                    oh = h_p * 2 + 0
                    ow = w_p * 2 + 0
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

                    # t = (1,0,1)
                    od = d_p * 2 + 1
                    oh = h_p * 2 + 0
                    ow = w_p * 2 + 1
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

                    # t = (1,1,0)
                    od = d_p * 2 + 1
                    oh = h_p * 2 + 1
                    ow = w_p * 2 + 0
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

                    # t = (1,1,1)
                    od = d_p * 2 + 1
                    oh = h_p * 2 + 1
                    ow = w_p * 2 + 1
                    id_num = od + pad_d - kd
                    ih_num = oh + pad_h - kh
                    iw_num = ow + pad_w - kw
                    mask_id = (id_num >= 0) & ((id_num & 1) == 0)
                    mask_ih = (ih_num >= 0) & ((ih_num & 1) == 0)
                    mask_iw = (iw_num >= 0) & ((iw_num & 1) == 0)
                    mask_all = mask_spatial & mask_id & mask_ih & mask_iw

                    id = id_num // 2
                    ih = ih_num // 2
                    iw = iw_num // 2

                    linear_idx = base_input_nc + id * HW_in + ih * W_in + iw
                    vals = tl.load(x_ptr + linear_idx, mask=mask_all, other=0.0)
                    acc += vals * w_val

    # At this point acc holds the sum of input*weights contributions across all in_channels and kernel positions,
    # summed over the corresponding high-res positions that map to each pooled output (i.e., sum_inputs_total).
    # Now we must compute:
    # avg_inputs = acc * (1/8)
    # then add conv_bias (which was added per high-res output before scale1), but after averaging conv_bias remains conv_bias.
    # Then multiply by scale1 (scale applied before pooling), then add post-pool bias, then multiply by scale2.
    scale1 = tl.load(scale1_ptr)
    scale2 = tl.load(scale2_ptr)
    post_bias = tl.load(post_bias_ptr + pid_cout)  # per-channel post-pool bias

    # conv bias handling: if present, add conv bias (not divided by 8)
    if has_conv_bias:
        conv_bias = tl.load(conv_b_ptr + pid_cout)
    else:
        conv_bias = 0.0

    avg_inputs = acc * inv8
    # apply conv bias (per-channel) and scale1
    out_vals = (avg_inputs + conv_bias) * scale1
    # add post-pool bias
    out_vals = out_vals + post_bias
    # final scaling
    out_vals = out_vals * scale2

    # compute output base index for storing: ((n * Cout + pid_cout) * D_out_p * H_out_p * W_out_p) + offs
    out_base = (pid_n * Cout + pid_cout) * (D_out_p * H_out_p * W_out_p)
    out_idx = out_base + offs

    # store with spatial mask
    tl.store(out_ptr + out_idx, out_vals, mask=mask_spatial)


def fused_trconv3d_pool(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_bias: torch.Tensor,
    scale1: torch.Tensor,
    post_bias: torch.Tensor,
    scale2: torch.Tensor,
    padding,
    stride=2,
    BLOCK=128
):
    """
    Wrapper to launch the Triton fused ConvTranspose3d + avgpool + bias + scalings kernel.
    x: (N, Cin, D_in, H_in, W_in)
    weight: (Cin, Cout, Kd, Kh, Kw)
    conv_bias: (Cout,) or None
    post_bias: (Cout,) per-channel bias added after pooling
    scale1, scale2: 0-dim tensors
    padding: tuple (pad_d, pad_h, pad_w)
    stride: int (assumed 2)
    """
    assert x.is_cuda and weight.is_cuda and post_bias.is_cuda and scale1.is_cuda and scale2.is_cuda, "All tensors must be CUDA tensors."
    assert x.dtype == torch.float32 and weight.dtype == torch.float32, "Only float32 supported."

    N, Cin, D_in, H_in, W_in = x.shape
    Cin_w, Cout, Kd, Kh, Kw = weight.shape
    assert Cin == Cin_w, "Mismatch between input channels and weight."
    pad_d, pad_h, pad_w = padding

    # Compute high-res conv-transpose output dims
    # output = (input - 1) * stride - 2*padding + kernel_size
    D_out_conv = (D_in - 1) * stride - 2 * pad_d + Kd
    H_out_conv = (H_in - 1) * stride - 2 * pad_h + Kh
    W_out_conv = (W_in - 1) * stride - 2 * pad_w + Kw

    # Pooled output dims after AvgPool3d(kernel_size=2)
    D_out_p = D_out_conv // 2
    H_out_p = H_out_conv // 2
    W_out_p = W_out_conv // 2

    x = x.contiguous()
    weight = weight.contiguous()
    post_bias = post_bias.contiguous().view(-1)
    scale1 = scale1.contiguous()
    scale2 = scale2.contiguous()

    out = torch.empty((N, Cout, D_out_p, H_out_p, W_out_p), device=x.device, dtype=x.dtype)

    spatial_size = D_out_p * H_out_p * W_out_p
    num_blocks = (spatial_size + BLOCK - 1) // BLOCK
    grid = (N, Cout, num_blocks)

    has_conv_bias = 1 if (conv_bias is not None) else 0
    conv_b_ptr = conv_bias.contiguous() if conv_bias is not None else torch.empty((1,), device=x.device, dtype=x.dtype)

    _trconv3d_pool_fused_kernel[grid](
        x, weight, conv_b_ptr, out, scale1, scale2, post_bias,
        N, Cin, D_in, H_in, W_in,
        Cout, Kd, Kh, Kw,
        pad_d, pad_h, pad_w,
        stride,
        D_out_conv, H_out_conv, W_out_conv,
        D_out_p, H_out_p, W_out_p,
        has_conv_bias,
        BLOCK=BLOCK
    )

    return out


class ModelNew(nn.Module):
    """
    Optimized model that replaces the PyTorch forward path by a fused Triton kernel that
    computes ConvTranspose3d (stride=2) followed by scale1, 3D AvgPool(kernel=2,stride=2),
    adding per-channel bias, and final scaling. The ConvTranspose3d parameters are stored
    in an nn.ConvTranspose3d module (for easy initialization), but the forward uses Triton.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super(ModelNew, self).__init__()
        # keep conv params for initialization and storage; forward uses fused Triton implementation
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        # user-level scales and biases (preserve original semantics)
        self.scale1 = nn.Parameter(torch.tensor(scale1, dtype=torch.float32))
        self.scale2 = nn.Parameter(torch.tensor(scale2, dtype=torch.float32))
        # post-pool bias (same as original)
        self.bias = nn.Parameter(torch.randn(bias_shape, dtype=torch.float32))

    def forward(self, x):
        # Use fused Triton kernel: pass conv weight and conv bias so we reproduce conv_transpose behavior
        weight = self.conv_transpose.weight
        conv_bias = self.conv_transpose.bias if self.conv_transpose.bias is not None else None
        # post-pool bias flattened per-channel
        post_bias = self.bias.view(self.bias.shape[0])
        # padding as tuple
        # ConvTranspose3d in our model uses symmetric padding on all dims
        pad = (self.conv_transpose.padding[0], self.conv_transpose.padding[1], self.conv_transpose.padding[2])
        return fused_trconv3d_pool(x, weight, conv_bias, self.scale1, post_bias, self.scale2, pad, stride=2, BLOCK=128)


# Keep compatibility helper variables and functions
batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
scale1 = 0.5
scale2 = 1.0
bias_shape = (out_channels, 1, 1, 1)


def get_inputs():
    # Return CUDA tensor to be consistent with fused kernel requirement
    return [torch.rand(batch_size, in_channels, depth, height, width).cuda().float()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape]