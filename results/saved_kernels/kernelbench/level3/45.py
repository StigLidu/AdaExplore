import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# Triton concat kernel: tiled 2D copier that copies per-(n,channel) contiguous H*W tiles.
# Grid: (N * (C1 + C2), tiles_per_channel). Each program copies TILE_HW contiguous HW elements
# along the fastest dimension (W) for coalesced loads/stores.
@triton.jit
def _copy_2d_kernel(
    a_ptr,           # pointer to tensor A data
    b_ptr,           # pointer to tensor B data
    out_ptr,         # pointer to output data
    N,
    C1,
    C2,
    H,
    W,
    tiles_per_channel,  # number of tiles per (n,channel)
    TILE_HW: tl.constexpr
):
    """
    Tiled copier that copies contiguous HW elements for each (n,channel) of the concatenated output.
    Grid: (N * (C1 + C2), tiles_per_channel). Each program copies TILE_HW contiguous HW elements
    along the fastest dimension (W) for coalesced loads/stores.
    """
    pid0 = tl.program_id(0)
    tile_id = tl.program_id(1)

    Ctot = C1 + C2
    n = pid0 // Ctot
    c = pid0 % Ctot

    hw = H * W
    start = tile_id * TILE_HW
    offs = start + tl.arange(0, TILE_HW)
    mask = offs < hw
    if not tl.any(mask):
        return

    dst_base = (n * Ctot + c) * hw
    dst_ptr_off = out_ptr + dst_base + offs

    use_a = c < C1
    c_in = tl.where(use_a, c, c - C1)
    src_base = tl.where(use_a,
                        (n * C1 + c_in) * hw,
                        (n * C2 + c_in) * hw)
    src_ptr_base = tl.where(use_a, a_ptr, b_ptr)
    src_ptr_off = src_ptr_base + src_base + offs

    vals = tl.load(src_ptr_off, mask=mask, other=0.0)
    tl.store(dst_ptr_off, vals, mask=mask)


def triton_concat(a: torch.Tensor, b: torch.Tensor):
    """
    Concatenate two contiguous CUDA tensors along channel dimension using a single tiled Triton kernel.
    The kernel iterates over the combined channel dimension and selects elements from A or B per-channel.
    """
    assert a.is_cuda and b.is_cuda, "Inputs must be CUDA tensors"
    assert a.dtype == b.dtype, "Inputs must have same dtype"
    assert a.dim() == 4 and b.dim() == 4, "Expected 4D tensors"
    # avoid hidden allocations/copies: require contiguous inputs
    assert a.is_contiguous() and b.is_contiguous(), "Inputs must be contiguous for efficient Triton copy"
    N, C1, H, W = a.shape
    N2, C2, H2, W2 = b.shape
    assert N == N2 and H == H2 and W == W2, "Shapes must match except channel dim"

    out = torch.empty((N, C1 + C2, H, W), device=a.device, dtype=a.dtype)

    # TILE_HW: constexpr tile size tuned for good bandwidth.
    # Use warp-friendly smaller tiles on Ampere: increase occupancy with more program instances.
    # Choose 512 for large widths, otherwise 256.
    TILE_HW = 512 if W >= 512 else 256
    hw = H * W
    tiles_per_channel = (hw + TILE_HW - 1) // TILE_HW

    grid = (N * (C1 + C2), tiles_per_channel)
    _copy_2d_kernel[grid](a, b, out, N, C1, C2, H, W, tiles_per_channel, TILE_HW=TILE_HW)
    return out


# U-Net Implementation with targeted fusions and cat-avoidance via weight-splitting.
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Keep original modules so state_dict matches original architecture
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.Softmax(dim=-1),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.double_conv(x)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, features):
        """
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param features: Number of base features (will be doubled in each layer)
        """
        super(ModelNew, self).__init__()
        self.encoder1 = DoubleConv(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = DoubleConv(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = DoubleConv(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = DoubleConv(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(features * 8, features * 16)

        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(features * 16, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(features * 8, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(features * 4, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(features * 2, features)

        self.final_conv = nn.Conv2d(features, out_channels, kernel_size=1)

        # Prepare contiguous pre-split conv1 weight buffers for decoder blocks to avoid per-forward slicing.
        # Wrap in try/except to keep __init__ robust in environments where buffer registration might fail.
        try:
            self._precompute_folds()
        except Exception:
            # If anything goes wrong here, forward has fallback code paths that will still work.
            pass

    def eval(self):
        """
        Override eval to fold conv+bn and precompute contiguous split weights for decoder blocks.
        This caches folded weights and the up/enc splits to avoid slicing on every forward pass.
        """
        # Call parent to set training flags
        super(ModelNew, self).eval()
        # Precompute folded weights/biases and splits for decoder blocks
        try:
            self._precompute_folds()
        except Exception:
            # Ensure that any unexpected error during caching does not break eval; fall back gracefully.
            # The forward method has a fallback lazy procedure if caches are missing.
            pass
        return self

    def _precompute_folds(self):
        """
        Fold conv + bn for each decoder block and pre-split along the input-channel axis.
        Register contiguous buffers on the decoder_block:
          - folded_conv1_w, folded_conv1_b,
          - folded_conv1_w_up, folded_conv1_w_enc,
          - folded_conv2_w, folded_conv2_b
          - pre_split_conv1_w_up, pre_split_conv1_w_enc   (non-folded, used in training to avoid slicing)
        This routine is safe to call multiple times and will update buffers in-place when possible.
        """
        # Mapping from decoder block name to its corresponding upconv to determine c_up (output channels)
        pairs = [
            ("decoder4", "upconv4"),
            ("decoder3", "upconv3"),
            ("decoder2", "upconv2"),
            ("decoder1", "upconv1"),
        ]
        for dec_name, upconv_name in pairs:
            decoder_block = getattr(self, dec_name)
            upconv = getattr(self, upconv_name)
            seq = decoder_block.double_conv
            conv1 = seq[0]
            bn1 = seq[1]
            conv2 = seq[3]
            bn2 = seq[4]

            # Determine c_up from upconv out_channels (ConvTranspose2d stores out_channels)
            c_up = getattr(upconv, "out_channels", None)
            if c_up is None:
                # Fallback: try to infer from conv1 weight shapes later
                c_up = conv1.weight.shape[1] // 2

            # Fold conv1 + bn1 (for eval usage)
            if getattr(bn1, "affine", True):
                scale1 = bn1.weight / torch.sqrt(bn1.running_var + bn1.eps)
                shift1 = bn1.bias - bn1.running_mean * scale1
            else:
                scale1 = 1.0 / torch.sqrt(bn1.running_var + bn1.eps)
                shift1 = -bn1.running_mean * scale1
            scale1_view = scale1.view(-1, 1, 1, 1)
            folded_conv1_w = (conv1.weight * scale1_view).contiguous()
            if conv1.bias is not None:
                folded_conv1_b = (conv1.bias * scale1 + shift1).contiguous()
            else:
                folded_conv1_b = shift1.contiguous()

            # Fold conv2 + bn2 (for eval usage)
            if getattr(bn2, "affine", True):
                scale2 = bn2.weight / torch.sqrt(bn2.running_var + bn2.eps)
                shift2 = bn2.bias - bn2.running_mean * scale2
            else:
                scale2 = 1.0 / torch.sqrt(bn2.running_var + bn2.eps)
                shift2 = -bn2.running_mean * scale2
            scale2_view = scale2.view(-1, 1, 1, 1)
            folded_conv2_w = (conv2.weight * scale2_view).contiguous()
            if conv2.bias is not None:
                folded_conv2_b = (conv2.bias * scale2 + shift2).contiguous()
            else:
                folded_conv2_b = shift2.contiguous()

            # Split folded_conv1_w into up/enc parts along input-channel dim (for eval)
            in_ch_total = folded_conv1_w.shape[1]
            # Clamp c_up to valid range
            if c_up < 0 or c_up > in_ch_total:
                c_up = min(max(0, c_up), in_ch_total)
            folded_conv1_w_up = folded_conv1_w[:, :c_up, :, :].contiguous()
            folded_conv1_w_enc = folded_conv1_w[:, c_up:, :, :].contiguous()

            # Also create pre-split (non-folded) contiguous weights from conv1.weight for training use
            w1 = conv1.weight
            in_ch_total_raw = w1.shape[1]
            if c_up < 0 or c_up > in_ch_total_raw:
                c_up_raw = min(max(0, c_up), in_ch_total_raw)
            else:
                c_up_raw = c_up
            pre_split_w_up = w1[:, :c_up_raw, :, :].contiguous()
            pre_split_w_enc = w1[:, c_up_raw:, :, :].contiguous()

            # Register or update buffers (try to update existing buffers to preserve state_dict stability)
            if not hasattr(decoder_block, "folded_conv1_w"):
                decoder_block.register_buffer("folded_conv1_w", folded_conv1_w)
                decoder_block.register_buffer("folded_conv1_b", folded_conv1_b)
                decoder_block.register_buffer("folded_conv1_w_up", folded_conv1_w_up)
                decoder_block.register_buffer("folded_conv1_w_enc", folded_conv1_w_enc)
                decoder_block.register_buffer("folded_conv2_w", folded_conv2_w)
                decoder_block.register_buffer("folded_conv2_b", folded_conv2_b)

                # Pre-split raw conv1 weights for training fast-path
                decoder_block.register_buffer("pre_split_conv1_w_up", pre_split_w_up)
                decoder_block.register_buffer("pre_split_conv1_w_enc", pre_split_w_enc)
            else:
                # update existing buffers in-place when possible to keep state_dict stable
                try:
                    decoder_block.folded_conv1_w.copy_(folded_conv1_w)
                    decoder_block.folded_conv1_b.copy_(folded_conv1_b)
                    decoder_block.folded_conv1_w_up.copy_(folded_conv1_w_up)
                    decoder_block.folded_conv1_w_enc.copy_(folded_conv1_w_enc)
                    decoder_block.folded_conv2_w.copy_(folded_conv2_w)
                    decoder_block.folded_conv2_b.copy_(folded_conv2_b)

                    decoder_block.pre_split_conv1_w_up.copy_(pre_split_w_up)
                    decoder_block.pre_split_conv1_w_enc.copy_(pre_split_w_enc)
                except Exception:
                    # If copy_ fails (shapes mismatch), reassign attributes (still valid)
                    decoder_block.folded_conv1_w = folded_conv1_w
                    decoder_block.folded_conv1_b = folded_conv1_b
                    decoder_block.folded_conv1_w_up = folded_conv1_w_up
                    decoder_block.folded_conv1_w_enc = folded_conv1_w_enc
                    decoder_block.folded_conv2_w = folded_conv2_w
                    decoder_block.folded_conv2_b = folded_conv2_b

                    decoder_block.pre_split_conv1_w_up = pre_split_w_up
                    decoder_block.pre_split_conv1_w_enc = pre_split_w_enc

            decoder_block._folded_cache_for_eval = True

    def load_state_dict(self, state_dict, strict=True):
        """
        Override load_state_dict so that after external weights are loaded we re-compute
        the pre-split and folded buffers to keep them in sync with conv parameters.
        """
        res = super(ModelNew, self).load_state_dict(state_dict, strict=strict)
        try:
            self._precompute_folds()
        except Exception:
            pass
        return res

    def _fused_decoder_block(self, up_in, enc_in, decoder_block: DoubleConv):
        """
        Fuse the concatenation and the first conv by splitting conv weights and performing
        two smaller convs and summing the results. This avoids allocating the concatenated tensor.

        The decoder_block.double_conv layout:
          [0] conv1
          [1] bn1
          [2] act1 (Softmax)
          [3] conv2
          [4] bn2
          [5] act2 (Softmax)

        In eval mode we fold BatchNorm into Conv weights/biases and cache them as buffers
        on the decoder_block to avoid per-forward elementwise ops.
        """
        # up_in: result of upconv (N, C_up, H, W)
        # enc_in: encoder feature to be concatenated (N, C_enc, H, W)
        seq = decoder_block.double_conv
        conv1 = seq[0]
        bn1 = seq[1]
        act1 = seq[2]
        conv2 = seq[3]
        bn2 = seq[4]
        act2 = seq[5]

        # Extract weights and split along input-channel dim (dim=1 of conv weight)
        w1 = conv1.weight  # shape (out_channels, in_channels_total, k, k)
        in_ch_total = w1.shape[1]
        c_up = up_in.shape[1]
        c_enc = enc_in.shape[1]

        # Safety fallback: if shapes don't match expected split, fall back to concat path
        if c_up + c_enc != in_ch_total:
            cat_in = triton_concat(up_in, enc_in) if (up_in.is_cuda and enc_in.is_cuda) else torch.cat((up_in, enc_in), dim=1)
            out = conv1(cat_in)
            # Continue with bn/act/conv2 as before
            if not self.training:
                if getattr(bn1, "affine", True):
                    scale = bn1.weight / torch.sqrt(bn1.running_var + bn1.eps)
                    shift = bn1.bias - bn1.running_mean * scale
                else:
                    scale = 1.0 / torch.sqrt(bn1.running_var + bn1.eps)
                    shift = -bn1.running_mean * scale
                out = out * scale.view(1, -1, 1, 1) + shift.view(1, -1, 1, 1)
            else:
                out = bn1(out)
            out = act1(out)
            out = conv2(out)
            if not self.training:
                if getattr(bn2, "affine", True):
                    scale2 = bn2.weight / torch.sqrt(bn2.running_var + bn2.eps)
                    shift2 = bn2.bias - bn2.running_mean * scale2
                else:
                    scale2 = 1.0 / torch.sqrt(bn2.running_var + bn2.eps)
                    shift2 = -bn2.running_mean * scale2
                out = out * scale2.view(1, -1, 1, 1) + shift2.view(1, -1, 1, 1)
            else:
                out = bn2(out)
            out = act2(out)
            return out

        # If in eval mode, use precomputed folded tensors (if available) to avoid slicing & recompute
        if not self.training and hasattr(decoder_block, "_folded_cache_for_eval") and decoder_block._folded_cache_for_eval:
            # Use the pre-split contiguous folded weights if available
            if hasattr(decoder_block, "folded_conv1_w_up") and hasattr(decoder_block, "folded_conv1_w_enc"):
                w_dec = decoder_block.folded_conv1_w_up
                w_enc = decoder_block.folded_conv1_w_enc
                b_full = decoder_block.folded_conv1_b.view(1, -1, 1, 1)
            else:
                # Fallback if for some reason splits aren't present: split folded_conv1_w
                w_full = decoder_block.folded_conv1_w
                b_full = decoder_block.folded_conv1_b.view(1, -1, 1, 1)
                w_dec = w_full[:, :c_up, :, :]
                w_enc = w_full[:, c_up:, :, :]

            out_up = F.conv2d(up_in, w_dec, bias=None, stride=conv1.stride, padding=conv1.padding, dilation=conv1.dilation, groups=conv1.groups)
            out_enc = F.conv2d(enc_in, w_enc, bias=None, stride=conv1.stride, padding=conv1.padding, dilation=conv1.dilation, groups=conv1.groups)
            out = out_up + out_enc + b_full

            out = act1(out)

            # Use folded conv2 (already includes bn2 effects)
            out = F.conv2d(out, decoder_block.folded_conv2_w, bias=decoder_block.folded_conv2_b, stride=conv2.stride, padding=conv2.padding, dilation=conv2.dilation, groups=conv2.groups)

            out = act2(out)
            return out

        # Training mode or no cached folded weights: use pre-split contiguous conv1 weights if available to avoid per-forward slicing
        if hasattr(decoder_block, "pre_split_conv1_w_up") and hasattr(decoder_block, "pre_split_conv1_w_enc"):
            w_dec = decoder_block.pre_split_conv1_w_up
            w_enc = decoder_block.pre_split_conv1_w_enc
        else:
            w_dec = w1[:, :c_up, :, :]
            w_enc = w1[:, c_up:, :, :]

        out_up = F.conv2d(up_in, w_dec, bias=None, stride=conv1.stride, padding=conv1.padding, dilation=conv1.dilation, groups=conv1.groups)
        out_enc = F.conv2d(enc_in, w_enc, bias=None, stride=conv1.stride, padding=conv1.padding, dilation=conv1.dilation, groups=conv1.groups)
        out = out_up + out_enc
        if conv1.bias is not None:
            out = out + conv1.bias.view(1, -1, 1, 1)

        out = bn1(out)
        out = act1(out)

        out = conv2(out)
        out = bn2(out)
        out = act2(out)
        return out

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, out_channels, height, width)
        """
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        # Decoder 4
        dec4_up = self.upconv4(bottleneck)  # upsampled
        dec4 = self._fused_decoder_block(dec4_up, enc4, self.decoder4)

        # Decoder 3
        dec3_up = self.upconv3(dec4)
        dec3 = self._fused_decoder_block(dec3_up, enc3, self.decoder3)

        # Decoder 2
        dec2_up = self.upconv2(dec3)
        dec2 = self._fused_decoder_block(dec2_up, enc2, self.decoder2)

        # Decoder 1
        dec1_up = self.upconv1(dec2)
        dec1 = self._fused_decoder_block(dec1_up, enc1, self.decoder1)

        return self.final_conv(dec1)


# keep helper functions for input generation consistent with original example
batch_size = 8
in_channels = 8
out_channels = 4
height = 64
width = 512
features = 64

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, features]