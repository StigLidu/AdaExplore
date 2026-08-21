import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# Autotune configurations for the Triton kernels (wider search for Ampere)
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 2048}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 4096}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK": 8192}, num_warps=8, num_stages=3),
]

@triton.autotune(configs=AUTOTUNE_CONFIGS, key=["n_elements"])
@triton.jit
def _add_after_relu_kernel(
    a_ptr,      # input a (to be ReLUed inside kernel)
    b_ptr,      # input b (added after ReLU)
    out_ptr,    # output
    n_elements, # total number of elements
    BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements

    a_vals = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    b_vals = tl.load(b_ptr + offsets, mask=mask, other=0.0)

    # relu(a) + b
    relu_a = tl.where(a_vals > 0.0, a_vals, 0.0)
    res = relu_a + b_vals

    tl.store(out_ptr + offsets, res, mask=mask)

def triton_add_after_relu(a: torch.Tensor, b: torch.Tensor):
    """
    Fused operation: out = relu(a) + b
    Inputs must be CUDA float32 and same shape.
    Returns a new tensor.
    """
    assert a.is_cuda and b.is_cuda, "Tensors must be on CUDA."
    assert a.dtype == torch.float32 and b.dtype == torch.float32, "Only float32 supported."
    assert a.shape == b.shape, "Shapes must match."

    # Ensure contiguous for pointer arithmetic
    a_c = a.contiguous()
    b_c = b.contiguous()
    out = torch.empty_like(a_c)

    n_elements = a_c.numel()
    grid = lambda meta: ((n_elements + meta["BLOCK"] - 1) // meta["BLOCK"],)
    _add_after_relu_kernel[grid](a_c, b_c, out, n_elements)
    return out

class ChannelShuffle(nn.Module):
    """
    Use PyTorch's reshape/transposition which is typically efficient for this op.
    Falls back to contiguous at the end to present a standard memory layout for following conv.
    """
    def __init__(self, groups):
        super(ChannelShuffle, self).__init__()
        self.groups = groups

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        groups = self.groups
        if channels % groups != 0:
            raise ValueError("channels must be divisible by groups")
        channels_per_group = channels // groups
        # Reshape -> transpose -> contiguous
        x = x.view(batch_size, groups, channels_per_group, height, width)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, channels, height, width)
        return x

class ShuffleNetUnitNew(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3):
        """
        Optimized ShuffleNet unit:
          - Uses PyTorch conv/bn layers (leveraging cuDNN/Kernel drivers)
          - Uses an efficient ChannelShuffle implemented in PyTorch (reshape/transpose)
          - Fuses relu + add for the non-identity shortcut path via Triton kernel
          - Uses in-place relu + add for identity shortcut to avoid kernel launch and extra alloc
        """
        super(ShuffleNetUnitNew, self).__init__()
        assert out_channels % 4 == 0
        mid_channels = out_channels // 4

        # 1x1 group conv
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)

        # Depthwise 3x3
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, groups=mid_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)

        # 1x1 group conv
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.shuffle = ChannelShuffle(groups)

        # Shortcut
        if in_channels == out_channels:
            # Identity shortcut; keep empty sequential
            self.shortcut = nn.Sequential()
            self._is_identity = True
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            self._is_identity = False

    def forward(self, x):
        # conv1 -> bn -> relu
        out = self.conv1(x)
        out = self.bn1(out)
        # Use in-place relu where beneficial
        out = F.relu(out)

        # conv2 -> bn
        out = self.conv2(out)
        out = self.bn2(out)

        # channel shuffle (fast view/transpose)
        out = self.shuffle(out)

        # conv3 -> bn
        out = self.conv3(out)
        out = self.bn3(out)

        if self._is_identity:
            # For identity shortcut: do in-place ReLU followed by in-place add to avoid extra alloc and kernel launches
            # We use in-place operations to reduce memory traffic; this is safe for the forward pass here.
            out = out.relu_()
            out.add_(x)
            return out
        else:
            # For non-identity shortcut, fuse relu(out) + shortcut(x) using Triton to reduce memory traffic
            sc = self.shortcut(x)
            # triton_add_after_relu expects CUDA float32 contiguous tensors
            # Let the helper ensure contiguity and kernel launch
            out = triton_add_after_relu(out, sc)
            return out

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000, groups=3, stages_repeats=[3, 7, 3], stages_out_channels=[24, 240, 480, 960]):
        """
        Optimized ShuffleNet model:
          - Keeps convolutional primitives in PyTorch (highly optimized)
          - Uses ChannelShuffle implemented via reshape/transpose (very efficient)
          - Uses Triton to fuse ReLU + Add for non-identity shortcuts
          - Uses in-place ops for identity shortcuts to minimize memory traffic
        """
        super(ModelNew, self).__init__()

        self.conv1 = nn.Conv2d(3, stages_out_channels[0], kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(stages_out_channels[0])
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stage2 = self._make_stage(stages_out_channels[0], stages_out_channels[1], stages_repeats[0], groups)
        self.stage3 = self._make_stage(stages_out_channels[1], stages_out_channels[2], stages_repeats[1], groups)
        self.stage4 = self._make_stage(stages_out_channels[2], stages_out_channels[3], stages_repeats[2], groups)

        self.conv5 = nn.Conv2d(stages_out_channels[3], 1024, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn5 = nn.BatchNorm2d(1024)

        self.fc = nn.Linear(1024, num_classes)

    def _make_stage(self, in_channels, out_channels, repeats, groups):
        layers = []
        layers.append(ShuffleNetUnitNew(in_channels, out_channels, groups))
        for _ in range(1, repeats):
            layers.append(ShuffleNetUnitNew(out_channels, out_channels, groups))
        return nn.Sequential(*layers)

    def forward(self, x):
        # conv1 -> bn1 -> relu -> pool
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)

        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)

        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x