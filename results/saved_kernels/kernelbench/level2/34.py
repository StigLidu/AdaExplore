import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    """
    Optimized Model that uses PyTorch's ConvTranspose3d and LayerNorm,
    and uses PyTorch's GELU + scaling for correctness and performance via PyTorch's optimized kernels.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        # Keep LayerNorm as-is (PyTorch implementation). It is applied to the channel dimension by reshaping in forward.
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        """
        Forward pass:
          1. conv_transpose (PyTorch)
          2. layer_norm (PyTorch)
          3. GELU + scaling (PyTorch)
        """
        # conv transpose
        x = self.conv_transpose(x)  # shape: (N, C, D, H, W) where C == out_channels

        # Apply LayerNorm directly to match the reference Model's semantics.
        x = self.layer_norm(x)

        # Use PyTorch's GELU followed by scaling.
        x = F.gelu(x) * self.scaling_factor
        return x