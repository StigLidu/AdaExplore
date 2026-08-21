import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.cuda.amp import autocast

# Hardware/runtime knobs for Ampere (A6000)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


@triton.jit
def _relu_kernel(
    x_ptr,            # pointer to input/output tensor data (in-place)
    n_elements,       # total number of elements
    BLOCK_SIZE: tl.constexpr,
    VEC: tl.constexpr
):
    pid = tl.program_id(0)
    # Each program handles BLOCK_SIZE vectors of width VEC -> BLOCK_SIZE * VEC elements
    block_start = pid * BLOCK_SIZE * VEC
    # create a flat range for the elements this program will process
    offsets = block_start + tl.arange(0, BLOCK_SIZE * VEC)
    mask = offsets < n_elements

    # Load (assumes fp16 input when used); do compute in fp32 and write back fp16
    vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    vals_f32 = vals.to(tl.float32)
    out_f32 = tl.where(vals_f32 > 0.0, vals_f32, 0.0)
    out = out_f32.to(tl.float16)
    tl.store(x_ptr + offsets, out, mask=mask)


def triton_relu_inplace(x: torch.Tensor) -> torch.Tensor:
    """
    In-place ReLU using Triton. Works for CUDA tensors (fp16 or fp32).
    Falls back to torch.relu for CPU tensors or for small tensors where launch overhead dominates.
    """
    if not x.is_cuda:
        return torch.relu(x)

    # fast-path empty tensors
    if x.numel() == 0:
        return x

    # Ensure contiguous 1D view for the kernel (kernel expects contiguous layout)
    if not x.is_contiguous():
        x = x.contiguous()

    n = x.numel()

    # If the tensor is small, Triton launch overhead can dominate; use PyTorch's inplace relu.
    SMALL_TENSOR_THRESHOLD = 64 * 1024  # 64k elements (empirical)
    if n <= SMALL_TENSOR_THRESHOLD:
        return x.relu_()

    # Choose vector width and block size tuned for Ampere when using fp16.
    if x.dtype == torch.float16:
        VEC = 8
        BLOCK = 2048
    else:
        # Conservative settings for fp32 (still vectorized but smaller width)
        VEC = 4
        BLOCK = 1024

    elements_per_block = BLOCK * VEC
    grid = ((n + elements_per_block - 1) // elements_per_block,)

    _relu_kernel[grid](x, n, BLOCK_SIZE=BLOCK, VEC=VEC)
    return x


class ModelNew(nn.Module):
    """
    VGG19-like model optimized for Ampere (NVIDIA A6000).

    Optimizations:
      - Convert model weights and buffers to fp16 and channels-last on first CUDA forward.
      - Run the entire forward under autocast(fp16) when on CUDA to maximize Tensor Core utilization.
      - Remove no-op Dropout layers to reduce overhead.
      - Use a lightweight Triton in-place ReLU kernel for large classifier activations (works with fp16/fp32).
      - Enable TF32 and cudnn.benchmark for fixed-size inputs.
    """
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()

        # Feature extractor (Conv2d + ReLU + MaxPool)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 5
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Classifier as explicit layers (so we can apply Triton relu)
        self.fc1 = nn.Linear(512 * 7 * 7, 4096, bias=True)
        self.fc2 = nn.Linear(4096, 4096, bias=True)
        self.fc3 = nn.Linear(4096, num_classes, bias=True)

        # Flags to avoid repeated conversions
        self._converted_to_channels_last_and_half = False

    def forward(self, x):
        # If CUDA, convert model once to channels_last and fp16 to maximize Tensor Core utilization.
        if x.is_cuda and not self._converted_to_channels_last_and_half:
            # Convert parameters/buffers to fp16 and channels-last where applicable
            # (Done once to avoid repeated dtype/format changes.)
            self.to(dtype=torch.float16, memory_format=torch.channels_last)
            self._converted_to_channels_last_and_half = True

        # Ensure input layout matches model preference when on CUDA
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        else:
            x = x.contiguous()

        # Run entire model under autocast(fp16) when on CUDA to allow fp16 fused kernels.
        if x.is_cuda:
            with autocast(enabled=True, dtype=torch.float16):
                x = self.features(x)
                # features output is fp16; flatten stays in fp16
                x = torch.flatten(x, 1)

                x = self.fc1(x)
                # In-place Triton ReLU on large activation buffer (fp16)
                x = x.contiguous()
                triton_relu_inplace(x)

                x = self.fc2(x)
                x = x.contiguous()
                triton_relu_inplace(x)

                x = self.fc3(x)
            # cast logits back to fp32 for downstream compatibility
            x = x.float()
        else:
            # CPU path: keep everything in fp32 for accuracy/performance on CPU
            x = self.features(x)
            x = torch.flatten(x, 1)
            x = self.fc1(x)
            x = torch.relu(x)
            x = self.fc2(x)
            x = torch.relu(x)
            x = self.fc3(x)

        return x