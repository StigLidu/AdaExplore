import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.cuda.amp import autocast

# Enable TF32 on Ampere for faster matmuls where acceptable
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# NOTE: removed small custom Triton elementwise add kernel.
# We use in-place torch.add(..., out=...) for residual additions which
# leverages PyTorch's highly-tuned CUDA kernels and AMP/TF32 benefits.

# From https://github.com/karpathy/minGPT/blob/master/mingpt/model.py
class NewGELU(nn.Module):
    """
    Use PyTorch's fused GELU for efficiency.
    """
    def __init__(self):
        super(NewGELU, self).__init__()
    
    def forward(self, x):
        return F.gelu(x)

class CausalSelfAttention(nn.Module):
    """
    A vanilla multi-head masked self-attention layer with a projection at the end.
    Uses PyTorch's fused scaled_dot_product_attention under autocast for performance.
    """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd)
        # regularization
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # Compute qkv once and create views to avoid extra temporaries / copies.
        # qkv shape: (B, T, 3*C) -> (B, T, 3, nh, hs) -> permute to (3, B, nh, T, hs)
        qkv = self.c_attn(x)
        qkv = qkv.view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # these are views (no copy), shape (B, nh, T, hs)

        # Use fused scaled_dot_product_attention with causal mask.
        # Use explicit float16 autocast so PyTorch selects fast TF32/FP16 kernels on Ampere,
        # and avoid an unnecessary contiguous+view by using reshape().
        with autocast(dtype=torch.float16):
            att_out = F.scaled_dot_product_attention(
                q, k, v,
                None,
                self.attn_dropout.p if hasattr(self.attn_dropout, 'p') else 0.0,
                True
            )
            y = att_out.transpose(1, 2).reshape(B, T, C)
            # output projection
            y = self.resid_dropout(self.c_proj(y))
        return y

class Model(nn.Module):
    """ original Transformer block (kept for reference) """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(n_embd, 4 * n_embd),
            c_proj  = nn.Linear(4 * n_embd, n_embd),
            act     = NewGELU(),
            dropout = nn.Dropout(resid_pdrop),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x)))) # MLP forward

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlpf(self.ln_2(x))
        return x

# Optimized ModelNew: fuse residual additions using a Triton add kernel to reduce temporary allocations.
class ModelNew(nn.Module):
    """ Model with in-place residual additions for improved performance. """
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(n_embd, 4 * n_embd),
            c_proj  = nn.Linear(4 * n_embd, n_embd),
            act     = NewGELU(),
            dropout = nn.Dropout(resid_pdrop),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))

    def forward(self, x):
        # compute attention under autocast to leverage TF32/FP16 kernels on Ampere
        with autocast(dtype=torch.float16):
            att_out = self.attn(self.ln_1(x))
        # prefer gradient-safe addition during training; allow in-place fast path for inference only
        if not self.training and x.is_cuda:
            # inference fast path: in-place add without autograd
            with torch.no_grad():
                torch.add(x, att_out, out=x)
        else:
            x = x + att_out

        # compute mlp under autocast and add (with same training vs inference policy)
        with autocast(dtype=torch.float16):
            mlp_out = self.mlpf(self.ln_2(x))
        if not self.training and x.is_cuda:
            with torch.no_grad():
                torch.add(x, mlp_out, out=x)
        else:
            x = x + mlp_out
        return x

# constants and helper input functions preserved for compatibility
batch_size = 128
max_seqlen = 1024
seq_len = 512
n_embd = 768
n_head = 8
attn_pdrop = 0.0
resid_pdrop = 0.0

def get_inputs():
    # Note: the evaluation harness typically moves inputs to CUDA as needed.
    return [torch.rand(batch_size, seq_len, n_embd)]

def get_init_inputs():
    return [n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen]