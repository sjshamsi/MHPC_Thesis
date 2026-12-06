"""Configurable copy of Walrus's space block (spatial_blocks/full_attention.py).

With the settings weights="original", block_input="rms_group_norm",
ff_activation="swiglu", qk_norm="layernorm", use_residual=True and
use_layer_scale=True it computes exactly what FullAttention computes, and it
uses the same attribute names, so FullAttention's state_dict loads into it
(tested in u1_experiment/tests/). The other settings give the experiment's
variants; see u1_experiment/PLAN.md, sections 4.2 and 8.1.
"""

import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath

from walrus.models.shared_utils.lr_rope_temporary import (
    RotaryEmbedding,
    apply_rotary_emb,
)
from walrus.models.spatial_blocks.full_attention import SwiGLU
from walrus.models.u1.layers import (
    RadialTanh,
    apply_layer_scale_init,
    make_block_input,
    make_linear,
    make_qk_norm,
)


def make_ff_activation(kind):
    """The feed-forward nonlinearity, on channels-last tensors."""
    if kind == "swiglu":
        return SwiGLU()
    if kind == "radial_tanh":
        return RadialTanh(channel_dim=-1)
    if kind == "elementwise_tanh":
        return nn.Tanh()
    raise ValueError(f"unknown ff_activation {kind!r}")


class U1FullAttention(nn.Module):
    def __init__(
        self,
        hidden_dim=768,
        mlp_dim=None,
        num_heads=12,
        drop_path=0.0,
        layer_scale_init_value=1e-6,
        bias_type="rel",
        max_d=3,
        weight_tied_axes=True,
        gradient_checkpointing=False,
        norm_layer=None,
        weights="u1",
        block_input="radial_tanh",
        ff_activation="radial_tanh",
        qk_norm="head_rms",
        use_residual=False,
        use_layer_scale=False,
        init_sigma_w=1.0,
    ):
        # bias_type, max_d, weight_tied_axes, gradient_checkpointing and norm_layer
        # are accepted because SpaceTimeSplitBlock and the configs pass them;
        # FullAttention ignores them too (it always uses RoPE).
        super().__init__()
        self.mlp_dim = mlp_dim or hidden_dim * 4
        if self.mlp_dim % 2 != 0:
            raise ValueError(f"mlp_dim must be even, got {self.mlp_dim}")
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim {hidden_dim} not divisible by {num_heads} heads")
        head_dim = hidden_dim // num_heads
        if weights == "u1" and head_dim % 8 != 0:
            # RoPE rotates head_dim // 4 channels per axis; pairs stay whole only
            # if that is even. Example: head_dim 32 -> 8 per axis, fine; 26 -> 6.5, not.
            raise ValueError(f"U(1) blocks need head_dim divisible by 8, got {head_dim}")
        if use_layer_scale and not use_residual:
            raise ValueError("layer-scale without a residual would kill the signal")

        self.num_heads = num_heads
        self.use_residual = use_residual
        self.weights = weights

        self.norm1 = make_block_input(block_input, hidden_dim, num_heads)

        # One fused projection for FF, Q, K and V, split afterwards.
        # Example at hidden 512, mlp 768: 512 -> 768 + 512 + 512 + 512 = 2304.
        self.fused_dims = (self.mlp_dim, hidden_dim, hidden_dim, hidden_dim)
        self.fused_ff_qkv = make_linear(
            weights, hidden_dim, sum(self.fused_dims), sigma_w=init_sigma_w
        )

        self.activation = make_ff_activation(ff_activation)
        # SwiGLU halves the FF channels; the other activations keep them all.
        if ff_activation == "swiglu":
            ff_out_inputs = self.mlp_dim // 2
        else:
            ff_out_inputs = self.mlp_dim
        self.ff_out = make_linear(
            weights, ff_out_inputs, hidden_dim, sigma_w=init_sigma_w
        )
        self.attn_out = make_linear(
            weights, hidden_dim, hidden_dim, sigma_w=init_sigma_w, bias=False
        )
        if use_layer_scale:
            apply_layer_scale_init(self.ff_out, weights, layer_scale_init_value)
            apply_layer_scale_init(self.attn_out, weights, layer_scale_init_value)

        self.q_norm = make_qk_norm(qk_norm, head_dim, num_heads)
        self.k_norm = make_qk_norm(qk_norm, head_dim, num_heads)

        # Same RoPE as FullAttention: head_dim // 4 channels per spatial axis.
        self.rotary_emb = RotaryEmbedding(head_dim // 4, freqs_for="pixel", max_freq=256)
        if drop_path > 0.0:
            self.drop_path = DropPath(drop_path)
        else:
            self.drop_path = nn.Identity()

    def make_rope_learnable(self, per_axis=False):
        self.rotary_emb.make_learnable(per_axis)

    def split_heads(self, t):
        # (b, h, w, d, heads * head_dim) -> (b, heads, h, w, d, head_dim)
        return rearrange(t, "b h w d (he c) -> b he h w d c", he=self.num_heads)

    def flatten_space(self, t):
        # (b, heads, h, w, d, head_dim) -> (b, heads, h * w * d, head_dim)
        return rearrange(t, "b he h w d c -> b he (h w d) c")

    def forward(self, x, bcs, return_att=False):
        # x: (batch, channels, h, w, d)
        _, _, H, W, D = x.shape
        block_input = x

        x = self.norm1(x)
        x = rearrange(x, "b c h w d -> b h w d c")
        ff, q, k, v = self.fused_ff_qkv(x).split(self.fused_dims, dim=-1)

        q = self.q_norm(self.split_heads(q))
        k = self.k_norm(self.split_heads(k))
        v = self.split_heads(v)
        pos_emb = self.rotary_emb.get_axial_freqs(H, W, D)
        q = apply_rotary_emb(pos_emb, q)
        k = apply_rotary_emb(pos_emb, k)

        att = F.scaled_dot_product_attention(
            self.flatten_space(q), self.flatten_space(k), self.flatten_space(v)
        )
        att = rearrange(att, "b he (h w d) c -> b h w d (he c)", h=H, w=W)

        attention_branch = self.attn_out(att)
        ff_branch = self.ff_out(self.activation(ff))
        x = self.drop_path(attention_branch + ff_branch)
        x = rearrange(x, "b h w d c -> b c h w d")
        if self.use_residual:
            x = x + block_input
        return x, []
