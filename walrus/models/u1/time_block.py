"""Configurable copy of Walrus's time block (temporal_blocks/axial_time_attention.py).

With weights="original", block_input="rms_group_norm", qk_norm="layernorm",
use_residual=True and use_layer_scale=True it computes exactly what
AxialTimeAttention computes (bias_type "rel" or "none"), and it uses the same
attribute names, so AxialTimeAttention's state_dict loads into it (tested in
u1_experiment/tests/). See u1_experiment/PLAN.md, sections 4.2 and 8.1.
"""

import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath

from walrus.models.shared_utils.position_biases import RelativePositionBias
from walrus.models.u1.layers import (
    apply_layer_scale_init,
    make_block_input,
    make_linear,
    make_qk_norm,
)


class U1AxialTimeAttention(nn.Module):
    def __init__(
        self,
        hidden_dim=768,
        num_heads=12,
        drop_path=0.0,
        layer_scale_init_value=1e-6,
        bias_type="rel",
        gradient_checkpointing=False,
        causal_in_time=False,
        norm_layer=None,
        weights="u1",
        block_input="radial_tanh",
        qk_norm="head_rms",
        use_residual=False,
        use_layer_scale=False,
        init_sigma_w=1.0,
    ):
        # gradient_checkpointing and norm_layer are accepted because
        # SpaceTimeSplitBlock passes them; AxialTimeAttention ignores the first too.
        super().__init__()
        if bias_type not in ("rel", "none"):
            raise ValueError(f"bias_type {bias_type!r} not supported here; use 'rel' or 'none'")
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim {hidden_dim} not divisible by {num_heads} heads")
        if use_layer_scale and not use_residual:
            raise ValueError("layer-scale without a residual would kill the signal")
        head_dim = hidden_dim // num_heads

        self.num_heads = num_heads
        self.bias_type = bias_type
        self.use_residual = use_residual
        self.weights = weights

        self.norm1 = make_block_input(block_input, hidden_dim, num_heads)

        if weights == "original":
            # Walrus uses 1x1 Conv3d layers, which act on channels-first tensors.
            self.input_head = nn.Conv3d(hidden_dim, 3 * hidden_dim, 1)
            self.output_head = nn.Conv3d(hidden_dim, hidden_dim, 1)
        else:
            # A 1x1 convolution is a linear map over channels at each position;
            # these act on channels-last tensors (see apply_channel_map).
            self.input_head = make_linear(
                weights, hidden_dim, 3 * hidden_dim, sigma_w=init_sigma_w
            )
            self.output_head = make_linear(
                weights, hidden_dim, hidden_dim, sigma_w=init_sigma_w
            )
        if use_layer_scale:
            apply_layer_scale_init(self.output_head, weights, layer_scale_init_value)

        self.qnorm = make_qk_norm(qk_norm, head_dim, num_heads)
        self.knorm = make_qk_norm(qk_norm, head_dim, num_heads)

        if bias_type == "rel":
            # T5-style bias added to the scores; with causal_in_time=True it also
            # masks future steps with -inf.
            self.rel_pos_bias = RelativePositionBias(
                n_heads=num_heads, bidirectional=(not causal_in_time)
            )
        else:
            self.rel_pos_bias = None

        if drop_path > 0.0:
            self.drop_path = DropPath(drop_path)
        else:
            self.drop_path = nn.Identity()

    def make_rope_learnable(self, per_axis=False):
        # This block has no RoPE (bias_type "rel" or "none"), as in the original.
        return None

    def apply_channel_map(self, layer, x):
        """Apply input_head or output_head to channels-first x, (n, c, h, w, d)."""
        if isinstance(layer, nn.Conv3d):
            return layer(x)
        channels_last = rearrange(x, "n c h w d -> n h w d c")
        mapped = layer(channels_last)
        return rearrange(mapped, "n h w d c -> n c h w d")

    def forward(self, x, return_att=False):
        # x: (time, batch, channels, h, w, d)
        T, _, _, H, W, D = x.shape
        block_input = x

        x = rearrange(x, "t b c h w d -> (t b) c h w d")
        x = self.norm1(x)
        x = self.apply_channel_map(self.input_head, x)
        # Each head's 3 * head_dim channels are split into q, k and v.
        # Example: head_dim 32 -> channels 0-31 are q, 32-63 k, 64-95 v.
        x = rearrange(
            x, "(t b) (he c) h w d -> (b h w d) he t c", t=T, he=self.num_heads
        )
        q, k, v = x.tensor_split(3, dim=-1)
        q = self.qnorm(q)
        k = self.knorm(k)

        if self.rel_pos_bias is not None:
            bias = self.rel_pos_bias(T, T)
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            # Same as the original: without the bias, attention is causal.
            x = F.scaled_dot_product_attention(
                q.contiguous(), k.contiguous(), v.contiguous(), is_causal=True
            )

        x = rearrange(x, "(b h w d) he t c -> (t b) (he c) h w d", h=H, w=W, d=D)
        x = self.apply_channel_map(self.output_head, x)
        x = rearrange(x, "(t b) c h w d -> t b c h w d", t=T)
        x = self.drop_path(x)
        if self.use_residual:
            x = x + block_input
        return x, []
