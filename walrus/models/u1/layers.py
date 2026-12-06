"""Building blocks for a U(1)-equivariant Walrus processor.

The hidden channels are read as pairs (2i, 2i+1), each pair one complex number
z = x[2i] + i * x[2i+1]. The symmetry rotates every pair of every token by the
same angle theta: z -> exp(i theta) * z.

Every module here commutes with that rotation (U1Linear, RadialTanh, U1RMSNorm,
HeadRMSNorm), except `make_linear` with kind "generic" or "original", which are
the non-equivariant controls.

Background: Iqbal et al. 2026, "Spontaneous symmetry breaking and Goldstone modes
for deep information propagation" (arXiv:2605.14685). Written from the paper,
not copied from its code. The plan is u1_experiment/PLAN.md, section 4.2.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class U1Linear(nn.Module):
    """Bias-free linear map that commutes with rotating every channel pair.

    Each 2x2 block of the weight is [[a, -b], [b, a]], which is multiplication
    by the complex number a + i b. A real 2x2 matrix commutes with all rotations
    exactly when it has this form, and a bias would break the symmetry, so this
    is the most general equivariant linear layer.

    Works on channels-last tensors, like nn.Linear: input (..., in_features).
    """

    def __init__(self, in_features, out_features, sigma_w=1.0):
        super().__init__()
        if in_features % 2 != 0 or out_features % 2 != 0:
            raise ValueError(
                f"U1Linear needs even sizes, got {in_features} -> {out_features}"
            )
        self.in_features = in_features
        self.out_features = out_features
        # One (a, b) pair per (output pair, input pair).
        # Example: 512 -> 1536 channels gives two 768 x 256 matrices.
        self.weight_real = nn.Parameter(
            torch.empty(out_features // 2, in_features // 2)
        )
        self.weight_imag = nn.Parameter(
            torch.empty(out_features // 2, in_features // 2)
        )
        self.reset_parameters(sigma_w)

    def reset_parameters(self, sigma_w):
        # std = sigma_w / sqrt(N_in), with N_in the number of real input channels.
        # Then one layer multiplies the mean square of its input by sigma_w^2
        # (the convention of Iqbal et al.). Example: sigma_w 1, 512 inputs -> std 0.0442.
        std = sigma_w / math.sqrt(self.in_features)
        nn.init.normal_(self.weight_real, mean=0.0, std=std)
        nn.init.normal_(self.weight_imag, mean=0.0, std=std)

    def full_weight(self):
        """The real (out_features, in_features) matrix built from the 2x2 blocks."""
        a = self.weight_real
        b = self.weight_imag
        top_row = torch.stack([a, -b], dim=-1)  # (out/2, in/2, 2): [a, -b]
        bottom_row = torch.stack([b, a], dim=-1)  # (out/2, in/2, 2): [b, a]
        blocks = torch.stack([top_row, bottom_row], dim=1)  # (out/2, 2, in/2, 2)
        return blocks.reshape(self.out_features, self.in_features)

    def forward(self, x):
        return F.linear(x, self.full_weight())

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}"


def make_linear(kind, in_features, out_features, sigma_w=1.0, bias=True):
    """Linear layer of the requested kind, on channels-last tensors.

    kind "u1": U1Linear, bias-free.
    kind "generic": nn.Linear without bias, weights N(0, (sigma_w / sqrt(in))^2),
        the same scale as U1Linear, so the two differ only in the weight constraint.
    kind "original": nn.Linear with PyTorch's default init, bias if `bias` is True.
    """
    if kind == "u1":
        return U1Linear(in_features, out_features, sigma_w=sigma_w)
    if kind == "generic":
        layer = nn.Linear(in_features, out_features, bias=False)
        std = sigma_w / math.sqrt(in_features)
        nn.init.normal_(layer.weight, mean=0.0, std=std)
        return layer
    if kind == "original":
        return nn.Linear(in_features, out_features, bias=bias)
    raise ValueError(f"unknown linear kind {kind!r}")


def radial_tanh_last(x, eps=1e-4):
    """Radial tanh on channels-last pairs: z -> tanh(|z|) * z / |z|.

    It squashes each pair's length and keeps its direction.
    For |z| < eps it uses tanh(r) / r ~ 1 - r^2 / 3, which avoids 0 / 0.
    """
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    # Work from r^2: both branches below then have finite gradients everywhere,
    # including at z = 0 (torch.where would turn a NaN in the unused branch into
    # a NaN gradient).
    radius_squared = pairs.pow(2).sum(dim=-1, keepdim=True)
    safe_radius = torch.sqrt(torch.clamp(radius_squared, min=eps * eps))
    large_scale = torch.tanh(safe_radius) / safe_radius
    small_scale = 1.0 - radius_squared / 3.0
    scale = torch.where(radius_squared < eps * eps, small_scale, large_scale)
    return (pairs * scale).reshape(x.shape)


class RadialTanh(nn.Module):
    """Radial tanh along `channel_dim` (1 for channels-first, -1 for channels-last)."""

    def __init__(self, channel_dim=-1):
        super().__init__()
        self.channel_dim = channel_dim

    def forward(self, x):
        moved = x.movedim(self.channel_dim, -1)
        squashed = radial_tanh_last(moved)
        return squashed.movedim(-1, self.channel_dim)

    def extra_repr(self):
        return f"channel_dim={self.channel_dim}"


class U1RMSNorm(nn.Module):
    """Normalise each channel pair by its RMS over the pair and over space.

    Input is channels-first, (B, C, H, W, D), like Walrus's RMSGroupNorm.
    For each sample and each pair, divide by sqrt(mean over space of |z|^2 / 2),
    so each component has unit RMS. One learnable scale per pair, no bias:
    a scalar per pair commutes with the rotation, a per-channel scale would not.
    """

    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        if num_channels % 2 != 0:
            raise ValueError(f"U1RMSNorm needs an even channel count, got {num_channels}")
        self.num_channels = num_channels
        self.eps = eps
        self.pair_scale = nn.Parameter(torch.ones(num_channels // 2))

    def forward(self, x):
        batch = x.shape[0]
        spatial = x.shape[2:]
        pairs = x.reshape(batch, self.num_channels // 2, 2, *spatial)
        # Mean of x^2 over the 2 components and over all spatial positions.
        reduce_dims = list(range(2, pairs.ndim))
        mean_square = pairs.pow(2).mean(dim=reduce_dims, keepdim=True)
        normed = pairs * torch.rsqrt(mean_square + self.eps)
        # pair_scale has shape (C/2,); make it (1, C/2, 1, 1, ...) to broadcast.
        scale_shape = [1, self.num_channels // 2] + [1] * (pairs.ndim - 2)
        normed = normed * self.pair_scale.view(scale_shape)
        return normed.reshape(x.shape)


class HeadRMSNorm(nn.Module):
    """RMS-normalise q or k over each head's channels, times one gain per head.

    Input (B, heads, ..., head_dim); the head axis must be axis 1, which holds
    in both Walrus attention blocks. The norm of a whole head does not change
    under rotation, so this is equivariant. It replaces LayerNorm, which subtracts
    the channel mean and has per-channel weights. With the gain at 1 it gives
    unit RMS per channel, the same logit scale as the original at initialisation.
    """

    def __init__(self, num_heads, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.eps = eps
        self.head_gain = nn.Parameter(torch.ones(num_heads))

    def forward(self, x):
        head_dim = x.shape[-1]
        normed = F.rms_norm(x, normalized_shape=(head_dim,), eps=self.eps)
        gain_shape = [1, self.num_heads] + [1] * (x.ndim - 2)
        return normed * self.head_gain.view(gain_shape)


def make_block_input(kind, hidden_dim, num_heads):
    """What runs at the start of a sub-block, on channels-first input (B, C, ...).

    "rms_group_norm": Walrus's RMSGroupNorm, as in the original blocks.
    "u1_rms_norm": U1RMSNorm (variant C).
    "radial_tanh": the paper's nonlinearity before each linear layer (D, E, G).
    "elementwise_tanh": tanh on each channel (variant G2).
    "none": nothing (variant B).
    """
    if kind == "rms_group_norm":
        # Imported here so this file does not depend on the rest of walrus.
        from walrus.models.shared_utils.normalization import RMSGroupNorm

        return RMSGroupNorm(num_heads, hidden_dim, affine=True)
    if kind == "u1_rms_norm":
        return U1RMSNorm(hidden_dim)
    if kind == "radial_tanh":
        return RadialTanh(channel_dim=1)
    if kind == "elementwise_tanh":
        return nn.Tanh()
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown block_input {kind!r}")


def make_qk_norm(kind, head_dim, num_heads):
    """Normalisation of q or k, on (B, heads, ..., head_dim) tensors."""
    if kind == "layernorm":
        return nn.LayerNorm(head_dim)
    if kind == "head_rms":
        return HeadRMSNorm(num_heads)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown qk_norm {kind!r}")


def apply_layer_scale_init(layer, kind, layer_scale_init_value):
    """Make an output layer start about `layer_scale_init_value` times smaller.

    For kind "original" this repeats Walrus's own trick exactly
    (spatial_blocks/full_attention.py, from line 58): kaiming_uniform_ with
    a = sqrt(5) / layer_scale_init_value, and the bias bound scaled the same way.
    For "u1" and "generic" it multiplies the weights drawn with sigma_w.
    """
    if kind == "original":
        nn.init.kaiming_uniform_(
            layer.weight, a=math.sqrt(5) / layer_scale_init_value
        )
        if layer.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
            bound = 1 / math.sqrt(fan_in) * layer_scale_init_value
            nn.init.uniform_(layer.bias, -bound, bound)
        return
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.mul_(layer_scale_init_value)


def rotate_pairs(x, angle, channel_dim):
    """Rotate every channel pair of x by `angle` (radians). Used by the tests.

    (x[2i], x[2i+1]) -> (cos * x[2i] - sin * x[2i+1], sin * x[2i] + cos * x[2i+1]).
    """
    moved = x.movedim(channel_dim, -1)
    pairs = moved.reshape(*moved.shape[:-1], moved.shape[-1] // 2, 2)
    real = pairs[..., 0]
    imag = pairs[..., 1]
    cos = math.cos(angle)
    sin = math.sin(angle)
    new_real = cos * real - sin * imag
    new_imag = sin * real + cos * imag
    rotated = torch.stack([new_real, new_imag], dim=-1).reshape(moved.shape)
    return rotated.movedim(-1, channel_dim)
