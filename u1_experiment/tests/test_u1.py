"""Unit tests for the U(1) blocks (u1_experiment/PLAN.md, section 7).

Run from the repository root, on CPU:
    OMP_NUM_THREADS=1 python -m pytest u1_experiment/tests -q -s
`-s` shows the printed parameter counts.
"""

import math
from functools import partial

import pytest
import torch
import torch.nn as nn

from walrus.models.shared_utils.lr_rope_temporary import (
    RotaryEmbedding,
    apply_rotary_emb,
)
from walrus.models.shared_utils.normalization import RMSGroupNorm
from walrus.models.spatial_blocks.full_attention import FullAttention
from walrus.models.spatiotemporal_blocks.space_time_split import SpaceTimeSplitBlock
from walrus.models.temporal_blocks.axial_time_attention import AxialTimeAttention
from walrus.models.u1.layers import (
    HeadRMSNorm,
    RadialTanh,
    U1Linear,
    U1RMSNorm,
    radial_tanh_last,
    rotate_pairs,
)
from walrus.models.u1.space_block import U1FullAttention
from walrus.models.u1.time_block import U1AxialTimeAttention
from walrus.models.u1.variants import space_settings, time_settings

# Small sizes for CPU. head_dim = 64 / 2 = 32, a multiple of 8 as the RoPE rule needs.
HIDDEN = 64
HEADS = 2
MLP = 96
TIME_STEPS = 3
BATCH = 2
SPACE = (4, 6, 1)  # h, w, d
ANGLES = [0.3, 1.7, -2.5]
EQUIVARIANT_TOLERANCE = 1e-5
EQUIVARIANT_VARIANTS = ["C", "D", "E"]


def relative_error(module_function, x, channel_dim, angle):
    """||f(Rx) - R f(x)|| / ||R f(x)|| for a global rotation R by `angle`."""
    output = module_function(x)
    rotated_then_applied = module_function(rotate_pairs(x, angle, channel_dim))
    applied_then_rotated = rotate_pairs(output, angle, channel_dim)
    difference = torch.linalg.vector_norm(rotated_then_applied - applied_then_rotated)
    return (difference / torch.linalg.vector_norm(applied_then_rotated)).item()


def largest_error(module_function, x, channel_dim):
    errors = []
    for angle in ANGLES:
        errors.append(relative_error(module_function, x, channel_dim, angle))
    return max(errors)


def space_input():
    return torch.randn(BATCH, HIDDEN, *SPACE)


def time_input():
    return torch.randn(TIME_STEPS, BATCH, HIDDEN, *SPACE)


def make_space_block(variant, sigma_w=None):
    block = U1FullAttention(
        hidden_dim=HIDDEN, mlp_dim=MLP, num_heads=HEADS, **space_settings(variant, sigma_w)
    )
    return block.eval()


def make_time_block(variant, sigma_w=None):
    block = U1AxialTimeAttention(
        hidden_dim=HIDDEN,
        num_heads=HEADS,
        causal_in_time=True,
        **time_settings(variant, sigma_w),
    )
    return block.eval()


def space_function(block):
    def apply(x):
        output, _ = block(x, None)
        return output

    return apply


def time_function(block):
    def apply(x):
        output, _ = block(x)
        return output

    return apply


# --- Test 1: each module is equivariant ---------------------------------------


def test_u1_linear_is_equivariant():
    torch.manual_seed(0)
    layer = U1Linear(HIDDEN, 3 * HIDDEN)
    x = torch.randn(BATCH, 5, HIDDEN)
    assert largest_error(layer, x, channel_dim=-1) < EQUIVARIANT_TOLERANCE


def test_radial_tanh_is_equivariant():
    torch.manual_seed(0)
    x = 3.0 * torch.randn(BATCH, HIDDEN, *SPACE)
    assert largest_error(RadialTanh(channel_dim=1), x, channel_dim=1) < EQUIVARIANT_TOLERANCE


def test_radial_tanh_values_and_gradient_at_zero():
    # tanh(|z|) z / |z|: the pair (3, 4) has length 5 and maps to tanh(5) * (0.6, 0.8).
    x = torch.tensor([3.0, 4.0, 0.0, 0.0], requires_grad=True)
    output = radial_tanh_last(x)
    expected = torch.tensor([0.6, 0.8, 0.0, 0.0]) * math.tanh(5.0)
    assert torch.allclose(output.detach(), expected, atol=1e-6)
    output.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_u1_rms_norm_is_equivariant():
    torch.manual_seed(0)
    norm = U1RMSNorm(HIDDEN)
    with torch.no_grad():
        norm.pair_scale.uniform_(0.5, 2.0)
    x = torch.randn(BATCH, HIDDEN, *SPACE)
    assert largest_error(norm, x, channel_dim=1) < EQUIVARIANT_TOLERANCE


def test_head_rms_norm_is_equivariant():
    torch.manual_seed(0)
    norm = HeadRMSNorm(HEADS)
    with torch.no_grad():
        norm.head_gain.uniform_(0.5, 2.0)
    x = torch.randn(BATCH, HEADS, 7, HIDDEN // HEADS)
    assert largest_error(norm, x, channel_dim=-1) < EQUIVARIANT_TOLERANCE


@pytest.mark.parametrize("variant", EQUIVARIANT_VARIANTS)
def test_space_block_is_equivariant(variant):
    torch.manual_seed(0)
    block = make_space_block(variant)
    error = largest_error(space_function(block), space_input(), channel_dim=1)
    assert error < EQUIVARIANT_TOLERANCE


@pytest.mark.parametrize("variant", EQUIVARIANT_VARIANTS)
def test_time_block_is_equivariant(variant):
    torch.manual_seed(0)
    block = make_time_block(variant)
    error = largest_error(time_function(block), time_input(), channel_dim=2)
    assert error < EQUIVARIANT_TOLERANCE


# --- Test 2: a stack of whole processor blocks --------------------------------


def make_stack(variant, number_of_blocks, sigma_w=None):
    blocks = []
    for _ in range(number_of_blocks):
        block = SpaceTimeSplitBlock(
            space_mixing=partial(
                U1FullAttention, mlp_dim=MLP, num_heads=HEADS, **space_settings(variant, sigma_w)
            ),
            time_mixing=partial(
                U1AxialTimeAttention, num_heads=HEADS, **time_settings(variant, sigma_w)
            ),
            channel_mixing=partial(nn.Identity),
            hidden_dim=HIDDEN,
            causal_in_time=True,
        )
        blocks.append(block.eval())
    return blocks


def stack_function(blocks):
    def apply(x):
        for block in blocks:
            x, _ = block(x, None)
        return x

    return apply


@pytest.mark.parametrize("variant", EQUIVARIANT_VARIANTS)
def test_stack_of_six_blocks_is_equivariant(variant):
    torch.manual_seed(0)
    blocks = make_stack(variant, number_of_blocks=6, sigma_w=1.5)
    error = largest_error(stack_function(blocks), time_input(), channel_dim=2)
    print(f"\nvariant {variant}: 6-block stack, relative error {error:.2e}")
    assert error < 1e-4


# --- Test 3: negative controls (should be clearly NOT equivariant) ------------


def test_original_space_block_is_not_equivariant():
    # With layer-scale the output is input + 1e-6 * update, and the identity part
    # is trivially equivariant. So test the update, output - input.
    torch.manual_seed(0)
    block = FullAttention(hidden_dim=HIDDEN, mlp_dim=MLP, num_heads=HEADS).eval()

    def update(x):
        output, _ = block(x, None)
        return output - x

    error = largest_error(update, space_input(), channel_dim=1)
    print(f"\noriginal FullAttention update: relative error {error:.2f}")
    assert error > 1e-2


def test_rms_group_norm_is_not_equivariant():
    torch.manual_seed(0)
    norm = RMSGroupNorm(HEADS, HIDDEN, affine=False)
    # Channels with different spatial RMS, as in real hidden states.
    channel_scales = torch.linspace(0.2, 3.0, HIDDEN).view(1, HIDDEN, 1, 1, 1)
    x = torch.randn(BATCH, HIDDEN, *SPACE) * channel_scales
    error = largest_error(norm, x, channel_dim=1)
    print(f"\nRMSGroupNorm(affine=False): relative error {error:.2f}")
    assert error > 1e-2


@pytest.mark.parametrize("variant", ["G", "G2"])
def test_generic_blocks_are_not_equivariant(variant):
    torch.manual_seed(0)
    block = make_space_block(variant)
    error = largest_error(space_function(block), space_input(), channel_dim=1)
    print(f"\nvariant {variant} space block: relative error {error:.2f}")
    assert error > 1e-2


# --- Test 4: RoPE commutes with the global rotation ---------------------------


@pytest.mark.parametrize("head_dim", [32, 48])
def test_rope_commutes_with_rotation(head_dim):
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim // 4, freqs_for="pixel", max_freq=256)
    h, w, d = SPACE
    freqs = rope.get_axial_freqs(h, w, d)
    q = torch.randn(BATCH, HEADS, h, w, d, head_dim)

    def apply(x):
        return apply_rotary_emb(freqs, x)

    assert largest_error(apply, q, channel_dim=-1) < EQUIVARIANT_TOLERANCE


# --- Test 5: the configurable copies reproduce the original blocks ------------


def test_space_block_reproduces_full_attention():
    torch.manual_seed(0)
    original = FullAttention(hidden_dim=HIDDEN, mlp_dim=MLP, num_heads=HEADS).eval()
    copy = make_space_block("A")
    copy.load_state_dict(original.state_dict(), strict=True)
    x = space_input()
    expected, _ = original(x, None)
    output, _ = copy(x, None)
    assert torch.equal(output, expected)


def test_time_block_reproduces_axial_time_attention():
    torch.manual_seed(0)
    original = AxialTimeAttention(
        hidden_dim=HIDDEN, num_heads=HEADS, causal_in_time=True
    ).eval()
    copy = make_time_block("A")
    copy.load_state_dict(original.state_dict(), strict=True)
    x = time_input()
    expected, _ = original(x)
    output, _ = copy(x)
    assert torch.equal(output, expected)


# --- Test 6: parameter counts at the experiment's size -----------------------


def count_parameters(module):
    total = 0
    for parameter in module.parameters():
        total = total + parameter.numel()
    return total


def test_print_parameter_counts():
    # The experiment's shape: hidden 512, mlp 768, 16 heads (head_dim 32).
    lines = []
    for variant in ["A", "B", "C", "D", "G", "E", "G2"]:
        space = U1FullAttention(
            hidden_dim=512, mlp_dim=768, num_heads=16, **space_settings(variant)
        )
        time = U1AxialTimeAttention(
            hidden_dim=512, num_heads=16, causal_in_time=True, **time_settings(variant)
        )
        per_block = count_parameters(space) + count_parameters(time)
        lines.append(
            f"variant {variant:>2}: {per_block:>9,} per block, {6 * per_block:>11,} for 6 blocks"
        )
    print("\nProcessor parameters at hidden 512, mlp 768, 16 heads:")
    for line in lines:
        print(line)
    original_space = FullAttention(hidden_dim=512, mlp_dim=768, num_heads=16)
    original_time = AxialTimeAttention(hidden_dim=512, num_heads=16)
    original_block = count_parameters(original_space) + count_parameters(original_time)
    print(f"original classes: {original_block:,} per block")
    assert original_block == 2_693_632
