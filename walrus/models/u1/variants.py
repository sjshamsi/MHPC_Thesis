"""Block settings for each variant of the U(1) experiment (u1_experiment/PLAN.md, 8.1).

Each entry gives the flags for U1FullAttention (space) and U1AxialTimeAttention
(time). The time block has no feed-forward branch, so it ignores ff_activation.
Variant A also runs on Walrus's original classes, which these settings reproduce
exactly (tested in u1_experiment/tests/test_u1.py).
"""

import math

# PyTorch's default nn.Linear init has variance 1 / (3 * fan_in), i.e. sigma_w = 1/sqrt(3).
# Variant C uses it so its U(1) layers start at the same scale as A's real layers.
DEFAULT_LINEAR_SIGMA_W = 1.0 / math.sqrt(3.0)

VARIANTS = {
    "A": {
        "weights": "original",
        "block_input": "rms_group_norm",
        "ff_activation": "swiglu",
        "qk_norm": "layernorm",
        "use_residual": True,
        "use_layer_scale": True,
    },
    "B": {
        "weights": "original",
        "block_input": "none",
        "ff_activation": "swiglu",
        "qk_norm": "layernorm",
        "use_residual": False,
        "use_layer_scale": False,
    },
    "C": {
        "weights": "u1",
        "block_input": "u1_rms_norm",
        "ff_activation": "radial_tanh",
        "qk_norm": "head_rms",
        "use_residual": True,
        "use_layer_scale": True,
        "init_sigma_w": DEFAULT_LINEAR_SIGMA_W,
    },
    "D": {
        "weights": "u1",
        "block_input": "radial_tanh",
        "ff_activation": "radial_tanh",
        "qk_norm": "head_rms",
        "use_residual": False,
        "use_layer_scale": False,
    },
    "G": {
        "weights": "generic",
        "block_input": "radial_tanh",
        "ff_activation": "radial_tanh",
        "qk_norm": "head_rms",
        "use_residual": False,
        "use_layer_scale": False,
    },
    "E": {
        "weights": "u1",
        "block_input": "radial_tanh",
        "ff_activation": "radial_tanh",
        "qk_norm": "head_rms",
        "use_residual": True,
        "use_layer_scale": False,
    },
    "G2": {
        "weights": "generic",
        "block_input": "elementwise_tanh",
        "ff_activation": "elementwise_tanh",
        "qk_norm": "head_rms",
        "use_residual": False,
        "use_layer_scale": False,
    },
}


def space_settings(variant, init_sigma_w=None):
    """Keyword arguments for U1FullAttention for this variant."""
    settings = dict(VARIANTS[variant])
    if init_sigma_w is not None:
        settings["init_sigma_w"] = init_sigma_w
    return settings


def time_settings(variant, init_sigma_w=None):
    """Keyword arguments for U1AxialTimeAttention (no ff_activation)."""
    settings = space_settings(variant, init_sigma_w)
    del settings["ff_activation"]
    return settings


def hydra_overrides(variant, init_sigma_w=None):
    """Command-line overrides that select this variant's blocks.

    Example for "D": ["model/processor/space_mixing=u1_full_attention", ...,
    "model.processor.space_mixing.weights=u1", ...].
    """
    overrides = [
        "model/processor/space_mixing=u1_full_attention",
        "model/processor/time_mixing=u1_axial_time_attention",
    ]
    for key, value in space_settings(variant, init_sigma_w).items():
        overrides.append(f"model.processor.space_mixing.{key}={value}")
    for key, value in time_settings(variant, init_sigma_w).items():
        overrides.append(f"model.processor.time_mixing.{key}={value}")
    return overrides


if __name__ == "__main__":
    # Print the overrides for one variant, one per line, for use in run scripts:
    #   python -m walrus.models.u1.variants D 1.2
    import sys

    chosen_variant = sys.argv[1]
    chosen_sigma = None
    if len(sys.argv) > 2:
        chosen_sigma = float(sys.argv[2])
    for line in hydra_overrides(chosen_variant, chosen_sigma):
        print(line)
