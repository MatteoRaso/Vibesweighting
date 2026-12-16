"""Shared CNN architecture specification for both Pixel Swarm agents.

This module contains only NumPy-free shape/configuration metadata so the GPT
agent can remain a NumPy-only inference implementation while the DQN uses
PyTorch. Keep layer dimensions and parameter ordering defined here.
"""
from __future__ import annotations

from pixel_swarm_actions import NUM_ACTIONS

# Selected production model from the capacity benchmark: approximately 10k.
CONV_CHANNELS: tuple[int, int, int] = (8, 12, 8)
HIDDEN_WIDTH: int = 68
KERNEL_SIZE: int = 3
STRIDE: int = 2
FEATURE_MAP_SIDE: int = 3
FLATTENED_FEATURES: int = FEATURE_MAP_SIDE * FEATURE_MAP_SIDE * CONV_CHANNELS[2]

CONV1_WEIGHT_SHAPE = (CONV_CHANNELS[0], 3, KERNEL_SIZE, KERNEL_SIZE)
CONV1_BIAS_SHAPE = (CONV_CHANNELS[0],)
CONV2_WEIGHT_SHAPE = (CONV_CHANNELS[1], CONV_CHANNELS[0], KERNEL_SIZE, KERNEL_SIZE)
CONV2_BIAS_SHAPE = (CONV_CHANNELS[1],)
CONV3_WEIGHT_SHAPE = (CONV_CHANNELS[2], CONV_CHANNELS[1], KERNEL_SIZE, KERNEL_SIZE)
CONV3_BIAS_SHAPE = (CONV_CHANNELS[2],)
DENSE1_WEIGHT_SHAPE = (HIDDEN_WIDTH, FLATTENED_FEATURES)
DENSE1_BIAS_SHAPE = (HIDDEN_WIDTH,)
DENSE2_WEIGHT_SHAPE = (NUM_ACTIONS, HIDDEN_WIDTH)
DENSE2_BIAS_SHAPE = (NUM_ACTIONS,)

# GPT flat-vector layout. The order must match ManualCNN.from_response().
CNN_LAYOUT: tuple[tuple[str, int], ...] = (
    ("conv1_weights", CONV1_WEIGHT_SHAPE[0] * CONV1_WEIGHT_SHAPE[1] * CONV1_WEIGHT_SHAPE[2] * CONV1_WEIGHT_SHAPE[3]),
    ("conv1_biases", CONV1_BIAS_SHAPE[0]),
    ("conv2_weights", CONV2_WEIGHT_SHAPE[0] * CONV2_WEIGHT_SHAPE[1] * CONV2_WEIGHT_SHAPE[2] * CONV2_WEIGHT_SHAPE[3]),
    ("conv2_biases", CONV2_BIAS_SHAPE[0]),
    ("conv3_weights", CONV3_WEIGHT_SHAPE[0] * CONV3_WEIGHT_SHAPE[1] * CONV3_WEIGHT_SHAPE[2] * CONV3_WEIGHT_SHAPE[3]),
    ("conv3_biases", CONV3_BIAS_SHAPE[0]),
    ("dense1_weights", DENSE1_WEIGHT_SHAPE[0] * DENSE1_WEIGHT_SHAPE[1]),
    ("dense1_biases", DENSE1_BIAS_SHAPE[0]),
    ("dense2_weights", DENSE2_WEIGHT_SHAPE[0] * DENSE2_WEIGHT_SHAPE[1]),
    ("dense2_biases", DENSE2_BIAS_SHAPE[0]),
)

CNN_PARAMETER_SHAPES = {
    "conv1_w": CONV1_WEIGHT_SHAPE,
    "conv1_b": CONV1_BIAS_SHAPE,
    "conv2_w": CONV2_WEIGHT_SHAPE,
    "conv2_b": CONV2_BIAS_SHAPE,
    "conv3_w": CONV3_WEIGHT_SHAPE,
    "conv3_b": CONV3_BIAS_SHAPE,
    "dense1_w": DENSE1_WEIGHT_SHAPE,
    "dense1_b": DENSE1_BIAS_SHAPE,
    "dense2_w": DENSE2_WEIGHT_SHAPE,
    "dense2_b": DENSE2_BIAS_SHAPE,
}

CNN_PARAMETER_COUNT: int = sum(size for _, size in CNN_LAYOUT)
CNN_TARGET_PARAMETER_COUNT: int = 10_000
CNN_ARCHITECTURE_DESCRIPTION = (
    f"32x32x3 -> Conv(3->{CONV_CHANNELS[0]},3x3,s2) -> "
    f"Conv({CONV_CHANNELS[0]}->{CONV_CHANNELS[1]},3x3,s2) -> "
    f"Conv({CONV_CHANNELS[1]}->{CONV_CHANNELS[2]},3x3,s2) -> "
    f"flatten 3x3x{CONV_CHANNELS[2]} ({FLATTENED_FEATURES}) -> "
    f"Dense({FLATTENED_FEATURES}->{HIDDEN_WIDTH}) -> Dense({HIDDEN_WIDTH}->{NUM_ACTIONS})"
)

if CNN_PARAMETER_COUNT != 10_041:
    raise RuntimeError(
        f"The selected 10k architecture should have 10,041 parameters, got {CNN_PARAMETER_COUNT}"
    )
