"""Shared 45-way movement/shooting action space for Pixel Swarm.

Both CNNs emit 45 scores. Agents select an action and pass a 45-element
(one-hot) action vector to ``PixelSwarmGame.step``. The game engine performs
the argmax and decodes the selected joint action.
"""
from __future__ import annotations

import numpy as np

MOVEMENT_ACTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),    # stay
    (0.0, -1.0),   # up
    (0.0, 1.0),    # down
    (-1.0, 0.0),   # left
    (1.0, 0.0),    # right
    (-1.0, -1.0),  # up-left
    (1.0, -1.0),   # up-right
    (-1.0, 1.0),   # down-left
    (1.0, 1.0),    # down-right
)
MOVEMENT_ACTION_NAMES: tuple[str, ...] = (
    "stay", "up", "down", "left", "right",
    "up_left", "up_right", "down_left", "down_right",
)
SHOOT_ACTIONS: tuple[str, ...] = ("none", "up", "down", "left", "right")
NUM_ACTIONS = len(MOVEMENT_ACTIONS) * len(SHOOT_ACTIONS)
ACTION_SPACE_VERSION = "45-joint-actions-v2-game-input-vector"
POLICY_ARCHITECTURE_VERSION = "pixel-swarm-cnn-10k-45-joint-hwc-v3"
ACTION_NAMES: tuple[str, ...] = tuple(
    f"move_{move}__shoot_{shoot}"
    for move in MOVEMENT_ACTION_NAMES
    for shoot in SHOOT_ACTIONS
)


def action_index_to_vector(action_index: int) -> np.ndarray:
    """Return a 45-element one-hot vector for a joint action index."""
    index = int(action_index)
    if not 0 <= index < NUM_ACTIONS:
        raise ValueError(f"Action index must be in [0, {NUM_ACTIONS - 1}]")
    vector = np.zeros(NUM_ACTIONS, dtype=np.float32)
    vector[index] = 1.0
    return vector


def action_indices_to_vectors(action_indices: np.ndarray | list[int] | tuple[int, ...]) -> np.ndarray:
    """Vectorize a batch of discrete action indices into one-hot 45-vectors."""
    indices = np.asarray(action_indices, dtype=np.int64)
    if indices.ndim != 1:
        raise ValueError("Action indices must be a one-dimensional array")
    if np.any(indices < 0) or np.any(indices >= NUM_ACTIONS):
        raise ValueError(f"Every action index must be in [0, {NUM_ACTIONS - 1}]")
    vectors = np.zeros((indices.size, NUM_ACTIONS), dtype=np.float32)
    if indices.size:
        vectors[np.arange(indices.size), indices] = 1.0
    return vectors


def components_to_action_index(move_x: float, move_y: float, shoot: str = "none") -> int:
    """Convert a discrete keyboard movement and shooting direction to an index."""
    move = (float(np.sign(move_x)), float(np.sign(move_y)))
    try:
        movement_index = MOVEMENT_ACTIONS.index(move)
    except ValueError as exc:
        raise ValueError(f"Unsupported movement combination: {move}") from exc
    try:
        shooting_index = SHOOT_ACTIONS.index(str(shoot))
    except ValueError as exc:
        raise ValueError(f"Unsupported shooting direction: {shoot}") from exc
    return movement_index * len(SHOOT_ACTIONS) + shooting_index


def decode_action_index(action_index: int) -> dict[str, object]:
    """Return a readable description of one joint movement/shooting choice."""
    index = int(action_index)
    if not 0 <= index < NUM_ACTIONS:
        raise ValueError(f"Action index must be in [0, {NUM_ACTIONS - 1}]")
    movement_index, shooting_index = divmod(index, len(SHOOT_ACTIONS))
    move_x, move_y = MOVEMENT_ACTIONS[movement_index]
    return {
        "action_index": index,
        "action_name": ACTION_NAMES[index],
        "movement": MOVEMENT_ACTION_NAMES[movement_index],
        "move_x": move_x,
        "move_y": move_y,
        "shoot": SHOOT_ACTIONS[shooting_index],
    }


def decode_action_vector(action_vector: np.ndarray | list[float] | tuple[float, ...]) -> dict[str, object]:
    """Decode a score or one-hot vector using the same argmax as the game."""
    values = np.asarray(action_vector, dtype=np.float32)
    if values.shape != (NUM_ACTIONS,) or not np.all(np.isfinite(values)):
        raise ValueError(f"Action vector must contain {NUM_ACTIONS} finite values")
    return decode_action_index(int(np.argmax(values)))
