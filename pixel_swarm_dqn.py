#!/usr/bin/env python3
"""Parallel Double-DQN trainer for Pixel Swarm.

The learner uses CUDA (default device) and collects experience from multiple
independent CPU game processes. Its complete CNN forward pass, layer dimensions,
parameter count, feature ordering, and 45-way action mapping match the GPT policy.
The DQN interprets the 45 linear outputs as Q-values.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pixel_swarm_actions import (
    ACTION_NAMES,
    ACTION_SPACE_VERSION,
    POLICY_ARCHITECTURE_VERSION,
    MOVEMENT_ACTIONS,
    MOVEMENT_ACTION_NAMES,
    NUM_ACTIONS,
    SHOOT_ACTIONS,
    action_index_to_vector,
    action_indices_to_vectors,
    decode_action_index,
)

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - tested with an installed torch
    raise SystemExit(
        "PyTorch is required for DQN training. Install a CUDA-enabled build using "
        "the selector at https://pytorch.org/get-started/locally/ and choose CUDA."
    ) from exc

from pixel_swarm_architecture import (
    CNN_ARCHITECTURE_DESCRIPTION,
    CNN_PARAMETER_COUNT,
    CONV_CHANNELS,
    FLATTENED_FEATURES,
    HIDDEN_WIDTH,
    KERNEL_SIZE,
    STRIDE,
)
from pixel_swarm_game import (
    ENEMY_SPAWN_MIN_INTERVAL,
    ENEMY_SPAWN_RAMP_FRAMES,
    ENEMY_SPAWN_START_INTERVAL,
    GAME_NAME,
    MAX_LIVE_ENEMIES,
    MAX_STEPS_DEFAULT,
    OBS_SIZE,
    PLAYER_WIN_KILLS,
    PixelSwarmGame,
    display_game_frame,
    initialize_display,
)



def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


# DQN reward shaping lives here, not in pixel_swarm_game.py. The shared game
# engine is only queried for cumulative outcome statistics; its legacy
# stats["reward"] field is deliberately ignored by this learner.
DQN_PARAMETER_COUNT = CNN_PARAMETER_COUNT


DQN_REWARD_WEIGHTS = {
    "kill": 1.0,
    "confirmed_hit": 0.20,
    "damage_taken": -0.35,
    "powerup_collected": 0.20,
    "surviving_frame": 0.001,
    "win": 10.0,
    "player_defeat": -2.5,
}


def compute_dqn_reward(previous_stats: dict[str, Any], current_stats: dict[str, Any]) -> float:
    """Calculate the DQN-only shaped reward from game-stat deltas.

    The game engine and its scoring rules are not modified. This reward is
    assembled entirely inside this trainer and is never used by the GPT agent.
    """
    def delta(key: str) -> int:
        return max(0, int(current_stats.get(key, 0)) - int(previous_stats.get(key, 0)))

    reward = (
        DQN_REWARD_WEIGHTS["kill"] * delta("kills")
        + DQN_REWARD_WEIGHTS["confirmed_hit"] * delta("shots_hit")
        + DQN_REWARD_WEIGHTS["damage_taken"] * delta("damage_taken")
        + DQN_REWARD_WEIGHTS["powerup_collected"] * delta("powerups_collected")
        + DQN_REWARD_WEIGHTS["surviving_frame"] * delta("frame")
    )
    if bool(current_stats.get("won", False)):
        reward += DQN_REWARD_WEIGHTS["win"]
    elif bool(current_stats.get("game_over", False)) and current_stats.get("terminal_reason") == "player_defeated":
        reward += DQN_REWARD_WEIGHTS["player_defeat"]
    return float(reward)


class PixelSwarmQNetwork(nn.Module):
    """Selected 10k CNN architecture, matching the GPT agent layer-for-layer."""

    def __init__(self) -> None:
        super().__init__()
        c1, c2, c3 = CONV_CHANNELS
        self.conv1 = nn.Conv2d(3, c1, kernel_size=KERNEL_SIZE, stride=STRIDE, padding=0)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=KERNEL_SIZE, stride=STRIDE, padding=0)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=KERNEL_SIZE, stride=STRIDE, padding=0)
        self.dense1 = nn.Linear(FLATTENED_FEATURES, HIDDEN_WIDTH)
        self.q_head = nn.Linear(HIDDEN_WIDTH, NUM_ACTIONS)
        self._initialize_for_fan_in_normalized_layers()

    def _initialize_for_fan_in_normalized_layers(self) -> None:
        """Use He-normal weights with the explicit /sqrt(fan_in) forward scaling."""
        for layer in (self.conv1, self.conv2, self.conv3, self.dense1):
            nn.init.normal_(layer.weight, mean=0.0, std=math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        # Keep initial Q-values modest while avoiding a zero-valued output head.
        nn.init.xavier_uniform_(self.q_head.weight, gain=0.5)
        nn.init.zeros_(self.q_head.bias)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Accept either NHWC uint8 replay batches or NCHW tensors.
        x = observations
        if x.ndim != 4:
            raise ValueError(f"Expected a rank-4 observation batch; got {tuple(x.shape)}")
        if x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        x = x.to(dtype=torch.float32).div_(127.5).sub_(1.0)
        fan1 = 3 * KERNEL_SIZE * KERNEL_SIZE
        fan2 = CONV_CHANNELS[0] * KERNEL_SIZE * KERNEL_SIZE
        fan3 = CONV_CHANNELS[1] * KERNEL_SIZE * KERNEL_SIZE
        x = F.relu(
            F.conv2d(x, self.conv1.weight, bias=None, stride=STRIDE) / math.sqrt(float(fan1))
            + self.conv1.bias.view(1, -1, 1, 1)
        )
        x = F.relu(
            F.conv2d(x, self.conv2.weight, bias=None, stride=STRIDE) / math.sqrt(float(fan2))
            + self.conv2.bias.view(1, -1, 1, 1)
        )
        x = F.relu(
            F.conv2d(x, self.conv3.weight, bias=None, stride=STRIDE) / math.sqrt(float(fan3))
            + self.conv3.bias.view(1, -1, 1, 1)
        )
        # Match the GPT/NumPy policy's H,W,C row-major flatten order exactly.
        x = x.permute(0, 2, 3, 1).contiguous().flatten(start_dim=1)
        x = F.relu(
            F.linear(x, self.dense1.weight, bias=None)
            / math.sqrt(float(FLATTENED_FEATURES)) + self.dense1.bias
        )
        return (
            F.linear(x, self.q_head.weight, bias=None)
            / math.sqrt(float(HIDDEN_WIDTH)) + self.q_head.bias
        )


def _game_worker(remote: Any, max_steps: int) -> None:
    """One CPU-only game process. It never initializes or touches CUDA."""
    game = PixelSwarmGame(max_steps=max_steps, target_kills=PLAYER_WIN_KILLS)
    try:
        while True:
            command, payload = remote.recv()
            if command == "reset":
                observation = game.reset(int(payload))
                remote.send((observation, game.get_stats()))
            elif command == "step":
                observation, stats = game.step(payload)
                done = bool(stats["game_over"])
                remote.send((observation, done, stats))
            elif command == "close":
                break
            else:
                raise ValueError(f"Unknown worker command: {command}")
    except EOFError:
        pass
    finally:
        remote.close()


class ParallelPixelSwarm:
    """Synchronous vector game with one spawned process per environment."""

    def __init__(self, num_envs: int, max_steps: int) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = int(num_envs)
        self.ctx = mp.get_context("spawn")
        self.parents: list[Any] = []
        self.processes: list[Any] = []
        self.last_stats: list[dict[str, Any] | None] = [None] * self.num_envs
        for index in range(self.num_envs):
            parent, child = self.ctx.Pipe()
            process = self.ctx.Process(
                target=_game_worker,
                args=(child, int(max_steps)),
                name=f"PixelSwarmEnv-{index}",
                daemon=True,
            )
            process.start()
            child.close()
            self.parents.append(parent)
            self.processes.append(process)

    def reset(self, seeds: list[int]) -> np.ndarray:
        if len(seeds) != self.num_envs:
            raise ValueError("Expected one reset seed per environment")
        for pipe, seed in zip(self.parents, seeds):
            pipe.send(("reset", int(seed)))
        results = [pipe.recv() for pipe in self.parents]
        observations, initial_stats = zip(*results)
        self.last_stats = [dict(stats) for stats in initial_stats]
        return np.stack(observations).astype(np.uint8, copy=False)

    def reset_at(self, index: int, seed: int) -> np.ndarray:
        self.parents[index].send(("reset", int(seed)))
        observation, stats = self.parents[index].recv()
        self.last_stats[index] = dict(stats)
        return np.asarray(observation, dtype=np.uint8)

    def step(self, action_vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        vectors = np.asarray(action_vectors, dtype=np.float32)
        expected_shape = (self.num_envs, NUM_ACTIONS)
        if vectors.shape != expected_shape or not np.all(np.isfinite(vectors)):
            raise ValueError(f"Expected a finite action-vector batch with shape {expected_shape}")
        if any(stats is None for stats in self.last_stats):
            raise RuntimeError("Call reset() before stepping the parallel environments")
        for pipe, action_vector in zip(self.parents, vectors):
            pipe.send(("step", action_vector))
        results = [pipe.recv() for pipe in self.parents]
        observations, dones, infos = zip(*results)
        rewards = [
            compute_dqn_reward(self.last_stats[index] or {}, stats)
            for index, stats in enumerate(infos)
        ]
        self.last_stats = [dict(stats) for stats in infos]
        return (
            np.stack(observations).astype(np.uint8, copy=False),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=np.bool_),
            list(infos),
        )

    def close(self) -> None:
        for pipe in self.parents:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for pipe in self.parents:
            try:
                pipe.close()
            except OSError:
                pass
        for process in self.processes:
            process.join(timeout=3.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)

    def __enter__(self) -> "ParallelPixelSwarm":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


class ReplayBuffer:
    """Compact uint8 image replay storage in host RAM."""

    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = int(capacity)
        obs_shape = (OBS_SIZE, OBS_SIZE, 3)
        self.states = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.next_states = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = rng

    def add(self, state: np.ndarray, action: int, reward: float,
            next_state: np.ndarray, done: bool) -> None:
        i = self.position
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.dones[i] = float(done)
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        indices = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.states[indices], self.actions[indices], self.rewards[indices],
            self.next_states[indices], self.dones[indices],
        )


def epsilon_at(step: int, decay_steps: int, start: float, end: float) -> float:
    fraction = min(1.0, max(0.0, step / max(1, decay_steps)))
    return start + fraction * (end - start)


def q_update(
    online: PixelSwarmQNetwork,
    target: PixelSwarmQNetwork,
    optimizer: torch.optim.Optimizer,
    batch: tuple[np.ndarray, ...],
    device: torch.device,
    gamma: float,
) -> float:
    states_np, actions_np, rewards_np, next_states_np, dones_np = batch
    states = torch.from_numpy(states_np).to(device=device, dtype=torch.uint8)
    actions = torch.from_numpy(actions_np).to(device=device, dtype=torch.long)
    rewards = torch.from_numpy(rewards_np).to(device=device, dtype=torch.float32)
    next_states = torch.from_numpy(next_states_np).to(device=device, dtype=torch.uint8)
    dones = torch.from_numpy(dones_np).to(device=device, dtype=torch.float32)

    current_q = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    # Double DQN: online network chooses the next action; target network values it.
    with torch.no_grad():
        next_actions = online(next_states).argmax(dim=1)
        next_q = target(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        expected_q = rewards + gamma * (1.0 - dones) * next_q
    loss = F.smooth_l1_loss(current_q, expected_q)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), max_norm=10.0)
    optimizer.step()
    return float(loss.detach().cpu())


def save_checkpoint(path: Path, online: PixelSwarmQNetwork,
                    target: PixelSwarmQNetwork, optimizer: torch.optim.Optimizer,
                    config: dict[str, Any], env_steps: int, gradient_steps: int,
                    epsilon: float, device: torch.device) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "online_state_dict": online.state_dict(),
        "target_state_dict": target.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "environment_steps": env_steps,
        "gradient_steps": gradient_steps,
        "epsilon": epsilon,
        "device_at_save": str(device),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }, path)


def write_csv_row(path: Path, row: dict[str, Any], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _cumulative_max(values: list[float]) -> list[float]:
    """Return the running maximum, retaining the best value at every point."""
    best = float("-inf")
    result: list[float] = []
    for value in values:
        best = max(best, float(value))
        result.append(best)
    return result


def save_training_plot(metrics_path: Path, output_path: Path) -> None:
    """Plot current performance and high-water marks accumulated during training.

    The primary curve is the best 20-episode mean observed so far. The best
    single-episode kill count is also shown as a second, more volatile record.
    This ensures that a later dip in recent performance never erases the best
    result previously achieved by the agent.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not metrics_path.exists():
        return
    with metrics_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return

    x = [int(row["environment_steps"]) for row in rows]
    recent_mean = [float(row.get("mean_20_episode_kills") or 0.0) for row in rows]

    # New logs store both running records explicitly. For older logs, derive
    # the best rolling mean from their recorded recent means.
    best_mean_values = [
        float(row["best_20_episode_mean_kills_so_far"])
        if row.get("best_20_episode_mean_kills_so_far") not in (None, "")
        else value
        for row, value in zip(rows, _cumulative_max(recent_mean))
    ]
    best_single_values = [
        float(row["best_episode_kills_so_far"])
        if row.get("best_episode_kills_so_far") not in (None, "")
        else float("nan")
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(
        x, recent_mean, color="0.55", linewidth=1.2, alpha=0.65,
        label="Recent 20-episode mean",
    )
    ax.plot(
        x, best_mean_values, linewidth=2.6,
        label="Best 20-episode mean so far",
    )
    if any(np.isfinite(value) for value in best_single_values):
        ax.plot(
            x, best_single_values, linestyle="--", linewidth=1.8,
            label="Best single episode so far",
        )
    ax.set_xlabel("Environment transitions")
    ax.set_ylabel("Kills per episode")
    ax.set_title("Pixel Swarm — Double DQN best results so far")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def resolve_torch_device(device_name: str, *, set_current: bool = False) -> torch.device:
    """Resolve a user-facing device name to a concrete, validated torch.device.

    ``torch.device("cuda")`` is valid for tensor placement, but
    ``torch.cuda.set_device`` requires an explicit index. Normalize the alias
    to ``cuda:0`` (or the requested ``cuda:N``) before selecting the device.
    """
    try:
        device = torch.device(device_name)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Invalid --device value {device_name!r}. Use 'cpu', 'cuda', or 'cuda:N'."
        ) from exc

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False. Install a CUDA-enabled "
                "PyTorch build compatible with your NVIDIA driver, then verify with "
                "python -c 'import torch; print(torch.cuda.is_available(), torch.version.cuda)' . "
                "Use --device cpu only for a temporary smoke test."
            )
        device_index = 0 if device.index is None else device.index
        device_count = torch.cuda.device_count()
        if device_index < 0 or device_index >= device_count:
            raise RuntimeError(
                f"CUDA device cuda:{device_index} was requested, but only {device_count} "
                "CUDA device(s) are visible. Check CUDA_VISIBLE_DEVICES and your driver."
            )
        device = torch.device("cuda", device_index)
        if set_current:
            # set_device accepts an integer or an indexed torch.device, not bare "cuda".
            torch.cuda.set_device(device_index)
    elif device.type != "cpu":
        raise ValueError(
            f"Unsupported --device value {device_name!r}. Use 'cpu', 'cuda', or 'cuda:N'."
        )

    return device


def validate_checkpoint_architecture(checkpoint: dict[str, Any]) -> None:
    """Reject checkpoints trained with a different flatten/normalization layout."""
    saved_config = checkpoint.get("config", {})
    version = saved_config.get("policy_architecture_version") if isinstance(saved_config, dict) else None
    if version != POLICY_ARCHITECTURE_VERSION:
        raise RuntimeError(
            "This DQN checkpoint predates the shared GPT/DQN forward-pass layout "
            "(H,W,C flattening and bias-after-normalization). Its tensor shapes may "
            "match, but its weights have different feature meanings. Start a fresh "
            "training run; this checkpoint is not compatible with the current policy."
        )


def train(args: argparse.Namespace) -> int:
    device = resolve_torch_device(args.device, set_current=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.set_num_threads(1)

    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    online = PixelSwarmQNetwork().to(device)
    target = PixelSwarmQNetwork().to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=args.learning_rate)
    replay = ReplayBuffer(args.replay_size, np_rng)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(args.output_dir) / f"dqn_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "algorithm": "Double DQN with experience replay and a target network",
        "game": GAME_NAME,
        "game_version": "1.4",
        "policy_action_space_version": ACTION_SPACE_VERSION,
        "policy_architecture_version": POLICY_ARCHITECTURE_VERSION,
        "feature_map_flatten_order": "H,W,C row-major (matches GPT ManualCNN)",
        "forward_normalization": f"weighted sum divided by sqrt(fan_in), then bias; dense1 divided by sqrt({FLATTENED_FEATURES}); linear 45-score output divided by sqrt({HIDDEN_WIDTH}), then bias",
        "seed": args.seed,
        "target_kills_to_win": PLAYER_WIN_KILLS,
        "max_steps_per_episode": args.max_steps,
        "enemy_spawn_pacing": {
            "start_interval_frames": ENEMY_SPAWN_START_INTERVAL,
            "minimum_interval_frames": ENEMY_SPAWN_MIN_INTERVAL,
            "ramp_frames": min(ENEMY_SPAWN_RAMP_FRAMES, max(1, args.max_steps // 2)),
            "ramp_reaches_max_within_first_100_kills": True,
            "maximum_live_enemies": MAX_LIVE_ENEMIES,
        },
        "num_parallel_environments": args.num_envs,
        "parallelism": "CPU game simulation in spawned processes; batched CNN inference and learning on CUDA",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "observation_shape": [OBS_SIZE, OBS_SIZE, 3],
        "movement_choices": [
            {"name": name, "move_x": vector[0], "move_y": vector[1]}
            for name, vector in zip(MOVEMENT_ACTION_NAMES, MOVEMENT_ACTIONS)
        ],
        "shooting_choices": list(SHOOT_ACTIONS),
        "joint_discrete_action_count": NUM_ACTIONS,
        "action_index_order": list(ACTION_NAMES),
        "cnn_architecture": CNN_ARCHITECTURE_DESCRIPTION,
        "cnn_parameter_target": 10_000,
        "parameter_count": DQN_PARAMETER_COUNT,
        "total_environment_steps": args.total_env_steps,
        "batch_size": args.batch_size,
        "replay_capacity": args.replay_size,
        "learning_starts": args.learning_starts,
        "train_frequency_vector_steps": args.train_frequency,
        "effective_gradient_updates_per_environment_transition": 1.0 / (args.num_envs * args.train_frequency),
        "target_update_gradient_steps": args.target_update,
        "gamma": args.gamma,
        "learning_rate": args.learning_rate,
        "epsilon_start": args.epsilon_start,
        "epsilon_end": args.epsilon_end,
        "epsilon_decay_environment_steps": args.epsilon_decay_steps,
        "reward_shaping_location": "pixel_swarm_dqn.py only; the shared game engine's stats['reward'] is ignored",
        "reward_shaping": dict(DQN_REWARD_WEIGHTS),
        "network_initialization": "He-normal std=sqrt(2) for layers normalized by sqrt(fan_in); Xavier gain=0.5 for Q head",
        "created_at_utc": utc_now(),
    }
    write_json(run_dir / "training_config.json", config)
    print(f"DQN run directory: {run_dir.resolve()}")
    print(f"Device: {device} | game workers: {args.num_envs} | Q actions: {NUM_ACTIONS}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    # Two uint8 replay image arrays consume about 2 * capacity * 32*32*3 bytes.
    replay_gib = 2 * args.replay_size * OBS_SIZE * OBS_SIZE * 3 / (1024 ** 3)
    print(f"Replay image allocation: approximately {replay_gib:.2f} GiB host RAM.")

    episode_fields = [
        "episode", "env_index", "seed", "steps", "return", "kills", "won",
        "terminal_reason", "shots_fired", "shots_hit", "shot_accuracy", "powerups_collected",
        "damage_taken", "ended_at_utc",
    ]
    metric_fields = [
        "environment_steps", "gradient_steps", "epsilon", "loss",
        "mean_20_episode_kills", "best_20_episode_mean_kills_so_far",
        "best_episode_kills_so_far", "mean_20_episode_steps",
        "recent20_player_defeated", "recent20_time_limit", "recent20_wins",
        "total_player_defeated", "total_time_limit", "total_wins",
        "episodes_completed", "cuda_memory_allocated_mb",
    ]
    episode_csv = run_dir / "episodes.csv"
    metrics_csv = run_dir / "training_metrics.csv"
    episodes: list[dict[str, Any]] = []
    recent_kills: deque[float] = deque(maxlen=20)
    recent_episode_steps: deque[int] = deque(maxlen=20)
    recent_terminal_reasons: deque[str] = deque(maxlen=20)
    terminal_reason_counts: Counter[str] = Counter()
    best_episode_kills_so_far = 0
    best_20_episode_mean_kills_so_far = 0.0
    episode_returns = np.zeros(args.num_envs, dtype=np.float64)
    episode_lengths = np.zeros(args.num_envs, dtype=np.int64)
    episode_ids = np.zeros(args.num_envs, dtype=np.int64)
    completed_episodes = 0
    gradient_steps = 0
    last_loss = 0.0
    last_checkpoint_at = 0
    env_steps = 0
    epsilon = args.epsilon_start
    next_reset_seeds = [args.seed + i * 100_003 for i in range(args.num_envs)]

    with ParallelPixelSwarm(args.num_envs, args.max_steps) as vector_env:
        observations = vector_env.reset(next_reset_seeds)
        start_time = time.perf_counter()
        while env_steps < args.total_env_steps:
            epsilon = epsilon_at(
                env_steps, args.epsilon_decay_steps, args.epsilon_start, args.epsilon_end
            )
            obs_tensor = torch.from_numpy(observations).to(device=device, dtype=torch.uint8)
            with torch.no_grad():
                greedy_actions = online(obs_tensor).argmax(dim=1).detach().cpu().numpy()
            actions = greedy_actions.astype(np.int64, copy=True)
            random_mask = np_rng.random(args.num_envs) < epsilon
            if np.any(random_mask):
                actions[random_mask] = np_rng.integers(0, NUM_ACTIONS, size=int(random_mask.sum()))

            action_vectors = action_indices_to_vectors(actions)
            next_observations, rewards, dones, infos = vector_env.step(action_vectors)
            for env_index in range(args.num_envs):
                replay.add(
                    observations[env_index], int(actions[env_index]), float(rewards[env_index]),
                    next_observations[env_index], bool(dones[env_index]),
                )
                episode_returns[env_index] += float(rewards[env_index])
                episode_lengths[env_index] += 1

                if dones[env_index]:
                    info = infos[env_index]
                    completed_episodes += 1
                    episode_ids[env_index] += 1
                    episode_kills = int(info["kills"])
                    recent_kills.append(float(episode_kills))
                    best_episode_kills_so_far = max(best_episode_kills_so_far, episode_kills)
                    # Update the rolling-performance record on every episode
                    # completion so a peak between checkpoint intervals is never lost.
                    recent_mean_at_episode_end = float(np.mean(recent_kills))
                    best_20_episode_mean_kills_so_far = max(
                        best_20_episode_mean_kills_so_far, recent_mean_at_episode_end
                    )
                    recent_episode_steps.append(int(episode_lengths[env_index]))
                    terminal_reason = str(info.get("terminal_reason") or "unknown")
                    recent_terminal_reasons.append(terminal_reason)
                    terminal_reason_counts[terminal_reason] += 1
                    episode_row = {
                        "episode": completed_episodes,
                        "env_index": env_index,
                        "seed": next_reset_seeds[env_index],
                        "steps": int(episode_lengths[env_index]),
                        "return": float(episode_returns[env_index]),
                        "kills": int(info["kills"]),
                        "won": bool(info["won"]),
                        "terminal_reason": terminal_reason,
                        "shots_fired": int(info["shots_fired"]),
                        "shots_hit": int(info["shots_hit"]),
                        "shot_accuracy": float(info["shot_accuracy"]),
                        "powerups_collected": int(info["powerups_collected"]),
                        "damage_taken": int(info["damage_taken"]),
                        "ended_at_utc": utc_now(),
                    }
                    episodes.append(episode_row)
                    write_csv_row(episode_csv, episode_row, episode_fields)
                    episode_returns[env_index] = 0.0
                    episode_lengths[env_index] = 0
                    next_reset_seeds[env_index] = (
                        args.seed + env_index * 100_003 + int(episode_ids[env_index]) * 1_000_003
                    )
                    next_observations[env_index] = vector_env.reset_at(
                        env_index, next_reset_seeds[env_index]
                    )

            observations = next_observations
            env_steps += args.num_envs

            if (env_steps >= args.learning_starts and replay.size >= args.batch_size
                    and (env_steps // args.num_envs) % args.train_frequency == 0):
                last_loss = q_update(
                    online, target, optimizer, replay.sample(args.batch_size), device, args.gamma
                )
                gradient_steps += 1
                if gradient_steps % args.target_update == 0:
                    target.load_state_dict(online.state_dict())

            if env_steps - last_checkpoint_at >= args.checkpoint_interval:
                elapsed = max(1e-9, time.perf_counter() - start_time)
                recent_mean = float(np.mean(recent_kills)) if recent_kills else 0.0
                best_20_episode_mean_kills_so_far = max(
                    best_20_episode_mean_kills_so_far, recent_mean
                )
                recent_mean_steps = float(np.mean(recent_episode_steps)) if recent_episode_steps else 0.0
                recent_reason_counts = Counter(recent_terminal_reasons)
                cuda_memory = (
                    torch.cuda.memory_allocated(device) / (1024 ** 2)
                    if device.type == "cuda" else 0.0
                )
                metric_row = {
                    "environment_steps": env_steps,
                    "gradient_steps": gradient_steps,
                    "epsilon": epsilon,
                    "loss": last_loss,
                    "mean_20_episode_kills": recent_mean,
                    "best_20_episode_mean_kills_so_far": best_20_episode_mean_kills_so_far,
                    "best_episode_kills_so_far": best_episode_kills_so_far,
                    "mean_20_episode_steps": recent_mean_steps,
                    "recent20_player_defeated": recent_reason_counts.get("player_defeated", 0),
                    "recent20_time_limit": recent_reason_counts.get("time_limit", 0),
                    "recent20_wins": recent_reason_counts.get("win_target_kills", 0),
                    "total_player_defeated": terminal_reason_counts.get("player_defeated", 0),
                    "total_time_limit": terminal_reason_counts.get("time_limit", 0),
                    "total_wins": terminal_reason_counts.get("win_target_kills", 0),
                    "episodes_completed": completed_episodes,
                    "cuda_memory_allocated_mb": cuda_memory,
                }
                write_csv_row(metrics_csv, metric_row, metric_fields)
                save_training_plot(metrics_csv, run_dir / "training.png")
                save_checkpoint(
                    run_dir / "checkpoint_latest.pt", online, target, optimizer,
                    config, env_steps, gradient_steps, epsilon, device,
                )
                last_checkpoint_at = env_steps
                fps = env_steps / elapsed
                print(
                    f"steps={env_steps:,}/{args.total_env_steps:,} | eps={epsilon:.3f} | "
                    f"loss={last_loss:.4f} | recent20={recent_mean:.1f} kills/ep, "
                    f"best20={best_20_episode_mean_kills_so_far:.1f}, "
                    f"record={best_episode_kills_so_far} kills | "
                    f"{recent_mean_steps:.0f} frames/ep | "
                    f"ends(death/timeout/win)="
                    f"{recent_reason_counts.get('player_defeated', 0)}/"
                    f"{recent_reason_counts.get('time_limit', 0)}/"
                    f"{recent_reason_counts.get('win_target_kills', 0)} | "
                    f"episodes={completed_episodes} | {fps:.1f} env steps/s"
                )

    final_epsilon = epsilon_at(
        env_steps, args.epsilon_decay_steps, args.epsilon_start, args.epsilon_end
    )
    if env_steps > last_checkpoint_at:
        cuda_memory = (
            torch.cuda.memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda" else 0.0
        )
        recent_reason_counts = Counter(recent_terminal_reasons)
        final_recent_mean = float(np.mean(recent_kills)) if recent_kills else 0.0
        best_20_episode_mean_kills_so_far = max(
            best_20_episode_mean_kills_so_far, final_recent_mean
        )
        write_csv_row(metrics_csv, {
            "environment_steps": env_steps,
            "gradient_steps": gradient_steps,
            "epsilon": final_epsilon,
            "loss": last_loss,
            "mean_20_episode_kills": final_recent_mean,
            "best_20_episode_mean_kills_so_far": best_20_episode_mean_kills_so_far,
            "best_episode_kills_so_far": best_episode_kills_so_far,
            "mean_20_episode_steps": float(np.mean(recent_episode_steps)) if recent_episode_steps else 0.0,
            "recent20_player_defeated": recent_reason_counts.get("player_defeated", 0),
            "recent20_time_limit": recent_reason_counts.get("time_limit", 0),
            "recent20_wins": recent_reason_counts.get("win_target_kills", 0),
            "total_player_defeated": terminal_reason_counts.get("player_defeated", 0),
            "total_time_limit": terminal_reason_counts.get("time_limit", 0),
            "total_wins": terminal_reason_counts.get("win_target_kills", 0),
            "episodes_completed": completed_episodes,
            "cuda_memory_allocated_mb": cuda_memory,
        }, metric_fields)
    save_checkpoint(
        run_dir / "checkpoint_final.pt", online, target, optimizer,
        config, env_steps, gradient_steps, final_epsilon, device,
    )
    save_training_plot(metrics_csv, run_dir / "training.png")
    write_json(run_dir / "training_summary.json", {
        "status": "completed",
        "environment_steps": env_steps,
        "gradient_steps": gradient_steps,
        "episodes_completed": completed_episodes,
        "mean_recent_20_episode_kills": float(np.mean(recent_kills)) if recent_kills else None,
        "mean_recent_20_episode_steps": float(np.mean(recent_episode_steps)) if recent_episode_steps else None,
        "mean_episode_steps_all_completed": float(np.mean([row["steps"] for row in episodes])) if episodes else None,
        "terminal_reason_counts": dict(terminal_reason_counts),
        "episodes_ended_by_player_defeat": terminal_reason_counts.get("player_defeated", 0),
        "episodes_ended_by_time_limit": terminal_reason_counts.get("time_limit", 0),
        "wins": terminal_reason_counts.get("win_target_kills", 0),
        "best_episode_kills": best_episode_kills_so_far,
        "best_20_episode_mean_kills": best_20_episode_mean_kills_so_far,
        "final_checkpoint": str((run_dir / "checkpoint_final.pt").resolve()),
        "elapsed_seconds": time.perf_counter() - start_time,
    })
    print(f"Training complete. Final checkpoint: {run_dir / 'checkpoint_final.pt'}")
    return 0


def evaluate(args: argparse.Namespace) -> int:
    device = resolve_torch_device(args.device, set_current=True)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    validate_checkpoint_architecture(checkpoint)
    network = PixelSwarmQNetwork().to(device)
    network.load_state_dict(checkpoint["online_state_dict"])
    network.eval()

    render = args.render
    pygame = window = font = clock = None
    if render:
        pygame, window, (font, clock) = initialize_display()

    run_dir = Path(args.output_dir) / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    try:
        for episode in range(args.eval_episodes):
            seed = args.seed + episode
            game = PixelSwarmGame(max_steps=args.max_steps, target_kills=PLAYER_WIN_KILLS)
            observation = game.reset(seed)
            log_path = run_dir / f"episode_{episode + 1:03d}.jsonl"
            observations: list[np.ndarray] = []
            actions: list[int] = []
            with log_path.open("w", encoding="utf-8") as log:
                while not game.game_over:
                    obs_tensor = torch.from_numpy(observation[None, ...]).to(
                        device=device, dtype=torch.uint8
                    )
                    with torch.no_grad():
                        action_index = int(network(obs_tensor).argmax(dim=1).item())
                    action_vector = action_index_to_vector(action_index)
                    observations.append(observation.copy())
                    actions.append(action_index)
                    observation, stats = game.step(action_vector)
                    log.write(json.dumps({
                        "frame": stats["frame"], "action_index": action_index,
                        "action_decoded": decode_action_index(action_index),
                        "action_vector": action_vector.tolist(), "stats": stats,
                    }, separators=(",", ":")) + "\n")
                    if render:
                        if not display_game_frame(
                            pygame, window, font, game,
                            attempt_text=f"DQN eval {episode + 1}/{args.eval_episodes}",
                            fps_clock=clock,
                        ):
                            break
            stats = game.get_stats()
            episode_result = {
                "episode": episode + 1, "seed": seed, "kills": stats["kills"],
                "score": stats["score"], "steps": stats["frame"], "won": stats["won"],
                "terminal_reason": stats["terminal_reason"], "health": stats["health"],
                "shots_fired": stats["shots_fired"], "shots_hit": stats["shots_hit"],
                "shot_accuracy": stats["shot_accuracy"],
                "powerups_collected": stats["powerups_collected"],
                "step_log": str(log_path),
            }
            results.append(episode_result)
            np.savez_compressed(
                run_dir / f"episode_{episode + 1:03d}_observations.npz",
                observations=np.stack(observations).astype(np.uint8) if observations else np.empty((0, OBS_SIZE, OBS_SIZE, 3), dtype=np.uint8),
                action_indices=np.asarray(actions, dtype=np.int64),
            )
            print(json.dumps(episode_result, indent=2))
    finally:
        if render and pygame is not None:
            pygame.quit()

    write_json(run_dir / "evaluation_summary.json", {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "device": str(device), "seed_base": args.seed,
        "target_kills_to_win": PLAYER_WIN_KILLS, "results": results,
    })
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or evaluate a parallel CNN Double-DQN Pixel Swarm agent.")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--device", default="cuda", help="Compute device: cpu, cuda (defaults to cuda:0), or a specific device such as cuda:1. CUDA is the default for the RTX 3090.")
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_DEFAULT)
    parser.add_argument("--num-envs", type=int, default=8, help="Number of parallel CPU game processes.")
    parser.add_argument("--total-env-steps", type=int, default=500_000, help="Total transitions collected across all environments.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--train-frequency", type=int, default=1, help="One gradient update per this many vector steps (8 envs -> 1 update per 8 transitions by default).")
    parser.add_argument("--target-update", type=int, default=1_000, help="Gradient steps between target-network syncs.")
    parser.add_argument("--gamma", type=float, default=0.995, help="Discount factor; higher value rewards longer survival and delayed hits.")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=1_000_000)
    parser.add_argument("--checkpoint-interval", type=int, default=25_000)
    parser.add_argument("--output-dir", default="pixel_swarm_dqn_runs")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint path for --mode eval.")
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--render", action="store_true", help="Render --mode eval episodes (parallel training stays headless).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.max_steps < 1:
            parser.error("--max-steps must be >= 1")
        if args.mode == "train":
            if args.render:
                parser.error("--render is only supported with --mode eval; training uses parallel headless workers")
            if args.total_env_steps < 1 or args.num_envs < 1 or args.batch_size < 1:
                parser.error("--total-env-steps, --num-envs, and --batch-size must be >= 1")
            if args.replay_size < args.batch_size:
                parser.error("--replay-size must be >= --batch-size")
            if args.learning_starts < 0 or args.train_frequency < 1 or args.target_update < 1:
                parser.error("--learning-starts must be >= 0; --train-frequency and --target-update must be >= 1")
            if args.checkpoint_interval < 1 or args.learning_rate <= 0:
                parser.error("--checkpoint-interval and --learning-rate must be positive")
            if not 0.0 <= args.gamma <= 1.0:
                parser.error("--gamma must be between 0 and 1")
            if not (0.0 <= args.epsilon_end <= args.epsilon_start <= 1.0):
                parser.error("epsilon values must satisfy 0 <= epsilon-end <= epsilon-start <= 1")
            if args.epsilon_decay_steps < 1:
                parser.error("--epsilon-decay-steps must be >= 1")
            return train(args)
        if args.mode == "eval":
            if not args.checkpoint:
                parser.error("--checkpoint is required when --mode eval")
            if args.eval_episodes < 1:
                parser.error("--eval-episodes must be >= 1")
            return evaluate(args)
    except KeyboardInterrupt:
        print("Interrupted; progress checkpoints remain in the run folder.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
