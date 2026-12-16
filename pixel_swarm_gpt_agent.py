#!/usr/bin/env python3
"""GPT-designed CNN policies for Pixel Swarm.

The shared game engine lives in pixel_swarm_game.py; this module contains only
GPT-based candidate generation, CNN inference, experiment evaluation, and logging.
Each GPT candidate manually specifies every scalar in a compact CNN. The CNN
observes a 32x32 RGB image and scores the same 45 joint movement/shooting
choices used by the DQN policy. Each candidate plays the same seeded scenario.

Raw private chain-of-thought is not available through the API. When supported,
Responses API reasoning summaries are saved as separate audit files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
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
    components_to_action_index,
    decode_action_index,
)
from pixel_swarm_architecture import (
    CNN_ARCHITECTURE_DESCRIPTION,
    CNN_LAYOUT,
    CNN_PARAMETER_COUNT,
    CNN_PARAMETER_SHAPES,
    CONV_CHANNELS,
    FLATTENED_FEATURES,
    HIDDEN_WIDTH,
)
from pixel_swarm_game import (
    ENEMY_SPAWN_MIN_INTERVAL,
    ENEMY_SPAWN_RAMP_FRAMES,
    ENEMY_SPAWN_START_INTERVAL,
    GAME_NAME,
    MAX_LIVE_ENEMIES,
    MAX_STEPS_DEFAULT,
    OBS_SIZE,
    PLAYER_MAX_HEALTH,
    PLAYER_WIN_KILLS,
    SEED_DEFAULT,
    WORLD_SIZE,
    PixelSwarmGame,
    display_game_frame,
    initialize_display,
)

# -----------------------------------------------------------------------------
# Experiment defaults
# -----------------------------------------------------------------------------
DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_REASONING_SUMMARY = "auto"
MAX_OUTPUT_TOKENS = 100_000
MAX_PARAMETER_MAGNITUDE = 2.5
ATTEMPTS_DEFAULT = 10


# The selected ~10k architecture, layout, shapes and count are shared with DQN.
# Both implementations must preserve this flat parameter order and HWC feature order.

GENERATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        # Constrain the vector length at the API schema level. Without these
        # constraints, strict Structured Outputs guarantees a JSON array but
        # does not guarantee that it contains exactly the network's parameter
        # count. This prevents overlong/short vectors before they reach NumPy.
        "parameters": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": CNN_PARAMETER_COUNT,
            "maxItems": CNN_PARAMETER_COUNT,
            "description": (
                f"Exactly {CNN_PARAMETER_COUNT} finite scalar CNN parameters, "
                "in the layer order and shapes described in the system prompt."
            ),
        },
        "design_summary": {"type": "string"},
        "change_summary": {"type": "string"},
        "previous_attempt_feedback": {"type": "string"},
    },
    "required": [
        "parameters", "design_summary", "change_summary", "previous_attempt_feedback"
    ],
    "additionalProperties": False,
}

FINAL_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "final_feedback": {"type": "string"},
        "observations": {"type": "string"},
        "suggested_next_experiment": {"type": "string"},
    },
    "required": ["final_feedback", "observations", "suggested_next_experiment"],
    "additionalProperties": False,
}

CSV_FIELDS = [
    "attempt", "score", "kills", "won", "terminal_reason", "steps", "survival_fraction", "final_health",
    "shots_fired", "shots_hit", "shot_accuracy", "powerups_collected",
    "damage_taken", "enemies_spawned", "spawn_top", "spawn_right", "spawn_bottom",
    "spawn_left", "environment_seed", "agent_seed_label", "weights_file", "step_log_file",
]



def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def append_jsonl(file: Any, payload: dict[str, Any]) -> None:
    file.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    file.write("\n")
    file.flush()


def sdk_obj_to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    return {}


def response_usage(response: Any) -> dict[str, Any] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json")
    return usage if isinstance(usage, dict) else {"repr": str(usage)}


def response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    chunks: list[str] = []
    for out in getattr(response, "output", []) or []:
        item = sdk_obj_to_dict(out)
        if item.get("type") != "message":
            continue
        for content in item.get("content", []) or []:
            block = sdk_obj_to_dict(content)
            if block.get("type") == "output_text" and isinstance(block.get("text"), str):
                chunks.append(block["text"])
            elif block.get("type") == "refusal":
                raise RuntimeError(f"The model refused: {block.get('refusal', '')}")
    return "\n".join(chunks).strip()


def extract_reasoning_summary(response: Any) -> list[str]:
    summaries: list[str] = []
    for out in getattr(response, "output", []) or []:
        item = sdk_obj_to_dict(out)
        if item.get("type") != "reasoning":
            continue
        for block in item.get("summary", []) or []:
            summary = sdk_obj_to_dict(block)
            text = summary.get("text")
            if summary.get("type") == "summary_text" and isinstance(text, str) and text.strip():
                summaries.append(text.strip())
    return summaries


def save_reasoning_summary(response: Any, prefix: Path, setting: str) -> list[str]:
    summaries = extract_reasoning_summary(response)
    write_json(prefix.with_suffix(".json"), {
        "source": "Responses API reasoning.summary",
        "summary_setting": setting,
        "summary_count": len(summaries),
        "summaries": summaries,
        "note": "API-provided reasoning summary, not raw private chain-of-thought.",
    })
    if summaries:
        readable = "\n\n---\n\n".join(summaries)
    elif setting == "none":
        readable = "Reasoning summaries were disabled for this call."
    else:
        readable = "No reasoning summary was returned by the API for this call."
    prefix.with_suffix(".txt").write_text(readable + "\n", encoding="utf-8")
    return summaries


def reasoning_config(effort: str, summary: str) -> dict[str, str]:
    config = {"effort": effort}
    if summary != "none":
        config["summary"] = summary
    return config


def check_response_completed(response: Any, purpose: str) -> None:
    status = getattr(response, "status", None)
    if status not in (None, "completed"):
        detail = getattr(response, "incomplete_details", None)
        raise RuntimeError(
            f"Responses API {purpose} did not complete (status={status}, details={detail}). "
            "Increase MAX_OUTPUT_TOKENS or inspect the saved request/response metadata."
        )


def make_openai_client() -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Missing OpenAI SDK. Install with: python -m pip install openai") from exc
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI()


# -----------------------------------------------------------------------------
# CNN implementation using NumPy only (no PyTorch required)
# -----------------------------------------------------------------------------
def conv2d_valid_stride(image: np.ndarray, weights: np.ndarray, bias: np.ndarray,
                        stride: int = 2) -> np.ndarray:
    """HWC valid convolution with OIHW weights, using NumPy's strided view."""
    kh, kw = weights.shape[2], weights.shape[3]
    windows = np.lib.stride_tricks.sliding_window_view(image, (kh, kw), axis=(0, 1))
    windows = windows[::stride, ::stride, :, :, :]
    output = np.einsum("hwckl,ockl->hwo", windows, weights, optimize=True)
    return output / math.sqrt(weights.shape[1] * kh * kw) + bias.reshape(1, 1, -1)


@dataclass
class ManualCNN:
    conv1_w: np.ndarray
    conv1_b: np.ndarray
    conv2_w: np.ndarray
    conv2_b: np.ndarray
    conv3_w: np.ndarray
    conv3_b: np.ndarray
    dense1_w: np.ndarray
    dense1_b: np.ndarray
    dense2_w: np.ndarray
    dense2_b: np.ndarray
    design_summary: str = ""
    change_summary: str = ""
    previous_attempt_feedback: str = ""
    response_id: str | None = None
    returned_model: str | None = None

    def __post_init__(self) -> None:
        expected = CNN_PARAMETER_SHAPES
        for name, shape in expected.items():
            array = np.asarray(getattr(self, name), dtype=np.float32)
            if array.shape != shape:
                raise ValueError(f"{name} must have shape {shape}; got {array.shape}")
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains NaN or infinite values")
            if np.max(np.abs(array), initial=0.0) > MAX_PARAMETER_MAGNITUDE:
                raise ValueError(
                    f"{name} contains a value exceeding +/-{MAX_PARAMETER_MAGNITUDE}"
                )
            setattr(self, name, array)

    def predict(self, observation: np.ndarray) -> np.ndarray:
        image = np.asarray(observation, dtype=np.float32)
        if image.shape != (OBS_SIZE, OBS_SIZE, 3):
            raise ValueError(f"Expected observation shape {(OBS_SIZE, OBS_SIZE, 3)}; got {image.shape}")
        x = image / 127.5 - 1.0
        x = np.maximum(0.0, conv2d_valid_stride(x, self.conv1_w, self.conv1_b))
        x = np.maximum(0.0, conv2d_valid_stride(x, self.conv2_w, self.conv2_b))
        x = np.maximum(0.0, conv2d_valid_stride(x, self.conv3_w, self.conv3_b))
        # Preserve coarse spatial position for dodging and directional shooting.
        x = x.reshape(-1)
        x = np.maximum(
            0.0,
            (x @ self.dense1_w.T) / math.sqrt(float(FLATTENED_FEATURES)) + self.dense1_b,
        )
        # Linear 45-way action scores; the DQN interprets the same outputs as Q-values.
        x = (x @ self.dense2_w.T) / math.sqrt(float(HIDDEN_WIDTH)) + self.dense2_b
        return x.astype(np.float32)

    @classmethod
    def from_response(cls, data: dict[str, Any]) -> "ManualCNN":
        flat = np.asarray(data.get("parameters", []), dtype=np.float32)
        if flat.shape != (CNN_PARAMETER_COUNT,):
            raise ValueError(
                f"GPT must return exactly {CNN_PARAMETER_COUNT} CNN parameters; got {flat.size}. "
                "The Responses API schema now enforces this with minItems=maxItems; "
                "check that you are running the latest pixel_swarm_gpt_agent.py and "
                "that the saved generation_request.json uses the updated schema."
            )
        if not np.all(np.isfinite(flat)):
            raise ValueError("GPT returned non-finite CNN parameters")
        if np.max(np.abs(flat), initial=0.0) > MAX_PARAMETER_MAGNITUDE:
            raise ValueError(f"GPT returned weights outside +/-{MAX_PARAMETER_MAGNITUDE}")
        values: dict[str, np.ndarray] = {}
        offset = 0
        shapes = CNN_PARAMETER_SHAPES
        for name, size in CNN_LAYOUT:
            count = int(size)
            values[name.replace("_weights", "_w").replace("_biases", "_b")] = (
                flat[offset:offset + count].reshape(shapes[
                    name.replace("_weights", "_w").replace("_biases", "_b")
                ])
            )
            offset += count
        return cls(
            **values,
            design_summary=str(data.get("design_summary", "")),
            change_summary=str(data.get("change_summary", "")),
            previous_attempt_feedback=str(data.get("previous_attempt_feedback", "")),
        )

    def flat_parameters(self) -> list[float]:
        arrays = [
            self.conv1_w.ravel(), self.conv1_b.ravel(),
            self.conv2_w.ravel(), self.conv2_b.ravel(),
            self.conv3_w.ravel(), self.conv3_b.ravel(),
            self.dense1_w.ravel(), self.dense1_b.ravel(),
            self.dense2_w.ravel(), self.dense2_b.ravel(),
        ]
        return np.concatenate(arrays).astype(float).tolist()

    def to_json(self) -> dict[str, Any]:
        return {
            "game": GAME_NAME,
            "architecture": CNN_ARCHITECTURE_DESCRIPTION,
            "parameter_count": CNN_PARAMETER_COUNT,
            "parameter_target": 10_000,
            "input_order": "32x32 RGB image; values normalized by x/127.5 - 1",
            "convolution": "valid convolution, stride 2, OIHW weight order, each layer divided by sqrt(fan_in), ReLU",
            "spatial_features": f"flattened 3x3x{CONV_CHANNELS[2]} feature map ({FLATTENED_FEATURES} values); no global pooling",
            "dense_activation": "ReLU hidden layer, linear 45-score output layer",
            "output_count": NUM_ACTIONS,
            "output_order": list(ACTION_NAMES),
            "output_meaning": "45 scores. Argmax selects one joint movement and shooting action. The exact mapping is movement-major, then shooting choice; this is shared with the DQN policy.",
            "movement_choices": [
                {"name": name, "move_x": vector[0], "move_y": vector[1]}
                for name, vector in zip(MOVEMENT_ACTION_NAMES, MOVEMENT_ACTIONS)
            ],
            "shooting_choices": list(SHOOT_ACTIONS),
            "design_summary": self.design_summary,
            "change_summary": self.change_summary,
            "previous_attempt_feedback": self.previous_attempt_feedback,
            "response_id": self.response_id,
            "returned_model": self.returned_model,
            "weights": {
                "conv1_w": self.conv1_w.tolist(), "conv1_b": self.conv1_b.tolist(),
                "conv2_w": self.conv2_w.tolist(), "conv2_b": self.conv2_b.tolist(),
                "conv3_w": self.conv3_w.tolist(), "conv3_b": self.conv3_b.tolist(),
                "dense1_w": self.dense1_w.tolist(), "dense1_b": self.dense1_b.tolist(),
                "dense2_w": self.dense2_w.tolist(), "dense2_b": self.dense2_b.tolist(),
            },
        }


# -----------------------------------------------------------------------------
# Model prompt and API generation
# -----------------------------------------------------------------------------

def compact_attempt_feedback(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only useful metrics in GPT prompts; full per-frame artifacts stay on disk."""
    fields = (
        "attempt", "score", "kills", "won", "terminal_reason", "steps", "survival_fraction", "final_health",
        "shots_fired", "shots_hit", "shot_accuracy", "damage_taken",
        "powerups_collected", "powerup_counts", "enemies_alive", "enemies_spawned",
        "spawn_counts", "design_summary", "change_summary", "previous_attempt_feedback",
    )
    return [{key: row[key] for key in fields if key in row} for row in results]

def build_generation_input(attempt: int, attempts_total: int, seed_label: int,
                           environment_seed: int, max_steps: int,
                           previous_results: list[dict[str, Any]],
                           best_parameters: list[float] | None,
                           best_attempt: int | None) -> list[dict[str, str]]:
    remaining_including = attempts_total - attempt + 1
    remaining_after = attempts_total - attempt
    # Keep the attempt budget dynamic: the same configured value controls both
    # the outer loop and the explicit budget supplied to GPT on every request.
    attempt_budget_text = (
        f"EXPERIMENT BUDGET (authoritative): this run is configured for "
        f"{attempts_total} total candidate attempts. You are generating candidate "
        f"{attempt} of {attempts_total}. Including this candidate, "
        f"{remaining_including} attempts remain; after this candidate, "
        f"{remaining_after} attempts will remain. Do not assume a fixed number "
        "of attempts; follow these run-specific values.\n\n"
    )
    system = (
        "You are manually designing a visual-control CNN for an original small 8-bit game. "
        "You must choose every scalar parameter yourself. Do not use code, tools, optimizers, "
        "training, or gradient descent. Return only the JSON object required by the schema. "
        "Do not request or provide private chain-of-thought. The short summary fields are "
        "user-visible design notes, not a hidden reasoning transcript.\n\n"
        + attempt_budget_text
        + f"GAME: {GAME_NAME}. The player is a cyan pixel-art ship near the center of a square "
        "128x128 arena. Endless enemies enter from all four edges and move toward the player. "
        "Red squares are ordinary chasers, orange small enemies are fast runners, and purple "
        "large enemies are slower two-hit tanks. Yellow pixels are bullets fired by the player. "
        "Powerups can be gold (rapid fire), cyan (temporary shield), or green (heal). The player "
        "has five health points; contact with enemies causes damage. A win occurs immediately "
        f"at {PLAYER_WIN_KILLS} kills. The game ends in defeat at zero health or at the safety "
        f"limit of {max_steps} frames. Enemy arrivals begin slowly (about one every "
        f"{ENEMY_SPAWN_START_INTERVAL} frames) and ramp to one every {ENEMY_SPAWN_MIN_INTERVAL} "
        f"frames within the first {ENEMY_SPAWN_RAMP_FRAMES} frames; this maximum arrival "
        "rate is reached well before 100 kills can be accumulated. The maximum live enemy count is "
        f"{MAX_LIVE_ENEMIES}.\n\n"
        "INPUT: one 32x32 RGB image. It is area-averaged from a 128x128 8-bit pixel-art render. "
        "The input is normalized channelwise as 2*(pixel/255)-1, so each channel is in [-1,1]. "
        "Channel order is RGB. The outer wall is gray-blue, the floor is very dark navy with a "
        "subtle grid, the player is bright cyan, enemies are red/orange/purple, bullets and the "
        "gun barrel are yellow, and pickups are green/cyan/gold. The small bars at the top-left "
        "show remaining health and active powerups.\n\n"
        f"CNN architecture and exact parameter count: {CNN_PARAMETER_COUNT} scalars "
        f"(the selected approximately 10,000-parameter architecture). The final conv feature "
        "map is flattened in H,W,C row-major order (NOT global-average-pooled), preserving coarse spatial positions.\n"
        f"1) conv1: input 3 channels, output {CONV_CHANNELS[0]} channels, 3x3 kernel, stride 2, valid; "
        f"weights shape {list(CNN_PARAMETER_SHAPES['conv1_w'])} in OIHW order, then {CONV_CHANNELS[0]} biases; ReLU. Output: 15x15x{CONV_CHANNELS[0]}.\n"
        f"2) conv2: input {CONV_CHANNELS[0]}, output {CONV_CHANNELS[1]}, 3x3 kernel, stride 2, valid; "
        f"weights {list(CNN_PARAMETER_SHAPES['conv2_w'])}, then {CONV_CHANNELS[1]} biases; ReLU. Output: 7x7x{CONV_CHANNELS[1]}.\n"
        f"3) conv3: input {CONV_CHANNELS[1]}, output {CONV_CHANNELS[2]}, 3x3 kernel, stride 2, valid; "
        f"weights {list(CNN_PARAMETER_SHAPES['conv3_w'])}, then {CONV_CHANNELS[2]} biases; ReLU. "
        f"Output: 3x3x{CONV_CHANNELS[2]}. Flatten in H,W,C row-major order into {FLATTENED_FEATURES} values.\n"
        f"4) Dense1: {FLATTENED_FEATURES} inputs to {HIDDEN_WIDTH} ReLU units; "
        f"weights {list(CNN_PARAMETER_SHAPES['dense1_w'])} row-major, then {HIDDEN_WIDTH} biases.\n"
        f"5) Dense2: {HIDDEN_WIDTH} inputs to {NUM_ACTIONS} linear action scores (no final activation); "
        f"weights {list(CNN_PARAMETER_SHAPES['dense2_w'])} row-major, then {NUM_ACTIONS} biases.\n"
        "Each convolution output is divided by sqrt(fan_in) before adding bias. Dense1 is "
        f"divided by sqrt({FLATTENED_FEATURES}), dense2 by sqrt({HIDDEN_WIDTH}), before adding bias.\n\n"
        f"FLAT PARAMETER ARRAY ORDER (exactly {CNN_PARAMETER_COUNT} finite numbers; "
        "the API schema enforces this exact array length):\n"
        + "; ".join(
            f"{chr(65 + index)}. {name.replace('_', ' ')}: {count}"
            for index, (name, count) in enumerate(CNN_LAYOUT)
        )
        + f". Total = {CNN_PARAMETER_COUNT}. "
        f"The maximum absolute value of any parameter must be <= {MAX_PARAMETER_MAGNITUDE}.\n\n"
        "OUTPUTS: exactly 45 linear scores, one per joint movement/shooting action. The output order is "
        f"{json.dumps(list(ACTION_NAMES))}. The ordering is movement-major: each of the nine movement "
        "choices (stay, up, down, left, right, up-left, up-right, down-left, down-right) is paired "
        "with the five shooting choices in this order: none, up, down, left, right. Choose the single "
        "highest-scoring output (argmax) and execute that combined action. This exact 45-action mapping "
        "is shared with the DQN agent. Pass the selected action as a 45-element one-hot vector to the game engine. "
        "The game engine also accepts the raw 45 scores and applies argmax. Diagonal movement "
        "is normalized by the game. Arrow directions are screen-relative. There is no mouse aiming and "
        "no automatic nearest-enemy targeting.\n\n"
        f"Goal: reach {PLAYER_WIN_KILLS} kills to win, while avoiding death; the time limit is "
        f"{max_steps} frames. "
        "Balance dodging with WASD-like movement, deliberate directional shooting toward visible "
        "targets, and moving to collect powerups. Consider that bullets travel quickly in straight "
        "lines; anticipating where moving enemies will be can help. The same environment seed is "
        "used for every candidate. Avoid "
        "claiming that an untested parameter adjustment guarantees improvement."
    )
    payload: dict[str, Any] = {
        "attempt": attempt,
        "total_attempts": attempts_total,
        "attempts_remaining_including_this_candidate": remaining_including,
        "attempts_remaining_after_this_candidate": remaining_after,
        "attempt_budget": {
            "total_candidate_attempts": attempts_total,
            "current_candidate_number": attempt,
            "remaining_including_current_candidate": remaining_including,
            "remaining_after_current_candidate": remaining_after,
            "authoritative": True,
            "instruction": "Use this run-specific budget. Do not assume a hardcoded default attempt count.",
        },
        "environment_seed": environment_seed,
        "max_steps": max_steps,
        "win_condition_kills": PLAYER_WIN_KILLS,
        "enemy_spawn_start_interval_frames": ENEMY_SPAWN_START_INTERVAL,
        "enemy_spawn_min_interval_frames": ENEMY_SPAWN_MIN_INTERVAL,
        "agent_seed_label": seed_label,
        "note_about_seed": "Responses API has no sampling seed parameter; agent_seed_label is experiment metadata/prompt context, not deterministic API seeding.",
        "previous_attempt_results": compact_attempt_feedback(previous_results),
        "best_attempt_so_far": best_attempt,
        "instructions": (
            f"Manually create the complete CNN parameters for candidate {attempt} of "
            f"{attempts_total}. The configured experiment budget is {attempts_total} candidates; "
            f"{remaining_including} remain including this candidate and {remaining_after} "
            "remain after it. Every attempt is a new candidate, but you may use the previous "
            "best parameter vector as a starting point and revise it. Use earlier scores, "
            "survival, accuracy, damage and pickup results to guide the next candidate. "
            f"Return exactly {CNN_PARAMETER_COUNT} values in the specified order. Do not assume the experiment "
            "has any fixed attempt count other than the explicit budget supplied here."
        ),
        "required_summary_fields": {
            "design_summary": "Brief description of the proposed visual strategy.",
            "change_summary": "What changed relative to the previous best network, or that this is the first candidate.",
            "previous_attempt_feedback": "What the latest measured score and metrics suggest; say 'No previous attempt' for attempt 1.",
        },
    }
    if best_parameters is not None:
        payload["best_candidate_parameters_to_refine"] = best_parameters
        payload["best_candidate_note"] = f"Best so far is attempt {best_attempt}; refine or replace it as appropriate."
    else:
        payload["best_candidate_note"] = "No existing candidate parameters are available yet."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)},
    ]


def generate_cnn(client: Any, model: str, effort: str, summary_setting: str,
                 seed_label: int, environment_seed: int, max_steps: int,
                 attempt: int, attempts_total: int,
                 previous_results: list[dict[str, Any]], best_parameters: list[float] | None,
                 best_attempt: int | None, attempt_dir: Path) -> ManualCNN:
    messages = build_generation_input(
        attempt, attempts_total, seed_label, environment_seed, max_steps,
        previous_results, best_parameters, best_attempt
    )
    request = {
        "model": model,
        "endpoint": "Responses API",
        "reasoning": reasoning_config(effort, summary_setting),
        "text_format": "strict JSON Schema",
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "environment_seed": environment_seed,
        "max_steps": max_steps,
        "attempt": attempt,
        "total_attempts": attempts_total,
        "attempts_remaining_including_this_candidate": attempts_total - attempt + 1,
        "attempts_remaining_after_this_candidate": attempts_total - attempt,
        "win_condition_kills": PLAYER_WIN_KILLS,
        "enemy_spawn_start_interval_frames": ENEMY_SPAWN_START_INTERVAL,
        "enemy_spawn_min_interval_frames": ENEMY_SPAWN_MIN_INTERVAL,
        "agent_seed_label": seed_label,
        "api_sampling_seed_supported": False,
        "input": messages,
        "reasoning_summary_note": "Only API-provided summary text is saved; raw private chain-of-thought is not exposed.",
    }
    write_json(attempt_dir / "generation_request.json", request)
    try:
        response = client.responses.create(
            model=model,
            input=messages,
            reasoning=reasoning_config(effort, summary_setting),
            text={
                "format": {
                    "type": "json_schema",
                    "name": "pixel_swarm_cnn_parameters",
                    "strict": True,
                    "schema": GENERATION_SCHEMA,
                }
            },
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
    except Exception as exc:
        message = str(exc).lower()
        if summary_setting != "none" and any(
            marker in message for marker in ("verification", "reasoning summary", "summarizer")
        ):
            raise RuntimeError(
                "The API rejected reasoning.summary. Check whether your API organization "
                "has access to reasoning summaries, or rerun with --reasoning-summary none. "
                f"Original API error: {exc}"
            ) from exc
        raise
    check_response_completed(response, "CNN generation")
    raw_text = response_text(response)
    if not raw_text:
        raise RuntimeError("GPT returned no CNN parameter JSON.")
    (attempt_dir / "agent_response.txt").write_text(raw_text + "\n", encoding="utf-8")
    try:
        output = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"GPT output was not valid JSON: {exc}") from exc
    write_json(attempt_dir / "agent_output.json", output)
    save_reasoning_summary(response, attempt_dir / "reasoning_summary", summary_setting)
    network = ManualCNN.from_response(output)
    network.response_id = getattr(response, "id", None)
    network.returned_model = getattr(response, "model", None)
    write_json(attempt_dir / "weights.json", network.to_json())
    write_json(attempt_dir / "generation_metadata.json", {
        "response_id": getattr(response, "id", None),
        "requested_model": model,
        "returned_model": getattr(response, "model", None),
        "status": getattr(response, "status", None),
        "created_at": getattr(response, "created_at", None),
        "reasoning_effort": effort,
        "reasoning_summary_setting": summary_setting,
        "usage": response_usage(response),
        "parameter_count": CNN_PARAMETER_COUNT,
        "received_at_utc": utc_now(),
        "agent_seed_label": seed_label,
        "api_sampling_seed_supported": False,
    })
    return network


# -----------------------------------------------------------------------------
# Evaluator, logging, plots, experiment summaries
# -----------------------------------------------------------------------------


def keyboard_action_from_bools(
    move_left: bool = False, move_right: bool = False,
    move_up: bool = False, move_down: bool = False,
    shoot_up: bool = False, shoot_down: bool = False,
    shoot_left: bool = False, shoot_right: bool = False,
) -> np.ndarray:
    """Build a 45-element one-hot game action from WASD/arrow-key states.

    Movement uses WASD. Shooting uses arrow keys. If multiple shooting arrows
    are held simultaneously, priority is up, down, left, then right.
    """
    move_x = float(move_right) - float(move_left)
    move_y = float(move_down) - float(move_up)
    shoot = "none"
    for held, direction in (
        (shoot_up, "up"), (shoot_down, "down"),
        (shoot_left, "left"), (shoot_right, "right"),
    ):
        if held:
            shoot = direction
            break
    action_index = components_to_action_index(move_x, move_y, shoot)
    return action_index_to_vector(action_index)


def run_human_game(seed: int, max_steps: int) -> int:
    pygame, window, (font, clock) = initialize_display()
    game = PixelSwarmGame(max_steps=max_steps)
    game.reset(seed)
    running = True
    while running and not game.game_over and game.frame < max_steps:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
        if not running:
            break
        keys = pygame.key.get_pressed()
        action = keyboard_action_from_bools(
            move_left=bool(keys[pygame.K_a]),
            move_right=bool(keys[pygame.K_d]),
            move_up=bool(keys[pygame.K_w]),
            move_down=bool(keys[pygame.K_s]),
            shoot_up=bool(keys[pygame.K_UP]),
            shoot_down=bool(keys[pygame.K_DOWN]),
            shoot_left=bool(keys[pygame.K_LEFT]),
            shoot_right=bool(keys[pygame.K_RIGHT]),
        )
        game.step(action)
        running = display_game_frame(
            pygame, window, font, game, "WASD: MOVE | ARROWS: SHOOT", fps_clock=clock
        )
    print("Human game result:", json.dumps(game.get_stats(), indent=2))
    pygame.quit()
    return 0


def run_episode(game: PixelSwarmGame, network: ManualCNN, seed: int, attempt: int,
                attempts_total: int, attempt_dir: Path, max_steps: int,
                render: bool) -> dict[str, Any]:
    observation = game.reset(seed)
    pygame = window = font = clock = None
    if render:
        pygame, window, (font, clock) = initialize_display()
    step_log_path = attempt_dir / "step_log.jsonl"
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    action_indices: list[int] = []
    outputs: list[np.ndarray] = []
    print(f"\nAttempt {attempt}: running {GAME_NAME} with environment seed {seed}...")
    interrupted = False
    try:
        with step_log_path.open("w", encoding="utf-8") as step_file:
            while game.frame < max_steps and not game.game_over:
                network_output = network.predict(observation)
                action_index = int(np.argmax(network_output))
                decoded_action = decode_action_index(action_index)
                action_vector = action_index_to_vector(action_index)
                observation_index = len(observations)
                observation_sha256 = hashlib.sha256(observation.tobytes()).hexdigest()
                observations.append(observation.copy())
                outputs.append(network_output.copy())
                actions.append(action_vector.copy())
                action_indices.append(action_index)
                observation, stats = game.step(action_vector)
                append_jsonl(step_file, {
                    "step": stats["frame"],
                    "observation_index": observation_index,
                    "observation_shape": [OBS_SIZE, OBS_SIZE, 3],
                    "observation_sha256": observation_sha256,
                    "cnn_outputs": network_output.astype(float).tolist(),
                    "action": {**decoded_action, "action_vector": action_vector.astype(float).tolist()},
                    "stats_after_step": stats,
                })
                if render:
                    if not display_game_frame(
                        pygame, window, font, game,
                        attempt_text=f"Attempt {attempt}/{attempts_total}",
                        fps_clock=clock,
                    ):
                        interrupted = True
                        break
    finally:
        if render and pygame is not None:
            pygame.quit()

    # Persist every policy input as compressed images so each decision can be replayed.
    if observations:
        np.savez_compressed(
            attempt_dir / "observations.npz",
            observations=np.stack(observations).astype(np.uint8),
            actions=np.stack(actions).astype(np.float32),
            action_indices=np.asarray(action_indices, dtype=np.int64),
            cnn_outputs=np.stack(outputs).astype(np.float32),
        )

    stats = game.get_stats()
    result = {
        "timestamp_utc": utc_now(),
        "game": GAME_NAME,
        "attempt": attempt,
        "environment_seed": seed,
        "score": int(stats["score"]),
        "kills": int(stats["kills"]),
        "steps": int(stats["frame"]),
        "survival_fraction": float(stats["frame"] / max(1, max_steps)),
        "final_health": int(stats["health"]),
        "game_over": bool(stats["game_over"]),
        "won": bool(stats["won"]),
        "terminal_reason": stats["terminal_reason"],
        "target_kills": int(stats["target_kills"]),
        "interrupted_by_user": interrupted,
        "shots_fired": int(stats["shots_fired"]),
        "shots_hit": int(stats["shots_hit"]),
        "shot_accuracy": float(stats["shot_accuracy"]),
        "damage_taken": int(stats["damage_taken"]),
        "powerups_collected": int(stats["powerups_collected"]),
        "powerup_counts": stats["powerup_counts"],
        "enemies_alive": int(stats["enemies_alive"]),
        "enemies_spawned": int(stats["enemies_spawned"]),
        "spawn_counts": stats["spawn_counts"],
        "enemy_spawn_history": list(game.enemy_spawn_history),
        "enemy_spawn_schedule": list(game.enemy_spawn_schedule),
        "enemy_spawn_schedule_history": list(game.enemy_spawn_schedule_history),
        "powerup_spawn_history": list(game.powerup_spawn_history),
        "powerup_schedule": list(game.powerup_schedule),
        "powerup_schedule_history": list(game.powerup_schedule_history),
        "step_log_file": str(step_log_path),
        "observations_file": str(attempt_dir / "observations.npz"),
    }
    write_json(attempt_dir / "result.json", result)
    write_json(attempt_dir / "replay_metadata.json", {
        "observation_file": "observations.npz",
        "observation_key": "observations",
        "observation_shape_per_step": [OBS_SIZE, OBS_SIZE, 3],
        "observation_dtype": "uint8 RGB",
        "observation_timing": "frame presented to the CNN before the associated action is taken",
        "actions_key": "actions",
        "actions_order": ["move_x", "move_y", "shoot_none", "shoot_up", "shoot_down", "shoot_left", "shoot_right"],
        "action_indices_key": "action_indices",
        "action_index_order": list(ACTION_NAMES),
        "cnn_outputs_key": "cnn_outputs",
        "cnn_output_count": NUM_ACTIONS,
        "step_log": "step_log.jsonl; each row links to the corresponding observation index",
    })
    print(
        f"Attempt {attempt} complete: kills={result['kills']} | steps={result['steps']} | "
        f"accuracy={result['shot_accuracy']:.1%} | pickups={result['powerups_collected']} | "
        f"health={result['final_health']}"
    )
    return result


def save_score_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_score_plot(results: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not results:
        return
    xs = [int(row["attempt"]) for row in results]
    ys = [float(row["score"]) for row in results]
    best = np.maximum.accumulate(np.asarray(ys, dtype=np.float64))
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.plot(xs, ys, marker="o", linewidth=1.8, label="Kills per attempt")
    ax.plot(xs, best, marker=".", linestyle="--", label="Best so far")
    ax.set_title(f"{GAME_NAME}: CNN candidate performance")
    ax.set_xlabel("Attempt")
    ax.set_ylabel("Enemies defeated")
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def update_summary(run_dir: Path, config: dict[str, Any], results: list[dict[str, Any]],
                   status: str, final_review: dict[str, Any] | None = None) -> None:
    best = max(results, key=lambda row: row["score"]) if results else None
    summary = {
        "status": status,
        "updated_at_utc": utc_now(),
        "config": config,
        "attempts_completed": len(results),
        "score_history": [{"attempt": r["attempt"], "score": r["score"]} for r in results],
        "best_attempt": ({
            "attempt": best["attempt"], "score": best["score"], "weights_file": best["weights_file"]
        } if best else None),
        "attempts": results,
        "final_agent_review": final_review,
        "reasoning_note": "Only API-provided reasoning summaries are saved; raw private chain-of-thought is not exposed by the API.",
    }
    write_json(run_dir / "experiment_summary.json", summary)
    if best:
        shutil.copy2(Path(best["weights_file"]), run_dir / "best_weights.json")


def run_final_review(client: Any, model: str, effort: str, summary_setting: str,
                     results: list[dict[str, Any]], run_dir: Path,
                     attempts_total: int) -> dict[str, Any] | None:
    if not results:
        return None
    system = (
        f"Review an iterative CNN policy experiment for {GAME_NAME}. Return a concise, "
        "evidence-based final report matching the JSON schema. Do not include private chain-of-thought."
    )
    payload = {
        "completed_attempts": len(results),
        "attempts_remaining": max(0, attempts_total - len(results)),
        "score_history": compact_attempt_feedback(results),
        "best_attempt": compact_attempt_feedback([max(results, key=lambda row: row["score"])])[0],
        "task": "Summarize measured results, compare candidate performance without overclaiming, and recommend one next experiment.",
    }
    inputs = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)},
    ]
    write_json(run_dir / "final_review_request.json", {
        "model": model, "reasoning": reasoning_config(effort, summary_setting),
        "attempts_remaining": 0, "input": inputs,
    })
    try:
        response = client.responses.create(
            model=model,
            input=inputs,
            reasoning=reasoning_config(effort, summary_setting),
            text={"format": {
                "type": "json_schema", "name": "pixel_swarm_final_review",
                "strict": True, "schema": FINAL_REVIEW_SCHEMA,
            }},
            max_output_tokens=6000,
        )
        check_response_completed(response, "final review")
        text = response_text(response)
        (run_dir / "final_review_response.txt").write_text(text + "\n", encoding="utf-8")
        review = json.loads(text)
        save_reasoning_summary(response, run_dir / "final_review_reasoning_summary", summary_setting)
        write_json(run_dir / "final_review_metadata.json", {
            "response_id": getattr(response, "id", None),
            "requested_model": model,
            "returned_model": getattr(response, "model", None),
            "reasoning_effort": effort,
            "reasoning_summary_setting": summary_setting,
            "usage": response_usage(response),
            "status": getattr(response, "status", None),
        })
        write_json(run_dir / "final_agent_review.json", review)
        return review
    except Exception as exc:
        write_json(run_dir / "final_review_error.json", {"error": repr(exc), "timestamp_utc": utc_now()})
        print(f"WARNING: Final review could not be generated: {exc}", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Have GPT-6.3 Astra design CNNs to play {GAME_NAME}.")
    parser.add_argument("--attempts", type=int, default=ATTEMPTS_DEFAULT, help=f"Number of GPT-designed CNN candidates (default: {ATTEMPTS_DEFAULT}).")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT, help="Game simulation seed (default: 42069).")
    parser.add_argument("--agent-seed", type=int, default=SEED_DEFAULT, help="Per-attempt seed label in prompts/logs (not an API sampling seed).")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_DEFAULT, help=f"Safety limit in game frames (default: {MAX_STEPS_DEFAULT}; win condition is {PLAYER_WIN_KILLS} kills).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Responses API model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh", "max"], default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--reasoning-summary", choices=["auto", "none"], default=DEFAULT_REASONING_SUMMARY)
    parser.add_argument("--output-dir", default="pixel_swarm_experiments", help="Root folder for experiment outputs.")
    parser.add_argument("--render", action="store_true", help="Show each candidate playing in a window (requires pygame-ce). ESC stops the current episode.")
    parser.add_argument("--play-human", action="store_true", help="Play yourself: WASD moves and arrow keys shoot; no API call.")
    args = parser.parse_args(argv)

    if args.attempts < 1:
        parser.error("--attempts must be at least 1")
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.play_human:
        return run_human_game(args.seed, args.max_steps)

    client = make_openai_client()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(args.output_dir) / f"run_{timestamp}"
    attempts_dir = run_dir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "game": GAME_NAME,
        "game_version": "1.3",
        "world_size": WORLD_SIZE,
        "observation_shape": [OBS_SIZE, OBS_SIZE, 3],
        "observation_type": "RGB pixel image, uint8; CNN normalizes to [-1,1]",
        "seed": args.seed,
        "agent_seed_base_label": args.agent_seed,
        "agent_seed_is_api_sampling_seed": False,
        "attempts": args.attempts,
        "max_steps_per_attempt": args.max_steps,
        "win_condition": {"kills": PLAYER_WIN_KILLS},
        "enemy_spawn_pacing": {
            "start_interval_frames": ENEMY_SPAWN_START_INTERVAL,
            "minimum_interval_frames": ENEMY_SPAWN_MIN_INTERVAL,
            "ramp_frames": min(ENEMY_SPAWN_RAMP_FRAMES, max(1, args.max_steps // 2)),
            "maximum_live_enemies": MAX_LIVE_ENEMIES,
        },
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "reasoning_summary": args.reasoning_summary,
        "cnn_architecture": CNN_ARCHITECTURE_DESCRIPTION,
        "cnn_parameter_target": 10_000,
        "comparison_rl_architecture": "identical CNN topology and identical 45 joint movement/shooting outputs in GPT and DQN policies",
        "cnn_parameter_count": CNN_PARAMETER_COUNT,
        "num_actions": NUM_ACTIONS,
        "policy_action_space_version": ACTION_SPACE_VERSION,
        "policy_architecture_version": POLICY_ARCHITECTURE_VERSION,
        "action_order": list(ACTION_NAMES),
        "movement_choices": [list(pair) for pair in MOVEMENT_ACTIONS],
        "shooting_choices": list(SHOOT_ACTIONS),
        "automatic_fire": False,
        "shooting_mode": "each output selects one joint movement plus one shooting choice; no-shot is an explicit option",
        "same_game_seed_every_attempt": True,
        "render": args.render,
        "created_at_utc": utc_now(),
    }
    write_json(run_dir / "experiment_config.json", config)
    print(f"Experiment folder: {run_dir.resolve()}")
    print(
        f"{GAME_NAME}: {args.attempts} attempts | win={PLAYER_WIN_KILLS} kills | "
        f"max frames={args.max_steps} | CNN parameters={CNN_PARAMETER_COUNT} | "
        f"model={args.model} | reasoning={args.reasoning_effort} | seed={args.seed}"
    )
    print("No Atari ROMs or Gymnasium/ALE packages are required.")

    results: list[dict[str, Any]] = []
    best_parameters: list[float] | None = None
    best_attempt: int | None = None
    best_score = float("-inf")
    game = PixelSwarmGame(max_steps=args.max_steps, target_kills=PLAYER_WIN_KILLS)
    update_summary(run_dir, config, results, "running")

    stopped_early = False
    try:
        for attempt in range(1, args.attempts + 1):
            attempt_dir = attempts_dir / f"attempt_{attempt:03d}"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            seed_label = args.agent_seed + attempt - 1
            attempts_left = args.attempts - attempt + 1
            if results:
                latest = results[-1]
                print(
                    f"\nGPT feedback: last attempt killed {latest['kills']} enemies; "
                    f"best={best_score}; attempts remaining including this candidate={attempts_left}."
                )
            else:
                print(f"\nGPT is designing candidate 1; attempts remaining={attempts_left}.")

            try:
                network = generate_cnn(
                    client=client,
                    model=args.model,
                    effort=args.reasoning_effort,
                    summary_setting=args.reasoning_summary,
                    seed_label=seed_label,
                    environment_seed=args.seed,
                    max_steps=args.max_steps,
                    attempt=attempt,
                    attempts_total=args.attempts,
                    previous_results=results,
                    best_parameters=best_parameters,
                    best_attempt=best_attempt,
                    attempt_dir=attempt_dir,
                )
            except Exception as exc:
                write_json(attempt_dir / "generation_error.json", {"error": repr(exc), "timestamp_utc": utc_now()})
                raise

            result = run_episode(
                game=game,
                network=network,
                seed=args.seed,
                attempt=attempt,
                attempts_total=args.attempts,
                attempt_dir=attempt_dir,
                max_steps=args.max_steps,
                render=args.render,
            )
            result.update({
                "model": args.model,
                "agent_seed_label": seed_label,
                "agent_response_id": network.response_id,
                "design_summary": network.design_summary,
                "change_summary": network.change_summary,
                "previous_attempt_feedback": network.previous_attempt_feedback,
                "weights_file": str(attempt_dir / "weights.json"),
            })
            write_json(attempt_dir / "result.json", result)
            if result["score"] > best_score:
                best_score = float(result["score"])
                best_parameters = network.flat_parameters()
                best_attempt = attempt

            results.append(result)
            spawn = result["spawn_counts"]
            save_score_row(run_dir / "scores.csv", {
                "attempt": attempt,
                "score": result["score"],
                "kills": result["kills"],
                "won": result["won"],
                "terminal_reason": result["terminal_reason"],
                "steps": result["steps"],
                "survival_fraction": result["survival_fraction"],
                "final_health": result["final_health"],
                "shots_fired": result["shots_fired"],
                "shots_hit": result["shots_hit"],
                "shot_accuracy": result["shot_accuracy"],
                "powerups_collected": result["powerups_collected"],
                "damage_taken": result["damage_taken"],
                "enemies_spawned": result["enemies_spawned"],
                "spawn_top": spawn["top"], "spawn_right": spawn["right"],
                "spawn_bottom": spawn["bottom"], "spawn_left": spawn["left"],
                "environment_seed": args.seed,
                "agent_seed_label": seed_label,
                "weights_file": result["weights_file"],
                "step_log_file": result["step_log_file"],
            })
            save_score_plot(results, run_dir / "scores.png")
            update_summary(run_dir, config, results, "running")
            print(
                f"Saved attempt {attempt}/{args.attempts}: score={result['score']} kills, "
                f"best={best_score} (attempt {best_attempt}), "
                f"won={result['won']}, terminal={result['terminal_reason']}, "
                f"attempts remaining={args.attempts - attempt}."
            )
            if result.get("interrupted_by_user"):
                print("Episode interrupted by user; stopping the experiment.")
                stopped_early = True
                break

        final_review = run_final_review(
            client, args.model, args.reasoning_effort, args.reasoning_summary,
            results, run_dir, args.attempts,
        )
        final_status = "stopped_by_user" if stopped_early else "completed"
        update_summary(run_dir, config, results, final_status, final_review)
    except Exception as exc:
        write_json(run_dir / "experiment_error.json", {
            "timestamp_utc": utc_now(), "error": repr(exc),
        })
        update_summary(run_dir, config, results, "failed_or_interrupted")
        raise

    print("\nExperiment finished.")
    print(f"Results folder: {run_dir.resolve()}")
    print(f"Scores CSV: {(run_dir / 'scores.csv').resolve()}")
    print(f"Score graph: {(run_dir / 'scores.png').resolve()}")
    if results:
        winner = max(results, key=lambda row: row["score"])
        print(f"Best candidate: attempt {winner['attempt']} | kills={winner['kills']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Existing attempt logs remain saved.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
