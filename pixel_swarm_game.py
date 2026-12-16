#!/usr/bin/env python3
"""Shared Pixel Swarm game engine and optional graphical frontend.

Both the GPT-designed CNN and the Double-DQN trainer import this module.
It deliberately has no dependency on either agent, OpenAI, or PyTorch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from pixel_swarm_actions import MOVEMENT_ACTIONS, NUM_ACTIONS, SHOOT_ACTIONS

# Stable game defaults. Agent-specific settings live in the agent scripts.
SEED_DEFAULT = 42069
MAX_STEPS_DEFAULT = 36_000  # 10 minutes at 60 simulation ticks per second; safety limit

# Game rules and observation dimensions.
GAME_NAME = "Pixel Swarm"
WORLD_SIZE = 128
OBS_SIZE = 32
OBS_DOWNSCALE = WORLD_SIZE // OBS_SIZE
PLAYER_MAX_HEALTH = 5
PLAYER_WIN_KILLS = 1000
ENEMY_SPAWN_START_INTERVAL = 75  # 1.25 seconds between early spawns at 60 FPS
ENEMY_SPAWN_MIN_INTERVAL = 20   # 3 spawns/second; slightly slower than the original 18-frame cap
ENEMY_SPAWN_RAMP_FRAMES = 580  # reach maximum rate in the first 10 seconds
MAX_LIVE_ENEMIES = 48

# 8-bit palette (RGB).
COLORS: dict[str, tuple[int, int, int]] = {
    "background": (12, 17, 30),
    "grid": (18, 27, 43),
    "wall": (65, 79, 103),
    "wall_light": (102, 119, 145),
    "player_dark": (25, 113, 150),
    "player": (50, 190, 225),
    "player_light": (145, 239, 250),
    "gun": (255, 221, 105),
    "bullet": (255, 242, 155),
    "enemy_red_dark": (117, 34, 48),
    "enemy_red": (230, 65, 72),
    "enemy_orange": (246, 142, 56),
    "enemy_orange_light": (255, 207, 118),
    "enemy_purple": (162, 83, 217),
    "enemy_purple_light": (220, 164, 255),
    "power_rapid": (250, 214, 75),
    "power_shield": (65, 210, 230),
    "power_heal": (90, 225, 125),
    "white": (245, 247, 250),
    "health_full": (80, 218, 120),
    "health_empty": (70, 48, 58),
}

# Game entities and deterministic game simulation.
@dataclass
class Enemy:
    x: float
    y: float
    kind: str
    hp: int
    speed: float
    radius: float


@dataclass
class Bullet:
    x: float
    y: float
    vx: float
    vy: float
    ttl: int = 48


@dataclass
class Powerup:
    x: float
    y: float
    kind: str
    ttl: int = 420


class PixelSwarmGame:
    """Tiny deterministic top-down survival/shooter game with RGB observations."""

    def __init__(self, max_steps: int = MAX_STEPS_DEFAULT,
                 target_kills: int = PLAYER_WIN_KILLS) -> None:
        self.max_steps = int(max_steps)
        self.target_kills = int(target_kills)
        if self.max_steps < 1 or self.target_kills < 1:
            raise ValueError("max_steps and target_kills must both be positive")
        self.enemy_rng = np.random.default_rng(SEED_DEFAULT)
        self.power_rng = np.random.default_rng(SEED_DEFAULT ^ 0x5A17)
        self.reset(SEED_DEFAULT)

    def reset(self, seed: int = SEED_DEFAULT) -> np.ndarray:
        # Separate streams keep enemy spawns consistent even if a policy collects
        # powerups at different times during its episode.
        self.enemy_rng = np.random.default_rng(int(seed))
        self.power_rng = np.random.default_rng(int(seed) ^ 0x5A17)
        self.frame = 0
        self.player_x = WORLD_SIZE / 2
        self.player_y = WORLD_SIZE / 2
        self.player_health = PLAYER_MAX_HEALTH
        self.invulnerability = 0
        self.rapid_timer = 0
        self.shield_timer = 0
        self.fire_cooldown = 0
        # The gun initially points upward; firing only occurs when a shooting
        # direction is explicitly selected by the policy or keyboard.
        self.aim_x = 0.0
        self.aim_y = -1.0
        self.enemies: list[Enemy] = []
        self.bullets: list[Bullet] = []
        self.powerups: list[Powerup] = []
        self.score = 0
        self.kills = 0
        self.shots_fired = 0
        self.shots_hit = 0
        self.damage_taken = 0
        self.powerups_collected = 0
        self.last_reward = 0.0
        self.won = False
        self.terminal_reason: str | None = None
        self.powerup_counts = {"rapid": 0, "shield": 0, "heal": 0}
        self.spawn_counts = {"top": 0, "right": 0, "bottom": 0, "left": 0}
        self.enemy_spawn_history: list[dict[str, Any]] = []
        self.enemy_spawn_schedule_history: list[dict[str, Any]] = []
        self.enemy_spawn_schedule: list[dict[str, Any]] = []
        spawn_frame = 1
        spawn_index = 0
        side_order: list[str] = []
        while spawn_frame <= self.max_steps:
            if spawn_index % 4 == 0:
                side_order = self.enemy_rng.permutation(["top", "right", "bottom", "left"]).tolist()
            side = side_order[spawn_index % 4]
            margin = 10
            if side == "top":
                spawn_x, spawn_y = float(self.enemy_rng.integers(margin, WORLD_SIZE - margin)), 7.0
            elif side == "right":
                spawn_x, spawn_y = 121.0, float(self.enemy_rng.integers(margin, WORLD_SIZE - margin))
            elif side == "bottom":
                spawn_x, spawn_y = float(self.enemy_rng.integers(margin, WORLD_SIZE - margin)), 121.0
            else:
                spawn_x, spawn_y = 7.0, float(self.enemy_rng.integers(margin, WORLD_SIZE - margin))
            random_type = float(self.enemy_rng.random())
            difficulty = min(0.28, spawn_frame / 6500.0)
            if random_type < 0.62 - difficulty / 2:
                enemy_kind, enemy_hp = "chaser", 1
                enemy_speed = 0.31 + min(0.23, spawn_frame / 9000)
                enemy_radius = 3.3
            elif random_type < 0.86:
                enemy_kind, enemy_hp = "runner", 1
                enemy_speed = 0.48 + min(0.28, spawn_frame / 7000)
                enemy_radius = 2.7
            else:
                enemy_kind, enemy_hp = "tank", 2
                enemy_speed = 0.22 + min(0.16, spawn_frame / 11000)
                enemy_radius = 4.2
            self.enemy_spawn_schedule.append({
                "frame": spawn_frame, "side": side, "x": spawn_x, "y": spawn_y,
                "kind": enemy_kind, "hp": enemy_hp, "speed": enemy_speed,
                "radius": enemy_radius,
            })
            spawn_index += 1
            # Start with sparse arrivals, then ramp pressure over the first half
            # of the round. The schedule is precomputed so every policy facing
            # the same seed sees identical spawn events and spawn locations.
            ramp_frames = min(ENEMY_SPAWN_RAMP_FRAMES, max(1, self.max_steps // 2))
            ramp_progress = min(1.0, spawn_frame / ramp_frames)
            interval = round(
                ENEMY_SPAWN_START_INTERVAL
                - (ENEMY_SPAWN_START_INTERVAL - ENEMY_SPAWN_MIN_INTERVAL) * ramp_progress
            )
            spawn_frame += max(ENEMY_SPAWN_MIN_INTERVAL, interval)
        self.enemy_spawn_schedule_index = 0
        self.powerup_spawn_history: list[dict[str, Any]] = []
        self.powerup_schedule_history: list[dict[str, Any]] = []
        self.powerup_schedule: list[dict[str, Any]] = []
        power_frame = int(self.power_rng.integers(250, 340))
        while power_frame <= self.max_steps:
            power_kind = ("rapid", "shield", "heal")[int(self.power_rng.integers(0, 3))]
            power_x = float(self.power_rng.integers(20, WORLD_SIZE - 20))
            power_y = float(self.power_rng.integers(20, WORLD_SIZE - 20))
            self.powerup_schedule.append({
                "frame": power_frame, "x": power_x, "y": power_y, "kind": power_kind,
            })
            power_frame += int(self.power_rng.integers(290, 390))
        self.powerup_schedule_index = 0
        self.game_over = False
        self.last_frame = self.render_rgb()
        return self._downsample(self.last_frame)

    @staticmethod
    def _rect(image: np.ndarray, x: float, y: float, width: int, height: int,
              color: tuple[int, int, int]) -> None:
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(WORLD_SIZE, x0 + max(1, int(width)))
        y1 = min(WORLD_SIZE, y0 + max(1, int(height)))
        if x0 < x1 and y0 < y1:
            image[y0:y1, x0:x1] = color

    @staticmethod
    def _line(image: np.ndarray, x0: float, y0: float, x1: float, y1: float,
              color: tuple[int, int, int], thickness: int = 1) -> None:
        count = max(1, int(max(abs(x1 - x0), abs(y1 - y0))))
        xs = np.rint(np.linspace(x0, x1, count + 1)).astype(int)
        ys = np.rint(np.linspace(y0, y1, count + 1)).astype(int)
        radius = max(0, thickness // 2)
        for x, y in zip(xs, ys):
            xlo, xhi = max(0, x - radius), min(WORLD_SIZE, x + radius + 1)
            ylo, yhi = max(0, y - radius), min(WORLD_SIZE, y + radius + 1)
            if xlo < xhi and ylo < yhi:
                image[ylo:yhi, xlo:xhi] = color

    def _process_enemy_spawn_schedule(self) -> None:
        if self.enemy_spawn_schedule_index >= len(self.enemy_spawn_schedule):
            return
        event = self.enemy_spawn_schedule[self.enemy_spawn_schedule_index]
        if self.frame != event["frame"]:
            return
        self.enemy_spawn_schedule_index += 1
        spawned = len(self.enemies) < MAX_LIVE_ENEMIES
        self.enemy_spawn_schedule_history.append({**event, "spawned": spawned})
        if spawned:
            self.enemies.append(Enemy(
                event["x"], event["y"], event["kind"], event["hp"],
                event["speed"], event["radius"],
            ))
            self.spawn_counts[event["side"]] += 1
            self.enemy_spawn_history.append(dict(event))

    def _process_powerup_schedule(self) -> None:
        if self.powerup_schedule_index >= len(self.powerup_schedule):
            return
        event = self.powerup_schedule[self.powerup_schedule_index]
        if self.frame != event["frame"]:
            return
        self.powerup_schedule_index += 1
        spawned = len(self.powerups) < 2
        self.powerup_schedule_history.append({**event, "spawned": spawned})
        if spawned:
            self.powerups.append(Powerup(event["x"], event["y"], event["kind"]))
            self.powerup_spawn_history.append(dict(event))

    def _fire(self, direction: str) -> None:
        direction_vectors = {
            "up": (0.0, -1.0),
            "down": (0.0, 1.0),
            "left": (-1.0, 0.0),
            "right": (1.0, 0.0),
        }
        direction_x, direction_y = direction_vectors[direction]
        self.aim_x, self.aim_y = direction_x, direction_y
        self.bullets.append(Bullet(
            self.player_x + direction_x * 5.0,
            self.player_y + direction_y * 5.0,
            direction_x * 4.4,
            direction_y * 4.4,
        ))
        self.shots_fired += 1
        self.fire_cooldown = 3 if self.rapid_timer > 0 else 7

    def step(self, action: np.ndarray | list[float] | tuple[float, ...]) -> tuple[np.ndarray, dict[str, Any]]:
        """Advance one frame from a 45-element joint-action score/vector.

        The vector is movement-major: each of nine movement choices is paired
        with five shooting choices. The selected joint action is ``argmax``;
        one-hot vectors and raw 45 Q-value/policy-score vectors are both valid.
        """
        if self.game_over or self.frame >= self.max_steps:
            return self.observe(), self.get_stats()
        values = np.asarray(action, dtype=np.float32)
        if values.shape != (NUM_ACTIONS,) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"Game action must contain exactly {NUM_ACTIONS} finite values "
                "(nine movement choices x five shooting choices)"
            )
        action_index = int(np.argmax(values))
        movement_index, shooting_index = divmod(action_index, len(SHOOT_ACTIONS))
        move_x, move_y = MOVEMENT_ACTIONS[movement_index]
        shoot_choice = SHOOT_ACTIONS[shooting_index]
        kills_before = self.kills
        hits_before = self.shots_hit
        damage_before = self.damage_taken
        pickups_before = self.powerups_collected
        self.frame += 1
        move_mag = math.hypot(move_x, move_y)
        if move_mag > 1.0:
            move_x, move_y = move_x / move_mag, move_y / move_mag
        # A small deadzone avoids visual jitter from almost-zero output.
        if abs(move_x) < 0.10:
            move_x = 0.0
        if abs(move_y) < 0.10:
            move_y = 0.0
        self.player_x = float(np.clip(self.player_x + move_x * 1.55, 8, WORLD_SIZE - 8))
        self.player_y = float(np.clip(self.player_y + move_y * 1.55, 11, WORLD_SIZE - 8))

        if shoot_choice != "none":
            direction_vectors = {
                "up": (0.0, -1.0), "down": (0.0, 1.0),
                "left": (-1.0, 0.0), "right": (1.0, 0.0),
            }
            self.aim_x, self.aim_y = direction_vectors[shoot_choice]

        if self.invulnerability > 0:
            self.invulnerability -= 1
        if self.rapid_timer > 0:
            self.rapid_timer -= 1
        if self.shield_timer > 0:
            self.shield_timer -= 1
        if self.fire_cooldown > 0:
            self.fire_cooldown -= 1
        # The player only fires while a direction is actively selected. Holding
        # an arrow key (or a CNN shooting category) repeats shots at cooldown.
        if shoot_choice != "none" and self.fire_cooldown <= 0:
            self._fire(shoot_choice)

        self._process_enemy_spawn_schedule()
        self._process_powerup_schedule()

        # Move bullets and expire them outside the room.
        alive_bullets: list[Bullet] = []
        for bullet in self.bullets:
            bullet.x += bullet.vx
            bullet.y += bullet.vy
            bullet.ttl -= 1
            if (bullet.ttl > 0 and 2 <= bullet.x <= WORLD_SIZE - 2
                    and 2 <= bullet.y <= WORLD_SIZE - 2):
                alive_bullets.append(bullet)
        self.bullets = alive_bullets

        # Enemies chase the player. Collision is handled after movement.
        for enemy in self.enemies:
            dx, dy = self.player_x - enemy.x, self.player_y - enemy.y
            distance = math.hypot(dx, dy)
            if distance > 1e-6:
                enemy.x += (dx / distance) * enemy.speed
                enemy.y += (dy / distance) * enemy.speed

        # Each bullet can hit at most one enemy per frame.
        hit_bullet_indices: set[int] = set()
        dead_enemy_indices: set[int] = set()
        for bi, bullet in enumerate(self.bullets):
            for ei, enemy in enumerate(self.enemies):
                if ei in dead_enemy_indices:
                    continue
                radius = enemy.radius + 1.7
                if (bullet.x - enemy.x) ** 2 + (bullet.y - enemy.y) ** 2 <= radius * radius:
                    enemy.hp -= 1
                    hit_bullet_indices.add(bi)
                    self.shots_hit += 1
                    if enemy.hp <= 0:
                        dead_enemy_indices.add(ei)
                        self.kills += 1
                        self.score += 1
                    break
        if hit_bullet_indices:
            self.bullets = [b for i, b in enumerate(self.bullets) if i not in hit_bullet_indices]
        if dead_enemy_indices:
            self.enemies = [e for i, e in enumerate(self.enemies) if i not in dead_enemy_indices]

        # Contact damage has brief invulnerability frames; shield powerup blocks it.
        if self.invulnerability == 0 and self.shield_timer == 0:
            for enemy in self.enemies:
                contact_dist = enemy.radius + 3.2
                dx, dy = self.player_x - enemy.x, self.player_y - enemy.y
                distance_sq = dx * dx + dy * dy
                if distance_sq <= contact_dist * contact_dist:
                    self.player_health -= 1
                    self.damage_taken += 1
                    self.invulnerability = 42
                    distance = max(1e-6, math.sqrt(distance_sq))
                    enemy.x -= (dx / distance) * 8.0
                    enemy.y -= (dy / distance) * 8.0
                    break

        # Powerups are collected by walking over them.
        remaining_powerups: list[Powerup] = []
        for powerup in self.powerups:
            powerup.ttl -= 1
            distance = math.hypot(powerup.x - self.player_x, powerup.y - self.player_y)
            if distance <= 7.0:
                self.powerups_collected += 1
                self.powerup_counts[powerup.kind] += 1
                if powerup.kind == "rapid":
                    self.rapid_timer = max(self.rapid_timer, 360)
                elif powerup.kind == "shield":
                    self.shield_timer = max(self.shield_timer, 280)
                elif powerup.kind == "heal":
                    self.player_health = min(PLAYER_MAX_HEALTH, self.player_health + 1)
            elif powerup.ttl > 0:
                remaining_powerups.append(powerup)
        self.powerups = remaining_powerups

        self.player_health = max(0, self.player_health)
        self.won = self.kills >= self.target_kills
        if self.won:
            self.game_over = True
            self.terminal_reason = "win_target_kills"
        elif self.player_health <= 0:
            self.game_over = True
            self.terminal_reason = "player_defeated"
        elif self.frame >= self.max_steps:
            self.game_over = True
            self.terminal_reason = "time_limit"

        # Small, transparent shaping signal for DQN. The GPT-designed policy
        # is still evaluated on raw kills/score; reward shaping is only used by
        # the RL trainer to make sparse survival feedback easier to learn.
        # Dense but bounded shaping rewards give the DQN feedback for a hit
        # even when a two-HP tank survives the first bullet. A small positive
        # survival signal avoids teaching the policy that each extra frame is
        # intrinsically bad. Raw game score and GPT-agent evaluation are unchanged.
        self.last_reward = (
            1.00 * float(self.kills - kills_before)
            + 0.20 * float(self.shots_hit - hits_before)
            - 0.35 * float(self.damage_taken - damage_before)
            + 0.20 * float(self.powerups_collected - pickups_before)
            + 0.001
        )
        if self.terminal_reason == "win_target_kills":
            self.last_reward += 10.0
        elif self.terminal_reason == "player_defeated":
            self.last_reward -= 2.5
        self.last_frame = self.render_rgb()
        return self._downsample(self.last_frame), self.get_stats()

    def render_rgb(self) -> np.ndarray:
        """Render 128x128 RGB 8-bit pixel art. No font or anti-aliasing required."""
        image = np.empty((WORLD_SIZE, WORLD_SIZE, 3), dtype=np.uint8)
        image[:] = COLORS["background"]
        for coordinate in range(16, WORLD_SIZE, 16):
            image[coordinate:coordinate + 1, 5:WORLD_SIZE - 5] = COLORS["grid"]
            image[5:WORLD_SIZE - 5, coordinate:coordinate + 1] = COLORS["grid"]

        # Room frame and reinforced corners.
        self._rect(image, 3, 3, 122, 2, COLORS["wall"])
        self._rect(image, 3, 123, 122, 2, COLORS["wall"])
        self._rect(image, 3, 3, 2, 122, COLORS["wall"])
        self._rect(image, 123, 3, 2, 122, COLORS["wall"])
        for x, y in ((3, 3), (119, 3), (3, 119), (119, 119)):
            self._rect(image, x, y, 6, 6, COLORS["wall_light"])

        # HUD bars are geometric so that they remain readable to the vision policy.
        for i in range(PLAYER_MAX_HEALTH):
            color = COLORS["health_full"] if i < self.player_health else COLORS["health_empty"]
            self._rect(image, 8 + i * 7, 8, 5, 3, color)
        if self.rapid_timer > 0:
            self._rect(image, 8, 14, min(28, self.rapid_timer // 12), 2, COLORS["power_rapid"])
        if self.shield_timer > 0:
            self._rect(image, 8, 18, min(28, self.shield_timer // 10), 2, COLORS["power_shield"])

        # Powerups first so the player sprite naturally appears above them.
        for powerup in self.powerups:
            color = {
                "rapid": COLORS["power_rapid"],
                "shield": COLORS["power_shield"],
                "heal": COLORS["power_heal"],
            }[powerup.kind]
            px, py = int(round(powerup.x)), int(round(powerup.y))
            self._rect(image, px - 3, py - 3, 7, 7, COLORS["wall_light"])
            self._rect(image, px - 2, py - 2, 5, 5, color)
            if powerup.kind == "heal":
                self._rect(image, px - 1, py - 2, 3, 5, COLORS["white"])
                self._rect(image, px - 2, py - 1, 5, 3, COLORS["white"])
            elif powerup.kind == "rapid":
                self._rect(image, px, py - 2, 2, 2, COLORS["white"])
                self._rect(image, px - 1, py, 2, 2, COLORS["white"])
            else:
                self._rect(image, px, py - 2, 1, 5, COLORS["white"])
                self._rect(image, px - 2, py, 5, 1, COLORS["white"])

        # Enemies from all four edges use distinctive pixel colors/shapes.
        for enemy in self.enemies:
            ex, ey = int(round(enemy.x)), int(round(enemy.y))
            if enemy.kind == "chaser":
                self._rect(image, ex - 4, ey - 4, 9, 9, COLORS["enemy_red_dark"])
                self._rect(image, ex - 3, ey - 3, 7, 7, COLORS["enemy_red"])
                self._rect(image, ex - 1, ey - 1, 2, 2, COLORS["white"])
            elif enemy.kind == "runner":
                self._rect(image, ex - 3, ey - 3, 7, 7, COLORS["enemy_orange"])
                self._rect(image, ex - 1, ey - 1, 3, 3, COLORS["enemy_orange_light"])
            else:
                self._rect(image, ex - 5, ey - 5, 11, 11, COLORS["enemy_purple"])
                self._rect(image, ex - 3, ey - 3, 7, 7, COLORS["enemy_purple_light"])
                self._rect(image, ex - 1, ey - 1, 3, 3, COLORS["enemy_purple"])

        # Projectiles are deliberately bright and a little larger than a single source pixel.
        for bullet in self.bullets:
            bx, by = int(round(bullet.x)), int(round(bullet.y))
            self._rect(image, bx - 1, by - 1, 3, 3, COLORS["bullet"])

        # Gun direction is visible as a short golden barrel.
        px, py = self.player_x, self.player_y
        self._line(image, px, py, px + self.aim_x * 9.0, py + self.aim_y * 9.0,
                   COLORS["gun"], thickness=3)
        # Player is a cyan pixel-art ship with a bright core.
        ix, iy = int(round(px)), int(round(py))
        self._rect(image, ix - 5, iy - 5, 11, 11, COLORS["player_dark"])
        self._rect(image, ix - 3, iy - 3, 7, 7, COLORS["player"])
        self._rect(image, ix - 1, iy - 1, 3, 3, COLORS["player_light"])
        if self.shield_timer > 0:
            # Four small cyan corners indicate the active shield.
            for ox, oy in ((-7, -7), (5, -7), (-7, 5), (5, 5)):
                self._rect(image, ix + ox, iy + oy, 2, 2, COLORS["power_shield"])
        if self.invulnerability > 0 and (self.invulnerability // 4) % 2 == 0:
            self._rect(image, ix - 6, iy - 6, 13, 1, COLORS["white"])
            self._rect(image, ix - 6, iy + 6, 13, 1, COLORS["white"])
        return image

    @staticmethod
    def _downsample(frame: np.ndarray) -> np.ndarray:
        small = frame.reshape(OBS_SIZE, OBS_DOWNSCALE, OBS_SIZE, OBS_DOWNSCALE, 3)
        return np.rint(small.mean(axis=(1, 3))).astype(np.uint8)

    def observe(self) -> np.ndarray:
        """Return the latest 32x32 RGB observation."""
        return self._downsample(self.last_frame)

    def get_stats(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "score": self.score,
            "kills": self.kills,
            "health": self.player_health,
            "shots_fired": self.shots_fired,
            "shots_hit": self.shots_hit,
            "shot_accuracy": self.shots_hit / max(1, self.shots_fired),
            "damage_taken": self.damage_taken,
            "powerups_collected": self.powerups_collected,
            "powerup_counts": dict(self.powerup_counts),
            "enemies_alive": len(self.enemies),
            "enemies_spawned": sum(self.spawn_counts.values()),
            "spawn_counts": dict(self.spawn_counts),
            "rapid_timer": self.rapid_timer,
            "shield_timer": self.shield_timer,
            "game_over": self.game_over,
            "won": self.won,
            "terminal_reason": self.terminal_reason,
            "target_kills": self.target_kills,
            "reward": float(self.last_reward),
            "spawn_interval_frames": (
                max(ENEMY_SPAWN_MIN_INTERVAL, round(
                    ENEMY_SPAWN_START_INTERVAL
                    - (ENEMY_SPAWN_START_INTERVAL - ENEMY_SPAWN_MIN_INTERVAL)
                    * min(1.0, self.frame / min(ENEMY_SPAWN_RAMP_FRAMES, max(1, self.max_steps // 2)))
                ))
            ),
        }

# Optional graphical frontend (pygame-ce is imported only when requested).
def initialize_display() -> tuple[Any, Any, Any]:
    """Initialize the optional graphical frontend.

    Use pygame-ce rather than the original pygame distribution. The current
    original pygame release has a pygame.font circular-import issue in some
    Python 3.15 installations; pygame-ce 2.5.8 adds Python 3.15 support.
    Both distributions import under the name ``pygame``, so they should not
    be installed side-by-side in the same environment.
    """
    install_hint = (
        "The graphical frontend needs pygame-ce 2.5.8 or newer. In this same "
        "Python environment, run:\n"
        "  python -m pip uninstall -y pygame pygame-ce\n"
        "  python -m pip install --no-cache-dir 'pygame-ce>=2.5.8'\n"
        "Then retry with --render or --play-human. Headless experiments do not "
        "need either package."
    )
    try:
        import pygame
    except Exception as exc:
        raise RuntimeError(f"Could not import the graphical frontend.\n{install_hint}") from exc

    try:
        pygame.init()
        window = pygame.display.set_mode((768, 768))
        pygame.display.set_caption("Pixel Swarm")
        font = pygame.font.Font(None, 25)
        clock = pygame.time.Clock()
    except Exception as exc:
        try:
            pygame.quit()
        except Exception:
            pass
        raise RuntimeError(
            f"Pygame failed while initializing its display/font modules.\n{install_hint}\n"
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    return pygame, window, (font, clock)


def display_game_frame(pygame: Any, window: Any, font: Any, game: PixelSwarmGame,
                       attempt_text: str = "", fps_clock: Any | None = None) -> bool:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return False
    frame = game.last_frame
    surface = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
    scaled = pygame.transform.scale(surface, window.get_size())
    window.blit(scaled, (0, 0))
    stats = game.get_stats()
    status_text = "  YOU WIN!" if stats.get("won") else (
        "  GAME OVER" if stats.get("game_over") else ""
    )
    overlay = font.render(
        f"{attempt_text}  Kills: {stats['kills']}/{stats['target_kills']}  HP: {stats['health']}  "
        f"Pickups: {stats['powerups_collected']}{status_text}  ESC: stop",
        True, (245, 245, 245), (12, 17, 30),
    )
    window.blit(overlay, (10, 10))
    pygame.display.flip()
    if fps_clock is not None:
        fps_clock.tick(60)
    return True
