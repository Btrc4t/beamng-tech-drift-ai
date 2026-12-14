"""Pytest config for the data package tests (no game required)."""
import os
import sys

import pytest

# Make the ``data`` package (and ``src``) importable regardless of cwd.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from beamng_tech_env.core.constants import (  # noqa: E402
    ALLOWED_GEARS,
    BEV_N,
    STEERING_AXES,
)
from gymnasium import spaces  # noqa: E402


class TinyDriftEnv(gym.Env):
    """A tiny stand-in for the BeamNG env: Dict obs (small BEV + vectors) and a
    continuous action with steering axes, pedals and gear selection. Episodes are
    short and deterministic-ish so the tests run fast without the game."""

    def __init__(self, horizon: int = 8):
        bev = (1, BEV_N, BEV_N)
        self.observation_space = spaces.Dict({
            "rpm": spaces.Box(0.0, 1.0, (1,), np.float32),
            "imu_acc": spaces.Box(-1.0, 1.0, (3,), np.float32),
            "drift_angle": spaces.Box(-1.0, 1.0, (1,), np.float32),
            "airspeed": spaces.Box(0.0, 1.0, (1,), np.float32),
            "gear": spaces.Box(0.0, 1.0, (1,), np.float32),
            "steering": spaces.Box(-1.0, 1.0, (1,), np.float32),
            "attack": spaces.Box(-1.0, 1.0, (1,), np.float32),
            "turn": spaces.Box(-1.0, 1.0, (1,), np.float32),
            "speed": spaces.Box(-1.0, 1.0, (1,), np.float32),
            "bev": spaces.Box(0, 255, bev, np.uint8),
        })
        # match the real env's action layout: one [0, 1] value per steering
        # direction, brake and parkingbrake in [0, 1], plus one [0, 1] value per
        # allowed gear (the gear value is also the throttle)
        n_gears = len(ALLOWED_GEARS)
        self.action_space = spaces.Box(
            low=np.concatenate([np.zeros(STEERING_AXES), np.zeros(2),
                                np.zeros(n_gears)]),
            high=np.concatenate([np.ones(STEERING_AXES), np.ones(2),
                                 np.ones(n_gears)]),
            dtype=np.float32)
        self.horizon = horizon
        self._t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        return self._obs(), {}

    def _obs(self):
        rng = self.np_random
        # deterministic gear: neutral for the first 3 steps, then 1st (the
        # shift lands on step 3), encoded like the real env: (gear + 1) / 7
        gear = 0 if self._t < 3 else 1
        return {
            "rpm": rng.random((1,)).astype(np.float32),
            "imu_acc": (rng.random((3,)) - 0.5).astype(np.float32),
            "drift_angle": (rng.random((1,)) - 0.5).astype(np.float32),
            "airspeed": rng.random((1,)).astype(np.float32),
            "gear": np.array([(gear + 1) / 7.0], dtype=np.float32),
            "steering": np.array([min(1.0, self._t * 0.25) * 2.0 - 1.0], np.float32),
            # the route channels: a time-varying "speed" (the car closing on
            # the route's target speed), the rest neutral
            "attack": np.zeros(1, np.float32),
            "turn": np.zeros(1, np.float32),
            "speed": np.array([min(1.0, self._t * 0.25)], np.float32),
            "bev": rng.integers(0, 256, (1, BEV_N, BEV_N), dtype=np.uint8),
        }

    def step(self, action):
        self._t += 1
        reward = float(np.sum(np.asarray(action) ** 2))
        terminated = self._t >= self.horizon
        return self._obs(), reward, terminated, False, {"step": self._t}


@pytest.fixture
def tiny_env():
    return TinyDriftEnv()
