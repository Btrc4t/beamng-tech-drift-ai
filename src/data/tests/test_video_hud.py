"""The offline video's route readout (TARGET / CENTER / ONROAD).

Game-free: the renderer is handed the episode's own recorded data, so the tests
feed it a straight route with a known pose per step and check what the panel
gets - the exact kph and metres the reward was scored with, the on-road flag
from the recorded channel when the episode carries one, and the recorded route
geometry as the fallback for episodes that predate the channel.
"""
import numpy as np
from beamng_tech_env import debug
from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    BEV_N,
    CENTERLINE_CORRIDOR,
    IDEAL_SPEED_MAX_KPH,
)

from data.curate import _render_chunk

WIDTH = 960
STEPS = 3
CENTERLINE = np.array([[float(x), 0.0, 0.0] for x in range(0, 51)])
HALF_WIDTHS = np.full(51, 3.0, np.float32)
# on the line, 1 m off it, and 6 m off a road that is only 3 m wide
POSES = [[10.0, 0.0, 0.0], [20.0, 1.0, 0.0], [30.0, 6.0, 0.0]]


def _obs(channel=None):
    """The sensor channels every episode carries, plus the route context if the
    episode has it."""
    obs = {
        "rpm": np.zeros((STEPS, 1), np.float32),
        "imu_acc": np.zeros((STEPS, 3), np.float32),
        "imu_angvel": np.zeros((STEPS, 3), np.float32),
        "drift_angle": np.zeros((STEPS, 1), np.float32),
        "airspeed": np.full((STEPS, 1), 90.0 / AIRSPEED_MAX_KPH, np.float32),
        "is_shifting": np.zeros((STEPS, 1), np.float32),
        "gear": np.zeros((STEPS, 1), np.float32),
        "ffb": np.zeros((STEPS, 1), np.float32),
        "steering": np.zeros((STEPS, 1), np.float32),
        "bev": np.full((STEPS, 1, BEV_N, BEV_N), 128, np.uint8),
        "attack": np.zeros((STEPS, 1), np.float32),
        "turn": np.zeros((STEPS, 1), np.float32),
        "speed": np.zeros((STEPS, 1), np.float32),
    }
    if channel is not None:
        obs["target_speed"] = np.array(channel[0], np.float32).reshape(-1, 1)
        obs["centerline_dist"] = np.array(channel[1], np.float32).reshape(-1, 1)
        obs["on_road"] = np.array(channel[2], np.float32).reshape(-1, 1)
    return obs


def _route(poses=POSES, geometry=True):
    if not geometry:
        return {}
    return {
        "centerline": CENTERLINE,
        "waypoints": None,
        "gate_s": None,
        "half_widths": HALF_WIDTHS,
        "bev_pos": np.asarray(poses, np.float64),
        "bev_fwd": np.tile([1.0, 0.0, 0.0], (STEPS, 1)),
        "bev_left": np.tile([0.0, 1.0, 0.0], (STEPS, 1)),
        "progress": np.arange(STEPS, dtype=np.float32),
    }


def _render(obs, info, route, monkeypatch):
    """Render the episode, capturing the payload each frame would draw."""
    payloads = []

    def capture(_cv2, payload, _traces, layout):
        payloads.append(payload)
        return np.zeros((layout.height, layout.width, 3), np.uint8)

    monkeypatch.setattr(debug, "_render_frame", capture)
    traces = (np.zeros(STEPS), np.zeros(STEPS), np.zeros(STEPS))
    action = np.zeros((STEPS, 9), np.float32)
    reward = np.zeros(STEPS, np.float32)
    _render_chunk((0, STEPS, (obs, action, reward), WIDTH, traces, route, info))
    return payloads


def test_the_panel_reads_the_route_context_from_the_step_info(monkeypatch):
    info = [{"reward_components": {"ideal_speed_kph": 90.0,
                                   "centerline_dist": 0.0, "offroad": False}},
            {"reward_components": {"ideal_speed_kph": 70.0,
                                   "centerline_dist": 1.0, "offroad": False}},
            {"reward_components": {"ideal_speed_kph": 90.0,
                                   "centerline_dist": 6.0, "offroad": True}}]
    payloads = _render(_obs(), info, _route(), monkeypatch)
    assert [p["ideal_speed"] for p in payloads] == [90.0, 70.0, 90.0]
    assert [p["centerline_dist"] for p in payloads] == [0.0, 1.0, 6.0]
    assert [p["on_road"] for p in payloads] == [True, True, False]


def test_the_recorded_channels_win_when_the_episode_has_them(monkeypatch):
    """An episode that carries the channels is read from them: they are what the
    policy observed, so they count even when no route geometry is stored."""
    info = [{"reward_components": {"ideal_speed_kph": float("nan"),
                                   "centerline_dist": float("nan"),
                                   "offroad": False}} for _ in range(STEPS)]
    channel = ([[1.0], [1.0], [0.0]], [[0.0], [0.0], [1.0]], [[1.0], [1.0], [0.0]])
    payloads = _render(_obs(channel), info, _route(geometry=False), monkeypatch)
    np.testing.assert_allclose([p["ideal_speed"] for p in payloads],
                               [IDEAL_SPEED_MAX_KPH, IDEAL_SPEED_MAX_KPH, 0.0])
    np.testing.assert_allclose([p["centerline_dist"] for p in payloads],
                               [0.0, 0.0, CENTERLINE_CORRIDOR])
    assert [p["on_road"] for p in payloads] == [True, True, False]


def test_the_geometry_fills_in_for_older_episodes(monkeypatch):
    """An episode recorded before the channels existed gets the flag from the
    route it carries, tested against that route's road surface."""
    info = [{"reward_components": {"ideal_speed_kph": 90.0,
                                   "centerline_dist": 0.0, "offroad": False}},
            {"reward_components": {"ideal_speed_kph": 90.0,
                                   "centerline_dist": 6.0, "offroad": False}}] * 3
    payloads = _render(_obs(), info, _route(), monkeypatch)
    assert [p["on_road"] for p in payloads] == [True, True, False]


def test_a_routeless_episode_leaves_the_readout_blank(monkeypatch):
    info = [{"reward_components": {"ideal_speed_kph": float("nan"),
                                   "centerline_dist": float("nan"),
                                   "offroad": False}} for _ in range(STEPS)]
    payloads = _render(_obs(), info, _route(geometry=False), monkeypatch)
    assert [p["ideal_speed"] for p in payloads] == [None] * STEPS
    assert [p["centerline_dist"] for p in payloads] == [None] * STEPS
    assert [p["on_road"] for p in payloads] == [None] * STEPS
