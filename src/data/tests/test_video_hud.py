"""The offline video's route readout (TARGET / CENTER / ONROAD) and its 3D view.

Game-free: the renderer is handed the episode's own recorded data, so the tests
feed it a straight route with a known pose per step and check what the panel
gets - the exact kph and metres the reward was scored with, the on-road flag
from the recorded channel when the episode carries one, the recorded route
geometry as the fallback for episodes that predate the channel, and the road the
video draws from that route: the ladder of route metres the model is handed.
"""
import numpy as np
from beamng_tech_env import debug
from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    BEV_N,
    CENTERLINE_CORRIDOR,
    IDEAL_SPEED_MAX_KPH,
    SPINE_AHEAD_LINES,
    SPINE_BEHIND_LINES,
    SPINE_SCALE_M,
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
        "progress": np.array([10.0, 20.0, 30.0], np.float32),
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


def test_the_video_draws_the_road_as_the_ladder_the_model_is_handed(monkeypatch):
    """An episode that never carried the road as geometry gets it from the route:
    the car's own cross-section, then the rungs of the ladder ahead of it and behind
    it, each one the road's real margins at that route distance."""
    view = _render(_obs(), [], _route(), monkeypatch)[0]["view3d"]
    assert view["points"].shape == (SPINE_AHEAD_LINES, 2, 3)
    assert view["back"].shape == (SPINE_BEHIND_LINES, 2, 3)
    assert view["ego"].shape == (4, 3)
    # the route runs 50 m, so every rung ahead but the 54 m one has road under it
    assert int((view["points"] != 0).any(axis=(1, 2)).sum()) == 8
    for rung, ahead in zip(view["points"], (0.0, 1.0, 2.0, 4.0, 7.0, 12.0, 20.0, 33.0)):
        np.testing.assert_allclose(rung[:, 0], ahead, atol=1e-6)
        np.testing.assert_allclose(sorted(rung[:, 1]), [-3.0, 3.0], atol=1e-6)
        assert rung[:, 2].max() == 0.0
    assert view["segments"] == 10   # eight rungs ahead plus three behind, joined


def test_an_episode_carrying_the_road_draws_the_road_it_carried(monkeypatch):
    """An episode collected with the road wrapper holds the ladder itself, in the
    car's own frame, so the video uses it instead of rebuilding it from the route."""
    obs = _obs()
    del obs["bev"]
    obs["road_front"] = np.array([[[[d, 3.0, 0.0], [d, -3.0, 0.0]]
                                   for d in range(9)] for _ in range(STEPS)],
                                 np.float32) / SPINE_SCALE_M
    obs["road_back"] = np.zeros((STEPS, 3, 2, 3), np.float32)
    view = _render(obs, [], _route(), monkeypatch)[0]["view3d"]
    assert view["points"].shape == (9, 2, 3)
    np.testing.assert_allclose(view["points"][1][:, 0], 1.0, atol=1e-6)


def test_a_drifting_car_is_turned_within_its_road(monkeypatch):
    """The ladder is sampled along the route but measured in the car's frame, so the
    drift turns it: the rung 1 m of route ahead of a car standing 1 m off the
    centerline at 45 degrees comes straight in front of that car."""
    obs = _obs()
    obs["drift_angle"] = np.full((STEPS, 1), 0.25, np.float32)   # 45 degrees
    view = _render(obs, [], _route(), monkeypatch)[1]["view3d"]
    np.testing.assert_allclose(view["points"][1].mean(axis=0)[:2],
                               [np.sqrt(2.0), 0.0], atol=1e-6)
    np.testing.assert_allclose(view["travel"],
                               [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0],
                               atol=1e-6)
