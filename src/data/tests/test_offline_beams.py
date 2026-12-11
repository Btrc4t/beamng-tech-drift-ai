"""Road beams for offline training (no game needed).

``--road-beams`` rebuilds each recorded episode's route from the geometry the
collector saved with it and derives the 20 beams from the edge of the road
surface at the recorded pose, falling back to the LiDAR beams for the frames
recorded after the car left the route.
"""
import numpy as np
from beamng_tech_env.core.constants import (
    BEAM_ANGLES,
    BEV_N,
    BEV_ROAD_LEVEL,
    LIDAR_MAX_DIST,
    N_BEAMS,
)
from beamng_tech_env.core.roads import Navigraph
from beamng_tech_env.wrappers import obs_to_beams
from gymnasium import spaces
from tests.test_roads import _navigraph_data

from train.commands.offline import build_replay_buffer, episode_beams

# a straight road wide enough to cover the whole beam range, and the route the
# episode was driven on along it
ROAD = [((-60, 0, 0), (60, 0, 0), 4.0)]
CENTERLINE = np.array([[-20, 0, 0], [0, 0, 0], [20, 0, 0]], float)
# two frames on the route, one recorded after the car drove past its end
POSES = np.array([[0, 0, 0], [10, 0, 0], [35, 0, 0]], float)
FORWARD = int(np.argmin(np.abs(BEAM_ANGLES)))
SIDE = int(np.where(BEAM_ANGLES == 84.0)[0][0])


def _episode():
    """A recorded episode: a few frames of a plain BEV plus the pose and route
    the collector saves with it."""
    t = len(POSES)
    bev = np.full((t, 1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8)
    # the off-route frame is the only one with an obstacle the LiDAR sees
    bev[2, 0, BEV_N // 2 - 4, BEV_N // 2] = 255
    return {
        "obs": {"bev": bev},
        "geo": {
            "bev_pos": POSES,
            "bev_fwd": np.tile([1.0, 0.0, 0.0], (t, 1)),
            "bev_left": np.tile([0.0, 1.0, 0.0], (t, 1)),
            "route_centerline": CENTERLINE,
        },
        "action": np.zeros((t, 2), np.float32),
        "reward": np.zeros(t, np.float32),
        "terminated": np.zeros(t, bool),
        "truncated": np.zeros(t, bool),
    }


class _Dataset:
    """The bit of a dataset the replay buffer reads: its spaces and episodes."""

    def __init__(self, episodes):
        self.episodes = episodes
        self.observation_space = spaces.Dict({
            "bev": spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (2, ), np.float32)

    def __len__(self):
        return sum(len(ep["reward"]) for ep in self.episodes)


def test_episode_beams_read_the_road_on_route():
    nav = Navigraph(_navigraph_data(ROAD))
    ep = _episode()
    beams = episode_beams(ep, nav)
    assert beams.shape == (len(POSES), N_BEAMS)
    for i, pos in enumerate(POSES[:2]):
        expected = nav.beam_edge_distances(pos, fwd=[1, 0, 0], left=[0, 1, 0])
        np.testing.assert_allclose(beams[i], expected / LIDAR_MAX_DIST, atol=1e-6)
    # straight ahead the road runs past the beam range, to the side it ends
    assert beams[0][FORWARD] == 1.0
    assert abs(beams[0][SIDE] - 4.0 / np.sin(np.deg2rad(84.0)) / LIDAR_MAX_DIST) < 1e-6


def test_episode_beams_fall_back_to_the_lidar_off_route():
    nav = Navigraph(_navigraph_data(ROAD))
    ep = _episode()
    lidar = obs_to_beams(ep["obs"])
    beams = episode_beams(ep, nav)
    np.testing.assert_allclose(beams[2], lidar[2])
    assert beams[2][FORWARD] < 1.0   # the wall the LiDAR sees, not the road edge
    assert beams[0][FORWARD] == 1.0  # the frames before it are road beams


def test_episode_beams_without_geometry_use_the_lidar():
    nav = Navigraph(_navigraph_data(ROAD))
    ep = _episode()
    ep["geo"] = {}
    assert episode_beams(ep, nav) is None   # the buffer then keeps the LiDAR beams
    ep["geo"] = {"bev_pos": POSES}   # no route recorded either
    assert episode_beams(ep, nav) is None


def test_replay_buffer_takes_its_beams_from_the_road_network():
    nav = Navigraph(_navigraph_data(ROAD))
    ep = _episode()
    lidar = obs_to_beams(ep["obs"])
    dataset = _Dataset([ep])

    buffer = build_replay_buffer(dataset, use_beams=True, frames=1,
                                 navigraph=nav)
    # SB3 stores each transition's beams with the env batch axis in front
    beams = buffer.observations["beams"].reshape(len(ep["reward"]), N_BEAMS)
    assert beams.shape == (len(ep["reward"]), N_BEAMS)
    np.testing.assert_allclose(beams[2], lidar[2])
    assert not np.allclose(beams[0], lidar[0])

    # without a network there is nothing to derive them from: the LiDAR beams,
    # in exactly the same shape
    plain = build_replay_buffer(dataset, use_beams=True, frames=1)
    np.testing.assert_allclose(
        plain.observations["beams"].reshape(len(ep["reward"]), N_BEAMS), lidar)
    assert plain.observations["beams"].shape == buffer.observations["beams"].shape
