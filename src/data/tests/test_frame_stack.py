"""Frame stacking: the online vec-env stack, the offline per-step window, and
the frame count read back off a saved model's observation space.

The point of these tests is that all three sides agree on the convention: each
channel grows along its stack axis (an image on the channel axis, anything else
on its last axis), oldest frame first, and a fresh stack is zero-padded. The
frames are spaced by the growth rate (Fibonacci) rather than taken consecutively:
0, 1, 3, 6, 11, 19 back, so a stack of N frames reaches much further back than
N consecutive steps.
"""
import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.vec_env import DummyVecEnv

from data.collector import TrajectoryCollector
from data.dataset import load_dataset
from train.commands.offline import build_replay_buffer
from train.common import frame_offsets, frame_stack, infer_frames, stack_window, stacked_space

FRAMES = 3
BEV_N = 8


class StepEnv(gym.Env):
    """A Dict-obs env whose channels encode the step number (the spawn is step
    1, never 0), so a stacked observation shows the frame order and the
    zero-padding directly. Channels cover every kind SB3 stacks: a vector, an
    image, and (in the shape test) grids that are neither."""

    def __init__(self, horizon=6):
        self.observation_space = gym.spaces.Dict({
            "rpm": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
            "speed": gym.spaces.Box(-1.0, 1.0, (1,), np.float32),
            "bev": gym.spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
        })
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.horizon = horizon
        self._t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 1
        return self._obs(), {}

    def _obs(self):
        return {"rpm": np.array([self._t / 10.0], np.float32),
                "speed": np.array([self._t / 10.0], np.float32),
                "bev": np.full((1, BEV_N, BEV_N), self._t, np.uint8)}

    def step(self, action):
        self._t += 1
        return self._obs(), 1.0, self._t >= self.horizon, False, {}


def _stacked(steps, frames=FRAMES):
    """Run the steps of a fresh env through the online stacker (the same vec env
    the training uses) and return the stacked observation of every step."""
    venv = frame_stack(DummyVecEnv([lambda: StepEnv(horizon=len(steps) + 1)]), frames)
    obs = venv.reset()
    out = [{k: v[0] for k, v in obs.items()}]
    for _ in range(len(steps) - 1):
        obs, _, _, _ = venv.step(np.zeros((1, 3), np.float32))
        out.append({k: v[0] for k, v in obs.items()})
    venv.close()
    return out


def _recorded():
    """The single-frame observations of one episode (what the dataset stores)."""
    env = StepEnv()
    steps = [env.reset()[0]]
    for _ in range(4):
        steps.append(env.step(np.zeros(3))[0])
    return steps


def test_stacking_keeps_the_bev_an_image():
    """The stacked BEV stays a 3D image (one channel per frame), so SB3's CNN
    feature extractor still runs on it; the vector channels grow along their
    last axis (their only axis, for a vector)."""
    venv = frame_stack(DummyVecEnv([lambda: StepEnv()]), FRAMES)
    space = venv.observation_space
    assert space.spaces["bev"].shape == (FRAMES, BEV_N, BEV_N)
    assert space.spaces["bev"].dtype == np.uint8
    assert space.spaces["rpm"].shape == (FRAMES,)
    assert space.spaces["speed"].shape == (FRAMES,)
    assert is_image_space(space.spaces["bev"])
    # the offline path builds the same space for its replay buffer
    assert space == stacked_space(StepEnv().observation_space, FRAMES)


def test_stacking_orders_oldest_first_and_zero_pads_the_start():
    venv = frame_stack(DummyVecEnv([lambda: StepEnv()]), FRAMES)
    obs = venv.reset()
    # the stack of a fresh episode is zero-padded: there is no history yet
    assert [int(p[0, 0]) for p in obs["bev"][0]] == [0, 0, 1]
    np.testing.assert_allclose(obs["rpm"][0], [0.0, 0.0, 0.1])
    obs, _, _, _ = venv.step(np.zeros((1, 3), np.float32))
    assert [int(p[0, 0]) for p in obs["bev"][0]] == [0, 1, 2]
    obs, _, _, _ = venv.step(np.zeros((1, 3), np.float32))
    assert [int(p[0, 0]) for p in obs["bev"][0]] == [0, 2, 3]
    # the vector channels concatenate the same way: one block per frame
    np.testing.assert_allclose(obs["rpm"][0], [0.0, 0.2, 0.3])
    np.testing.assert_allclose(obs["speed"][0], [0.0, 0.2, 0.3])


def test_offline_window_matches_the_online_stack():
    """Behavior cloning builds the same stacked observation the online vec env
    produces, from the recorded single-frame steps."""
    steps = _recorded()
    stacked = _stacked(steps)
    space = StepEnv().observation_space
    assert len(stacked) == len(steps) == 5
    for i in range(len(steps)):
        window = stack_window(steps, i, FRAMES, space)
        assert set(window) == set(steps[i])
        for key in steps[i]:
            np.testing.assert_allclose(window[key], stacked[i][key],
                                       err_msg=f"{key} at step {i}")


def test_window_grows_each_channel_on_its_stack_axis():
    """A 2D grid and a float grid are not images, so SB3 grows them along their
    last axis; the window builder must follow it channel by channel."""
    space = gym.spaces.Dict({
        "vec": gym.spaces.Box(-1.0, 1.0, (3,), np.float32),
        "bev": gym.spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
        "grid": gym.spaces.Box(0.0, 1.0, (1, 4, 4), np.float32),
        "flat": gym.spaces.Box(0.0, 1.0, (4, 4), np.float32),
    })
    steps = [{k: np.full(sp.shape, i / 10, sp.dtype)
              for k, sp in space.spaces.items()} for i in range(FRAMES + 2)]
    stacked = stacked_space(space, FRAMES)
    for i in range(len(steps)):
        window = stack_window(steps, i, FRAMES, space)
        for key, channel in space.spaces.items():
            assert window[key].shape == stacked.spaces[key].shape, key
            assert stacked.spaces[key].contains(window[key]), key


def test_the_frames_are_the_growth_rate_offsets():
    """The spacing between frames is Fibonacci, so the offsets are its running
    sums: current, 1 back, 3, 6, 11, 19 - six frames cover twenty steps."""
    assert frame_offsets(1) == (0,)
    assert frame_offsets(2) == (0, 1)
    assert frame_offsets(4) == (0, 1, 3, 6)
    assert frame_offsets(6) == (0, 1, 3, 6, 11, 19)
    assert frame_offsets(9) == (0, 1, 3, 6, 11, 19, 32, 53, 87)
    with pytest.raises(ValueError):
        frame_offsets(0)


def test_a_deep_stack_reads_the_history_at_those_offsets():
    """The online stack picks the frames at the growth-rate offsets and pads the
    ones that reach past the start of the episode with zeros."""
    frames = 6
    stack = _stacked(list(range(9)), frames)  # nine steps of one fresh episode
    np.testing.assert_allclose(stack[0]["rpm"], [0.0] * (frames - 1) + [0.1])
    # at step 9 the frames are the steps 3, 6, 8 and 9 (offsets 6, 3, 1, 0) and
    # two zeros where 11 and 19 back fall before the episode, oldest first
    np.testing.assert_allclose(stack[-1]["rpm"], [0.0, 0.0, 0.3, 0.6, 0.8, 0.9])
    np.testing.assert_allclose([int(p[0, 0]) for p in stack[-1]["bev"]],
                               [0, 0, 3, 6, 8, 9])


def test_the_terminal_observation_is_stacked_too():
    """A finished episode's last observation reaches SB3 in the stacked layout.

    SB3 swaps ``info["terminal_observation"]`` into the transition it writes to
    the replay buffer, so an unstacked one (the inner vec env's own shape) is
    too short for the buffer's channel and the store blows up on the mismatch.
    """
    stack = frame_stack(DummyVecEnv([lambda: StepEnv(horizon=4)]), FRAMES)
    stack.reset()
    for _ in range(3):
        obs, _, dones, infos = stack.step(np.zeros((1, 3), np.float32))
    assert dones[0]
    terminal = infos[0]["terminal_observation"]
    assert stack.observation_space.contains(terminal)
    for key, space in stack.observation_space.spaces.items():
        assert terminal[key].shape == space.shape, key
    # the frames are the finished episode's steps 1, 3 and 4, oldest first
    np.testing.assert_allclose(terminal["rpm"], [0.1, 0.3, 0.4])
    assert [int(p[0, 0]) for p in terminal["bev"]] == [1, 3, 4]
    # the observation handed back is already the next episode's first frame
    np.testing.assert_allclose(obs["rpm"][0], [0.0, 0.0, 0.1])


def test_the_offline_window_samples_the_same_offsets_as_the_online_stack():
    """Behavior cloning and the online vec env agree frame by frame once the
    history is deeper than the consecutive window."""
    frames = 6
    env = StepEnv(horizon=20)
    steps = [env.reset()[0]] + [env.step(np.zeros(3))[0] for _ in range(9)]
    stacked = _stacked(steps, frames)
    space = StepEnv().observation_space
    for i in range(len(steps)):
        window = stack_window(steps, i, frames, space)
        for key in steps[i]:
            np.testing.assert_allclose(window[key], stacked[i][key],
                                       err_msg=f"{key} at step {i}")


def test_infer_frames_reads_the_count_back_off_the_space():
    base = StepEnv().observation_space
    assert infer_frames(stacked_space(base, FRAMES), base) == FRAMES
    assert infer_frames(base, base) == 1
    # a beams-style channel (the BEV swapped for 20 floats) stacks the same way
    beams = gym.spaces.Dict({"beams": gym.spaces.Box(0.0, 1.0, (20,), np.float32)})
    beams4 = gym.spaces.Dict({"beams": gym.spaces.Box(0.0, 1.0, (80,), np.float32)})
    assert infer_frames(beams4, beams) == 4
    # a channel of a different layout (a model from an older env) is skipped
    other = gym.spaces.Dict({"rpm": gym.spaces.Box(0.0, 1.0, (2, 1), np.float32)})
    assert infer_frames(other, base) == 1


def test_replay_buffer_observes_the_window(tiny_env, tmp_path):
    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=2, policy=None, max_steps=6, verbose=False)
    dataset = load_dataset(ds)
    buffer = build_replay_buffer(dataset, use_beams=False, frames=FRAMES)
    space = buffer.observation_space
    # the conftest tiny env's BEV is the real size, so the beams can be derived
    # from it
    bev_shape = tiny_env.observation_space.spaces["bev"].shape
    assert space.spaces["bev"].shape == (FRAMES, *bev_shape[1:])
    assert space.spaces["speed"].shape == (FRAMES,)
    assert all(space.contains({k: v[i][0] for k, v in buffer.observations.items()})
               for i in range(buffer.pos))
    # the first step of an episode has no history: the stack is zero-padded and
    # carries the spawn frame last (the buffer keeps a leading step axis)
    spawn = dataset.episodes[0]["obs"]["bev"][0]
    first = buffer.observations["bev"][0][0]
    np.testing.assert_array_equal(first[:FRAMES - 1],
                                  np.zeros((FRAMES - 1, *bev_shape[1:]), np.uint8))
    np.testing.assert_array_equal(first[-1], spawn[0])
