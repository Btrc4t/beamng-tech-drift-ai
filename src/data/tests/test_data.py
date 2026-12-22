"""Fast, game-free tests for the data collection + offline training pipeline."""
import gymnasium as gym
import numpy as np
import pytest
from beamng_tech_env.core.constants import (
    DEFAULT_STEERING_WHEEL_LOCK,
    STEERING_AXES,
    gear_to_action,
    pedals_from_action,
    steering_action_from_position,
    steering_position_from_action,
)

from data.collector import TrajectoryCollector
from data.dataset import load_dataset, resolve_dataset, to_replay_buffer
from data.replay import BeamNGReplayRecorder

# the human-mode stand-in ramps the wheel to full lock over this many steps
RAMP_STEPS = 10


class HumanTinyEnv(gym.Wrapper):
    """Simulates the env's human mode: the action passed in is ignored and each
    step returns the 'applied action' the game would have read back from the
    electrics sensor (a deterministic function of the step count)."""

    def __init__(self, env):
        super().__init__(env)
        self._t = 0

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._t = 0
        return obs, info

    def step(self, action):
        self._t += 1
        obs, reward, terminated, truncated, info = super().step(action)
        gear = 0 if self._t < 3 else 1  # matches the tiny env's obs gear
        info["applied_action"] = np.concatenate([
            steering_action_from_position(  # a steady ramp up to full lock
                min(self._t, RAMP_STEPS) * DEFAULT_STEERING_WHEEL_LOCK / RAMP_STEPS),
            np.array([0.0, 0.0], dtype=np.float32),  # no brake, no park brake
            gear_to_action(gear, 0.5),               # gear, its value the throttle
        ])
        return obs, reward, terminated, truncated, info


class StubBeamng:
    """Records the lua commands it is given; the record call succeeds."""

    def __init__(self):
        self.commands = []

    def queue_lua_command(self, chunk, response=False):
        self.commands.append(chunk)
        return "ok"


class NoStreamBeamng(StubBeamng):
    """The engine has no file stream, so the record call reports no_stream."""

    def queue_lua_command(self, chunk, response=False):
        self.commands.append(chunk)
        return "no_stream" if "s:record(" in chunk else "ok"


class SpawnTinyEnv(gym.Wrapper):
    """Adds a spawn waypoint name to the reset info (like the BeamNG env)."""

    def __init__(self, env, spawn="wp_test"):
        super().__init__(env)
        self._spawn = spawn

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        info = dict(info)
        info["spawn"] = self._spawn
        return obs, info


def test_collect_and_reload_roundtrip(tiny_env, tmp_path):
    collector = TrajectoryCollector(tiny_env, out_dir=tmp_path / "ds")
    stats = collector.collect_episodes(n_episodes=3, policy=None, max_steps=8, verbose=False)

    # files written: one npz per episode, no separate meta file (the spaces
    # are embedded in each episode)
    ds = tmp_path / "ds"
    assert not (ds / "meta.pkl").exists()
    assert len(list(ds.glob("episode_*.npz"))) == 3
    assert [s["terminated"] for s in stats] == [True, True, True]

    # reload and check the flat transition count (3 episodes x 8 steps)
    dataset = load_dataset(ds)
    assert len(dataset) == 3 * 8
    # the embedded spaces round-trip exactly
    assert dataset.observation_space == tiny_env.observation_space
    assert dataset.action_space == tiny_env.action_space

    item = dataset[0]
    assert set(item.keys()) == {"obs", "action", "reward", "next_obs",
                                "terminated", "truncated", "info"}
    assert set(item["obs"].keys()) == set(tiny_env.observation_space.spaces.keys())
    assert item["obs"]["bev"].shape == tiny_env.observation_space.spaces["bev"].shape
    assert item["obs"]["bev"].dtype == np.uint8
    assert item["action"].shape == tiny_env.action_space.shape

    # last step of an episode: terminated True, next_obs == obs
    last = dataset[7]
    assert last["terminated"] is True
    np.testing.assert_array_equal(last["next_obs"]["bev"], last["obs"]["bev"])

    # replay buffer builds and samples with matching shapes
    buffer = to_replay_buffer(dataset)
    assert buffer.size() == len(dataset)
    batch = buffer.sample(16)
    assert batch.actions.shape == (16, *tiny_env.action_space.shape)
    assert batch.observations["bev"].shape == (16, *tiny_env.observation_space.spaces["bev"].shape)
    assert batch.dones.shape == (16, 1)


def test_collect_with_replay_recorder(tiny_env, tmp_path):
    stub = StubBeamng()
    recorder = BeamNGReplayRecorder(stub, prefix="test")
    collector = TrajectoryCollector(tiny_env, out_dir=tmp_path / "ds",
                                    replay_recorder=recorder)
    stats = collector.collect_episodes(n_episodes=2, policy=None, max_steps=8, verbose=False)

    # each episode produced a replay filename recorded in the stats
    assert all(s["replay"] for s in stats)
    assert stats[0]["replay"].startswith("replays/test_")
    assert stats[0]["replay"].endswith(".rpl")
    # start + defensive-stop + stop per episode => at least 3 lua calls each
    assert len(stub.commands) >= 2 * 3
    # the record command embeds the episode filename
    assert any(stats[0]["replay"] in c for c in stub.commands)

    # the replay name is persisted in the episode npz
    dataset = load_dataset(tmp_path / "ds")
    assert len(dataset.episodes) == len(stats)
    with np.load(tmp_path / "ds" / "episode_000000.npz", allow_pickle=True) as data:
        assert str(data["replay"]) == stats[0]["replay"]


def test_replay_recorder_no_stream(tiny_env, tmp_path):
    recorder = BeamNGReplayRecorder(NoStreamBeamng(), prefix="x")
    assert recorder.start(0) is None
    assert recorder.is_recording is False
    assert recorder.stop(0) is None


def test_collect_episodes_spawn_fresh(tiny_env, tmp_path):
    """Recording resets with fresh_spawn, so every episode starts at a new spawn
    point instead of continuing from where the previous one ended (the env's
    checkpoint/resume pose, which training keeps)."""
    resets = []

    class LoggingEnv(gym.Wrapper):
        def reset(self, seed=None, options=None):
            resets.append(options or {})
            return super().reset(seed=seed, options=options)

    TrajectoryCollector(LoggingEnv(tiny_env), out_dir=tmp_path / "ds").collect_episodes(
        n_episodes=2, policy=None, max_steps=4, verbose=False)
    assert all(r.get("fresh_spawn") for r in resets)

    # opting out keeps the resume behaviour
    resets.clear()
    TrajectoryCollector(LoggingEnv(tiny_env), out_dir=tmp_path / "ds2").collect_episodes(
        n_episodes=1, policy=None, max_steps=4, verbose=False, fresh_spawn=False)
    assert not resets[0].get("fresh_spawn")


def _make_dataset(root, name):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "episode_000000.npz").write_bytes(b"")
    return d


def test_resolve_dataset(tmp_path):
    human = _make_dataset(tmp_path, "human")
    random_ds = _make_dataset(tmp_path, "random")

    # a dataset folder is used as-is
    assert resolve_dataset(human) == human
    assert resolve_dataset(random_ds) == random_ds
    # the data root fills in the dataset name, preferring human
    assert resolve_dataset(tmp_path) == human

    # a root holding a single non-human dataset resolves to it
    only = tmp_path / "only"
    _make_dataset(only, "random")
    assert resolve_dataset(only) == only / "random"

    # several datasets without human -> ambiguous, error
    multi = tmp_path / "multi"
    _make_dataset(multi, "a")
    _make_dataset(multi, "b")
    with pytest.raises(FileNotFoundError):
        resolve_dataset(multi)

    # a missing path: error without create, created as a dataset with it
    with pytest.raises(FileNotFoundError):
        resolve_dataset(tmp_path / "nope")
    assert resolve_dataset(tmp_path / "nope", create=True) == tmp_path / "nope"

    # an existing root without datasets: <root>/human with create, error without
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_dataset(empty)
    assert resolve_dataset(empty, create=True) == empty / "human"
    assert (empty / "human").is_dir()


def _split_dataset(tiny_env, tmp_path, n_episodes=8, seed=7):
    """A collected dataset split with curate (val-ratio 0.5); returns the
    (data_dir, n_train, n_val) so the tests don't hard-code the hash."""
    from data.curate import main as curate_main

    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=n_episodes, policy=None, max_steps=8, verbose=False)
    curate_main(["split", "--data", str(ds), "--val-ratio", "0.5",
                 "--seed", str(seed)])
    n_train = len(list((ds / "train").glob("episode_*.npz")))
    n_val = len(list((ds / "validation").glob("episode_*.npz")))
    return ds, n_train, n_val


def test_curate_split(tiny_env, tmp_path, capsys):
    """split moves the episodes into train/ and validation/ (the Hub split
    layout), writes the dataset card, and is deterministic and idempotent."""
    from data.curate import _split_fraction
    from data.curate import main as curate_main

    ds, n_train, n_val = _split_dataset(tiny_env, tmp_path)
    out = capsys.readouterr().out
    assert f"{n_train} train, {n_val} validation" in out
    assert 0 < n_train < 8 and 0 < n_val < 8  # both splits are non-empty

    # the assignment is the deterministic per-episode hash
    val = {f"episode_{i:06d}.npz" for i in range(8)
           if _split_fraction(7, f"episode_{i:06d}.npz") < 0.5}
    train = {f"episode_{i:06d}.npz" for i in range(8)} - val
    assert {p.name for p in (ds / "train").glob("episode_*.npz")} == train
    assert {p.name for p in (ds / "validation").glob("episode_*.npz")} == val
    assert not list(ds.glob("episode_*.npz"))  # nothing left at the top level

    # the dataset card carries the Hub's manual split configuration
    readme = (ds / "README.md").read_text()
    assert "configs:" in readme
    assert "split: train" in readme
    assert "split: validation" in readme
    assert 'path: "train/*.npz"' in readme
    assert 'path: "validation/*.npz"' in readme

    # idempotent: a second run moves nothing
    curate_main(["split", "--data", str(ds), "--val-ratio", "0.5", "--seed", "7"])
    out = capsys.readouterr().out
    assert "moved 0 episode(s)" in out

    # a new episode joins without reshuffling the existing ones
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=1, policy=None, max_steps=8, verbose=False)
    new = "episode_000008.npz"
    if _split_fraction(7, new) < 0.5:
        val.add(new)
    else:
        train.add(new)
    curate_main(["split", "--data", str(ds), "--val-ratio", "0.5", "--seed", "7"])
    assert {p.name for p in (ds / "train").glob("episode_*.npz")} == train
    assert {p.name for p in (ds / "validation").glob("episode_*.npz")} == val


def test_load_dataset_split(tiny_env, tmp_path):
    """A split dataset loads all episodes by default and one split on
    request; a flat dataset passes through in full regardless of split."""
    ds, n_train, n_val = _split_dataset(tiny_env, tmp_path)

    all_ds = load_dataset(ds)
    train_ds = load_dataset(ds, split="train")
    val_ds = load_dataset(ds, split="validation")
    assert all_ds.split is None
    assert train_ds.split == "train"
    assert len(all_ds) == 8 * 8
    assert len(train_ds) == n_train * 8
    assert len(val_ds) == n_val * 8

    # a split the dataset lacks yields no episodes
    with pytest.raises(FileNotFoundError):
        load_dataset(ds, split="test")

    # a single split folder is a flat dataset: it loads in full, and a split
    # request on a flat dataset passes through in full
    train_only = load_dataset(ds / "train")
    assert len(train_only) == n_train * 8
    assert len(load_dataset(ds / "train", split="train")) == n_train * 8


def test_resolve_dataset_split(tmp_path):
    human = tmp_path / "human"
    (human / "train").mkdir(parents=True)
    (human / "train" / "episode_000000.npz").write_bytes(b"")
    (human / "validation").mkdir(parents=True)
    (human / "validation" / "episode_000001.npz").write_bytes(b"")

    # a split dataset resolves to itself...
    assert resolve_dataset(human) == human
    # ...and the data root resolves to it (preferring human)
    assert resolve_dataset(tmp_path) == human

    # a single split folder is a plain dataset folder
    assert resolve_dataset(human / "train") == human / "train"

    # a root with a split dataset plus another dataset: human is preferred
    multi = tmp_path / "multi"
    _make_dataset(multi, "a")
    (multi / "human" / "train").mkdir(parents=True)
    (multi / "human" / "train" / "episode_000000.npz").write_bytes(b"")
    assert resolve_dataset(multi) == multi / "human"

    # a root with several non-human split datasets is ambiguous
    two = tmp_path / "two"
    for name in ("a", "b"):
        (two / name / "train").mkdir(parents=True)
        (two / name / "train" / "episode_000000.npz").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        resolve_dataset(two)


def test_load_training_dataset_split(tiny_env, tmp_path, capsys):
    """A split dataset trains on its train split by default; --split
    overrides it."""
    import argparse

    from train.common import load_training_dataset

    root = tmp_path / "data"
    ds, n_train, n_val = _split_dataset(tiny_env, root)

    args = argparse.Namespace(data=str(root), no_synthetic=False, ai_data=False,
                              split=None)
    dataset, data_dir = load_training_dataset(args)
    assert data_dir == ds
    assert dataset.split == "train"
    assert len(dataset) == n_train * 8
    assert "using the train split" in capsys.readouterr().out

    args = argparse.Namespace(data=str(root), no_synthetic=False, ai_data=False,
                              split="validation")
    dataset, _ = load_training_dataset(args)
    assert dataset.split == "validation"
    assert len(dataset) == n_val * 8


def test_load_training_dataset_ai_data(tiny_env, tmp_path):
    """--ai-data adds the synthetic AI data (data/ai) to the resolved
    dataset; without it the training data is the resolved dataset alone."""
    import argparse

    from train.common import load_training_dataset

    root = tmp_path / "data"
    for name in ("human", "ai"):
        TrajectoryCollector(tiny_env, out_dir=root / name).collect_episodes(
            n_episodes=1, policy=None, max_steps=8, verbose=False)

    args = argparse.Namespace(data=str(root), no_synthetic=False, ai_data=False)
    dataset, data_dir = load_training_dataset(args)
    assert data_dir == root / "human"  # the default resolution is unchanged
    assert len(dataset) == 8

    args = argparse.Namespace(data=str(root), no_synthetic=False, ai_data=True)
    dataset, data_dir = load_training_dataset(args)
    assert data_dir == root / "human"
    assert len(dataset) == 16  # human + ai


def test_collect_human_mode(tiny_env, tmp_path):
    env = HumanTinyEnv(tiny_env)
    collector = TrajectoryCollector(env, out_dir=tmp_path / "ds")
    stats = collector.collect_episodes(n_episodes=2, policy="human", max_steps=8,
                                       verbose=False)

    assert len(stats) == 2
    assert len(list((tmp_path / "ds").glob("episode_*.npz"))) == 2

    # the recorded actions must be the read-back applied actions, not the
    # dummy zeros the collector steps with
    with np.load(tmp_path / "ds" / "episode_000000.npz", allow_pickle=True) as data:
        actions = data["action"]
    assert actions[0][:STEERING_AXES] == pytest.approx([0.0, 0.1])
    assert steering_position_from_action(actions[0][:STEERING_AXES]) == pytest.approx(45.0)   # t=1
    assert steering_position_from_action(actions[7][:STEERING_AXES]) == pytest.approx(360.0)   # t=8


def test_collect_ai_mode(tiny_env, tmp_path):
    """Synthetic mode: the built-in AI drives, so the collector uses the same
    read-back mechanism as human mode (policy="ai")."""
    env = HumanTinyEnv(tiny_env)
    collector = TrajectoryCollector(env, out_dir=tmp_path / "ds")
    stats = collector.collect_episodes(n_episodes=2, policy="ai", max_steps=8,
                                       verbose=False)

    assert len(stats) == 2
    assert len(list((tmp_path / "ds").glob("episode_*.npz"))) == 2

    with np.load(tmp_path / "ds" / "episode_000000.npz", allow_pickle=True) as data:
        actions = data["action"]
    assert steering_position_from_action(actions[0][:STEERING_AXES]) == pytest.approx(45.0)   # t=1
    assert steering_position_from_action(actions[7][:STEERING_AXES]) == pytest.approx(360.0)  # the ramp keeps climbing
    assert np.allclose(actions[:, STEERING_AXES], 0.0)          # brake idle
    # the gear vector uses the env's action encoding (gear_to_action), not the
    # obs encoding: neutral (t<3) -> gear_to_action(0), 1st (t>=3) -> 1st gear
    # carrying the half throttle
    assert np.allclose(actions[:2, STEERING_AXES + 2:], gear_to_action(0, 0.5))
    assert np.allclose(actions[2:, STEERING_AXES + 2:], gear_to_action(1, 0.5))
    assert np.allclose(actions[:, STEERING_AXES + 1], 0.0)      # parking brake
    # the gear value is the throttle the env would apply
    assert pedals_from_action(actions[2])[0] == pytest.approx(0.5)
    assert pedals_from_action(actions[0])[0] == pytest.approx(0.0)

    # the dataset loads and the actions are the applied ones
    dataset = load_dataset(tmp_path / "ds")
    assert len(dataset) == 2 * 8
    assert steering_position_from_action(dataset[0]["action"][:STEERING_AXES]) == pytest.approx(45.0)


def test_collect_human_infinite_interrupt(tiny_env, tmp_path):
    env = HumanTinyEnv(tiny_env)
    original_step = env.step
    calls = {"n": 0}

    def stepping(action):
        calls["n"] += 1
        if calls["n"] == 12:  # 8 (ep1) + 4 (into ep2)
            raise KeyboardInterrupt
        return original_step(action)

    env.step = stepping
    collector = TrajectoryCollector(env, out_dir=tmp_path / "ds")
    stats = collector.collect_episodes(n_episodes=0, policy="human", max_steps=8,
                                       verbose=False)

    # only the first full episode is kept; the in-progress one is discarded
    assert len(stats) == 1
    assert len(list((tmp_path / "ds").glob("episode_*.npz"))) == 1


def test_bc_training_reduces_loss(tiny_env, tmp_path, capsys):
    import argparse

    from stable_baselines3 import PPO

    from train.commands.offline import make_dummy_env, train_bc

    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=4, policy=None, max_steps=8, verbose=False)
    dataset = load_dataset(ds)
    buffer = to_replay_buffer(dataset)

    args = argparse.Namespace(algo="ppo", steps=60, batch_size=32, lr=3e-3,
                              entropy_coef=0.0, log_every=30, device="cpu",
                              init=None, out=str(tmp_path / "bc.zip"))
    train_bc(args, buffer, dataset.observation_space, dataset.action_space)
    out = capsys.readouterr().out
    assert "rmse=" in out  # the log line reports nll, entropy, and rmse
    assert (tmp_path / "bc.zip").exists()

    # the saved model must load and predict
    model = PPO.load(args.out, env=make_dummy_env(dataset.observation_space,
                                                  dataset.action_space), device="cpu")
    obs, _ = tiny_env.reset()
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape == dataset.action_space.shape


def test_bc_td3_regression(tiny_env, tmp_path, capsys):
    import argparse

    from stable_baselines3 import TD3

    from train.commands.offline import make_dummy_env, train_bc

    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=4, policy=None, max_steps=8, verbose=False)
    dataset = load_dataset(ds)
    buffer = to_replay_buffer(dataset)

    from train.common import DEFAULT_WEIGHT_DECAY, apply_weight_decay

    # the shipped default is SB3's own behaviour: no decay
    assert DEFAULT_WEIGHT_DECAY == 0.0
    decay = 1e-3  # the value a run uses when the tanh actor saturates
    args = argparse.Namespace(algo="td3", steps=60, batch_size=32, lr=3e-3,
                              entropy_coef=0.0, log_every=30, device="cpu",
                              weight_decay=decay,
                              init=None, out=str(tmp_path / "bc_td3.zip"))
    train_bc(args, buffer, dataset.observation_space, dataset.action_space)
    out = capsys.readouterr().out
    assert "mse=" in out and "rmse=" in out  # the TD3 log line reports mse + rmse
    assert (tmp_path / "bc_td3.zip").exists()

    # the saved model must load as a TD3 and predict
    model = TD3.load(args.out, env=make_dummy_env(dataset.observation_space,
                                                  dataset.action_space), device="cpu")
    obs, _ = tiny_env.reset()
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape == dataset.action_space.shape
    # online runs resume from these checkpoints, and SB3 restores the optimiser
    # state from the zip, so the decay asked for has to be re-applied to the
    # loaded model
    apply_weight_decay(model, decay)
    assert model.actor.optimizer.param_groups[0]["weight_decay"] == decay
    assert model.critic.optimizer.param_groups[0]["weight_decay"] == decay


def test_bc_saves_on_interrupt(tiny_env, tmp_path, monkeypatch):
    import argparse

    from train.commands.offline import train_bc

    monkeypatch.chdir(tmp_path)  # the default out path is relative
    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=2, policy=None, max_steps=8, verbose=False)
    dataset = load_dataset(ds)
    buffer = to_replay_buffer(dataset)

    args = argparse.Namespace(algo="ppo", steps=100, batch_size=8, lr=3e-3,
                              entropy_coef=0.0, log_every=1000, device="cpu",
                              init=None, out=None, data=str(ds))
    calls = {"n": 0}
    original_sample = buffer.sample

    def sample(batch_size):
        calls["n"] += 1
        if calls["n"] == 3:  # interrupt mid-training
            raise KeyboardInterrupt
        return original_sample(batch_size)

    buffer.sample = sample
    train_bc(args, buffer, dataset.observation_space, dataset.action_space)

    # the partial model is saved with the step count in the name, under the
    # algorithm's subfolder
    saved = list((tmp_path / "models/bc/ppo").glob("*.zip"))
    assert [p.name for p in saved] == ["ds_steps3.zip"]


def test_replay_buffer_observes_beams_or_the_bev(tiny_env, tmp_path):
    """Offline imitation uses one layout: the 20 beams or the BEV image."""
    from train.commands.offline import build_replay_buffer

    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=2, policy=None, max_steps=5, verbose=False)
    dataset = load_dataset(ds)
    frames = 2
    bev_shape = dataset.observation_space.spaces["bev"].shape

    beams = build_replay_buffer(dataset, use_beams=True, frames=frames)
    assert "beams" in beams.observation_space.spaces
    assert "bev" not in beams.observation_space.spaces

    image = build_replay_buffer(dataset, use_beams=False, frames=frames)
    assert "beams" not in image.observation_space.spaces
    assert image.observation_space.spaces["bev"].shape == (frames, *bev_shape[1:])
    assert beams.size() == image.size() == len(dataset)


def test_offline_can_imitate_on_the_road_as_geometry(tmp_path):
    """--road-3d trades the picture of the road for its margin points: an episode
    that recorded the geometry is read straight off it, one that did not has the
    road read off the corridor painted on its recorded BEV."""
    import pickle

    from beamng_tech_env.core.constants import BEV_CORRIDOR_MAX, BEV_N
    from beamng_tech_env.envs.base import make_action_space, make_observation_space
    from beamng_tech_env.wrappers import road_space

    from train.commands.offline import build_replay_buffer

    space, act = make_observation_space(), make_action_space()
    n = 8
    bev = np.zeros((n, 1, BEV_N, BEV_N), np.uint8)
    # a road painted down the middle of every row of the grid
    bev[:, 0, :BEV_N - 8, BEV_N // 2 - 3:BEV_N // 2 + 3] = BEV_CORRIDOR_MAX
    kwargs = {f"obs_{key}": np.zeros((n,) + value.shape, value.dtype)
              for key, value in space.spaces.items()}
    kwargs["obs_bev"] = bev
    on_road = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0], np.float32)
    kwargs["obs_on_road"] = on_road
    kwargs["action"] = np.tile(np.arange(n, dtype=np.float32) / n, (act.shape[0], 1)).T
    kwargs["reward"] = np.ones(n, dtype=np.float32)
    kwargs["terminated"] = np.zeros(n, dtype=bool)
    kwargs["truncated"] = np.zeros(n, dtype=bool)
    kwargs["space_obs"] = np.frombuffer(pickle.dumps(space), np.uint8)
    kwargs["space_act"] = np.frombuffer(pickle.dumps(act), np.uint8)
    kwargs["env_meta"] = np.frombuffer(pickle.dumps({}), np.uint8)
    np.savez(tmp_path / "episode_000000.npz", **kwargs)

    buffer = build_replay_buffer(load_dataset(tmp_path), road3d=True)
    assert {"road_front", "road_back"} <= set(buffer.observation_space.spaces)
    assert "bev" not in buffer.observation_space.spaces
    assert buffer.size() == n
    # the painted corridor is enough to fill both sides with real margin points
    assert np.abs(buffer.observations["road_front"][0]).sum() > 0
    assert np.abs(buffer.observations["road_back"][0]).sum() > 0

    # an episode that recorded the geometry is read off it, not off the raster
    channels = {key: road_space(space).spaces[key].shape
                for key in ("road_front", "road_back")}
    road = {key: np.linspace(0.1, 0.9, int(np.prod(shape)), np.float32).reshape(shape)
            for key, shape in channels.items()}
    for key, shape in channels.items():
        kwargs[f"obs_{key}"] = np.tile(road[key], (n,) + (1,) * len(shape))
    np.savez(tmp_path / "episode_000001.npz", **kwargs)
    buffer = build_replay_buffer(load_dataset(tmp_path), road3d=True)
    assert buffer.size() == 2 * n
    for key, channel in road.items():
        assert np.allclose(buffer.observations[key][n], channel)

    # the road channels are cloned on the road the route runs on, the same filter the
    # beams use
    filtered = build_replay_buffer(load_dataset(tmp_path), road3d=True,
                                   on_road_only=True)
    assert filtered.size() == int(on_road.sum()) * 2


def test_cloning_on_beams_uses_only_the_on_road_steps(tmp_path):
    """The beams are cut where their ray leaves the route's road, so a step off
    that road carries a degenerate observation: by default a beams run clones
    only the steps recorded on the road, and --no-onroad-filter keeps them all."""
    import pickle

    from beamng_tech_env.envs.base import make_action_space, make_observation_space

    from train.commands.offline import build_replay_buffer

    space, act = make_observation_space(), make_action_space()
    on_road = np.array([1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    n = len(on_road)
    kwargs = {f"obs_{key}": np.zeros((n,) + value.shape, value.dtype)
              for key, value in space.spaces.items()}
    kwargs["obs_on_road"] = on_road
    kwargs["action"] = np.tile(np.arange(n, dtype=np.float32) / n, (act.shape[0], 1)).T
    kwargs["reward"] = np.ones(n, dtype=np.float32)
    kwargs["terminated"] = np.zeros(n, dtype=bool)
    kwargs["truncated"] = np.zeros(n, dtype=bool)
    kwargs["space_obs"] = np.frombuffer(pickle.dumps(space), np.uint8)
    kwargs["space_act"] = np.frombuffer(pickle.dumps(act), np.uint8)
    kwargs["env_meta"] = np.frombuffer(pickle.dumps({}), np.uint8)
    np.savez(tmp_path / "episode_000000.npz", **kwargs)

    dataset = load_dataset(tmp_path)
    filtered = build_replay_buffer(dataset, use_beams=True, on_road_only=True)
    assert filtered.size() == 3
    # the transitions kept are the ones recorded on the road, in order
    np.testing.assert_allclose(filtered.actions[:, 0, 0], [0.0, 0.4, 0.6])

    everything = build_replay_buffer(dataset, use_beams=True)
    assert everything.size() == len(dataset) == 5
    np.testing.assert_allclose(everything.actions[:, 0, 0], np.arange(5) / 5)

    # an episode that records no road at all (a run with no route) is kept whole
    # rather than emptied by a filter with nothing to test against
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    kwargs.pop("obs_on_road")
    np.savez(bare_dir / "episode_000000.npz", **kwargs)
    bare = load_dataset(bare_dir)
    assert build_replay_buffer(bare, use_beams=True, on_road_only=True).size() == len(bare)


def test_bc_reports_held_out_metrics(tiny_env, tmp_path, capsys):
    """With a validation split, the loss and RMSE are also measured on the
    episodes the policy never trained on, and improve over training."""
    import argparse

    from train.commands.offline import build_replay_buffer, train_bc

    ds, n_train, n_val = _split_dataset(tiny_env, tmp_path)
    train_dataset = load_dataset(ds, split="train")
    val_dataset = load_dataset(ds, split="validation")
    buffer = build_replay_buffer(train_dataset, use_beams=False)
    val_buffer = build_replay_buffer(val_dataset, use_beams=False)
    assert val_buffer.size() == len(val_dataset) > 0

    args = argparse.Namespace(algo="ppo", steps=120, batch_size=16, lr=3e-3,
                              entropy_coef=0.0, log_every=40, device="cpu",
                              init=None, out=str(tmp_path / "bc_val.zip"))
    train_bc(args, buffer, train_dataset.observation_space,
            train_dataset.action_space, val_buffer)
    out = capsys.readouterr().out
    held_out = [line for line in out.splitlines() if "val rmse=" in line]
    assert len(held_out) >= 3  # the baseline before training plus every log
    assert "final validation" in out

    first = float(held_out[0].split("val rmse=")[1])
    last = float(held_out[-1].split("val rmse=")[1])
    assert last < first


def test_bc_without_a_split_has_no_validation(tiny_env, tmp_path, capsys):
    """A flat dataset has nothing to hold out: it trains and says so."""
    import argparse

    from train.commands.offline import cmd_offline

    ds = tmp_path / "flat"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=3, policy=None, max_steps=6, verbose=False)

    args = argparse.Namespace(algo="ppo", data=str(ds), split=None,
                val_split="validation", no_val=False,
                steps=5, batch_size=8, lr=1e-3, entropy_coef=0.0,
                log_every=5, device="cpu", init=None,
                out=str(tmp_path / "bc_flat.zip"),
                beams=False, frames=1, half_bev=False, quarter_bev=False,
                no_synthetic=True,
                ai_data=False)
    cmd_offline(args)
    out = capsys.readouterr().out
    assert "no validation/ split" in out
    assert "val rmse=" not in out


def test_validation_buffer_skips_the_split_being_trained_on(tiny_env, tmp_path):
    import argparse

    from train.commands.offline import _validation_buffer

    ds, _, _ = _split_dataset(tiny_env, tmp_path)
    args = argparse.Namespace(val_split="validation", no_val=False, split=None,
                              device="cpu")
    buffer = _validation_buffer(args, ds, use_beams=False, frames=1)
    assert buffer is not None
    assert buffer.size() == len(load_dataset(ds, split="validation"))

    # training on the eval split itself would score on the training episodes
    args.split = "validation"
    assert _validation_buffer(args, ds, use_beams=False, frames=1) is None
    args.split = None
    args.no_val = True
    assert _validation_buffer(args, ds, use_beams=False, frames=1) is None


def test_resume_from_cli_values(tmp_path):
    from train.common import ResumeFrom, find_latest_model

    # the CLI passes "last"/"best", which must map onto the enum
    assert ResumeFrom("last") is ResumeFrom.LAST
    assert ResumeFrom("best") is ResumeFrom.BEST

    run = tmp_path / "2026.01.01-00.00"
    run.mkdir()
    (run / "last_model.zip").write_bytes(b"x")
    assert find_latest_model(tmp_path, ResumeFrom("last")) == run / "last_model.zip"

    # missing checkpoint falls back to the other type
    (run / "last_model.zip").unlink()
    (run / "best_model.zip").write_bytes(b"x")
    assert find_latest_model(tmp_path, ResumeFrom("last")) == run / "best_model.zip"

    # no checkpoint in any run -> train from scratch
    (run / "best_model.zip").unlink()
    assert find_latest_model(tmp_path, ResumeFrom("last")) is None


def test_curate_list(tiny_env, tmp_path, capsys):
    from data.curate import main as curate_main

    env = SpawnTinyEnv(tiny_env)
    ds = tmp_path / "ds"
    TrajectoryCollector(env, out_dir=ds).collect_episodes(
        n_episodes=2, policy=None, max_steps=8, verbose=False)

    curate_main(["list", "--data", str(ds)])
    out = capsys.readouterr().out
    assert "episode_000000.npz" in out
    assert "episode_000001.npz" in out
    assert "wp_test" in out
    assert "8 steps (0.4 s)" in out
    assert "0.000" in out  # the tiny env takes no damage
    assert "reward:" in out

    # episodes are listed from highest to lowest reward per step
    from data import curate
    # ep0: 8 steps x 1.5 = 12.0 total (1.5/step)
    # ep1: 4 steps x 2.5 = 10.0 total (2.5/step)
    # the total order (ep0 first) differs from the per-step order (ep1 first)
    p0 = ds / "episode_000000.npz"
    ep = curate._load_episode(p0)
    ep["reward"][:] = 1.5
    curate._save_episode(p0, ep)
    p1 = ds / "episode_000001.npz"
    ep = curate._load_episode(p1)
    ep["reward"] = ep["reward"][:4]
    ep["reward"][:] = 2.5
    curate._save_episode(p1, ep)
    curate_main(["list", "--data", str(ds)])
    out = capsys.readouterr().out
    assert out.index("episode_000001.npz") < out.index("episode_000000.npz")

    # --min-seconds lists only the episodes at least that long; with several
    # values it lists the episodes above each threshold in turn
    curate_main(["list", "--data", str(ds), "--min-seconds", "0.3"])
    out = capsys.readouterr().out
    assert "episode_000000.npz" in out
    assert "episode_000001.npz" not in out

    curate_main(["list", "--data", str(ds), "--min-seconds", "0.3", "0.2"])
    out = capsys.readouterr().out
    assert out.index(">= 0.2s") < out.index(">= 0.3s")
    assert out.count("episode_000000.npz") == 4  # in both sections
    assert out.count("episode_000001.npz") == 2  # only in the >= 0.2s section

    # a single-episode listing prints only that episode
    curate_main(["list", "--data", str(ds), "--episode", "1"])
    out = capsys.readouterr().out
    assert "episode_000001.npz" in out
    assert "episode_000000.npz" not in out

    # episodes without a spawn field (collected before the env had one)
    # list the spawn as "-"
    ds2 = tmp_path / "ds2"
    TrajectoryCollector(tiny_env, out_dir=ds2).collect_episodes(
        n_episodes=1, policy=None, max_steps=8, verbose=False)
    curate_main(["list", "--data", str(ds2)])
    out = capsys.readouterr().out
    assert "spawn:  -" in out

    # a missing episode index is reported
    curate_main(["list", "--data", str(ds), "--episode", "99"])
    out = capsys.readouterr().out
    assert "no such episode" in out


def test_curate_truncate_off_route(tmp_path, capsys):
    """Cut each episode where its recorded poses leave the route: the driving
    after that is not driving the route the episode was generated for."""
    from data import curate
    from data.curate import main as curate_main

    ds = tmp_path / "ds"
    ds.mkdir()
    T = 30
    centerline = np.array([(5.0 * i, 0.0, 0.0) for i in range(21)], np.float32)

    def write(name, poses):
        np.savez(ds / name,
                 obs_rpm=np.zeros((T, 1), np.float32),
                 action=np.zeros((T, 7), np.float32),
                 reward=np.ones(T, np.float32),
                 terminated=np.zeros(T, bool),
                 truncated=np.zeros(T, bool),
                 info=np.array([{} for _ in range(T)], dtype=object),
                 ep_length=np.int32(T),
                 ep_reward=np.float32(T),
                 ep_terminated=np.bool_(False),
                 ep_truncated=np.bool_(False),
                 route_centerline=centerline,
                 bev_pos=np.asarray(poses, np.float32),
                 bev_fwd=np.tile([1.0, 0.0, 0.0], (T, 1)),
                 bev_left=np.tile([0.0, 1.0, 0.0], (T, 1)),
                 route_progress=np.arange(T, dtype=np.float32))

    stays_on = [[2.0 * i, 0.5, 0.0] for i in range(T)]
    leaves_at_24 = [[2.0 * i, 0.5, 0.0] for i in range(T)]
    for i in range(24, T):
        leaves_at_24[i][1] = 40.0
    leaves_at_3 = [[2.0 * i, 0.5, 0.0] for i in range(T)]
    for i in range(3, T):
        leaves_at_3[i][1] = 40.0
    write("episode_000000.npz", stays_on)
    write("episode_000001.npz", leaves_at_24)
    write("episode_000002.npz", leaves_at_3)

    curate_main(["truncate-off-route", "--data", str(ds), "--dry-run"])
    out = capsys.readouterr().out
    assert "would truncate episode_000001.npz: 30 -> 24 steps" in out
    assert "would delete episode_000002.npz" in out
    assert "episode_000000.npz" not in out

    curate_main(["truncate-off-route", "--data", str(ds)])
    out = capsys.readouterr().out
    assert "truncate 1, delete 1, skip 1 episode(s)" in out

    ep = curate._load_episode(ds / "episode_000001.npz")
    assert len(ep["reward"]) == 24
    assert bool(ep["truncated"][-1])
    assert not bool(ep["terminated"][-1])
    assert ep["meta"]["ep_length"] == 24
    assert len(ep["route"]["bev_pos"]) == 24

    untouched = curate._load_episode(ds / "episode_000000.npz")
    assert len(untouched["reward"]) == T
    assert not (ds / "episode_000002.npz").exists()

    # an episode with no recorded route is left alone
    ds2 = tmp_path / "ds2"
    ds2.mkdir()
    np.savez(ds2 / "episode_000000.npz",
             obs_rpm=np.zeros((T, 1), np.float32),
             action=np.zeros((T, 7), np.float32),
             reward=np.ones(T, np.float32),
             terminated=np.zeros(T, bool),
             truncated=np.zeros(T, bool),
             info=np.array([{} for _ in range(T)], dtype=object),
             ep_length=np.int32(T))
    curate_main(["truncate-off-route", "--data", str(ds2)])
    out = capsys.readouterr().out
    assert "truncate 0, delete 0, skip 1 episode(s)" in out


def _inject_damage(path, step, amount=1.0):
    """Mark one step of an episode as taking damage (via info reward_components)."""
    from data import curate

    ep = curate._load_episode(path)
    rc = dict(ep["info"][step].get("reward_components", {}))
    rc["dmg_delta"] = amount
    ep["info"][step]["reward_components"] = rc
    curate._save_episode(path, ep)


def test_curate_truncate_damage(tiny_env, tmp_path, capsys):
    from data import curate
    from data.curate import main as curate_main

    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=3, policy=None, max_steps=8, verbose=False)
    _inject_damage(ds / "episode_000000.npz", step=6)
    _inject_damage(ds / "episode_000001.npz", step=2)

    # dry run: ep0 first damage at 6 -> cut 4 (margin 2), ep1 at 2 -> cut 0
    # which is below min-keep 1, so it would be deleted instead
    curate_main(["truncate-damage", "--data", str(ds),
                 "--margin", "2", "--min-keep", "1", "--dry-run"])
    out = capsys.readouterr().out
    assert "would truncate episode_000000.npz: 8 -> 4 steps" in out
    assert "would delete episode_000001.npz (8 steps)" in out
    assert "would truncate 1, would delete 1 episode(s), losing 12 of 24 steps (50.0%)" in out
    assert len(list(ds.glob("episode_*.npz"))) == 3  # nothing changed

    # for real: ep0 truncated to 4 steps, ep1 deleted, ep2 untouched
    curate_main(["truncate-damage", "--data", str(ds),
                 "--margin", "2", "--min-keep", "1"])
    out = capsys.readouterr().out
    assert "truncated 1, deleted 1 episode(s)" in out
    assert not (ds / "episode_000001.npz").exists()

    ep = curate._load_episode(ds / "episode_000000.npz")
    assert len(ep["reward"]) == 4
    assert len(ep["info"]) == 4
    assert not (curate._damage_series(ep) > 0.1).any()  # damage step removed
    assert not ep["terminated"].any()
    assert ep["truncated"][-1] and not ep["truncated"][:-1].any()
    assert int(ep["meta"]["ep_length"]) == 4
    assert not ep["meta"]["ep_terminated"]
    assert ep["meta"]["ep_truncated"]
    assert float(ep["meta"]["ep_reward"]) == pytest.approx(float(ep["reward"].sum()))

    untouched = curate._load_episode(ds / "episode_000002.npz")
    assert len(untouched["reward"]) == 8


def test_curate_truncate_short(tiny_env, tmp_path, capsys):
    from data import curate
    from data.curate import main as curate_main

    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=2, policy=None, max_steps=8, verbose=False)
    # one longer episode into the same dir (the numbering continues)
    tiny_env.horizon = 16
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=1, policy=None, max_steps=16, verbose=False)
    # damage is irrelevant: the cut is at the end, not at the damage step
    _inject_damage(ds / "episode_000001.npz", step=3)

    # --margin is required
    with pytest.raises(SystemExit):
        curate_main(["truncate-short", "--data", str(ds)])

    # dry run: only the two short episodes are considered, cut at end - margin
    curate_main(["truncate-short", "--data", str(ds),
                 "--max-steps", "10", "--margin", "2", "--min-keep", "1",
                 "--dry-run"])
    out = capsys.readouterr().out
    assert "would truncate episode_000000.npz: 8 -> 6 steps (margin 2)" in out
    assert "would truncate episode_000001.npz: 8 -> 6 steps (margin 2)" in out
    assert "would truncate 2, would delete 0 episode(s), losing 4 of 32 steps (12.5%)" in out
    assert len(list(ds.glob("episode_*.npz"))) == 3  # nothing changed

    curate_main(["truncate-short", "--data", str(ds),
                 "--max-steps", "10", "--margin", "2", "--min-keep", "1"])
    out = capsys.readouterr().out
    assert "truncated 2, deleted 0 episode(s)" in out

    ep0 = curate._load_episode(ds / "episode_000000.npz")
    assert len(ep0["reward"]) == 6
    ep1 = curate._load_episode(ds / "episode_000001.npz")
    assert len(ep1["reward"]) == 6  # cut at the end, not at the damage step
    long_ep = curate._load_episode(ds / "episode_000002.npz")
    assert len(long_ep["reward"]) == 16  # untouched


def test_curate_truncate_start(tiny_env, tmp_path, capsys):
    from data import curate
    from data.curate import main as curate_main

    ds = tmp_path / "ds"
    # tiny_env shifts neutral -> 1st on step 3, so the leading idle is steps 0-1
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=1, policy=None, max_steps=8, verbose=False)

    # dry run: --lead 1 starts the episode 1 step before the shift (step 2),
    # dropping the first 2 steps; nothing is written
    curate_main(["truncate-start", "--data", str(ds), "--lead", "1", "--dry-run"])
    out = capsys.readouterr().out
    assert "would truncate episode_000000.npz: drop first 2 steps" in out
    assert "first gear change at 3" in out
    assert "would truncate 1, skip 0 episode(s)" in out
    assert len(list(ds.glob("episode_*.npz"))) == 1  # nothing changed

    curate_main(["truncate-start", "--data", str(ds), "--lead", "1"])
    out = capsys.readouterr().out
    assert "truncated 1, skipped 0 episode(s)" in out

    ep = curate._load_episode(ds / "episode_000000.npz")
    assert len(ep["reward"]) == 6  # 8 - 2
    gear = curate._gear_series(ep)
    assert gear[0] == 0            # first step is the last neutral step
    assert (gear[1:] == 1).all()    # the rest is 1st; the shift is step 1 now

    # idempotent: a second run finds no leading idle to drop (shift at step 1,
    # --lead 1 -> start 0) and skips the episode
    curate_main(["truncate-start", "--data", str(ds), "--lead", "1", "--dry-run"])
    out = capsys.readouterr().out
    assert "would truncate 0, skip 1 episode(s)" in out


def test_curate_keeps_the_route(tiny_env, tmp_path, capsys):
    """The route an episode recorded survives curating: the geometry is written
    back and the per-step route arrays are cut along with the episode, so the
    route the offline video renders matches the steps that remain."""
    from data import curate
    from data.curate import main as curate_main

    ds = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=1, policy=None, max_steps=8, verbose=False)
    T = 8
    ep = curate._load_episode(ds / "episode_000000.npz")
    # the stand-in env has no rig, so there is no route to record
    assert ep["route"]["centerline"] is None
    ep["route"] = {
        "centerline": np.array([[x, 0.0, 0.0] for x in range(0, 101, 10)],
                               np.float32),
        "waypoints": np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0],
                               [100.0, 0.0, 0.0]], np.float32),
        "gate_s": np.array([0.0, 50.0, 100.0], np.float32),
        "bev_pos": np.tile([1.0, 2.0, 3.0], (T, 1)).astype(np.float32),
        "bev_fwd": np.tile([1.0, 0.0, 0.0], (T, 1)).astype(np.float32),
        "bev_left": np.tile([0.0, 1.0, 0.0], (T, 1)).astype(np.float32),
        "progress": np.arange(T, dtype=np.float32),
    }
    curate._save_episode(ds / "episode_000000.npz", ep)
    with np.load(ds / "episode_000000.npz", allow_pickle=True) as d:
        for key in ("route_centerline", "route_waypoints", "route_gate_s",
                    "bev_pos", "bev_fwd", "bev_left", "route_progress"):
            assert key in d.files
        np.testing.assert_array_equal(d["route_progress"],
                                      ep["route"]["progress"])

    # cutting the episode cuts the per-step route arrays with it, while the
    # world-coordinate geometry stays whole
    curate_main(["truncate-start", "--data", str(ds), "--lead", "1"])
    out = capsys.readouterr().out
    assert "truncated 1, skipped 0 episode(s)" in out
    cut = curate._load_episode(ds / "episode_000000.npz")
    assert len(cut["reward"]) == 6
    assert cut["route"]["progress"].tolist() == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert cut["route"]["bev_pos"].shape == (6, 3)
    assert np.allclose(cut["route"]["centerline"], ep["route"]["centerline"])

def test_find_pairs_from_dataset(tmp_path, monkeypatch, capsys):
    """A dataset directory yields the replays its episodes reference, in
    episode order (not the loose .rpl files it may contain)."""
    from data.regenerate import _find_pairs

    data = tmp_path / "human"
    (data / "replays").mkdir(parents=True)
    game = tmp_path / "game"
    (game / "replays").mkdir(parents=True)
    monkeypatch.setenv("BNG_SAVE_DIR", str(game))

    # episode 0's replay lives in the dataset's replays/ subfolder
    r0 = data / "replays" / "a.rpl"
    r0.write_bytes(b"rpl")
    # episode 1's replay lives in the game's replays folder
    r1 = game / "replays" / "b.rpl"
    r1.write_bytes(b"rpl")
    for i, rep in enumerate(["replays/a.rpl", "replays/b.rpl"]):
        np.savez_compressed(data / f"episode_{i:06d}.npz",
                            replay=np.array(rep))
    # episode 2 has no replay recorded: it is skipped with a note
    np.savez_compressed(data / "episode_000002.npz", replay=np.array(""))
    # a stale .rpl loose in the dataset dir is not picked up
    (data / "stale.rpl").write_bytes(b"rpl")

    assert _find_pairs(data) == [(data / "episode_000000.npz", r0),
                                   (data / "episode_000001.npz", r1)]
    out = capsys.readouterr().out
    assert "episode_000002.npz" in out
    assert "no replay recorded" in out

    # the old modes still work: a single .rpl, and a bare folder of .rpl
    assert _find_pairs(r1) == [(None, r1)]
    folder = tmp_path / "folder"
    folder.mkdir()
    f0 = folder / "x.rpl"
    f0.write_bytes(b"rpl")
    assert _find_pairs(folder) == [(None, f0)]


def test_find_replay_prefers_the_dataset_then_the_shared_folder(tmp_path, monkeypatch):
    """An episode's replay is looked for in its dataset's own replays/ folder,
    then in the replays/ folder beside the datasets, then in the game's."""
    from data.curate import _find_replay

    game = tmp_path / "game"
    (game / "replays").mkdir(parents=True)
    monkeypatch.setenv("BNG_SAVE_DIR", str(game))
    data = tmp_path / "human"
    data.mkdir()
    shared = tmp_path / "replays"
    shared.mkdir()
    (game / "replays" / "a.rpl").write_bytes(b"game")

    # nothing local: the game's copy is found
    assert _find_replay(data, "replays/a.rpl") == game / "replays" / "a.rpl"
    # the shared store beside the datasets is the next place tried
    (shared / "a.rpl").write_bytes(b"shared")
    assert _find_replay(data, "replays/a.rpl") == shared / "a.rpl"
    # ...and a copy inside the dataset itself wins over it
    (data / "replays").mkdir()
    (data / "replays" / "a.rpl").write_bytes(b"own")
    assert _find_replay(data, "replays/a.rpl") == data / "replays" / "a.rpl"
    assert _find_replay(data, "") is None


def test_collect_replays_writes_to_a_shared_folder(tmp_path, monkeypatch, capsys):
    """collect-replays copies each episode's .rpl out of the game folder, into
    --dest when given, and says which ones it could not find."""
    import argparse

    from data.curate import cmd_collect_replays

    game = tmp_path / "game"
    (game / "replays").mkdir(parents=True)
    monkeypatch.setenv("BNG_SAVE_DIR", str(game))
    data = tmp_path / "human"
    data.mkdir()
    (game / "replays" / "a.rpl").write_bytes(b"game-a")
    (game / "replays" / "b.rpl").write_bytes(b"game-b")
    for i, rep in enumerate(["replays/a.rpl", "replays/b.rpl", "replays/gone.rpl"]):
        np.savez_compressed(data / f"episode_{i:06d}.npz", replay=np.array(rep))

    shared = tmp_path / "replays"
    cmd_collect_replays(argparse.Namespace(data=str(data),
                                          game_folder=str(game),
                                          dest=str(shared)))
    assert (shared / "a.rpl").read_bytes() == b"game-a"
    assert (shared / "b.rpl").read_bytes() == b"game-b"
    assert not (data / "replays").exists()
    out = capsys.readouterr().out
    assert "copied 2 replay(s)" in out and "gone.rpl not in" in out

    # running it again is a no-op: the already-collected replays are counted
    capsys.readouterr()
    cmd_collect_replays(argparse.Namespace(data=str(data),
                                          game_folder=str(game),
                                          dest=str(shared)))
    again = capsys.readouterr().out
    assert "copied 0 replay(s)" in again and "2 already there" in again


def test_compute_reward():
    from beamng_tech_env.core.constants import (
        DRIFT_REWARD_MAX,
        DRIFT_REWARD_PCT,
        WAYPOINT_RATE,
    )
    from beamng_tech_env.core.reward import compute_reward

    # stationary, undamaged: nothing to reward, the reward is 0
    total, comps = compute_reward(0.0, 0.0, 0.0)
    assert total == 0.0
    assert comps["distance_reward"] == 0.0
    assert comps["drift_reward"] == 0.0

    # closing in on the next waypoint: positive distance reward
    total, comps = compute_reward(0.5, 0.0, 0.0, 0.5)
    assert comps["distance_reward"] == WAYPOINT_RATE * 0.5
    assert total == WAYPOINT_RATE * 0.5

    # moving away from the next waypoint: negative distance reward
    total, comps = compute_reward(0.5, 0.0, 0.0, -0.5)
    assert comps["distance_reward"] == -WAYPOINT_RATE * 0.5
    assert total == -WAYPOINT_RATE * 0.5

    # the delta is clamped to the distance travelled in the step (passing a
    # gate: the nearest waypoint jumps to the next one)
    total, comps = compute_reward(0.5, 0.0, 0.0, -10.0)
    assert comps["wp_delta"] == -0.5
    assert total == -WAYPOINT_RATE * 0.5

    # moving, drifting: distance + drift, no other components
    total, comps = compute_reward(0.5, 50.0, 0.0, 0.5)
    assert comps["distance_reward"] == WAYPOINT_RATE * 0.5
    assert comps["drift_reward"] == min(DRIFT_REWARD_MAX, 50.0 * DRIFT_REWARD_PCT)
    assert total == comps["distance_reward"] + comps["drift_reward"]

    # any damage suppresses the rest of the step: the hit is the whole reward
    total, comps = compute_reward(0.5, 50.0, 200.0, 0.5)
    assert comps["dmg_delta"] == 200.0
    assert comps["dmg_reward"] == -1.0
    assert comps["damage_suppressed"] is True
    assert comps["drift_reward"] == 0.0
    assert comps["distance_reward"] == 0.0
    assert total == -1.0

    # damage is never a bonus: the game repairs damage (or the sensor resets),
    # and that drop pays nothing
    total, comps = compute_reward(0.5, 50.0, -2000.0, 0.5)
    assert comps["dmg_delta"] == 0.0
    assert comps["dmg_reward"] == 0.0
    assert total == min(DRIFT_REWARD_MAX, 50.0 * DRIFT_REWARD_PCT) + WAYPOINT_RATE * 0.5

    # a drift score below the ceiling scales linearly
    total, comps = compute_reward(0.5, 2.0, 0.0, 0.5)
    assert comps["drift_reward"] == pytest.approx(2.0 * DRIFT_REWARD_PCT)

    # a big drift score is capped at the drift reward ceiling
    total, comps = compute_reward(0.0, 200.0, 0.0)
    assert comps["drift_reward"] == DRIFT_REWARD_MAX

    # a negative drift score never counts
    total, comps = compute_reward(0.5, -50.0, 0.0, 0.5)
    assert comps["drift_reward"] == 0.0
    assert total == WAYPOINT_RATE * 0.5


def test_compute_reward_distance_cap():
    from beamng_tech_env.core.constants import (
        DISTANCE_REWARD_MAX_DELTA,
        DISTANCE_REWARD_MAX_KMH,
        TICK_DT,
        WAYPOINT_RATE,
    )
    from beamng_tech_env.core.reward import compute_reward

    # the ceiling is the metres one physics tick covers at the capped speed
    # (50 kph over a 50 ms tick)
    assert DISTANCE_REWARD_MAX_DELTA == pytest.approx(
        DISTANCE_REWARD_MAX_KMH / 3.6 * TICK_DT)

    # under the ceiling, route progress pays in full
    total, comps = compute_reward(0.5, 0.0, 0.0, 0.5)
    assert comps["wp_delta"] == pytest.approx(0.5)
    assert total == WAYPOINT_RATE * 0.5

    # a step faster than the ceiling earns no more than the capped distance:
    # speeding past 50 kph stops increasing the distance reward
    total, comps = compute_reward(2.0, 0.0, 0.0, 2.0)
    assert comps["wp_delta"] == pytest.approx(DISTANCE_REWARD_MAX_DELTA)
    assert total == WAYPOINT_RATE * DISTANCE_REWARD_MAX_DELTA

    # the ceiling limits forward progress only: backing up is charged in full
    total, comps = compute_reward(2.0, 0.0, 0.0, -2.0)
    assert comps["wp_delta"] == pytest.approx(-2.0)
    assert total == -WAYPOINT_RATE * 2.0

    # no ceiling when the cap is turned off
    total, comps = compute_reward(2.0, 0.0, 0.0, 2.0, distance_cap=None)
    assert comps["wp_delta"] == pytest.approx(2.0)


def test_compute_reward_speed_term():
    from beamng_tech_env.core.constants import (
        ALIGN_REWARD_RATE,
        CENTERLINE_CORRIDOR,
        SPEED_REWARD_MAX,
        SPEED_TOLERANCE,
        WAYPOINT_RATE,
    )
    from beamng_tech_env.core.reward import compute_reward, speed_factor

    # holding the speed the route asks for pays the whole speed term
    total, comps = compute_reward(0.5, 0.0, 0.0, 0.5,
                                  airspeed=60.0, ideal_speed=60.0)
    assert comps["speed_factor"] == 1.0
    assert comps["speed_reward"] == SPEED_REWARD_MAX
    assert total == pytest.approx(WAYPOINT_RATE * 0.5 + SPEED_REWARD_MAX)

    # over and under the ideal speed cost the same, and proportionally
    over = compute_reward(0.5, 0.0, 0.0, 0.5, airspeed=70.0, ideal_speed=60.0)
    under = compute_reward(0.2, 0.0, 0.0, 0.2, airspeed=50.0, ideal_speed=60.0)
    edge = pytest.approx(1.0 - 10.0 / (60.0 * SPEED_TOLERANCE))
    assert over[1]["speed_factor"] == under[1]["speed_factor"] == edge
    assert over[0] - under[0] == pytest.approx(
        WAYPOINT_RATE * (0.5 - 0.2))

    # at the tolerance edge and beyond there is nothing to earn, and a parked
    # car in front of an empty straight earns no speed reward
    assert speed_factor(120.0, 60.0) == 0.0
    assert speed_factor(30.0, 60.0) == 0.0
    assert speed_factor(0.0, 90.0) == 0.0

    # no route means no ideal speed, so the term is 0 rather than a free 1.0
    assert speed_factor(50.0, None) == 0.0
    assert speed_factor(50.0, float("nan")) == 0.0
    total, comps = compute_reward(0.5, 0.0, 0.0, 0.5)
    assert comps["speed_reward"] == 0.0
    assert comps["ideal_speed_kph"] == 0.0

    # off the route, the speed term goes with the rest of the route terms
    total, comps = compute_reward(0.5, 0.0, 0.0, 0.5, off_route=True,
                                  airspeed=60.0, ideal_speed=60.0)
    assert comps["speed_reward"] == 0.0
    assert total == 0.0

    # out of the centerline corridor it fades with them too
    total, comps = compute_reward(0.5, 0.0, 0.0, 0.5,
                                  centerline_dist=CENTERLINE_CORRIDOR,
                                  airspeed=60.0, ideal_speed=60.0)
    assert comps["corridor_factor"] == 0.0
    assert comps["speed_reward"] == 0.0
    assert total == 0.0

    # a reversing car is not driving the route, so only the alignment gain pays
    total, comps = compute_reward(0.5, 0.0, 0.0, 0.0, reversing=True,
                                  attack_delta=10.0,
                                  airspeed=60.0, ideal_speed=60.0)
    assert comps["speed_reward"] == 0.0
    assert total == pytest.approx(ALIGN_REWARD_RATE * 10.0)


def test_compute_reward_multipliers():
    from beamng_tech_env.core.constants import (
        DRIFT_REWARD_MAX,
        DRIFT_REWARD_PCT,
        OFFROAD_REWARD_MULT,
        REWARD_DEADBAND,
        WAYPOINT_RATE,
    )
    from beamng_tech_env.core.reward import compute_reward

    base = min(DRIFT_REWARD_MAX, 50.0 * DRIFT_REWARD_PCT) + WAYPOINT_RATE * 0.5

    # on-road, moving forward: the full reward, no multiplier
    total, comps = compute_reward(0.5, 50.0, 0.0, 0.5)
    assert comps["reward_mult"] == 1.0
    assert total == base

    # off-road: the step pays nothing at all, every term multiplied by 0
    total, comps = compute_reward(0.5, 50.0, 0.0, 0.5, offroad=True)
    assert comps["offroad"] is True
    assert comps["reward_mult"] == OFFROAD_REWARD_MULT == 0.0
    assert comps["drift_reward"] == pytest.approx(DRIFT_REWARD_MAX)
    assert total == 0.0

    # a damaged off-road step pays the crash: the driving is worth nothing, but
    # the off-road multiplier never scales the damage penalty
    total, comps = compute_reward(0.5, 50.0, 100.0, 0.5, offroad=True)
    assert comps["damage_suppressed"] is True
    assert comps["dmg_reward"] == pytest.approx(-0.5)
    assert total == pytest.approx(-0.5)

    # on the road, a total below REWARD_DEADBAND is noise and reads 0
    total, comps = compute_reward(0.5, 0.016, 0.0, 0.0)
    assert comps["drift_reward"] == pytest.approx(0.004)
    assert total == 0.0
    # and one above it is paid
    total, _ = compute_reward(0.5, 0.12, 0.0, 0.0)
    assert total > REWARD_DEADBAND


def test_compute_reward_reversing():
    from beamng_tech_env.core.constants import (
        ALIGN_REWARD_MAX_DELTA,
        ALIGN_REWARD_RATE,
        DRIFT_REWARD_MAX,
        OFFROAD_REWARD_MULT,
        REVERSE_PROGRESS_MULT,
        WAYPOINT_RATE,
    )
    from beamng_tech_env.core.reward import compute_reward

    # reversing: the drift and speed terms are dropped, forward progress earns
    # nothing, and the reward is the attack angle closing on the centerline
    total, comps = compute_reward(5.0, 80.0, 0.0, 5.0, reversing=True,
                                  attack_delta=30.0)
    assert comps["reversing"] is True
    assert comps["reward_mult"] == 1.0
    assert comps["align_reward"] == pytest.approx(ALIGN_REWARD_RATE * 30.0)
    assert total == pytest.approx(ALIGN_REWARD_RATE * 30.0)
    assert comps["drift_reward"] == 0.0
    # a reversing car is not driving the route, so progress it makes earns nothing
    assert comps["distance_reward"] == 0.0

    # swinging further away from the centerline is punished
    total, _ = compute_reward(1.0, 0.0, 0.0, 1.0, reversing=True, attack_delta=-10.0)
    assert total == pytest.approx(-ALIGN_REWARD_RATE * 10.0)

    # backing up along the route is charged, at REVERSE_PROGRESS_MULT of the rate a
    # forward step is paid for progress, on top of whatever the realign earned
    total, comps = compute_reward(1.0, 0.0, 0.0, -1.0, reversing=True,
                                  attack_delta=10.0)
    assert comps["wp_delta"] == pytest.approx(-1.0)
    assert comps["distance_reward"] == pytest.approx(-WAYPOINT_RATE * REVERSE_PROGRESS_MULT)
    assert total == pytest.approx(ALIGN_REWARD_RATE * 10.0
                                  - WAYPOINT_RATE * REVERSE_PROGRESS_MULT)
    # the same lost progress while driving forward is charged in full
    total, _ = compute_reward(1.0, 0.0, 0.0, -1.0, attack_delta=10.0)
    assert total == pytest.approx(-WAYPOINT_RATE)

    # no route (NaN attack delta): nothing to reward
    total, comps = compute_reward(1.0, 0.0, 0.0, 1.0, reversing=True,
                                  attack_delta=float("nan"))
    assert comps["attack_delta"] == 0.0
    assert total == 0.0

    # a route-tangent flip at a junction can swing the attack angle by close to
    # 180 deg in a single step; only ALIGN_REWARD_MAX_DELTA of it counts
    total, comps = compute_reward(1.0, 0.0, 0.0, 1.0, reversing=True,
                                  attack_delta=174.0)
    assert comps["attack_delta"] == ALIGN_REWARD_MAX_DELTA
    assert total == pytest.approx(ALIGN_REWARD_RATE * ALIGN_REWARD_MAX_DELTA)
    total, comps = compute_reward(1.0, 0.0, 0.0, 1.0, reversing=True,
                                  attack_delta=-174.0)
    assert comps["attack_delta"] == -ALIGN_REWARD_MAX_DELTA
    assert total == pytest.approx(-ALIGN_REWARD_RATE * ALIGN_REWARD_MAX_DELTA)

    # damage suppresses the alignment gain as well, reversing or not
    total, _ = compute_reward(1.0, 0.0, 200.0, 1.0, reversing=True, attack_delta=20.0)
    assert total == pytest.approx(-1.0)

    # off-road: nothing is paid, reversing included
    total, comps = compute_reward(1.0, 0.0, 0.0, 1.0, offroad=True, reversing=True,
                                  attack_delta=30.0)
    assert comps["reward_mult"] == OFFROAD_REWARD_MULT
    assert comps["align_reward"] == pytest.approx(ALIGN_REWARD_RATE * 30.0)
    assert total == 0.0


def test_compute_reward_deadband():
    from beamng_tech_env.core.constants import REWARD_DEADBAND, WAYPOINT_RATE
    from beamng_tech_env.core.reward import compute_reward

    below = REWARD_DEADBAND * 0.75 / WAYPOINT_RATE
    # a total below the deadband in absolute value is rounded to 0, both ways,
    # while the components keep their unrounded values
    total, comps = compute_reward(0.5, 0.0, 0.0, below)
    assert total == 0.0
    assert comps["distance_reward"] == pytest.approx(REWARD_DEADBAND * 0.75)
    total, comps = compute_reward(0.5, 0.0, 0.0, -below)
    assert total == 0.0
    assert comps["distance_reward"] == pytest.approx(-REWARD_DEADBAND * 0.75)

    # at or above the deadband the total is kept
    total, _ = compute_reward(0.5, 0.0, 0.0, REWARD_DEADBAND / WAYPOINT_RATE)
    assert total == pytest.approx(REWARD_DEADBAND)
    total, _ = compute_reward(0.5, 0.0, 0.0, -REWARD_DEADBAND / WAYPOINT_RATE)
    assert total == pytest.approx(-REWARD_DEADBAND)

    # the deadband is a noise floor, not a floor on slow driving: creeping a
    # centimetre along the route is a real (small) reward, not noise
    total, _ = compute_reward(0.01, 0.0, 0.0, 0.01)
    assert total == pytest.approx(WAYPOINT_RATE * 0.01)

    # components that nearly cancel leave a deadband total
    total, comps = compute_reward(1.0, 0.1604, 0.0, -0.0535)
    assert total == 0.0
    assert comps["drift_reward"] == pytest.approx(0.0401)
    assert comps["distance_reward"] == pytest.approx(-0.040125)
    # a damaged step is not a near-cancellation: the other terms are gone, so
    # the penalty stands on its own
    total, comps = compute_reward(1.0, 0.1604, 8.0, 0.0)
    assert comps["damage_suppressed"] is True
    assert comps["drift_reward"] == 0.0
    assert comps["dmg_reward"] == pytest.approx(-0.04)
    assert total == pytest.approx(-0.04)


def test_compute_reward_no_route():
    from beamng_tech_env.core.constants import DRIFT_REWARD_MAX, DRIFT_REWARD_PCT
    from beamng_tech_env.core.reward import compute_reward

    # no route (NaN delta): the distance reward is 0.0, the other components
    # are unaffected
    total, comps = compute_reward(0.5, 50.0, 0.0, float("nan"))
    assert comps["wp_delta"] == 0.0
    assert comps["distance_reward"] == 0.0
    assert comps["drift_reward"] == min(DRIFT_REWARD_MAX, 50.0 * DRIFT_REWARD_PCT)
    assert total == comps["drift_reward"]


def test_compute_reward_off_route():
    from beamng_tech_env.core.constants import OFFROAD_REWARD_MULT
    from beamng_tech_env.core.reward import compute_reward

    # the car has left the route: no drift, distance or alignment credit, only
    # the damage penalty survives
    total, comps = compute_reward(5.0, 200.0, 100.0, 5.0, attack_delta=30.0,
                                  off_route=True)
    assert comps["off_route"] is True
    assert comps["drift_reward"] == 0.0
    assert comps["distance_reward"] == 0.0
    assert comps["wp_delta"] == 0.0
    assert comps["align_reward"] == 0.0
    assert total == pytest.approx(-0.5)

    # reversing off the route earns nothing either
    total, _ = compute_reward(1.0, 0.0, 0.0, 1.0, reversing=True,
                              attack_delta=30.0, off_route=True)
    assert total == 0.0

    # off-road and off the route: the driving pays nothing, the hit still does
    total, comps = compute_reward(1.0, 0.0, 100.0, 0.0, offroad=True,
                                  off_route=True)
    assert comps["reward_mult"] == OFFROAD_REWARD_MULT
    assert comps["dmg_reward"] == pytest.approx(-0.5)
    assert total == pytest.approx(-0.5)

    # on the route (the default) nothing changes
    total, comps = compute_reward(1.0, 0.0, 0.0, 1.0)
    assert comps["off_route"] is False
    assert total == pytest.approx(comps["distance_reward"])


def test_align_episode():
    from data.regenerate import _align_episode

    # the episode's airspeed is the .rpl's, shifted by 9 s (a curated
    # episode starts part-way into its .rpl); the speed ramps and wobbles,
    # so the offset is distinctive (a pure ramp would match every window)
    t_rpl = np.arange(0.0, 25.0, 0.05)
    air_rpl = _synthetic_speed(t_rpl) * 3.6   # kph
    T = 100
    air_ep = air_rpl[180:180 + T]             # 9 s in
    offset, corr = _align_episode(air_ep, air_rpl)
    assert offset == 9.0
    assert corr > 0.999

    # a (nearly) stationary episode has no signal: offset 0 is assumed
    offset, corr = _align_episode(np.zeros(50), air_rpl)
    assert offset == 0.0
    assert corr == 1.0

    # a .rpl shorter than the episode can't hold it
    offset, corr = _align_episode(air_ep, air_rpl[:50])
    assert offset is None


def _synthetic_speed(t):
    """The synthetic .rpl's speed (m/s): a ramp with a chirp wobble, so the
    alignment has a distinctive signal (a pure ramp matches every window, and
    a fixed-period wobble aliases with the 5 s window)."""
    return 5.0 + 2.0 * t + 8.0 * np.sin(2.0 * np.pi * t * t / 40.0)


def _synthetic_rpl():
    """A 25 s 40 Hz .rpl: the car drives -Y (its forward) at
    _synthetic_speed, in 2nd gear. Built the same way RplTrajectory builds
    itself."""
    from beamng_tech_env.core.rpl import RplTrajectory

    t = np.arange(0.0, 25.0, 0.025)
    v = _synthetic_speed(t)
    y = -np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1])
                                         * (t[1] - t[0]))])
    pos = np.column_stack([np.zeros_like(t), y, np.zeros_like(t)])
    quat = np.zeros((len(t), 4))
    quat[:, 3] = 1.0   # identity: forward = (0, -1, 0)
    rpl = RplTrajectory.__new__(RplTrajectory)
    rpl.t = t
    rpl.pos = pos
    rpl.quat = quat
    rpl.vel = np.empty_like(pos)
    rpl.vel[1:-1] = (pos[2:] - pos[:-2]) / (t[2:] - t[:-2])[:, None]
    rpl.vel[0] = (pos[1] - pos[0]) / (t[1] - t[0])
    rpl.vel[-1] = (pos[-1] - pos[-2]) / (t[-1] - t[-2])
    e = {"gear": 2.0, "rpm": 3000.0, "maxrpm": 6250.0, "isShifting": 0.0,
         "throttle_input": 0.5, "brake_input": 0.0, "parkingbrake_input": 0.0,
         "steering": 0.0}
    rpl.electrics = [dict(e) for _ in t]
    return rpl


def _synthetic_navigraph():
    """A straight road along the synthetic .rpl's path, 3.5 m half-width.
    Short segments (like the real navigraph's edges): Navigraph.nearby only
    checks a segment's endpoints/midpoint, so a single long segment would
    drop the road mid-way."""
    from beamng_tech_env.core.roads import Navigraph

    ys = np.arange(0.0, -300.0, -10.0)
    pts = np.column_stack([np.zeros_like(ys), ys, np.zeros_like(ys)])
    nav = Navigraph.__new__(Navigraph)
    nav.a = pts[:-1]
    nav.b = pts[1:]
    nav.hw_a = np.full(len(nav.a), 3.5)
    nav.hw_b = np.full(len(nav.b), 3.5)
    nav.mid = 0.5 * (nav.a + nav.b)
    nav.max_hw = 3.5
    return nav


def test_regen_offline_roundtrip():
    """Offline regeneration: the .rpl drives the rebuild (airspeed/gear/
    action/road BEV/reward recomputed), the FFB + damage are reused from the
    original episode, the LiDAR BEV is corrected in place (the "bev" channel
    is the original LiDAR corrected against the road network), and the
    curated episode's offset into the .rpl is found."""
    from beamng_tech_env.core.constants import (
        AIRSPEED_MAX_KPH,
        BEV_CURB_LEVEL,
        BEV_N,
        BEV_ROAD_LEVEL,
        DRIVING_REWARD,
        TICK_DT,
        gear_to_action,
    )
    from beamng_tech_env.core.roads import car_grid_axes

    from data.regenerate import _regenerate_offline, _resample_rpl

    rpl = _synthetic_rpl()
    navigraph = _synthetic_navigraph()
    T = 100
    offset = 9.0
    t20 = offset + np.arange(T) * 0.05
    v = _synthetic_speed(t20)                 # m/s at each step
    # the original LiDAR: street-level returns everywhere, just under the curb
    # height so the correction has something to flatten (the correction must
    # flatten the road surface to the street level and leave the off-road
    # returns untouched - not replace them with the road network)
    street = BEV_ROAD_LEVEL + BEV_CURB_LEVEL - 1
    bev = np.full((T, 1, BEV_N, BEV_N), street, np.uint8)
    ffb = np.zeros((T, 1), np.float32)
    ep = {
        "obs": {
            "airspeed": (v * 3.6 / AIRSPEED_MAX_KPH).astype(np.float32)
                        .reshape(T, 1),
            "bev": bev,
            "ffb": ffb,
        },
        "action": np.zeros((T, 4), np.float32),
        "reward": np.zeros(T, np.float32),
        "terminated": np.zeros(T, bool),
        "truncated": np.ones(T, bool),
        "info": [{"reward_components": {"dmg_delta": 0.0}} for _ in range(T)],
        "meta": {"replay": np.array("replays/x.rpl"),
                 "ep_reward": np.float32(0.0)},
    }
    out = _regenerate_offline(ep, rpl, navigraph)
    assert out is not None

    # the road reference is recomputed the way the regeneration does (the
    # road_bev channel is no longer saved): the per-step pose from the
    # resampled .rpl, rasterized from the same navigraph
    times = np.minimum(offset + np.arange(T) * TICK_DT, rpl.t[-1])
    states, _ = _resample_rpl(rpl, times)
    roads = []
    for state in states:
        fwd, left = car_grid_axes(state, 2.0)
        roads.append(navigraph.to_bev(state["pos"], fwd=fwd, left=left))
    road = np.stack(roads).reshape(T, BEV_N, BEV_N)

    # the FFB is reused from the original, untouched; the LiDAR BEV is the
    # original, corrected against the road network (road surface = street
    # level, the off-road returns as the LiDAR saw them)
    assert np.array_equal(out["obs"]["ffb"], ffb)
    bev = out["obs"]["bev"]
    assert bev.dtype == np.uint8
    np.testing.assert_array_equal(
        bev.reshape(T, BEV_N, BEV_N),
        np.where(road > 0.5, BEV_ROAD_LEVEL, street).astype(np.uint8))
    # the road_bev channel is no longer saved
    assert "road_bev" not in out["obs"]
    # the route channels are neutral: this episode carries no recorded route
    # (routes are planned by the live pass, see _run_live)
    assert out["obs"]["attack"].shape == (T, 1)
    assert out["obs"]["turn"].shape == (T, 1)
    assert out["obs"]["speed"].shape == (T, 1)
    assert out["obs"]["target_speed"].shape == (T, 1)
    assert out["obs"]["centerline_dist"].shape == (T, 1)
    assert out["obs"]["on_road"].shape == (T, 1)
    np.testing.assert_allclose(out["obs"]["attack"], 0.0)
    np.testing.assert_allclose(out["obs"]["turn"], 0.0)
    np.testing.assert_allclose(out["obs"]["speed"], 0.0)
    np.testing.assert_allclose(out["obs"]["target_speed"], 0.0)
    np.testing.assert_allclose(out["obs"]["centerline_dist"], 0.0)
    np.testing.assert_allclose(out["obs"]["on_road"], 0.0)
    # the .rpl-derived channels are recomputed at the aligned time
    np.testing.assert_allclose(out["obs"]["airspeed"].reshape(-1),
                               v * 3.6 / AIRSPEED_MAX_KPH, atol=1e-2)
    assert (out["obs"]["gear"] == 3.0 / 7.0).all()
    assert (out["obs"]["rpm"] == 3000.0 / 6250.0).all()
    # the recorded action: half throttle carried by 2nd gear, no brake pedal
    np.testing.assert_allclose(out["action"][:, STEERING_AXES], 0.0, atol=1e-6)
    np.testing.assert_allclose(
        out["action"][:, STEERING_AXES + 2:],
        np.tile(gear_to_action(2, 0.5), (out["action"].shape[0], 1)), atol=1e-6)
    # the wheel position is observed directly (the .rpl's steering is 0 deg)
    np.testing.assert_allclose(out["obs"]["steering"], 0.0, atol=1e-6)
    # neither steering axis is raised when the wheel is centred
    np.testing.assert_allclose(out["action"][:, :STEERING_AXES], 0.0, atol=1e-6)
    # the road covers the road the car is on
    assert (road > 0.5).any(axis=(1, 2)).all()
    # the reward: the driving bonus and nothing else - the offline regeneration has
    # no route (the signed distance reward is 0.0), the car drives straight (no
    # drift), the damage is 0, and the recorded pedals pay the fixed bonus
    np.testing.assert_allclose(out["reward"], DRIVING_REWARD, atol=0.02)
    assert out["info"][0]["reward_components"]["dmg_delta"] == 0.0
    # the episode's flags/replay are carried over
    assert np.array_equal(out["truncated"], ep["truncated"])
    assert str(out["meta"]["replay"]) == "replays/x.rpl"
    np.testing.assert_allclose(float(out["meta"]["ep_reward"]), T * DRIVING_REWARD,
                               atol=1e-3)

    # an episode the .rpl can't match is skipped (None): a profile with no
    # correlation to the .rpl's (an alternating one, not a ramp - two ramps
    # would correlate perfectly)
    ep2 = dict(ep)
    ep2["obs"] = dict(ep["obs"])
    ep2["obs"]["airspeed"] = np.where(np.arange(T) % 2 == 0,
                                      0.1, 0.9).astype(np.float32).reshape(T, 1)
    assert _regenerate_offline(ep2, rpl, navigraph) is None


def test_regen_offline_aligns_the_grid_axes_with_the_travel():
    """The BEV grid axes saved with a rebuilt episode follow the travel
    direction, not the heading: a recording whose velocity is 30 deg off the
    recorded orientation comes back with the grid axes rotated by that drift, so
    the road the car is on runs straight up the regenerated BEV instead of
    tilting with the slide."""
    from beamng_tech_env.core.rpl import RplTrajectory

    from data.regenerate import _regenerate_offline

    t = np.arange(0.0, 20.0, 0.025)
    speed = _synthetic_speed(t)
    # the orientation stays identity (forward = -Y) while the path runs 30 deg
    # to the left of it: the car slides the whole episode
    th = np.deg2rad(30.0)
    travel = np.array([-np.sin(th), -np.cos(th), 0.0])
    dist = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1])
                                            * (t[1] - t[0]))])
    pos = travel[None, :] * dist[:, None]
    quat = np.zeros((len(t), 4))
    quat[:, 3] = 1.0
    rpl = RplTrajectory.__new__(RplTrajectory)
    rpl.t, rpl.pos, rpl.quat = t, pos, quat
    rpl.vel = np.empty_like(pos)
    rpl.vel[1:-1] = (pos[2:] - pos[:-2]) / (t[2:] - t[:-2])[:, None]
    rpl.vel[0] = (pos[1] - pos[0]) / (t[1] - t[0])
    rpl.vel[-1] = (pos[-1] - pos[-2]) / (t[-1] - t[-2])
    e = {"gear": 3.0, "rpm": 3000.0, "maxrpm": 6250.0, "isShifting": 0.0,
         "throttle_input": 0.5, "brake_input": 0.0, "parkingbrake_input": 0.0,
         "steering": 0.0}
    rpl.electrics = [dict(e) for _ in t]

    out = _regenerate_offline(None, rpl, _synthetic_navigraph())
    assert out is not None
    fwd = np.asarray(out["bev_fwd"])
    assert np.isfinite(fwd).all()
    step = np.diff(np.asarray(out["bev_pos"]), axis=0)
    travel_dir = step / np.linalg.norm(step, axis=1, keepdims=True)
    assert np.linalg.norm(fwd[1:] - travel_dir) < 0.05
    # ... and not the heading the .rpl recorded
    assert np.linalg.norm(fwd[1:] - np.array([0.0, -1.0, 0.0])) > 0.4


def test_regen_offline_carries_the_recorded_route():
    """Offline regeneration never plans a route - the live (``--lidar``) pass
    does, with the game - so it rebuilds the route an episode recorded: the
    geometry round-trips through _route_from_geometry, the route channels, the
    route progress and the route part of the reward are real, and an episode
    with no recorded route stays neutral."""
    from beamng_tech_env.core.constants import (
        AIRSPEED_MAX_KPH,
        CENTERLINE_CORRIDOR,
        IDEAL_SPEED_MAX_KPH,
        ROUTE_DIVERGENCE_MAX,
    )
    from beamng_tech_env.core.roads import polyline_distances

    from data.regenerate import _regenerate_offline, _route_from_geometry

    # nothing recorded: no route, and a centerline too short to be one is
    # dropped rather than turned into a degenerate route
    assert _route_from_geometry(None) is None
    assert _route_from_geometry({"centerline": None}) is None
    assert _route_from_geometry({"centerline": [(0.0, 0.0, 0.0)]}) is None

    rpl = _synthetic_rpl()
    # the driving runs straight down -Y, so the route the live pass recorded for
    # it is that line, spanning the recording
    centerline = np.asarray(rpl.pos, np.float64)
    seg = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    length = float(cum[-1])
    gates = [int(round(f * (len(centerline) - 1))) for f in (0.0, 0.5, 1.0)]
    geometry = {
        "centerline": centerline,
        "waypoints": centerline[gates],
        "gate_s": cum[gates],
        "half_widths": np.full(len(centerline), 3.0, np.float32),
    }
    route = _route_from_geometry(geometry)
    assert route is not None
    assert route.length == pytest.approx(length, abs=1e-6)
    assert np.allclose(route.waypoints, geometry["waypoints"])
    assert np.allclose(route.gate_s, geometry["gate_s"])
    # the recorded road widths give the route a road surface: the driving down
    # the line is on it, a car 5 m to the side of it is not (the line runs along
    # -Y, so sideways is X)
    surface = route.road_surface()
    assert surface.num_cells > 0
    middle = centerline[len(centerline) // 2]
    assert route.on_road(middle) is True
    assert route.on_road(middle + np.array([2.5, 0.0, 0.0])) is True
    assert route.on_road(middle + np.array([5.0, 0.0, 0.0])) is False
    # the recorded route matches the driving, which is the guarantee the live
    # pass enforces before it stores a route at all
    assert polyline_distances(route.centerline, rpl.pos).max() <= ROUTE_DIVERGENCE_MAX

    ep = {
        "obs": {"airspeed": (np.linalg.norm(rpl.vel, axis=1)[::2]
                             * 3.6 / AIRSPEED_MAX_KPH).astype(np.float32)
                             .reshape(len(rpl.t) // 2, 1)},
        "action": np.zeros((len(rpl.t) // 2, 4), np.float32),
        "reward": np.zeros(len(rpl.t) // 2, np.float32),
        "terminated": np.zeros(len(rpl.t) // 2, bool),
        "truncated": np.ones(len(rpl.t) // 2, bool),
        "info": [{"reward_components": {"dmg_delta": 0.0}}
                 for _ in range(len(rpl.t) // 2)],
        "meta": {},
        "route": geometry,
    }
    out = _regenerate_offline(ep, rpl, _synthetic_navigraph())
    assert out is not None
    T = len(out["reward"])
    # the geometry is carried over verbatim (recorded gates included)
    assert np.allclose(out["route_geometry"]["centerline"], centerline)
    assert np.allclose(out["route_geometry"]["waypoints"], geometry["waypoints"])
    assert np.allclose(out["route_geometry"]["gate_s"], geometry["gate_s"])
    assert np.allclose(out["route_geometry"]["half_widths"],
                       geometry["half_widths"])
    # the route progress walks the route, ending at its far end (the last step
    # sits a little short of the recording's last pose)
    assert out["route_progress"].shape == (T,)
    np.testing.assert_allclose(out["route_progress"][0], 0.0, atol=1e-3)
    np.testing.assert_allclose(out["route_progress"][-1], length, atol=2.0)
    assert np.all(np.diff(out["route_progress"]) > 0.0)
    # the route channels are read off the recorded line for the whole episode:
    # the driving is straight, so nothing bends, and the car is well under the
    # speed a straight asks for, so the speed channel is a real delta
    assert np.isfinite(out["obs"]["attack"]).all()
    np.testing.assert_allclose(out["obs"]["turn"], 0.0, atol=1e-6)
    assert np.isfinite(out["obs"]["speed"]).all()
    assert (np.abs(out["obs"]["speed"]) > 0.0).all()
    # the route's own context travels with them, step by step, and is the same
    # numbers the reward is scored with: the target speed the line asks for, the
    # distance off it and the on-road flag
    for step, comp in enumerate(c["reward_components"] for c in out["info"]):
        np.testing.assert_allclose(out["obs"]["target_speed"][step],
                                   comp["ideal_speed_kph"] / IDEAL_SPEED_MAX_KPH,
                                   atol=1e-6)
        np.testing.assert_allclose(out["obs"]["centerline_dist"][step],
                                   comp["centerline_dist"] / CENTERLINE_CORRIDOR,
                                   atol=1e-6)
        np.testing.assert_allclose(out["obs"]["on_road"][step],
                                   0.0 if comp["offroad"] else 1.0)
    # the driving is straight down the line, so the target is the ceiling and the
    # distance off it is 0 for the whole episode. The flag reads off the road
    # only for the first step: that pose sits at the very end of the ribbon the
    # road surface is rasterized from, and a cell counts as road only when its
    # centre is inside it
    np.testing.assert_allclose(out["obs"]["target_speed"], 1.0, atol=1e-6)
    np.testing.assert_allclose(out["obs"]["centerline_dist"], 0.0, atol=1e-6)
    assert (out["obs"]["on_road"][1:] == 1.0).all()
    # the reward now has a route component (progress along the route)
    assert any(c["reward_components"]["wp_delta"] > 0.0 for c in out["info"][:10])


def test_out_index_keeps_numbering():
    """Regenerated episodes keep the source dataset's numbering: a dataset
    episode takes its own index (a skipped one leaves a gap, not a shift),
    and a bare .rpl takes the next free index."""
    from pathlib import Path

    from data.regenerate import _episode_index, _out_index

    # the index is read from the episode filename
    assert _episode_index(Path("episode_000017.npz")) == 17
    assert _episode_index(Path("episode_000000.npz")) == 0
    assert _episode_index(Path("drift_2026-10-16_000000.rpl")) is None
    assert _episode_index(Path("other.npz")) is None

    # a dataset episode keeps its source index
    idx, next_index = _out_index(Path("episode_000017.npz"), 0)
    assert idx == 17
    assert next_index == 18
    # a bare .rpl takes the next free index
    idx, next_index = _out_index(Path("r0.rpl"), 5)
    assert idx == 5
    assert next_index == 6
    # a skipped episode leaves a gap: the next one keeps its own index
    idx, next_index = _out_index(Path("episode_000001.npz"), 18)
    assert idx == 1
    assert next_index == 18


def test_steering_channel_is_delayed(tmp_path, tiny_env):
    """The steering channel of a recorded row shows the wheel of an earlier
    step, so a cloned policy cannot get a near-zero error by echoing it."""
    collector = TrajectoryCollector(tiny_env, out_dir=tmp_path / "ds",
                                    steering_lag=1)
    collector.collect_episodes(n_episodes=1, max_steps=6)
    episode = load_dataset(tmp_path / "ds").episodes[0]
    # the tiny env's steering channel, as read, per step
    raw = np.array([min(1.0, t * 0.25) * 2.0 - 1.0 for t in range(6)], np.float32)
    recorded = episode["obs"]["steering"][:, 0]
    np.testing.assert_allclose(recorded[1:], raw[:-1], atol=1e-6)
    np.testing.assert_allclose(recorded[0], raw[0], atol=1e-6)


def test_steering_lag_zero_keeps_the_wheel_as_read(tmp_path, tiny_env):
    collector = TrajectoryCollector(tiny_env, out_dir=tmp_path / "ds",
                                    steering_lag=0)
    collector.collect_episodes(n_episodes=1, max_steps=6)
    episode = load_dataset(tmp_path / "ds").episodes[0]
    raw = np.array([min(1.0, t * 0.25) * 2.0 - 1.0 for t in range(6)], np.float32)
    np.testing.assert_allclose(episode["obs"]["steering"][:, 0], raw, atol=1e-6)


def test_recorder_keeps_recorded_and_seen_obs_in_sync(tmp_path, tiny_env):
    """The wrapper that records online delays the steering it also hands to the
    policy, so the training contract matches what the policy is shown."""
    from data.collector import TrajectoryRecorder

    env = TrajectoryRecorder(tiny_env, out_dir=tmp_path / "online", steering_lag=1)
    obs, _ = env.reset()
    seen = [obs["steering"][0]]
    terminated = False
    while not terminated:
        obs, _, terminated, _, _ = env.step(env.action_space.sample())
        seen.append(obs["steering"][0])
    episode = load_dataset(tmp_path / "online").episodes[0]
    recorded = episode["obs"]["steering"][:, 0]
    raw = np.array([min(1.0, t * 0.25) * 2.0 - 1.0 for t in range(len(recorded))],
                   np.float32)
    expected = np.concatenate([raw[:1], raw[:-1]])
    # the rows saved are exactly the observations the policy was shown
    np.testing.assert_allclose(recorded, expected, atol=1e-6)
    np.testing.assert_allclose(np.asarray(seen[:len(recorded)], np.float32),
                              expected, atol=1e-6)
