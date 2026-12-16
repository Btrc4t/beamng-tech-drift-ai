"""The forward-half BEV observation: the space it builds, the offline buffer
that feeds it, the policy it trains, and the layout a saved model's space gives
back.

Game-free: the cut only changes the image the policy reads, so the tiny env
fixture and hand-built spaces are enough to check that the rows behind the car
are the ones dropped, that the offline buffer agrees with the online wrapper,
that a cut-down BEV still trains a convolutional policy (SB3's own CNN is built
for a 64x64 image), and that a checkpoint trained on the half grid is not
resumed into a run observing the whole one, or the other way round.
"""
import numpy as np
import pytest
from beamng_tech_env.core.constants import BEV_HALF, BEV_N
from beamng_tech_env.envs.base import make_action_space, make_observation_space
from beamng_tech_env.wrappers import (
    BeamsWrapper,
    HalfBEVWrapper,
    beams_space,
    bev_half_space,
)
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.ppo import MultiInputPolicy

from data.collector import TrajectoryCollector
from data.dataset import load_dataset
from train.commands.offline import build_replay_buffer, make_dummy_env
from train.common import (
    BevCombinedExtractor,
    ResumeFrom,
    bev_policy_kwargs,
    find_latest_model,
    infer_frames,
    infer_half_bev,
    observation_layout,
    online_flags,
    stacked_space,
)

HALF = (1, BEV_HALF, BEV_N)


def _dataset(tiny_env, tmp_path):
    """A two-episode recording of the tiny env, as a dataset."""
    out = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=out).collect_episodes(
        n_episodes=2, policy=None, max_steps=5, verbose=False)
    return load_dataset(out)


def test_the_wrapper_and_the_space_agree():
    """The wrapper's space is exactly what it hands the policy: the top half of
    the grid, everything else untouched."""
    env = HalfBEVWrapper(make_dummy_env(make_observation_space(), make_action_space()))
    obs, _info = env.reset()
    assert env.observation_space.spaces["bev"].shape == HALF
    assert obs["bev"].shape == HALF
    assert env.observation_space.spaces["bev"].dtype == np.uint8
    assert set(env.observation_space.spaces) == set(make_observation_space().spaces)


def test_beams_are_never_cut():
    """A beams observation has no image, so the half wrapper leaves it alone."""
    env = HalfBEVWrapper(BeamsWrapper(make_dummy_env(make_observation_space(),
                                                     make_action_space())))
    assert "bev" not in env.observation_space.spaces
    assert env.observation_space.spaces["beams"].shape == (20,)


def test_offline_buffer_observes_the_half_grid(tiny_env, tmp_path):
    dataset = _dataset(tiny_env, tmp_path)
    full = build_replay_buffer(dataset, use_beams=False)
    half = build_replay_buffer(dataset, use_beams=False, half_bev=True)

    assert half.observation_space.spaces["bev"].shape == HALF
    assert full.observation_space.spaces["bev"].shape == (1, BEV_N, BEV_N)
    assert half.size() == full.size()
    assert half.observations["bev"].shape[-2:] == (BEV_HALF, BEV_N)
    assert full.observations["bev"].shape[-2:] == (BEV_N, BEV_N)
    # the recorded episode keeps the whole grid: only the buffer sees the cut
    assert dataset.observation_space.spaces["bev"].shape == (1, BEV_N, BEV_N)


def test_a_cut_bev_gets_a_cnn_that_fits_it():
    """SB3's default CNN cannot run a 32-row image, so a half BEV is given an
    extractor sized to the grid; the full grid and the beams keep SB3's own."""
    assert bev_policy_kwargs(bev_half_space(make_observation_space())) \
        == {"features_extractor_class": BevCombinedExtractor}
    assert bev_policy_kwargs(make_observation_space()) == {}
    assert bev_policy_kwargs(beams_space(make_observation_space())) == {}
    # stacked frames of a half grid are still too short for SB3's CNN
    stacked = stacked_space(bev_half_space(make_observation_space()), 2)
    assert bev_policy_kwargs(stacked) == {"features_extractor_class": BevCombinedExtractor}
    assert infer_frames(stacked, bev_half_space(make_observation_space())) == 2
    stacked_full = stacked_space(make_observation_space(), 2)
    assert bev_policy_kwargs(stacked_full) == {}


def test_a_half_bev_policy_trains_and_round_trips(tiny_env, tmp_path):
    """The whole point: a policy trained on the half grid loads and predicts."""
    half = bev_half_space(make_observation_space())
    act = make_action_space()
    venv = DummyVecEnv([lambda: make_dummy_env(half, act)])
    model = PPO(MultiInputPolicy, venv, verbose=0,
                policy_kwargs=bev_policy_kwargs(half))
    path = tmp_path / "half.zip"
    model.save(path)
    loaded = PPO.load(path, env=DummyVecEnv([lambda: make_dummy_env(half, act)]))
    assert isinstance(loaded.policy.features_extractor, BevCombinedExtractor)
    action, _state = loaded.predict(venv.reset())
    assert action.shape == (1, act.shape[0])


def test_a_full_bev_policy_keeps_sb3s_own_extractor(tiny_env, tmp_path):
    base = make_observation_space()
    model = PPO(MultiInputPolicy, DummyVecEnv(
        [lambda: make_dummy_env(base, make_action_space())]), verbose=0,
        policy_kwargs=bev_policy_kwargs(base))
    path = tmp_path / "full.zip"
    model.save(path)
    assert "features_extractor_class" not in PPO.load(path).policy_kwargs


def test_a_saved_space_says_whether_it_was_cut():
    base = make_observation_space()
    half = bev_half_space(base)
    assert infer_half_bev(half, base) is True
    assert infer_half_bev(base, base) is False
    assert infer_half_bev(beams_space(base), base) is False  # no image at all
    assert infer_half_bev(bev_half_space(base, half=False), base) is False
    beams, route_obs, frames, cut = observation_layout(half, base)
    assert (beams, route_obs, frames, cut) == (False, False, 1, True)
    assert "--half-bev" in online_flags("ppo", half_bev=True)
    assert "--half-bev" not in online_flags("ppo")


def test_a_half_checkpoint_is_not_resumed_into_a_full_run(tiny_env, tmp_path):
    """The resume search skips a checkpoint whose BEV height differs from the
    env's, whatever its keys say."""
    models = tmp_path / "models"
    base = make_observation_space()
    for name, space in (("a_full", base), ("b_half", bev_half_space(base))):
        run = models / name
        run.mkdir(parents=True)
        PPO(MultiInputPolicy, make_dummy_env(space, tiny_env.action_space),
            policy_kwargs=bev_policy_kwargs(space)).save(run / "last_model.zip")

    assert find_latest_model(models, ResumeFrom.LAST, observation_space=base) \
        == models / "a_full" / "last_model.zip"
    assert find_latest_model(models, ResumeFrom.LAST,
                             observation_space=bev_half_space(base)) \
        == models / "b_half" / "last_model.zip"


def test_an_init_model_teaches_the_run_to_cut(tmp_path):
    """``online --init`` picks the cut up from the checkpoint, and stops when the
    flags ask for a grid the model does not have."""
    from types import SimpleNamespace

    from train.commands.online import _match_init_layout

    base, act = make_observation_space(), make_action_space()
    half = bev_half_space(base)
    models = {}
    for name, space in (("full", base), ("half", half)):
        model = PPO(MultiInputPolicy,
                    DummyVecEnv([lambda: make_dummy_env(space, act)]),
                    policy_kwargs=bev_policy_kwargs(space), verbose=0)
        path = tmp_path / f"{name}.zip"
        model.save(path)
        models[name] = str(path)

    def args(path):
        return SimpleNamespace(init=path, algo="ppo")

    # the dummy models carry no route channels, so the run picks up both the
    # missing route and the cut from the checkpoint
    assert _match_init_layout(args(models["half"]), False, False, 1) \
        == (False, False, 1, True)
    assert _match_init_layout(args(models["half"]), False, False, 1,
                              half_bev=True) == (False, False, 1, True)
    assert _match_init_layout(args(models["full"]), False, False, 1) \
        == (False, False, 1, False)
    with pytest.raises(SystemExit) as exc:
        _match_init_layout(args(models["full"]), False, False, 1, half_bev=True)
    assert "--half-bev" in str(exc.value)


def test_offline_cloning_trains_on_the_half_grid(tiny_env, tmp_path):
    """The whole offline path, flag to checkpoint: what the saved model says it
    saw is the forward half of the BEV."""
    import argparse

    from train.commands.offline import cmd_offline
    from train.common import model_obs_space

    ds = tmp_path / "flat"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=3, policy=None, max_steps=6, verbose=False)
    out = tmp_path / "bc_half.zip"
    cmd_offline(argparse.Namespace(algo="ppo", data=str(ds), split=None,
                                   val_split="validation", no_val=False,
                                   steps=8, batch_size=8, lr=1e-3,
                                   entropy_coef=0.0, log_every=4, device="cpu",
                                   init=None, out=str(out), beams=False, frames=1,
                                   half_bev=True, no_synthetic=True, ai_data=False))

    space = model_obs_space(out)
    assert space.spaces["bev"].shape == HALF
    assert infer_half_bev(space, make_observation_space()) is True
