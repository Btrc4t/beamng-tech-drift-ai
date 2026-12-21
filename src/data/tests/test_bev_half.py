"""The cut BEV observation: the space it builds, the offline buffer that feeds
it, the policy it trains, and the layout a saved model's space gives back.

Game-free: the cut only changes the image the policy reads, so the tiny env
fixture and hand-built spaces are enough to check that the rows behind the car and
the columns to the sides are the ones dropped, that the offline buffer agrees with
the online wrapper, that a cut-down BEV still trains a convolutional policy (SB3's
own CNN is built for a 64x64 image), and that a checkpoint trained on one cut is
not resumed into a run observing a different one.
"""
import numpy as np
import pytest
from beamng_tech_env.core.constants import BEV_HALF, BEV_N, BEV_QUARTER, BEV_SIDE_CUT, N_REAR_BEAMS
from beamng_tech_env.envs.base import make_action_space, make_observation_space
from beamng_tech_env.wrappers import (
    BeamsWrapper,
    HalfBEVWrapper,
    QuarterBEVWrapper,
    beams_space,
    bev_crop_space,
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
    infer_bev_crop,
    infer_frames,
    observation_layout,
    online_flags,
    stacked_space,
)

HALF = (1, BEV_HALF, BEV_N)
QUARTER = (1, BEV_HALF, BEV_QUARTER)


def _dataset(tiny_env, tmp_path):
    """A two-episode recording of the tiny env, as a dataset."""
    out = tmp_path / "ds"
    TrajectoryCollector(tiny_env, out_dir=out).collect_episodes(
        n_episodes=2, policy=None, max_steps=5, verbose=False)
    return load_dataset(out)


def test_the_wrapper_and_the_space_agree():
    """The wrapper's space is exactly what it hands the policy: the top half of
    the grid for --half-bev, the top-centre quarter for --quarter-bev, and
    everything else untouched."""
    for wrapper, shape in ((HalfBEVWrapper, HALF), (QuarterBEVWrapper, QUARTER)):
        env = wrapper(make_dummy_env(make_observation_space(), make_action_space()))
        obs, _info = env.reset()
        assert env.observation_space.spaces["bev"].shape == shape
        assert obs["bev"].shape == shape
        assert env.observation_space.spaces["bev"].dtype == np.uint8
        # the cut drops the rows behind the car, so it gains the rear arc of the
        # beams to make up for them
        assert set(env.observation_space.spaces) == set(
            make_observation_space().spaces) | {"rear_beams"}


def test_beams_are_never_cut():
    """A beams observation has no image, so the cut wrappers leave it alone."""
    for wrapper in (HalfBEVWrapper, QuarterBEVWrapper):
        env = wrapper(BeamsWrapper(make_dummy_env(make_observation_space(),
                                                 make_action_space())))
        assert "bev" not in env.observation_space.spaces
        assert env.observation_space.spaces["beams"].shape == (20,)


def test_offline_buffer_observes_the_cut_grids(tiny_env, tmp_path):
    dataset = _dataset(tiny_env, tmp_path)
    full = build_replay_buffer(dataset, use_beams=False)
    half = build_replay_buffer(dataset, use_beams=False, bev_crop="half")
    quarter = build_replay_buffer(dataset, use_beams=False, bev_crop="quarter")

    assert half.observation_space.spaces["bev"].shape == HALF
    assert quarter.observation_space.spaces["bev"].shape == QUARTER
    assert full.observation_space.spaces["bev"].shape == (1, BEV_N, BEV_N)
    assert quarter.size() == full.size() == half.size()
    assert half.observations["bev"].shape[-2:] == (BEV_HALF, BEV_N)
    assert quarter.observations["bev"].shape[-2:] == (BEV_HALF, BEV_QUARTER)
    assert full.observations["bev"].shape[-2:] == (BEV_N, BEV_N)
    # the cut steps carry the rear arc of the beams, read off the whole recorded
    # grid, and are normalized like the beams themselves
    assert half.observations["rear_beams"].shape[-1] == N_REAR_BEAMS
    rear = half.observations["rear_beams"]
    assert np.all((0.0 <= rear) & (rear <= 1.0))
    assert "rear_beams" not in full.observations
    np.testing.assert_array_equal(half.observations["rear_beams"],
                                  quarter.observations["rear_beams"])
    # the recorded episode keeps the whole grid: only the buffer sees the cut
    assert dataset.observation_space.spaces["bev"].shape == (1, BEV_N, BEV_N)
    # the quarter is the half with its sides gone, not a different set of rows
    np.testing.assert_array_equal(
        quarter.observations["bev"],
        half.observations["bev"][..., BEV_SIDE_CUT:BEV_N - BEV_SIDE_CUT])


def test_a_cut_bev_gets_a_cnn_that_fits_it():
    """SB3's default CNN cannot run a 32-row image, so a cut BEV is given an
    extractor sized to the grid; the full grid and the beams keep SB3's own."""
    for space in (bev_half_space(make_observation_space()),
                  bev_crop_space(make_observation_space(), "quarter")):
        assert bev_policy_kwargs(space) == {"features_extractor_class":
                                           BevCombinedExtractor}
    assert bev_policy_kwargs(make_observation_space()) == {}
    assert bev_policy_kwargs(beams_space(make_observation_space())) == {}
    # stacked frames of a cut grid are still too short for SB3's CNN
    stacked = stacked_space(bev_crop_space(make_observation_space(), "quarter"), 2)
    assert bev_policy_kwargs(stacked) == {
        "features_extractor_class": BevCombinedExtractor}
    assert infer_frames(stacked,
                        bev_crop_space(make_observation_space(), "quarter")) == 2
    stacked_full = stacked_space(make_observation_space(), 2)
    assert bev_policy_kwargs(stacked_full) == {}


def test_a_cut_bev_policy_trains_and_round_trips(tiny_env, tmp_path):
    """The whole point: a policy trained on a cut grid loads and predicts."""
    for crop in ("half", "quarter"):
        space = bev_crop_space(make_observation_space(), crop)
        act = make_action_space()
        venv = DummyVecEnv([lambda: make_dummy_env(space, act)])
        model = PPO(MultiInputPolicy, venv, verbose=0,
                    policy_kwargs=bev_policy_kwargs(space))
        path = tmp_path / f"{crop}.zip"
        model.save(path)
        loaded = PPO.load(path,
                         env=DummyVecEnv([lambda: make_dummy_env(space, act)]))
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


def test_a_saved_space_says_how_it_was_cut():
    base = make_observation_space()
    half = bev_half_space(base)
    quarter = bev_crop_space(base, "quarter")
    assert infer_bev_crop(half, base) == "half"
    assert infer_bev_crop(quarter, base) == "quarter"
    assert infer_bev_crop(base, base) == "full"
    assert infer_bev_crop(beams_space(base), base) == "full"  # no image at all
    assert infer_bev_crop(bev_half_space(base, half=False), base) == "full"
    # a half and a quarter grid have the same height: the columns tell them apart
    assert observation_layout(half, base) == (False, False, 1, "half")
    assert observation_layout(quarter, base) == (False, False, 1, "quarter")
    assert "--half-bev" in online_flags("ppo", bev_crop="half")
    assert "--quarter-bev" in online_flags("ppo", bev_crop="quarter")
    assert "--quarter-bev" not in online_flags("ppo")
    assert "--half-bev" not in online_flags("ppo", bev_crop="quarter")


def test_a_cut_checkpoint_is_not_resumed_into_another_cut(tiny_env, tmp_path):
    """The resume search skips a checkpoint whose BEV grid differs from the env's,
    whatever its keys say: a half model does not fit a quarter run either."""
    models = tmp_path / "models"
    base = make_observation_space()
    spaces = {"a_full": base,
              "b_half": bev_half_space(base),
              "c_quarter": bev_crop_space(base, "quarter")}
    for name, space in spaces.items():
        run = models / name
        run.mkdir(parents=True)
        PPO(MultiInputPolicy, make_dummy_env(space, tiny_env.action_space),
            policy_kwargs=bev_policy_kwargs(space)).save(run / "last_model.zip")

    for name in spaces:
        assert find_latest_model(models, ResumeFrom.LAST,
                                 observation_space=spaces[name]) \
            == models / name / "last_model.zip"


def test_an_init_model_teaches_the_run_to_cut(tmp_path):
    """``online --init`` picks the cut up from the checkpoint, and stops when the
    flags ask for a grid the model does not have."""
    from types import SimpleNamespace

    from train.commands.online import _match_init_layout

    base, act = make_observation_space(), make_action_space()
    models = {}
    for name, space in (("full", base), ("half", bev_half_space(base)),
                        ("quarter", bev_crop_space(base, "quarter"))):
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
        == (False, False, 1, "half", False)
    assert _match_init_layout(args(models["quarter"]), False, False, 1) \
        == (False, False, 1, "quarter", False)
    assert _match_init_layout(args(models["quarter"]), False, False, 1,
                             bev_crop="quarter") == (False, False, 1, "quarter", False)
    assert _match_init_layout(args(models["full"]), False, False, 1) \
        == (False, False, 1, "full", False)
    with pytest.raises(SystemExit) as exc:
        _match_init_layout(args(models["full"]), False, False, 1, bev_crop="half")
    assert "--half-bev" in str(exc.value)
    with pytest.raises(SystemExit) as exc:
        _match_init_layout(args(models["half"]), False, False, 1, bev_crop="quarter")
    assert "quarter" in str(exc.value)


def test_offline_cloning_trains_on_a_cut_grid(tiny_env, tmp_path):
    """The whole offline path, flag to checkpoint: what the saved model says it
    saw is the grid the flag asked for."""
    import argparse

    from train.commands.offline import cmd_offline
    from train.common import model_obs_space

    ds = tmp_path / "flat"
    TrajectoryCollector(tiny_env, out_dir=ds).collect_episodes(
        n_episodes=3, policy=None, max_steps=6, verbose=False)
    for crop, shape in (("half", HALF), ("quarter", QUARTER)):
        out = tmp_path / f"bc_{crop}.zip"
        cmd_offline(argparse.Namespace(algo="ppo", data=str(ds), split=None,
                                       val_split="validation", no_val=False,
                                       steps=8, batch_size=8, lr=1e-3,
                                       entropy_coef=0.0, log_every=4, device="cpu",
                                       init=None, out=str(out), beams=False, frames=1,
                                       half_bev=crop == "half",
                                       quarter_bev=crop == "quarter",
                                       no_synthetic=True, ai_data=False))

        space = model_obs_space(out)
        assert space.spaces["bev"].shape == shape
        assert infer_bev_crop(space, make_observation_space()) == crop
