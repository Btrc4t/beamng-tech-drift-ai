"""Online distillation: a student policy cloned onto a teacher's actions.

These run against the tiny stand-in env, not the game, but the loop is the
same one ``train.py distill`` runs in BeamNG.
"""
import gymnasium as gym
import numpy as np
import pytest
import torch as th
from beamng_tech_env.core.constants import BEV_N, N_BEAMS
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.ppo import MultiInputPolicy as PpoPolicy
from stable_baselines3.td3 import MultiInputPolicy as Td3Policy

from train.commands.distill import NativeAiTeacher, _mlp_widths, run_distillation
from train.common import detect_algo

CPU = "cpu"


class FixedTeacher:
    """A stand-in teacher: it always commands the same action.

    The distillation loop only calls ``predict``, so a teacher can be any object
    that answers an observation with an action, in the shape SB3 returns it.
    """

    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)

    def predict(self, obs, deterministic=True):
        return self.action[None, ...], None  # SB3: (action, action_distribution)


def _agreement(teacher, student, env, n=8):
    """Mean |student action - teacher action| over a few observations."""
    obs = env.reset()
    diffs = []
    for _ in range(n):
        teacher_action = teacher.predict(obs, deterministic=True)[0]
        student_action = student.predict(obs, deterministic=True)[0]
        diffs.append(float(np.mean(np.abs(teacher_action - student_action))))
        obs, _, _, _ = env.step(teacher_action)
    return float(np.mean(diffs))


def test_distil_td3_into_ppo(tiny_env):
    """A deterministic teacher can be cloned into a stochastic student."""
    th.manual_seed(0)
    np.random.seed(0)
    env = DummyVecEnv([lambda: tiny_env])
    teacher = TD3(Td3Policy, env, policy_kwargs={"net_arch": [64, 64]},
                  verbose=0, device=CPU)
    student = PPO(PpoPolicy, env, policy_kwargs={"net_arch": [16]},
                  verbose=0, device=CPU)

    before = _agreement(teacher, student, env)
    best, episodes = run_distillation(teacher, student, env, steps=300,
                                      train_freq=1, batch_size=32, lr=3e-3,
                                      memory=300, student_mix=1.0, log_every=150,
                                      device=CPU, seed=0)
    assert _agreement(teacher, student, env) < before
    assert best is not None and best < before
    assert episodes  # the short episodes the loop ran to the end


def test_distil_ppo_into_td3(tiny_env):
    """The other direction too: a Gaussian teacher into a deterministic student,
    which learns the mean of the teacher's distribution."""
    th.manual_seed(1)
    np.random.seed(1)
    env = DummyVecEnv([lambda: tiny_env])
    teacher = PPO(PpoPolicy, env, policy_kwargs={"net_arch": [64, 64]},
                  verbose=0, device=CPU)
    student = TD3(Td3Policy, env, policy_kwargs={"net_arch": [8]},
                  verbose=0, device=CPU)

    before = _agreement(teacher, student, env)
    run_distillation(teacher, student, env, steps=300, train_freq=1,
                     batch_size=32, lr=3e-3, memory=300, student_mix=1.0,
                     log_every=150, device=CPU, seed=0)
    assert _agreement(teacher, student, env) < before


def test_labels_come_from_the_teacher(tiny_env):
    """Whatever drives the game, the student is trained on the teacher's action,
    not on the one that actually moved the car."""
    th.manual_seed(3)
    np.random.seed(3)
    env = DummyVecEnv([lambda: tiny_env])
    label = np.array([0.9, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert label.shape[0] == tiny_env.action_space.shape[0]
    teacher = FixedTeacher(label)
    student = TD3(Td3Policy, env, policy_kwargs={"net_arch": [8]},
                  verbose=0, device=CPU)

    run_distillation(teacher, student, env, steps=600, train_freq=1,
                     batch_size=64, lr=3e-3, memory=400, student_mix=1.0,
                     log_every=200, device=CPU, seed=3)
    predicted = student.predict(env.reset(), deterministic=True)[0][0]
    # a TD3 actor is tanh-squashed, so it saturates near the action bounds
    # instead of hitting them exactly
    assert np.allclose(predicted, label, atol=0.15)


def test_mlp_widths_read_off_both_policies(tiny_env):
    """The default student architecture is the teacher's real one, which is
    stored nowhere in the zip and has a different layout per algorithm."""
    env = DummyVecEnv([lambda: tiny_env])
    assert _mlp_widths(TD3(Td3Policy, env, policy_kwargs={"net_arch": [64, 64]},
                          verbose=0, device=CPU)) == [64, 64]
    assert _mlp_widths(PPO(PpoPolicy, env, policy_kwargs={"net_arch": [48, 48]},
                          verbose=0, device=CPU)) == [48, 48]


def test_detect_algo_from_a_saved_model(tiny_env, tmp_path):
    """The algorithm is recovered from the saved hyperparameters, which is what
    tells a TD3 teacher from a PPO one."""
    env = DummyVecEnv([lambda: tiny_env])
    td3_path = tmp_path / "td3.zip"
    ppo_path = tmp_path / "ppo.zip"
    TD3(Td3Policy, env, verbose=0, device=CPU).save(td3_path)
    PPO(PpoPolicy, env, verbose=0, device=CPU).save(ppo_path)
    assert detect_algo(td3_path)[0] is TD3
    assert detect_algo(ppo_path)[0] is PPO


def test_beams_teacher_distils_into_a_cnn_student(tiny_env):
    """A teacher that never saw the BEV image can train a student that reads it.

    The env is built in the student's layout (the stacked BEV image), the
    teacher's own channels are re-derived from it - its 20 beams are read off the
    road painted on the same frames the student looks at - and SB3 runs a CNN over
    the image key, so a beams-only TD3 distils into a convolutional PPO student,
    both on the teacher's four frames.
    """
    from beamng_tech_env.wrappers import BeamsWrapper, bev_to_beams, bev_to_road, road_beams_of

    from train.commands.distill import _teacher_view
    from train.common import frame_stack

    frames = 4
    th.manual_seed(5)
    np.random.seed(5)

    # SB3 needs an env to build a model, but the teacher is only ever called
    # through its own space, exactly as a model loaded from a zip is
    teacher = TD3(Td3Policy,
                  frame_stack(DummyVecEnv([lambda: BeamsWrapper(tiny_env)]), frames),
                  policy_kwargs={"net_arch": [32]}, verbose=0, device=CPU)
    teacher_space = teacher.observation_space

    env = frame_stack(DummyVecEnv([lambda: tiny_env]), frames)
    student = PPO(PpoPolicy, env, policy_kwargs={"net_arch": [16]},
                  verbose=0, device=CPU)

    # the student sees the image, not the beams; SB3 gives it a CNN because the
    # channel is an image-shaped Box
    assert env.observation_space.spaces["bev"].shape == (frames, BEV_N, BEV_N)
    assert "beams" not in env.observation_space.spaces
    assert any(isinstance(layer, th.nn.Conv2d) for layer in student.policy.modules())

    view = _teacher_view(teacher, env.observation_space)
    obs = env.observation_space.sample()
    viewed = view._view(obs)
    assert set(viewed) == set(teacher_space.spaces)
    road = bev_to_road(obs["bev"], obs.get("drift_angle"), obs.get("airspeed"),
                       obs.get("gear"))
    expected = np.asarray(road_beams_of(road)).reshape(-1)
    np.testing.assert_allclose(viewed["beams"], expected, atol=1e-6)
    # with --lidar-beams the same teacher is fed the older reading, the first
    # LiDAR return along each ray of the image the student is given
    raster = _teacher_view(teacher, env.observation_space,
                           lidar_beams=True)._view(obs)
    np.testing.assert_allclose(
        raster["beams"],
        np.concatenate([bev_to_beams(obs["bev"][i]) for i in range(frames)]),
        atol=1e-6)

    # a frame the stack has no history for is zero-filled, and its beams are 0
    # too, matching how a stacked beams channel is padded
    padded = dict(obs, bev=np.zeros((frames, BEV_N, BEV_N), np.uint8))
    padded["bev"][-1] = obs["bev"][-1]
    beams = view._view(padded)["beams"]
    assert np.all(beams[:N_BEAMS * (frames - 1)] == 0.0)
    np.testing.assert_allclose(beams[N_BEAMS * (frames - 1):],
                               np.asarray(road_beams_of(bev_to_road(
                                   obs["bev"][-1],
                                   np.asarray(obs["drift_angle"])[-1],
                                   np.asarray(obs["airspeed"])[-1],
                                   np.asarray(obs["gear"])[-1]))), atol=1e-6)
    # the opt-in reading pads the same way and still comes off the frame itself
    raster = _teacher_view(teacher, env.observation_space,
                           lidar_beams=True)._view(padded)["beams"]
    assert np.all(raster[:N_BEAMS * (frames - 1)] == 0.0)
    np.testing.assert_allclose(raster[N_BEAMS * (frames - 1):],
                               bev_to_beams(obs["bev"][-1]), atol=1e-6)

    before = _agreement(view, student, env)
    best, episodes = run_distillation(view, student, env, steps=400, train_freq=1,
                                      batch_size=64, lr=3e-3, memory=400,
                                      student_mix=1.0, log_every=200, device=CPU,
                                      seed=2)
    assert _agreement(view, student, env) < before
    assert best is not None and best < before
    assert episodes


def test_a_beams_teacher_labels_a_cut_bev_student(tiny_env):
    """A teacher that only reads beams can label a student cut to part of the
    BEV: with --lidar-beams the readings of the ground the cut kept come off the
    image the student sees and the rear arc off the rear-beam channel the cut
    carries; by default the front beams read the road painted on those frames and
    the rear arc still comes off that channel."""
    from beamng_tech_env.core.constants import BEV_HALF, N_REAR_BEAMS, REAR_BEAMS
    from beamng_tech_env.wrappers import BeamsWrapper, HalfBEVWrapper, bev_to_beams

    from train.commands.distill import _teacher_view
    from train.common import bev_policy_kwargs, frame_stack

    frames = 2
    th.manual_seed(11)
    np.random.seed(11)

    teacher = TD3(Td3Policy,
                  frame_stack(DummyVecEnv([lambda: BeamsWrapper(tiny_env)]), frames),
                  policy_kwargs={"net_arch": [32]}, verbose=0, device=CPU)
    env = frame_stack(DummyVecEnv([lambda: HalfBEVWrapper(tiny_env)]), frames)
    assert env.observation_space.spaces["bev"].shape == (frames, BEV_HALF, BEV_N)
    assert env.observation_space.spaces["rear_beams"].shape == (frames * N_REAR_BEAMS,)

    view = _teacher_view(teacher, env.observation_space, lidar_beams=True)
    obs = env.observation_space.sample()
    viewed = view._view(obs)
    assert set(viewed) == set(teacher.observation_space.spaces)
    front = [i for i in range(N_BEAMS) if i not in set(REAR_BEAMS)]
    for f in range(frames):
        beams = viewed["beams"][f * N_BEAMS:(f + 1) * N_BEAMS]
        np.testing.assert_allclose(beams[REAR_BEAMS],
                                   obs["rear_beams"][f * N_REAR_BEAMS:
                                                    (f + 1) * N_REAR_BEAMS], atol=1e-6)
        np.testing.assert_allclose(beams[front],
                                   bev_to_beams(obs["bev"][f])[front], atol=1e-6)

    # a padding frame the stack has no history for carries no beams at all
    padded = dict(obs, bev=np.zeros((frames, BEV_HALF, BEV_N), np.uint8),
                  rear_beams=np.zeros((frames * N_REAR_BEAMS,), np.float32))
    padded["bev"][-1] = obs["bev"][-1]
    padded["rear_beams"][-N_REAR_BEAMS:] = obs["rear_beams"][-N_REAR_BEAMS:]
    beams = view._view(padded)["beams"]
    assert np.all(beams[:N_BEAMS * (frames - 1)] == 0.0)

    # the road-reading default takes the rear arc from the same channel and still
    # gives an empty padding frame nothing
    geometry = _teacher_view(teacher, env.observation_space)
    for f in range(frames):
        road = geometry._view(obs)["beams"][f * N_BEAMS:(f + 1) * N_BEAMS]
        np.testing.assert_allclose(road[REAR_BEAMS],
                                   obs["rear_beams"][f * N_REAR_BEAMS:
                                                    (f + 1) * N_REAR_BEAMS], atol=1e-6)
    assert np.all(geometry._view(padded)["beams"][:N_BEAMS * (frames - 1)] == 0.0)

    student = PPO(PpoPolicy, env, policy_kwargs=bev_policy_kwargs(env.observation_space),
                  verbose=0, device=CPU)
    best, episodes = run_distillation(view, student, env, steps=300, train_freq=1,
                                      batch_size=32, lr=3e-3, memory=300,
                                      student_mix=1.0, log_every=150, device=CPU,
                                      seed=11)
    assert best is not None and episodes


def test_a_teacher_needs_a_channel_the_env_has(tiny_env):
    """A BEV teacher cannot be run on a beams-only env: the image is gone."""
    from beamng_tech_env.wrappers import BeamsWrapper

    from train.commands.distill import _teacher_view
    from train.common import frame_stack

    teacher = TD3(Td3Policy, DummyVecEnv([lambda: tiny_env]),
                  policy_kwargs={"net_arch": [8]}, verbose=0, device=CPU)
    env = frame_stack(DummyVecEnv([lambda: BeamsWrapper(tiny_env)]), 1)
    with pytest.raises(SystemExit):
        _teacher_view(teacher, env.observation_space)


def test_dest_layout_defaults_to_the_teacher(tiny_env):
    """--dest-obs says what the student observes; unset means the teacher's."""
    from beamng_tech_env.wrappers import Road3DWrapper, beams_space

    from train.commands.distill import _dest_layout
    from train.common import stacked_space

    beams4 = stacked_space(beams_space(tiny_env.observation_space), 4)
    assert _dest_layout(beams4, None) == "beams"
    assert _dest_layout(beams4, "bev") == "bev"
    assert _dest_layout(tiny_env.observation_space, None) == "bev"
    # a teacher that observes the road as geometry is copied into a student that
    # observes the same thing
    road_space = Road3DWrapper(tiny_env).observation_space
    assert _dest_layout(road_space, None) == "road3d"
    assert _dest_layout(road_space, "bev") == "bev"
    assert _dest_layout(None, "road3d") == "road3d"
    # the game's own AI has no saved space, so without --dest-obs the student
    # gets the full BEV image
    assert _dest_layout(None, None) == "bev"
    assert _dest_layout(None, "beams") == "beams"


def test_a_road_geometry_teacher_cannot_teach_a_beams_student(tiny_env):
    """The road's margin points come from the road network, so a student without
    the channel cannot supply what a road-geometry teacher observes: the mismatch
    is named, not silently re-derived."""
    from beamng_tech_env.wrappers import BeamsWrapper, Road3DWrapper

    from train.commands.distill import _check_layout_pair, _teacher_view

    road = PPO(PpoPolicy, DummyVecEnv([lambda: Road3DWrapper(tiny_env)]),
               policy_kwargs={"net_arch": [8]}, verbose=0, device=CPU)
    matched = _teacher_view(road, Road3DWrapper(tiny_env).observation_space)
    assert matched is road
    with pytest.raises(SystemExit) as exc:
        _teacher_view(road, BeamsWrapper(tiny_env).observation_space)
    assert "--dest-obs road3d" in str(exc.value)
    with pytest.raises(SystemExit) as exc:
        _check_layout_pair(road.observation_space, "beams", "teacher.zip")
    assert "road3d" in str(exc.value)

    # a beams teacher can be fed from a road-geometry student: its readings are
    # rebuilt from the road's footprint
    beams = PPO(PpoPolicy, DummyVecEnv([lambda: BeamsWrapper(tiny_env)]),
                policy_kwargs={"net_arch": [8]}, verbose=0, device=CPU)
    _check_layout_pair(beams.observation_space, "road3d", "teacher.zip")
    # the raster layouts still convert into each other, and so does a like for like
    _check_layout_pair(beams.observation_space, "bev", "teacher.zip")
    _check_layout_pair(beams.observation_space, "beams", "teacher.zip")
    _check_layout_pair(None, "road3d", None)
    # an image teacher has nothing to read: the margin points carry no LiDAR returns
    bev = PPO(PpoPolicy, DummyVecEnv([lambda: tiny_env]),
              policy_kwargs={"net_arch": [8]}, verbose=0, device=CPU)
    with pytest.raises(SystemExit) as exc:
        _check_layout_pair(bev.observation_space, "road3d", "teacher.zip")
    assert "--dest-obs bev" in str(exc.value)


def test_a_beams_teacher_reads_a_road_geometry_student(tiny_env):
    """The beams handed to a beams teacher when the student observes the road as
    geometry are cut where that road's footprint ends, frame by frame, in the flat
    layout a stacked beams model expects."""
    from beamng_tech_env.core.constants import BEAM_ANGLES, LIDAR_MAX_DIST
    from beamng_tech_env.core.world import RoadSpine, road_sides
    from beamng_tech_env.wrappers import (
        BeamsWrapper,
        Road3DWrapper,
        road_channels,
        road_to_beams,
        travel_direction,
    )

    from train.commands.distill import _beams_of_road, _teacher_view, run_distillation
    from train.common import frame_stack

    frames = 2
    th.manual_seed(5)
    np.random.seed(5)
    teacher = TD3(Td3Policy,
                  frame_stack(DummyVecEnv([lambda: BeamsWrapper(tiny_env)]), frames),
                  policy_kwargs={"net_arch": [32]}, verbose=0, device=CPU)
    env = frame_stack(DummyVecEnv([lambda: Road3DWrapper(tiny_env)]), frames)
    view = _teacher_view(teacher, env.observation_space)

    def _road(spine):
        front, back = road_sides(spine, 15.0, np.zeros(3), np.eye(3))
        return road_channels({"edges": front, "edges_back": back})

    xs = list(np.arange(-15.0, 61.0, 5.0))
    long_road = _road(RoadSpine([[x, 0.0, 1.5] for x in xs], [4.0] * len(xs)))
    short_road = _road(RoadSpine([[-15.0, 0.0, 1.5], [0.0, 0.0, 1.5], [20.0, 0.0, 1.5]],
                                 [4.0, 4.0, 4.0]))
    obs = env.observation_space.sample()
    # the frames of a stacked non-image channel run along its last axis, oldest first
    for key in ("road_front", "road_back"):
        obs[key] = np.concatenate([long_road[key], short_road[key]],
                                  axis=-1).astype(np.float32)
    # the car is drifting 48 degrees: the beams' bearings start at the direction it
    # is travelling, not at the nose the road runs along, so the reading straight
    # down the nose is the one that runs the length of the road
    drift = 48.0
    obs["drift_angle"] = np.full(frames, drift / 180.0, np.float32)
    obs["airspeed"] = np.full(frames, 0.8, np.float32)  # well above the damping speed
    obs["gear"] = np.full(frames, 0.25, np.float32)     # 1st gear, not reverse
    travel = travel_direction(obs)
    assert travel[1] == pytest.approx(np.sin(np.deg2rad(drift)), rel=1e-6)
    viewed = view._view(obs)
    assert set(viewed) == set(teacher.observation_space.spaces)
    assert viewed["beams"].shape == (frames * N_BEAMS,)
    np.testing.assert_allclose(viewed["beams"],
                               np.concatenate([road_to_beams(long_road["road_front"],
                                                             long_road["road_back"], travel),
                                              road_to_beams(short_road["road_front"],
                                                            short_road["road_back"], travel)]),
                               atol=1e-6)
    np.testing.assert_allclose(_beams_of_road(obs), viewed["beams"])
    angles = np.asarray(BEAM_ANGLES)
    nose = int(np.argmin(np.abs(angles + drift)))  # the bearing pointing at the nose
    travel_beam = int(np.argmin(np.abs(angles)))   # the direction of travel
    # the road runs past the range along the nose, and the beam down the travel
    # direction is cut at the road's margin 4 m to the side, 5.38 m out, reported
    # down the tenth metre ladder as 5.3 m
    assert viewed["beams"][nose] == pytest.approx(1.0)
    assert viewed["beams"][travel_beam] == pytest.approx(5.3 / LIDAR_MAX_DIST)
    # the newer frame's road ends at 20 m, so along the nose it reads that far
    assert viewed["beams"][N_BEAMS + nose] == pytest.approx(20.0 / LIDAR_MAX_DIST)
    student = PPO(PpoPolicy, env, policy_kwargs={"net_arch": [16]},
                  verbose=0, device=CPU)
    best, episodes = run_distillation(view, student, env, steps=300, train_freq=1,
                                     batch_size=32, lr=3e-3, memory=300,
                                     student_mix=1.0, log_every=150, device=CPU, seed=5)
    assert best is not None and episodes


class AiDrivenEnv(gym.Wrapper):
    """Stand-in for the env in AI mode: it takes the action it is sent but
    reports a fixed driver action in its infos, the way the env reads the built-in
    AI's pedals back off the electrics sensor."""

    def __init__(self, env, action):
        super().__init__(env)
        self.action = np.asarray(action, dtype=np.float32)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info = dict(info)
        info["applied_action"] = self.action
        return obs, reward, terminated, truncated, info


def test_the_game_ai_labels_the_steps_it_drives(tiny_env):
    """With no model file, the labels are the actions the built-in driver took."""
    th.manual_seed(7)
    np.random.seed(7)
    dim = tiny_env.action_space.shape[0]
    label = np.zeros(dim, dtype=np.float32)
    label[0], label[2], label[4] = 0.9, 0.1, 1.0   # steer, brake, gear
    env = DummyVecEnv([lambda: AiDrivenEnv(tiny_env, label)])
    teacher = NativeAiTeacher("route", dim)
    student = TD3(Td3Policy, env, policy_kwargs={"net_arch": [8]},
                  verbose=0, device=CPU)

    best, episodes = run_distillation(teacher, student, env, steps=600,
                                      train_freq=1, batch_size=64, lr=3e-3,
                                      memory=400, student_mix=0.0,
                                      log_every=200, device=CPU, seed=7,
                                      # the copied action is only checkable if the
                                      # deterministic actor stays out of the tanh's
                                      # saturated corners, which is what decay does
                                      weight_decay=1e-3)
    # the AI read back an action for the steps it drove, and the student copied
    # it; the steps where the vec env reset the episode carry no read-back
    assert teacher.labels > 0
    assert best is not None
    assert episodes
    predicted = student.predict(env.reset(), deterministic=True)[0][0]
    assert np.allclose(predicted, label, atol=0.15)


def test_the_ai_teacher_has_nothing_to_label_before_the_first_step(tiny_env):
    """Before the AI has driven, predict hands back an idle action and no label
    is recorded, so the loop never invents one."""
    dim = tiny_env.action_space.shape[0]
    label = np.linspace(0.0, 1.0, dim, dtype=np.float32)
    teacher = NativeAiTeacher("route", dim)
    assert teacher.labels == 0
    action, distribution = teacher.predict({}, deterministic=True)
    assert distribution is None
    np.testing.assert_array_equal(action, np.zeros(dim, dtype=np.float32))
    # an env that reports no read-back (the AI had not started yet) labels nothing
    assert teacher.label_after_step([{}]) is None
    assert teacher.labels == 0
    np.testing.assert_allclose(teacher.label_after_step([{"applied_action": label}]),
                               label)
    assert teacher.labels == 1


def test_online_init_adapts_to_the_model_layout(tmp_path, tiny_env):
    """A distilled model can be resumed online.

    SB3 only binds a model to an env with the observation space it was saved
    with, so an --init model's layout - beams or the BEV image, the route
    channels, the frame count - has to be built into the run. A layout the flags
    never mention is taken from the model; a flag that contradicts it stops the
    run with the flags that fit, instead of failing later inside SB3.
    """
    from types import SimpleNamespace

    from beamng_tech_env.wrappers import BeamsWrapper

    from train.commands.online import _match_init_layout
    from train.common import frame_stack, online_flags

    frames = 4
    model = TD3(Td3Policy,
                frame_stack(DummyVecEnv([lambda: BeamsWrapper(tiny_env)]), frames),
                policy_kwargs={"net_arch": [16]}, verbose=0, device=CPU)
    path = tmp_path / "distilled.zip"
    model.save(path)

    assert _match_init_layout(SimpleNamespace(init=str(path), algo="ppo"),
                             False, True, 1) == (True, True, frames, "full", False)

    # flags that contradict the model: stop, and say what the model needs
    with pytest.raises(SystemExit) as exc:
        _match_init_layout(SimpleNamespace(init=str(path), algo="ppo"),
                           False, False, 2)
    assert online_flags("ppo", use_beams=True, route_obs=True,
                        frames=frames) in str(exc.value)

    # a BEV model asked to run on the beams is the same contradiction the other
    # way round, and asking for nothing at all loads it unchanged
    bev_model = PPO(PpoPolicy, DummyVecEnv([lambda: tiny_env]),
                   policy_kwargs={"net_arch": [8]}, verbose=0, device=CPU)
    bev_path = tmp_path / "bev.zip"
    bev_model.save(bev_path)
    with pytest.raises(SystemExit) as exc:
        _match_init_layout(SimpleNamespace(init=str(bev_path), algo="ppo"),
                           True, True, 1)
    assert "--beams" in str(exc.value)
    assert _match_init_layout(SimpleNamespace(init=str(bev_path), algo="ppo"),
                              False, True, 1) == (False, True, 1, "full", False)


def test_an_init_model_with_the_road_channel_is_read_as_one(tmp_path, tiny_env):
    """A checkpoint trained with the road as geometry loads with --road-3d: the
    run picks the channel up from the model, and asking for beams the model never
    had stops with the flags that actually fit. Those flags can carry the beams
    alongside the road, since a beam now reads the road rather than the image."""
    from types import SimpleNamespace

    from beamng_tech_env.wrappers import Road3DWrapper

    from train.commands.online import _match_init_layout
    from train.common import online_flags

    model = PPO(PpoPolicy, DummyVecEnv([lambda: Road3DWrapper(tiny_env)]),
                policy_kwargs={"net_arch": [8]}, verbose=0, device=CPU)
    path = tmp_path / "road3d.zip"
    model.save(path)
    args = SimpleNamespace(init=str(path), algo="ppo")

    assert _match_init_layout(args, False, True, 1) == (False, True, 1, "full", True)
    with pytest.raises(SystemExit) as exc:
        _match_init_layout(args, True, True, 1)
    assert "--road-3d" in str(exc.value)
    assert "--beams" in online_flags("ppo", use_beams=True, road3d=True)
    assert "--lidar-beams" in online_flags("ppo", use_beams=True, road3d=True,
                                           lidar_beams=True)
