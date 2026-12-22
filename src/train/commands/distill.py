"""Distil a saved policy into a smaller one, in the live game.

``train.py distill --teacher <model.zip>`` loads a teacher, drives the game,
and trains a student policy on the teacher's actions: every step the teacher
labels the current observation with the action it would take, and the student
copies it. That is behavior cloning, the same objective ``offline`` uses on
recorded human data - a stochastic student (PPO) maximises the log-likelihood
of the teacher's action, a deterministic one (TD3) regresses onto it (MSE).

``--teacher ai`` skips the model file and uses the game's own built-in driver
as the teacher: the env is created in AI mode, the car is handed to BeamNG's
AI, and the label for every step is the pedal input that driver was applying,
read back off the electrics sensor (``info["applied_action"]``, the same
channel the data collector records for a human or AI episode). The built-in AI
steers whatever the loop sends, so the student can never visit its own states
with this teacher - the labels are plain imitation of the game's driving. See
``--ai-mode`` for which AI mode drives.

The two models do not have to be the same algorithm or the same size. The
labels are plain actions in the shared action space, so a TD3 teacher distils
into a PPO student and the other way round; nothing is weight-transfer, only
behaviour, which is what makes the cross-type case work at all. ``--arch`` sets
the student's MLP widths (default: the teacher's own), so ``--arch 32`` turns a
128-wide policy into a 32-wide one that behaves like it.

By default the *student* drives and the teacher labels whatever states the
student reaches (DAgger). That is the point of doing it online: plain cloning
only ever covers the states the teacher visited, so a distilled policy has no
answer for the mistakes the student makes on its own and drifts as soon as it
drives by itself. ``--student-mix 0`` lets the teacher drive instead, which is
just imitation of the teacher's trajectories. With ``--teacher ai`` the game's
AI is always at the wheel, so the student never drives and the mix is ignored.

Each model observes through one of the env's layouts: the LiDAR BEV image plus
the route channels (the one SB3 runs a CNN over), the 20 derived ultrasonic
beams, or the road as geometry. ``--dest-obs beams`` / ``--dest-obs bev`` /
``--dest-obs road3d`` picks the student's
(default: the teacher's own layout, so an ordinary distillation keeps the same
observation). The teacher's layout is read from its zip and the observation is
re-expressed for it - a beams-only teacher gets the beams derived from the BEV
the student is looking at, and for a student cut to part of the BEV the beams of
the rear arc come from the rear-beam channel the cut keeps. The labels are
actions, so a beams-only teacher can distil into a convolutional student that
never saw the beams, and the other way round.

The student is saved under
``models/<STUDENT_ALGO>/<run>/`` like any online run, so ``train.py online
--algo <student>`` picks it up afterwards for RL fine-tuning.
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import torch as th
from beamng_tech_env.core.constants import N_BEAMS, N_REAR_BEAMS, REAR_BEAMS
from beamng_tech_env.wrappers import (
    bev_to_beams,
    bev_to_road,
    road_beams_of,
    road_to_beams,
    travel_direction,
)
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.logger import configure

from train.common import (
    ALGOS,
    DEFAULT_WEIGHT_DECAY,
    action_target,
    bev_policy_kwargs,
    detect_algo,
    domain_action,
    infer_frames,
    model_obs_space,
    online_flags,
)

# the literal accepted for --teacher to mean "the game's own AI" instead of a
# model path
AI_TEACHER = "ai"
AI_MODES = ("route", "random", "span", "traffic")
# the student's net when the teacher has no architecture to copy (the built-in
# AI has none): SB3's own default widths
DEFAULT_DISTILL_ARCH = [64, 64]


class NativeAiTeacher:
    """The game's built-in AI as a teacher: no model file, no weights.

    The env is created in AI mode, so the built-in driver controls the car and
    the env sends no control of its own; it reads the driver's pedals back off
    the electrics sensor every step and puts them in ``info["applied_action"]``
    (the read-back the data collector records for human and AI episodes).
    ``label_after_step`` takes that action as the label for the transition just
    driven, which is the one the student is trained on.
    """

    def __init__(self, mode: str = "route", action_dim: int = 0):
        self.mode = mode
        self.action_dim = int(action_dim)
        self.labels = 0
        self._idle = np.zeros(self.action_dim, dtype=np.float32)
        self._latest = None

    def label_after_step(self, infos):
        """The action the built-in AI commanded on the tick just taken, or None
        when the env reported none (a step before the AI has started driving)."""
        for info in infos:
            action = info.get("applied_action")
            if action is not None:
                self._latest = np.asarray(action, dtype=np.float32)
                self.labels += 1
                return self._latest
        return None

    def predict(self, observation, state=None, episode_start=None,
                deterministic=False):
        """The AI's most recent action.

        Only used to drive the game when the student is not driving, and in AI
        mode the env ignores whatever it is sent, so this is the idle action
        until the first label arrives."""
        return self._latest if self._latest is not None else self._idle, None


def _mlp_widths(model) -> list[int]:
    """The hidden MLP widths of a loaded SB3 policy.

    SB3 stores no architecture in the zip, and the networks are laid out
    differently per algorithm (TD3: an actor and a critic, PPO: an MlpExtractor
    with a policy net and a value net), so read the policy net directly and drop
    its action head, the Linear that outputs the action dimension.
    """
    policy = model.policy
    extractor = getattr(policy, "mlp_extractor", None)
    if extractor is not None:
        net = extractor.policy_net
    else:
        actor = getattr(policy, "actor", policy)
        net = next((child for child in actor.children()
                    if isinstance(child, th.nn.Sequential)), None)
    if net is None:
        return []
    action_dim = int(model.action_space.shape[0])
    linear = [layer for layer in net if isinstance(layer, th.nn.Linear)]
    if linear and linear[-1].out_features == action_dim:
        linear = linear[:-1]
    return [int(layer.out_features) for layer in linear]


def _param_count(model) -> int:
    """Number of trainable parameters in the policy networks."""
    return sum(p.numel() for p in model.policy.parameters())


def _clip(action, space) -> np.ndarray:
    """Keep an action inside the env's bounds (SB3 clips its own predictions,
    but a hand-computed drive action has to be clipped by us)."""
    return np.clip(np.asarray(action, dtype=np.float32), space.low, space.high)


def _obs_to_tensor(obs, device: str):
    if isinstance(obs, dict):
        return {key: th.as_tensor(value, dtype=th.float32, device=device)
                for key, value in obs.items()}
    return th.as_tensor(obs, dtype=th.float32, device=device)


def _clone_step(policy, observations, labels, stochastic: bool, optimizer):
    """One behavior-cloning gradient step of ``policy`` towards ``labels``.

    ``labels`` are env-domain actions: the ones the teacher would have sent to
    the game. A squashed policy (TD3) has to be trained on their tanh-domain
    values, and the agreement is reported in the units the game sees, so cloning
    a PPO teacher into a TD3 student (or the other way round) lands the student
    on the same actions instead of drifting them to the midpoint of the action
    bounds. Returns ``(loss, rmse)``: the cloning objective (negative
    log-likelihood for a Gaussian policy, MSE for a deterministic one) and the
    gap between what the student would command and what the teacher commanded.
    """
    policy.set_training_mode(True)
    target = action_target(policy, labels)
    if stochastic:
        distribution = policy.get_distribution(observations)
        loss = -distribution.log_prob(target).mean()
        predicted = distribution.mode()
    else:
        predicted = policy.forward(observations, deterministic=True)
        loss = th.nn.functional.mse_loss(predicted, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    gap = domain_action(policy, predicted) - labels
    rmse = float(th.sqrt((gap ** 2).mean()).detach())
    return float(loss.detach()), rmse


def run_distillation(teacher, student, env, *, steps: int, train_freq: int,
                     batch_size: int, lr: float, memory: int, student_mix: float,
                     log_every: int, device: str, log_dir: Path | None = None,
                     best_path: Path | None = None, seed: int | None = None,
                     weight_decay: float = DEFAULT_WEIGHT_DECAY):
    """Drive ``env`` for ``steps`` steps, let the teacher label every state, and
    train the student on those labels.

    Labels accumulate in a rolling CPU replay buffer (the game produces a few
    transitions a second, far fewer than an offline dataset holds), and every
    ``train_freq`` env steps a batch of it is cloned into the student. Returns
    the best agreement RMSE seen (student versus teacher) and the list of the
    episode rewards the driven episodes collected.
    """
    policy = student.policy
    stochastic = hasattr(policy, "get_distribution")
    # a teacher that drives the game itself (the built-in AI) labels the step it
    # just took rather than predicting one from the observation, so the label is
    # read out of the env's infos after every step
    label_after_step = getattr(teacher, "label_after_step", None)
    # a deterministic student (TD3) has a tanh actor that can be driven into the
    # saturated corner where its gradient is exactly zero; decay pulls it back
    optimizer = th.optim.Adam(policy.parameters(), lr=lr,
                             weight_decay=0.0 if stochastic else weight_decay)
    buffer = DictReplayBuffer(memory, env.observation_space, env.action_space,
                             device="cpu")
    logger = configure(str(log_dir), ["csv", "tensorboard"]) if log_dir else None
    rng = np.random.default_rng(seed)

    best_rmse = None
    episodes = []
    episode_reward = 0.0
    agreement = []
    obs = env.reset()

    for step in range(1, steps + 1):
        # SB3's predict returns (action, action_distribution); only the action
        # is a label
        label, _ = teacher.predict(obs, deterministic=True)
        label = _clip(label, env.action_space)
        if student_mix > 0 and rng.random() < student_mix:
            drive, _ = student.predict(obs, deterministic=False)
            drive = _clip(drive, env.action_space)
        else:
            drive = label

        next_obs, reward, dones, infos = env.step(drive)
        if label_after_step is not None:
            step_label = label_after_step(infos)
            if step_label is not None:
                label = _clip(step_label, env.action_space)
        episode_reward += float(np.sum(reward))
        buffer.add(
            obs=obs,
            next_obs=next_obs,
            action=label,
            reward=np.asarray(reward, dtype=np.float32),
            done=np.asarray(dones, dtype=np.float32),
            infos=[{"TimeLimit.truncated": bool(info.get("TimeLimit.truncated"))
                    for info in infos}],
        )
        obs = next_obs
        if np.any(dones):
            episodes.append(episode_reward)
            episode_reward = 0.0

        if step % train_freq == 0 and buffer.size() > 0:
            batch = buffer.sample(min(batch_size, buffer.size()))
            observations = _obs_to_tensor(batch.observations, device)
            labels = batch.actions.to(device)
            loss, rmse = _clone_step(policy, observations, labels, stochastic, optimizer)
            agreement.append(rmse)

            if logger is not None:
                logger.record("distill/teacher_agreement_rmse", rmse)
                logger.record("distill/clone_loss", loss)
                logger.record("distill/buffer_size", buffer.size())
                logger.dump(step)

            if best_rmse is None or rmse < best_rmse:
                best_rmse = rmse
                if best_path is not None:
                    best_path.parent.mkdir(parents=True, exist_ok=True)
                    student.save(best_path)

            if step % log_every == 0:
                recent = float(np.mean(agreement[-log_every:]))
                mean_episode = float(np.mean(episodes)) if episodes else 0.0
                print(f"[distill] step {step:7d}/{steps}  agreement rmse={recent:.4f}"
                      f"  episodes={len(episodes)}  mean episode reward={mean_episode:.1f}")

    return best_rmse, episodes


def _beams_of_stack(bev, rear=None) -> np.ndarray:
    """The beams of a frame-stacked observation, in the shape a beams model expects.

    Every frame of the stacked image gives its own 20 beams, concatenated oldest
    frame first - the same order SB3's VecFrameStack puts the frames of a stacked
    beams channel in. A frame that is all zeros is padding (the start of an
    episode, where the stack has no history yet), and SB3 pads those with zeros,
    so their beams are 0 rather than the "nothing in range" value an empty grid
    would otherwise give.

    ``rear``: the rear-beam channel of a student cut to part of the BEV (see
    :class:`BEVCropWrapper`), frame by frame like the image. The cut image keeps
    no ground behind the car, so the beams of the rear arc are taken from that
    channel instead of from the image; the front beams are still read off the
    part of the grid the student is given.
    """
    frames = np.asarray(bev)
    frames = frames.reshape(-1, *frames.shape[-2:])
    beams = np.asarray(bev_to_beams(frames)).reshape(-1, N_BEAMS)
    if rear is not None:
        rear = np.asarray(rear).reshape(-1, N_REAR_BEAMS)
        beams[:, REAR_BEAMS] = rear
    if frames.shape[0] > 1:
        beams[~frames.any(axis=(-1, -2))] = 0.0
    return beams.reshape(-1).astype(np.float32)


def _beams_of_observation(observation) -> np.ndarray:
    """The beams of a frame-stacked observation, flat like a beams model wants.

    They are read off the road the route runs on: the corridor the env paints on
    each frame's BEV is that road, so its footprint gives the distance at which
    every bearing leaves it. A student cut to part of the BEV keeps the rear arc of
    the beams as its own channel (see BEVCropWrapper), so those readings are taken
    from it rather than off the cropped grid. A frame the stack has no history for
    carries no image at all, and gets no beams, exactly as the raster reading does.
    """
    image = np.asarray(observation["bev"])
    frames = image.reshape(-1, image.shape[-2], image.shape[-1])
    road = bev_to_road(observation["bev"], observation.get("drift_angle"),
                       observation.get("airspeed"), observation.get("gear"))
    beams = np.asarray(road_beams_of(road)).reshape(-1, N_BEAMS)
    rear = observation.get("rear_beams")
    if rear is not None:
        beams[:, REAR_BEAMS] = np.asarray(rear).reshape(-1, N_REAR_BEAMS)
    beams[~frames.any(axis=(-1, -2))] = 0.0
    return beams.reshape(-1).astype(np.float32)


def _beams_of_road(observation) -> np.ndarray:
    """The beams of a frame-stacked road observation, flat like a beams model wants.

    Each of the two road channels carries its frames along the last axis, three
    numbers per waypoint each, so both are split back into frames, the two sides of
    each frame are joined into the road's footprint, and the readings are laid out
    oldest frame first - the order SB3's VecFrameStack puts the frames of a stacked
    beams channel in. The bearings start at the direction the car is travelling,
    exactly as they do for the beams the env measures off the LiDAR, so
    ``observation`` supplies the drift angle that turns the car's nose into that
    direction.
    """
    front = np.asarray(observation["road_front"])
    back = np.asarray(observation["road_back"])
    frames = max(front.shape[-1] // 3, 1)
    travel = travel_direction(observation) if observation is not None else None
    return np.concatenate([road_to_beams(front[..., 3 * i:3 * i + 3],
                                        back[..., 3 * i:3 * i + 3], travel)
                           for i in range(frames)]).astype(np.float32)


class _TeacherView:
    """The teacher, fed the observation in the layout it was trained on.

    The env is built in the student's layout, so the two can differ: the
    teacher's own channels are taken straight from the observation, and the 20
    beams are derived from the BEV the student is looking at. SB3's
    CombinedExtractor looks up one feature extractor per key, so an unfiltered
    observation would raise - this is what lets a beams-only teacher label the
    states a convolutional student drives.
    """

    def __init__(self, model, env_space, lidar_beams: bool = False):
        self.model = model
        self.space = model.observation_space
        self.lidar_beams = bool(lidar_beams)
        # the beams are rebuilt from the road the student is driving on, or from
        # the BEV image when --lidar-beams asks for the LiDAR reading; the rear
        # arc of a cut image only comes off that image
        derivable = {"beams"} if "road_front" in env_space.spaces else set()
        if "bev" in env_space.spaces:
            derivable |= {"beams", "rear_beams"}
        missing = set(self.space.spaces) - set(env_space.spaces) - derivable
        if missing:
            hint = ("--dest-obs road3d" if _layout_name(self.space) == "road3d"
                else "--dest-obs beams or --dest-obs bev")
            raise SystemExit(
                f"the teacher observes {sorted(missing)} but the student's "
                f"observation carries none of them and nothing they can be "
                f"rebuilt from; match the layouts with {hint}"
            )

    def _view(self, observation):
        if not isinstance(observation, dict):
            return observation
        viewed = {}
        for key, space in self.space.spaces.items():
            if key in observation:
                viewed[key] = observation[key]
            elif key == "beams" and "bev" in observation:
                viewed[key] = (_beams_of_stack(observation["bev"],
                                             observation.get("rear_beams"))
                               if self.lidar_beams
                               else _beams_of_observation(observation))
            elif key == "beams" and "road_front" in observation:
                viewed[key] = _beams_of_road(observation)
        return viewed

    def predict(self, observation, state=None, episode_start=None,
                deterministic=False):
        return self.model.predict(self._view(observation), state, episode_start,
                                  deterministic)

    def __getattr__(self, name):
        return getattr(self.model, name)


def _check_layout_pair(teacher_space, dest_obs: str, teacher_path) -> None:
    """Stop a distillation whose teacher cannot be fed from the student's layout.

    Channels are interchangeable where one can be rebuilt from the other: the beams
    come off the BEV image the env already builds, and off the road's footprint
    when the student carries the road as geometry. The BEV image itself is a height
    map of what the LiDAR saw, which neither a beam reading nor a chain of margin
    points can give back.
    """
    if teacher_space is None:
        return
    teacher_layout = _layout_name(teacher_space)
    if teacher_layout == dest_obs:
        return
    if dest_obs == "road3d" and "bev" in teacher_space.spaces:
        raise SystemExit(
            f"{teacher_path} observes the BEV image, and a road-geometry student "
            "has no image to hand it: the margin points say where the road is, not "
            "what the LiDAR returned. Train the teacher on beams (--beams), whose "
            "readings can be taken off the road's footprint, or distil into a "
            "student that keeps the image with --dest-obs bev."
        )
    if teacher_layout == "road3d":
        raise SystemExit(
            f"{teacher_path} observes the road as geometry, but this run trains "
            f"the student on {dest_obs}: the margin points cannot be derived from "
            "a BEV picture or a beam reading, so teach with --dest-obs road3d"
        )


def _teacher_view(model, env_space, lidar_beams: bool = False):
    """The teacher as the distillation loop should see it: the model itself when
    it already observes exactly what the env produces, otherwise an adapter."""
    if set(model.observation_space.spaces) == set(env_space.spaces):
        return model
    return _TeacherView(model, env_space, lidar_beams)


def _layout_name(space) -> str:
    """The observation layout a space is: "road3d", "beams" or "bev"."""
    spaces = getattr(space, "spaces", {})
    if "road_front" in spaces:
        return "road3d"
    return "beams" if "beams" in spaces else "bev"


def _dest_layout(teacher_space, dest_obs: str | None) -> str:
    """Which observation the student is trained on: "beams", "bev" or "road3d".

    Unspecified means the teacher's own layout, so a plain distillation copies a
    model into a smaller one of the same shape; naming it explicitly is how a
    beams-only teacher trains a convolutional student, or the other way round. A
    teacher that observes the road as geometry can only be copied into a student
    that observes it the same way, since those margin points come from the road
    network rather than from anything a beam or a BEV pixel shows. A teacher with
    no saved space at all (the game's built-in AI) has no layout of its own, so
    the BEV image is used unless it is named.
    """
    if dest_obs is not None:
        return dest_obs
    if teacher_space is None:
        return "bev"
    return _layout_name(teacher_space)


def _build_env(teacher_space, dest_obs: str, debug_window: bool, log_dir: Path,
               distance_cap_kmh: float | None = None, route_random: bool = True,
               idle_spawn_chance: float | None = None, ai_mode: str | None = None,
               ai_speed: float | None = None, ai_aggression: float = 0.3,
               route_obs: bool | None = None, frames: int | None = None,
               bev_crop: str = "full", route_walk: bool = False,
               off_road_termination: bool = True, off_road_mult: float | None = None,
               road3d: bool = False, lidar_beams: bool = False):
    """The game env in the student's layout - the 20 beams, or the BEV image -
    as a vec env SB3 can consume.

    The frame count is the teacher's (read off its saved space), so both models
    are driven over the same states with the same history; an AI teacher has no
    saved space, so ``frames`` is used (1 by default). ``bev_crop`` hands the
    student only part of the BEV image ("half" its forward half, "quarter" that
    half cut to its middle columns). Each episode is
    routed between pins dropped on the road network (route_random) so the
    student is labelled on many different routes instead of the one the farthest
    pin always gives; --fixed-route plans every episode to that farthest pin.
    ``route_walk`` builds each episode's route by walking connected road sections
    from the spawn, turning left or right at every junction and carrying straight
    on where no turn is open, until ROUTE_WALK_LENGTH (1800 m) of road is covered,
    and shows the game the stretch of road ahead of the car. ``ai_mode`` hands the
    car to the game's built-in AI, which is what makes it the teacher.
    ``off_road_termination`` is False when the student is allowed to drive off the
    road it is meant to drive without the episode ending, and ``off_road_mult`` is
    what such a step keeps of its driving reward (0, nothing, by default); a
    damage penalty is charged whatever that says.
    """
    import beamng_tech_env  # noqa: F401  (registers the env id)
    import gymnasium as gym
    from beamng_tech_env.wrappers import (
        BeamsWrapper,
        BEVCropWrapper,
        Road3DWrapper,
        RouteObsWrapper,
    )
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from train.common import frame_stack

    env = gym.make("beamng_tech_env/BeamNGTech-v0.39", render_mode="human",
                   distance_cap_kmh=distance_cap_kmh,
                   route_random=route_random,
                   idle_spawn_chance=idle_spawn_chance,
                   route_walk=route_walk,
                   off_road_termination=off_road_termination,
                   off_road_mult=off_road_mult,
                   **({"ai_mode": ai_mode, "ai_speed": ai_speed,
                       "ai_aggression": ai_aggression} if ai_mode else {}))
    if route_obs is None:
        # a saved teacher that observes the route channels means the env has to
        # produce them; an AI teacher has no space to read, so it drives with
        # them
        route_obs = "attack" in teacher_space.spaces if teacher_space else True
    if route_obs:
        env = RouteObsWrapper(env)
    if dest_obs == "beams":
        env = BeamsWrapper(env, lidar=lidar_beams)
    if bev_crop != "full" and dest_obs == "bev":
        env = BEVCropWrapper(env, bev_crop, lidar=lidar_beams)
    if road3d:
        # the road the route runs on, as the chain of quads its margin points
        # make in the car's frame, and the 3D view in the window
        env = Road3DWrapper(env)
    # the teacher's own history depth: stacking multiplies one axis of every
    # channel by the frame count, so it is readable off its saved space
    if teacher_space is not None:
        frames = infer_frames(teacher_space, env.observation_space)
    else:
        frames = max(int(frames or 1), 1)
    env = Monitor(env, filename=str(log_dir / "monitor.csv"))
    if debug_window:
        from beamng_tech_env.debug import DebugWindowWrapper
        # a teacher that reads beams makes the derived rays worth drawing even for
        # a student carried on the road as geometry; otherwise 3D mode shows only
        # the road
        env = DebugWindowWrapper(
            env, show_beams="beams" in getattr(teacher_space, "spaces", {}))
    return frame_stack(DummyVecEnv([lambda: env]), frames), frames, route_obs


def cmd_distill(args) -> None:
    uses_game_ai = args.teacher.strip().lower() == AI_TEACHER
    if uses_game_ai:
        # the built-in AI has no weights and no saved observation space: the
        # student's layout and width have to come from the command line
        teacher_path = None
        teacher_model = None
        teacher_space = None
    else:
        teacher_path = Path(args.teacher)
        if not teacher_path.is_file():
            raise SystemExit(f"no teacher model at {teacher_path}")
        teacher_model, _ = detect_algo(teacher_path)
        teacher_space = model_obs_space(teacher_path)
        if teacher_space is None:
            raise SystemExit(f"cannot read the observation space of {teacher_path}")

    run_id = datetime.now().strftime("%Y.%m.%d-%H.%M")
    models_dir = Path(f"models/{args.algo.upper()}/{run_id}")
    log_dir = Path(f"logs/{args.algo.upper()}/{run_id}")
    models_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    dest_obs = _dest_layout(teacher_space, args.dest_obs)
    road3d = args.road_3d or dest_obs == "road3d"
    lidar_beams = bool(args.lidar_beams) and not road3d
    if road3d and args.lidar_beams:
        # the road as geometry means no LiDAR picture is built at all, so the
        # opt-in reading has nothing to measure
        print("note: --road-3d builds no LiDAR picture, so --lidar-beams has "
              "nothing to read: the beams come off the road's margin points")
    if args.road_3d and dest_obs != "road3d":
        # the road channel takes the raster out of the observation outright, so a
        # --road-3d student cannot be a beams or BEV one at the same time
        print(f"note: --road-3d replaces --dest-obs {dest_obs}: the student "
              "observes the road as geometry")
        dest_obs = "road3d"
    _check_layout_pair(teacher_space, dest_obs, teacher_path)
    bev_crop = ("quarter" if args.quarter_bev
                else "half" if args.half_bev else "full")
    if bev_crop != "full" and dest_obs in ("beams", "road3d"):
        print(f"note: --{bev_crop}-bev has no effect on a {dest_obs} student: "
              "there is no BEV image in its observation")
        bev_crop = "full"
    if args.init:
        init_space = model_obs_space(args.init)
        if init_space is not None and _layout_name(init_space) != dest_obs:
            raise SystemExit(
                f"{args.init} observes {_layout_name(init_space)}, but this run "
                f"trains a student on {dest_obs}: pass --dest-obs "
                f"{_layout_name(init_space)} or leave --init out"
            )
    env, frames, route_obs = _build_env(
        teacher_space, dest_obs, args.debug_window, log_dir,
        args.distance_cap_kmh, route_random=not args.fixed_route,
        idle_spawn_chance=args.idle_spawn_chance,
        route_walk=args.route_walk,
        off_road_termination=not args.no_off_road_termination,
        off_road_mult=args.off_road_mult,
        ai_mode=args.ai_mode if uses_game_ai else None,
        ai_speed=args.ai_speed,
        ai_aggression=args.ai_aggression,
        route_obs=False if (uses_game_ai and args.no_route_obs) else None,
        frames=args.frames, bev_crop=bev_crop, road3d=road3d,
        lidar_beams=lidar_beams)
    env_space = env.observation_space

    if uses_game_ai:
        print(f"Teacher: the game's built-in AI (mode {args.ai_mode})")
        if args.student_mix > 0:
            # in AI mode the env sends no control at all, so the student's
            # action never reaches the car and DAgger is not possible
            print("note: the game's AI drives the car, so --student-mix has no "
                  "effect: every label comes from a state the AI chose")
        teacher = NativeAiTeacher(args.ai_mode, env.action_space.shape[0])
    else:
        print(f"Teacher: {teacher_model.__name__} from {teacher_path}")
        # SB3 refuses to bind a model to an env whose observation space differs
        # from the one saved in its zip, so a teacher observing a different
        # layout is loaded without an env and re-expressed by _teacher_view
        teacher = teacher_model.load(teacher_path, verbose=0, device=args.device)
        teacher = _teacher_view(teacher, env_space, lidar_beams)
    student_model, student_policy = ALGOS[args.algo]
    arch = args.arch or (_mlp_widths(teacher) if not uses_game_ai
                         else DEFAULT_DISTILL_ARCH)
    print(f"Student: {student_model.__name__} net_arch={arch}")

    policy_kwargs = {"net_arch": arch}
    # a student looking at a cut-down BEV needs a CNN sized to that grid
    policy_kwargs.update(bev_policy_kwargs(env_space))
    if args.algo == "ppo" and args.student_std:
        # a distilled policy should not wander: the exploration std of the
        # fresh student is what it drives the game with before it has learned
        policy_kwargs["log_std_init"] = float(np.log(args.student_std))
    if args.init:
        student = student_model.load(args.init, env=env, verbose=0, device=args.device)
        print(f"Student initialised from {args.init}")
    else:
        student = student_model(student_policy, env, policy_kwargs=policy_kwargs,
                                verbose=0, device=args.device)

    if args.algo == "td3" and args.student_std > 0:
        # TD3 has no distribution to explore with; its noise is what makes the
        # student visit states it would not reach with the copied policy
        from stable_baselines3.common.noise import NormalActionNoise
        dim = env.action_space.shape
        student.action_noise = NormalActionNoise(mean=np.zeros(dim),
                                                sigma=np.full(dim, args.student_std))

    if uses_game_ai:
        print(f"Student has {_param_count(student)} parameters, taught by the "
              "game's own driver")
    else:
        teacher_params, student_params = _param_count(teacher), _param_count(student)
        print(f"Distilling {teacher_params} parameters into {student_params}")
    student_layout = {"road3d": "the road as geometry",
                      "beams": "the beams",
                      "bev": "the BEV image"}[dest_obs]
    if uses_game_ai:
        print(f"Student observes {student_layout} ({dest_obs}); the game's AI "
              "has no observation of its own, it just drives")
    else:
        teacher_layout = _layout_name(teacher_space)
        print(f"Student observes {student_layout} ({dest_obs}), the teacher "
              f"{teacher_layout}")
        if teacher_layout != dest_obs:
            if teacher_layout == "beams" and dest_obs == "road3d":
                print("The teacher's beams are read off the road's footprint, so "
                      "its labels follow the road rather than whatever stands "
                      "beside it")
            else:
                print("The teacher's channels are re-derived from the student's "
                      "observation, so its labels stay valid")

    out = Path(args.out) if args.out else models_dir / "last_model.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    best_path = models_dir / "best_model.zip"

    print(f"Driving the game for {args.steps} steps, cloning every step into the student")
    try:
        best_rmse, episodes = run_distillation(
            teacher, student, env,
            steps=args.steps, train_freq=args.train_freq, batch_size=args.batch_size,
            lr=args.lr, memory=args.memory, student_mix=args.student_mix,
            log_every=args.log_every, device=args.device, log_dir=log_dir,
            best_path=best_path, seed=args.seed, weight_decay=args.weight_decay)
        if uses_game_ai:
            print(f"{teacher.labels} of the {args.steps} steps carried an action "
                "read back from the game's driver")
    except KeyboardInterrupt:
        print("[distill] interrupted")
        student.save(out)
        print(f"saved distilled model -> {out}")
        return
    finally:
        env.close()

    student.save(out)
    print(f"saved distilled model -> {out}")
    if best_path.is_file():
        print(f"best agreement so far -> {best_path} (rmse {best_rmse:.4f}, "
              f"{len(episodes)} episodes driven)")
    print(f"continue with: python train.py online "
          f"{online_flags(args.algo, dest_obs == 'beams', route_obs, frames,
                          bev_crop, road3d)}")
