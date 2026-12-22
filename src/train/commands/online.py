"""Online training against the live game (PPO or TD3).

The observation is the env's float channels plus the LiDAR BEV image and the
route channels (attack/turn/speed, via RouteObsWrapper - the default);
``--beams`` swaps the BEV image for 20 derived ultrasonic beams;
``--no-route-obs`` drops
the route channels, and ``--frames N`` gives the policy N frames of every
channel, sampled at the growth-rate offsets back from the current step (0, 1,
2, 3, 5, 8 ...) rather than the last N consecutive steps, at the vec-env layer.
``--distance-cap-kmh`` limits the route-progress reward to the metres a step
covers at that speed (default 50 kph), so speeding past it earns nothing extra.

``train.py online``: resumes automatically from the newest checkpoint under
``models/<ALGO>/``, and saves the latest weights on interrupt or when the run
completes normally. ``--algo td3`` switches to off-policy TD3 (replay buffer,
deterministic policy, exploration via ``--action-noise``); ``--init`` starts
from a saved model (e.g. a BC warm start) and builds the env in that model's own
observation layout, so a distilled student can be resumed without repeating its
``--beams``/``--frames``.

``--endpoints host:port,...`` trains against N game hosts in parallel (a
vector env with one ZeroMQ client sub-env per host; each host runs
``host_game.py``, which owns the game and the tcom loop). Eval reuses the
training sub-envs (round-robin over the hosts, with the env's special eval
reset); replays and the debug window are single-game features and are skipped
in that mode.
"""
from datetime import datetime
from pathlib import Path

# Importing the package registers the env id used by gym.make below.
import beamng_tech_env  # noqa: F401
import gymnasium as gym
import numpy as np
from beamng_tech_env.core.constants import (
    DEFAULT_STEERING_WHEEL_LOCK,
    STEERING_AXES,
    pedals_from_action,
    steering_position_from_action,
)
from beamng_tech_env.wrappers import BeamsWrapper, BEVCropWrapper, Road3DWrapper, RouteObsWrapper
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

from train.common import (
    ALGOS,
    REPLAY_PREFIX,
    ResumeFrom,
    _model_action_dim,
    apply_weight_decay,
    bev_policy_kwargs,
    find_latest_model,
    frame_stack,
    model_obs_space,
    observation_layout,
    online_flags,
)


def _bev_frame(bev) -> np.ndarray:
    """The newest BEV grid as a single-channel (1, H, W) image for TensorBoard.

    The BEV can arrive batched (one grid per game) and, with --frames, stacked
    along its channel axis; in both cases the newest grid is the last entry. The
    remaining grid gets its channel dimension back, because add_image expects a
    CHW array and fails on a bare (H, W) one.
    """
    arr = np.asarray(bev)
    while arr.ndim > 2:
        arr = arr[-1]
    return arr[None, ...]


class RewardComponentsCallback(BaseCallback):
    """Log the env's per-step reward components to TensorBoard.

    The env reports each reward term (drift/dmg/slow/fast) in ``info`` every
    step; this writes them as ``reward/*`` scalars so you can see *why* the
    total reward moves, not just that it moved.

    With ``record_replays`` it also drives the game's native replay system:
    each training episode is captured to a ``.rpl`` file, and at the end of
    the episode the replay path and the spawn point are written to
    TensorBoard as text, so the dashboard links the two.
    """

    def __init__(self, env, verbose=0, record_replays=False, replay_prefix="drift"):
        super().__init__(verbose)
        self._is_vec = isinstance(env, gym.vector.VectorEnv)
        if self._is_vec:
            self.env = env
        else:
            # gym.make wraps the env in OrderEnforcing/PassiveEnvChecker; the
            # raw env (which stores reward components in _last_info) sits at
            # the bottom of that .env chain, so walk down to it
            while hasattr(env, "env"):
                env = env.env
            self.env = env
        self._tb_writer = None
        # True until the first on_step; flags the first step of an episode
        self._prev_done = True
        # native replay recording (optional): one .rpl per training episode;
        # single-env only, because the per-sub-env beamng clients are not
        # reachable through the vector env
        self._record_replays = record_replays and not self._is_vec
        self._replay_recorder = None
        self._replay_index = 0
        self._current_replay = None
        if self._record_replays:
            from data.replay import BeamNGReplayRecorder
            # beamng only exists after the first reset, so resolve it lazily
            self._replay_recorder = BeamNGReplayRecorder(
                lambda: getattr(self.env, "beamng", None), prefix=replay_prefix)

    def _log_episode_summary(self, replay_path, step) -> None:
        """Write the episode's spawn point (and replay path, if any) as text."""
        writer = self._tb_writer
        if writer is None:
            return
        reset_pos = getattr(self.env, "_reset_pos", None)
        reset_spawn = getattr(self.env, "_reset_spawn", "") or ""
        if reset_pos is not None:
            x, y, z = (float(v) for v in reset_pos)
            spawn_text = f"{reset_spawn} at ({x:.1f}, {y:.1f}, {z:.1f})"
        else:
            spawn_text = reset_spawn or "unknown"
        writer.add_text("episode/spawn", spawn_text, step)
        if replay_path:
            writer.add_text("episode/replay", replay_path, step)

    def _log_actions(self, step) -> None:
        """Log what the policy commanded this step, steering especially.

        SB3 clips continuous actions to the action space bounds, so a policy
        that drives both steering axes to 1.0 saturates the pair, and with no
        winner the wheel is centred. The two axes and the magnitude the winner
        carries make that visible in TensorBoard alongside the decoded wheel
        angle; the observed wheel angle next to them shows whether the command
        actually reached the car.
        """
        actions = self.locals.get("clipped_actions")
        if actions is None:
            actions = self.locals.get("actions")
        if actions is None:
            return
        lock = getattr(self.env, "steering_wheel_lock", None) or DEFAULT_STEERING_WHEEL_LOCK
        decoded, lefts, rights, ratios = [], [], [], []
        for action in np.asarray(actions, float):
            left, right = action[:STEERING_AXES]
            deg = steering_position_from_action(action[:STEERING_AXES], lock)
            decoded.append(deg)
            lefts.append(float(left))
            rights.append(float(right))
            ratios.append(abs(deg) / lock)
        self._tb_writer.add_scalar("action/steering_deg", float(np.mean(decoded)), step)
        self._tb_writer.add_scalar("action/steering_left", float(np.mean(lefts)), step)
        self._tb_writer.add_scalar("action/steering_right", float(np.mean(rights)), step)
        self._tb_writer.add_scalar("action/steering_ratio", float(np.mean(ratios)), step)
        self._tb_writer.add_scalar("action/steering_full_left",
                                   float(np.mean([d <= -0.9 * lock for d in decoded])), step)
        self._tb_writer.add_scalar("action/steering_full_right",
                                   float(np.mean([d >= 0.9 * lock for d in decoded])), step)
        # the pedals the exclusive-pedal rule leaves standing: the gear channel
        # is the throttle, so a parking brake above it means no drive at all, and
        # the fraction of steps where that happens is the handbrake-stuck signal
        pedals = [pedals_from_action(action) for action in np.asarray(actions, float)]
        self._tb_writer.add_scalar("action/throttle", float(np.mean([p[0] for p in pedals])), step)
        self._tb_writer.add_scalar("action/brake", float(np.mean([p[1] for p in pedals])), step)
        self._tb_writer.add_scalar("action/parking_brake",
                                   float(np.mean([p[2] for p in pedals])), step)
        self._tb_writer.add_scalar("action/no_drive",
                                   float(np.mean([p[0] == 0.0 for p in pedals])), step)
        self._tb_writer.add_scalar("action/parking_brake_wins",
                                   float(np.mean([p[0] == 0.0 and p[2] > 0.0 for p in pedals])), step)
        obs = self.locals.get("new_obs")
        if isinstance(obs, dict) and "steering" in obs:
            self._tb_writer.add_scalar("obs/steering",
                                       float(np.mean(np.asarray(obs["steering"], float))), step)

    def _on_step(self) -> bool:
        if self._tb_writer is None:
            self._tb_writer = next(
                (getattr(fmt, "writer", None) for fmt in self.logger.output_formats
                 if getattr(fmt, "writer", None) is not None),
                None,
            )
        if self._tb_writer is None:
            return True
        step = self.model.num_timesteps
        self._log_actions(step)
        if self._is_vec:
            # one _last_info per sub-env; log the mean of each reward
            # component across the games (BEV images and replays are
            # single-env only)
            infos = self.env.get_attr("_last_info")
            for key in {k for info in infos
                        for k in (info.get("reward_components") or {})}:
                values = [info["reward_components"][key] for info in infos
                          if key in (info.get("reward_components") or {})]
                self._tb_writer.add_scalar(f"reward/{key}",
                                           float(np.mean(values)), step)
            dones = self.locals.get("dones")
            self._prev_done = bool(np.any(dones)) if dones is not None else False
            return True
        last_info = getattr(self.env, "_last_info", {})
        comps = last_info.get("reward_components")
        if comps:
            for key, value in comps.items():
                self._tb_writer.add_scalar(f"reward/{key}", float(value), step)
        dones = self.locals.get("dones")
        current_done = bool(np.any(dones)) if dones is not None else False
        # the env sets failure_reason when an episode ends in failure (damage, a
        # flat tire, or leaving the road it was meant to drive), so this captures
        # the bird's-eye view at the moment the episode stops; when the env is
        # wrapped (e.g. BeamsWrapper), the obs carries no BEV, so fall back to the
        # raw env's last one
        if last_info.get("failure_reason"):
            bev = self.locals.get("new_obs", {}).get("bev")
            if bev is None:
                bev = getattr(self.env, "_last_bev", None)
            if bev is not None:
                self._tb_writer.add_image("crash/bev", _bev_frame(bev), step)
        # the first step of a new episode (right after a done) logs the reset
        # bird's-eye view, so you can compare the start state against the crash
        if self._prev_done:
            reset_bev = getattr(self.env, "_reset_bev", None)
            if reset_bev is not None:
                self._tb_writer.add_image("episode_start/bev", _bev_frame(reset_bev),
                                         step)
            # log the numeric spawn channels (rpm/gear/airspeed/...) so the real
            # start observation is inspectable, not just the BEV image
            reset_obs = getattr(self.env, "_reset_obs", None)
            if reset_obs is not None:
                for key, value in reset_obs.items():
                    if key == "bev":
                        continue
                    arr = np.asarray(value).ravel()
                    for j, v in enumerate(arr):
                        name = f"episode_start/{key}" if arr.size == 1 else f"episode_start/{key}[{j}]"
                        self._tb_writer.add_scalar(name, float(v), step)
            # start recording this episode's native replay from the spawn
            if self._replay_recorder is not None and getattr(self.env, "beamng", None) is not None:
                self._current_replay = self._replay_recorder.start(self._replay_index)
                self._replay_index += 1
        # the step that ends an episode: stop its replay and log where it
        # spawned plus the .rpl path, so the dashboard links the two
        if current_done:
            replay_path = None
            if self._replay_recorder is not None and self._current_replay is not None:
                replay_path = self._replay_recorder.stop(self._replay_index - 1) or self._current_replay
                self._current_replay = None
            self._log_episode_summary(replay_path, step)
        self._prev_done = current_done
        return True


class SB3VecEnvAdapter(VecEnvWrapper):
    """Adapt a gymnasium vector env to SB3's VecEnv API.

    SB3 2.9 only recognises its own ``VecEnv`` hierarchy: a gymnasium
    ``AsyncVectorEnv`` is neither a ``VecEnv`` nor a ``gym.Env``, so
    ``_wrap_env`` rejects it. It also expects ``step_wait`` to return a
    4-tuple (``dones = terminated | truncated``) with per-env infos as a
    list of dicts, while gymnasium returns a 5-tuple with a batched info
    dict. Spaces are exposed unbatched (``single_*``), the same convention
    SB3's own vec envs use, so a checkpoint trained with one env loads with
    any number of sub-envs.
    """

    def __init__(self, venv):
        super().__init__(venv, observation_space=venv.single_observation_space,
                         action_space=venv.single_action_space)

    def step_wait(self):
        obs, rewards, terminated, truncated, infos = self.venv.step_wait()
        dones = terminated | truncated
        # gymnasium batches the per-env info dict; SB3's buffers extend it as
        # a list and index it per env, so unbatch it (list values are already
        # per-env, arrays/scalars are distributed)
        per_env = [{} for _ in range(self.num_envs)]
        for key, value in infos.items():
            if isinstance(value, (list, tuple)) and len(value) == self.num_envs:
                for i, item in enumerate(value):
                    per_env[i][key] = item
            elif (isinstance(value, np.ndarray) and value.ndim
                  and value.shape[0] == self.num_envs):
                for i in range(self.num_envs):
                    per_env[i][key] = value[i]
            else:
                for i in range(self.num_envs):
                    per_env[i][key] = value
        for i in range(self.num_envs):
            per_env[i]["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
            if dones[i]:
                per_env[i]["terminal_observation"] = (
                    {k: v[i] for k, v in obs.items()} if isinstance(obs, dict) else obs[i])
        return obs, rewards, dones, per_env

    def reset(self):
        obs, _infos = self.venv.reset()
        return obs

    def get_attr(self, attr_name, indices=None):
        return self.venv.get_attr(attr_name)

    def set_attr(self, attr_name, value, indices=None):
        self.venv.set_attr(attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return self.venv.env_method(method_name, *method_args, **method_kwargs)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return self.venv.env_is_wrapped(wrapper_class)


class SaveOnInterruptCallback(BaseCallback):
    """Persist the latest weights when training is interrupted (CTRL+C)
    or finishes its timesteps.

    The online mode wraps ``learn()`` in ``try/except KeyboardInterrupt`` and
    calls :meth:`save_last`, so progress since the last ``best_model`` save is
    not lost; the same call runs after ``learn()`` returns normally. The model
    reference is set by SB3 during ``init_callback``.
    """

    def __init__(self, save_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        return True

    def save_last(self, reason: str = "interrupt") -> None:
        model = getattr(self, "model", None)
        if model is None:
            return
        model.save(self.save_path)
        if self.verbose:
            print(f"[{reason}] saved latest model -> {self.save_path}")


class RoundRobinEvalEnv(gym.Env):
    """Eval env that reuses the training sub-envs, round-robining over hosts.

    Each eval episode resets the next sub-env (round-robin) with the env's
    special eval reset and steps it with the deterministic policy. This reuses
    the training connections (no dedicated eval host) and spreads the eval load
    across all hosts. The sub-envs are driven through the vector env's
    :meth:`call`, which routes to the single active sub-env (see
    :class:`EvalRoutingWrapper`).
    """

    metadata = {"render_modes": []}

    def __init__(self, venv):
        self.venv = venv
        self.num_envs = venv.num_envs
        self._index = -1
        self.observation_space = venv.single_observation_space
        self.action_space = venv.single_action_space

    def _next(self):
        self._index = (self._index + 1) % self.num_envs
        return self._index

    def reset(self, seed=None, options=None):
        idx = self._next()
        results = self.venv.call("_eval_reset", idx)
        obs, info = results[idx]
        return obs, info

    def step(self, action):
        idx = self._index
        return self.venv.call("_eval_step", idx, action)[idx]


def _parse_endpoints(raw):
    """Parse a ``host:port,host:port`` CSV into a list of (host, int port)."""
    endpoints = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        host, sep, port = item.rpartition(":")
        if not sep or not host:
            raise ValueError(
                f"bad endpoint {item!r} in --endpoints (expected host:port)")
        try:
            endpoints.append((host, int(port)))
        except ValueError:
            raise ValueError(
                f"bad port in endpoint {item!r} (expected host:port)")
    if not endpoints:
        raise ValueError(f"no endpoints in --endpoints {raw!r}")
    return endpoints


def _action_dim(env):
    """The per-env action dim (a vector env's action_space is batched)."""
    action_space = (env.single_action_space
                    if isinstance(env, gym.vector.VectorEnv)
                    else env.action_space)
    return action_space.shape


def _online_model_kwargs(args, env, log_dir) -> dict:
    """Constructor kwargs for the online model, per algorithm.

    PPO takes an entropy bonus, a learning rate, a number of passes over each
    rollout, and a batch of steps per iteration. TD3 is
    deterministic, so it instead needs an exploration noise (its only way to
    explore) and an update rate: train_freq decides how often a batch is drawn
    from the replay buffer. SB3 rejects n_steps > 1 for a Dict observation
    space, which this env is, so TD3 keeps n_steps at 1 and gets its updates
    from train_freq instead.
    """
    kwargs = dict(verbose=1, tensorboard_log=log_dir)
    if args.algo == "ppo":
        kwargs["n_steps"] = 300
        kwargs["ent_coef"] = args.ent_coef
        if args.lr:
            kwargs["learning_rate"] = args.lr
        if args.n_epochs:
            kwargs["n_epochs"] = args.n_epochs
        if args.action_std:
            # the steering and gear axes live in [0, 1], so the exploration std
            # should stay inside that range; SB3's default of 1.0 clips nearly
            # every action to a bound (see constants.steering_position_from_action)
            kwargs["policy_kwargs"] = {"log_std_init": float(np.log(args.action_std))}
    else:
        kwargs["train_freq"] = (args.train_freq, "step")
        kwargs["gradient_steps"] = args.gradient_steps
        kwargs["batch_size"] = args.batch_size
        if args.buffer_size:
            kwargs["buffer_size"] = args.buffer_size
        kwargs["learning_starts"] = args.learning_starts
        if args.weight_decay:
            kwargs["policy_kwargs"] = {
                "optimizer_kwargs": {"weight_decay": args.weight_decay}}
        if args.action_noise > 0:
            from stable_baselines3.common.noise import NormalActionNoise
            dim = _action_dim(env)
            kwargs["action_noise"] = NormalActionNoise(
                mean=np.zeros(dim), sigma=np.full(dim, args.action_noise))
    # a BEV cut to its forward half is too short for SB3's own CNN feature
    # extractor, so the image channel gets one sized to the grid (see common)
    extractor_kwargs = bev_policy_kwargs(env.observation_space)
    if extractor_kwargs:
        kwargs["policy_kwargs"] = {**(kwargs.get("policy_kwargs") or {}),
                                   **extractor_kwargs}
    return kwargs


def _loaded_model_kwargs(args) -> dict:
    """Hyperparameters to force back in when a checkpoint is loaded.

    SB3's ``load`` restores every hyperparameter from the zip, so a resumed or
    initialised model keeps the update rate, batch size and replay buffer it was
    saved with however the CLI was invoked. Passing them as load kwargs puts
    them in place before the replay buffer and the optimiser are rebuilt, so
    they survive even when the checkpoint recorded different values.
    """
    if args.algo == "ppo":
        kwargs = {"ent_coef": args.ent_coef}
        if args.lr:
            kwargs["learning_rate"] = args.lr
        if args.n_epochs:
            kwargs["n_epochs"] = args.n_epochs
        return kwargs
    kwargs = {"train_freq": (args.train_freq, "step"),
              "gradient_steps": args.gradient_steps,
              "batch_size": args.batch_size}
    if args.buffer_size:
        kwargs["buffer_size"] = args.buffer_size
    return kwargs


def _apply_learning_starts(model, args) -> None:
    """Make TD3's warm-up count from the start of this run.

    SB3 compares ``learning_starts`` to the model's cumulative timestep count,
    which a resumed checkpoint carries over, so offsetting it by that count is
    what makes the warm-up run-relative. The replay buffer is not stored in the
    checkpoint, so those steps are also the only data the first updates have.
    """
    if args.algo != "td3":
        return
    model.learning_starts = model.num_timesteps + args.learning_starts
    print(f"TD3: one update every {args.train_freq} env steps "
          f"({args.gradient_steps} gradient steps, batch {args.batch_size}), "
          f"buffer {model.buffer_size}, learning starts "
          f"{args.learning_starts} steps into this run")


def _apply_action_std(model, args) -> None:
    """Pin a loaded PPO model's exploration std.

    ``policy_kwargs`` only apply when the policy is built, so a resumed
    checkpoint keeps whatever std it grew to; overwriting it here lets a run
    bring a saturated policy's exploration back inside the action bounds.
    """
    if args.algo != "ppo" or not args.action_std:
        return
    log_std = getattr(model.policy, "log_std", None)
    if log_std is None:
        return
    log_std.data.fill_(float(np.log(args.action_std)))
    print(f"action std set to {args.action_std:g}")


def _match_init_layout(args, use_beams: bool, use_route_obs: bool, frames: int,
                       bev_crop: str = "full", road3d: bool = False):
    """The observation layout an ``--init`` model needs, reconciled with the flags.

    SB3 refuses to bind a model to an env whose observation space differs from
    the one saved in its zip, so the wrappers have to match the model. A layout
    the flags never mention is taken from the model (the way ``drive`` reads its
    env off the model); a flag that contradicts it stops the run with the flags
    that fit, instead of failing later inside SB3 with a raw space diff.
    """
    from beamng_tech_env.envs.base import make_action_space, make_observation_space

    space = model_obs_space(args.init)
    if space is None:
        # the zip carries no readable space: let SB3's own check decide
        return use_beams, use_route_obs, frames, bev_crop, road3d
    model_beams, model_route, model_frames, model_crop = observation_layout(
        space, make_observation_space())
    model_road3d = "road_front" in getattr(space, "spaces", {})
    problems = []

    if model_road3d != road3d:
        if road3d:
            problems.append("it observes the BEV image, this run observes the "
                            "road as geometry (--road-3d)")
        else:
            road3d = True
            print(f"{args.init} observes the road as geometry: running with "
                  "--road-3d")
    if model_beams != use_beams:
        if use_beams:
            problems.append("it observes no beams, this run observes the beams "
                            "(--beams)")
        else:
            use_beams = True
            print(f"{args.init} observes the beams: running with --beams")
    if model_route != use_route_obs:
        if use_route_obs:
            use_route_obs = False
            print(f"{args.init} has no route channels: running with "
                  "--no-route-obs")
        else:
            problems.append("it observes the route channels, this run drops "
                            "them (--no-route-obs)")
    if model_frames != frames:
        if frames == 1:
            frames = model_frames
            print(f"{args.init} consumes {model_frames} frames: stacking "
                  f"--frames {model_frames}")
        else:
            problems.append(f"it consumes {model_frames} frames, this run "
                            f"stacks {frames} (--frames {model_frames})")
    if bev_crop != "full" and model_beams:
        problems.append("it observes the beams, which carry no BEV image to cut, "
                        "while this run asks for a cut BEV (--half-bev or "
                        "--quarter-bev)")
    elif model_crop != bev_crop:
        if bev_crop != "full":
            problems.append(f"it observes the {model_crop} BEV image, this run "
                            f"cuts it to the {bev_crop} one "
                            f"(--{bev_crop}-bev)")
        else:
            bev_crop = model_crop
            print(f"{args.init} observes the {model_crop} BEV: running with "
                  f"--{model_crop}-bev")

    model_action_dim = _model_action_dim(args.init)
    if (model_action_dim is not None
            and model_action_dim != int(make_action_space().shape[0])):
        problems.append(f"its action space has {model_action_dim} dims, this "
                        "env has a different action vocabulary")

    if problems:
        raise SystemExit(
            f"{args.init} cannot be loaded into this run: " + "; ".join(problems)
            + "\ntrain it with: train.py online "
            + online_flags(args.algo, model_beams, model_route, model_frames,
                           model_crop, model_road3d,
                           getattr(args, "lidar_beams", False))
        )
    return use_beams, use_route_obs, frames, bev_crop, road3d


def cmd_online(args) -> None:
    MODEL, POLICY = ALGOS[args.algo]
    run_id = datetime.now().strftime("%Y.%m.%d-%H.%M")
    models_dir = Path(f"models/{MODEL.__name__}/{run_id}")
    log_dir = Path(f"logs/{MODEL.__name__}/{run_id}")
    models_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    endpoints = _parse_endpoints(args.endpoints) if args.endpoints else None
    use_beams = args.beams
    use_route_obs = not args.no_route_obs
    frames = args.frames
    bev_crop = "quarter" if args.quarter_bev else "half" if args.half_bev else "full"
    if bev_crop != "full" and use_beams:
        # the beams come from the whole BEV: cutting the image would cut the
        # bearings behind the car too, and the image is not in the observation
        print(f"note: --{bev_crop}-bev has no effect with --beams: there is no "
              "BEV image in the observation, and the beams still sweep the whole "
              "circle")
        bev_crop = "full"
    use_road3d = getattr(args, "road_3d", False)
    lidar_beams = getattr(args, "lidar_beams", False)
    if use_road3d and bev_crop != "full":
        # the road channel takes the BEV image out of the observation, so there
        # is no image left to cut
        print("note: --road-3d takes the BEV image out of the observation, so "
              "--half-bev and --quarter-bev have no effect")
        bev_crop = "full"
    if use_road3d and use_beams:
        print("note: --road-3d with --beams keeps the beams, read off the road's "
              "margin points rather than off the BEV image, since the image is "
              "gone")
    if use_road3d and lidar_beams:
        # road as geometry means the rig builds no LiDAR picture at all, so the
        # opt-in reading has nothing to measure
        print("note: --road-3d stops the LiDAR picture being built, so "
              "--lidar-beams has nothing to read: the beams come off the road's "
              "margin points")
        lidar_beams = False
    if args.init:
        # the env is built before the model loads, so the model's own layout has
        # to be read off its zip first (see _match_init_layout)
        use_beams, use_route_obs, frames, bev_crop, use_road3d = \
            _match_init_layout(args, use_beams, use_route_obs, frames, bev_crop,
                              use_road3d)

    def _wrap_sub_env(env):
        if use_route_obs:
            # the default observation: the BEV image plus the route channels
            # (attack/turn/speed)
            env = RouteObsWrapper(env)
        if use_beams:
            # the beams observation swaps the BEV image for 20 ultrasonic beams;
            # a policy reads one or the other, never both. They read the road by
            # default; --lidar-beams reads the LiDAR picture instead
            env = BeamsWrapper(env, lidar=lidar_beams)
        if bev_crop != "full":
            # only the image the policy reads gets smaller: the env still builds
            # the whole BEV, road-corrected and with the route corridor on it
            env = BEVCropWrapper(env, bev_crop, lidar=lidar_beams)
        if use_road3d:
            # the road the route runs on, as the chain of quads its margin points
            # make, in the car's own frame; it takes the BEV image out
            env = Road3DWrapper(env)
        return env

    if endpoints is not None:
        # one connect-only sub-env per hosted game; per-sub-env wrappers are
        # applied in the factory (they cannot wrap the vector env itself)
        from beamng_tech_env.envs import BeamNGTechHostedVectorEnv
        venv = BeamNGTechHostedVectorEnv(endpoints, sub_env_wrapper=_wrap_sub_env)
        inner_env = venv  # the callback reads _last_info through get_attr
        # SB3 2.9 only accepts its own VecEnv subclasses (see the adapter)
        env = frame_stack(SB3VecEnvAdapter(venv), frames)
        for flag, name in ((args.replays, "--replays"),
                           (args.debug_window, "--debug-window")):
            if flag:
                print(f"{name} is ignored in vector mode")
        if args.idle_spawn_chance is not None:
            print("--idle-spawn-chance is a host-side flag: set it on each "
                  "host_game.py instead")
        if args.no_off_road_termination:
            print("--no-off-road-termination is a host-side flag: set it on each "
                  "host_game.py instead")
        if args.off_road_mult is not None:
            print("--off-road-mult is a host-side flag: set it on each "
                  "host_game.py instead")
        if args.route_walk:
            print("--route-walk is a host-side flag: set it on each host_game.py "
                  "instead")
        if args.road_3d:
            print("--road-3d is computed where the rig lives: start each "
                  "host_game.py with --road-3d too, or the channel arrives empty")
    else:
        env = gym.make("beamng_tech_env/BeamNGTech-v0.39", render_mode="human",
                       distance_cap_kmh=args.distance_cap_kmh,
                       idle_spawn_chance=args.idle_spawn_chance,
                       off_road_termination=not args.no_off_road_termination,
                       off_road_mult=args.off_road_mult,
                       route_walk=args.route_walk)
        env = _wrap_sub_env(env)
        inner_env = env  # gym.make's wrapper; the callback unwraps it to the raw env
        env = Monitor(env, filename=str(log_dir / "monitor.csv"))
        if args.debug_window:
            # outermost: the display thread gets every frame the agent sees; the
            # agent loop only pays for a non-blocking queue put (see debug.py)
            from beamng_tech_env.debug import DebugWindowWrapper
            env = DebugWindowWrapper(env)
        if frames > 1:
            # SB3 needs a vec env for frame stacking (VecFrameStack lives at
            # that layer); the window above stays inside it, so it keeps
            # displaying single frames (DummyVecEnv calls the factory once)
            env = frame_stack(DummyVecEnv([lambda: env]), frames)

    if endpoints is not None:
        # eval reuses the training sub-envs (round-robin over the hosts), so no
        # dedicated eval host is needed; the special eval reset (a fresh pin on
        # the road network) is passed explicitly because the stack-based
        # detection cannot reach across the network (see EvalRoutingWrapper)
        eval_env = RoundRobinEvalEnv(venv)
        if frames > 1:
            # the eval policy consumes the same stacked observation as training
            eval_env = frame_stack(DummyVecEnv([lambda: eval_env]), frames)
        eval_callback = EvalCallback(eval_env, best_model_save_path=models_dir,
                                     log_path=log_dir, eval_freq=args.eval_freq,
                                     deterministic=True, render=False,
                                     warn=False)
    else:
        # deterministic=True uses the policy's mean action (no sampling noise)
        # for eval; it is independent of the env's own reset-time randomness
        eval_callback = EvalCallback(env, best_model_save_path=models_dir,
                                     log_path=log_dir, eval_freq=args.eval_freq,
                                     deterministic=True, render=True)
    reward_callback = RewardComponentsCallback(
        inner_env, record_replays=bool(args.replays and endpoints is None),
        replay_prefix=REPLAY_PREFIX)

    # resume only from a checkpoint whose spaces match this run's (a different
    # observation layout - beams vs the BEV image - or a different action layout
    # - the old steering vocabulary - would fail SB3's load-time space check);
    # None -> train from scratch
    prev_model = find_latest_model(models_dir.parent, ResumeFrom(args.resume_from),
                                   observation_space=env.observation_space,
                                   action_space=env.action_space)
    save_callback = SaveOnInterruptCallback(models_dir / "last_model.zip", verbose=1)
    if args.init:
        # explicit starting point (e.g. a BC model); the critic starts fresh
        # but the actor carries over
        print(f"Initialising from {args.init}")
        model = MODEL.load(args.init, env=env, verbose=1, device=args.device,
                           **_loaded_model_kwargs(args))
        model.tensorboard_log = log_dir
        _apply_action_std(model, args)
        learn_kwargs = dict(reset_num_timesteps=False)
    elif prev_model is not None:
        print(f"Resuming from {prev_model}")
        model = MODEL.load(prev_model, env=env, verbose=1, device=args.device,
                           **_loaded_model_kwargs(args))
        # learn() configures its own tensorboard logger from tensorboard_log;
        # with reset_num_timesteps=False it continues into the newest run dir.
        model.tensorboard_log = log_dir
        _apply_action_std(model, args)
        learn_kwargs = dict(reset_num_timesteps=False)
    else:
        print("No saved checkpoint found; training from scratch (last resort)")
        model = MODEL(POLICY, env, **_online_model_kwargs(args, env, log_dir),
                      device=args.device)
        learn_kwargs = dict()
    _apply_learning_starts(model, args)
    if args.init or prev_model is not None:
        # a loaded model inherits its hyperparameters from the zip; the saved
        # action_noise is a VectorizedActionNoise tied to the env count at save
        # time, so it goes stale when the count changes (a 2-endpoint checkpoint
        # resumed with 1 endpoint would add (2, 8) noise to a (1, 8) action and
        # crash the replay buffer's reshape). Rebuild it from the CLI so
        # _setup_learn re-wraps it for the current env count; BC seeds have no
        # exploration noise, so without this a loaded TD3 would run fully
        # deterministic (and can stall in a local optimum)
        if args.algo == "td3":
            from stable_baselines3.common.noise import NormalActionNoise
            dim = _action_dim(env)
            model.action_noise = (
                NormalActionNoise(mean=np.zeros(dim),
                                  sigma=np.full(dim, args.action_noise))
                if args.action_noise > 0 else None)
            # the checkpoint carries its own optimiser state, so a model saved
            # without decay would keep training without it
            apply_weight_decay(model, args.weight_decay)
    try:
        callbacks = [callback for callback in (eval_callback, reward_callback,
                                               save_callback)
                     if callback is not None]
        model.learn(args.timesteps, callback=callbacks, **learn_kwargs)
        save_callback.save_last(reason="done")
    except KeyboardInterrupt:
        save_callback.save_last()
    except Exception:
        # the env gave up (e.g. BeamNG unresponsive N times in a row):
        # persist the weights, then let the traceback end the process
        save_callback.save_last(reason="crash")
        raise
