"""Shared helpers for the train.py subcommands.

The single training entry point (train.py) parses the CLI and dispatches to
one module per subcommand (online.py, offline.py, drive.py, bootstrap.py);
the pieces they share live here.
"""
import base64
import json
import pickle
import zipfile
from collections import deque
from enum import Enum
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from beamng_tech_env.core.constants import BEV_N, N_BEAMS
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    FlattenExtractor,
)
from stable_baselines3.common.vec_env import VecEnvWrapper
from stable_baselines3.common.vec_env.stacked_observations import StackedObservations
from stable_baselines3.ppo import MultiInputPolicy as PpoPolicy
from stable_baselines3.td3 import MultiInputPolicy as Td3Policy

from data.dataset import load_dataset, resolve_dataset, split_subdirs

# algorithm name -> (SB3 model class, MultiInput policy class). Both policies
# share the (policy, env, ...) constructor, so the online and offline paths are
# written once and driven by this table.
ALGOS = {
    "ppo": (PPO, PpoPolicy),
    "td3": (TD3, Td3Policy),
}
# per-algo default gradient steps for `offline`
DEFAULT_STEPS = {"ppo": 100_000, "td3": 100_000}

# Weight decay on TD3's actor and critic, off by default (SB3 never sets it).
# TD3's actor ends in a tanh squashed into the action bounds, and maximising the
# critic can drive its logits out into the flat tail, where tanh is exactly 1.0
# and its derivative exactly 0: from there the actor receives no gradient at all
# and commands one action forever. Weight decay is the only term that still acts
# at that point, because it pushes on the weights directly rather than through
# the activation, so it is worth trying (1e-3) when the actor saturates.
DEFAULT_WEIGHT_DECAY = 0.0


def apply_weight_decay(model, weight_decay: float) -> None:
    """Set the weight decay of a TD3 model's actor and critic optimisers.

    SB3 restores the optimiser state from the checkpoint when a model is loaded,
    so a checkpoint trained without decay keeps it; this is how a run started
    from one still gets the decay.
    """
    for part in (getattr(model, "actor", None), getattr(model, "critic", None)):
        optimizer = getattr(part, "optimizer", None)
        if optimizer is None:
            continue
        for group in optimizer.param_groups:
            group["weight_decay"] = weight_decay


def detect_algo(model_path) -> tuple[type, type]:
    """(SB3 model class, MultiInput policy class) of a saved SB3 model.

    SB3 stores no algorithm name in the zip, and PPO and TD3 share the same
    policy module (stable_baselines3.common.policies), so the policy class
    cannot tell them apart: fall back to the algorithm-specific
    hyperparameters saved alongside it (PPO: clip_range/n_epochs, TD3:
    tau/policy_delay).
    """
    data = json.loads(zipfile.ZipFile(model_path).read("data"))
    module = data["policy_class"]["__module__"]
    model = {"stable_baselines3.ppo.policies": PPO,
             "stable_baselines3.td3.policies": TD3}.get(module)
    if model is None:
        if "clip_range" in data:
            model = PPO
        elif "tau" in data or "policy_delay" in data:
            model = TD3
        else:
            raise SystemExit(
                f"unknown SB3 model {model_path}: policy module {module!r} "
                "and no PPO/TD3 hyperparameters in the saved data")
    return model, ALGOS[model.__name__.lower()][1]


class ResumeFrom(str, Enum):
    """Which saved checkpoint to resume training from."""
    LAST = "last"   # last_model.zip: most recent state (saved on interrupt)
    BEST = "best"   # best_model.zip: highest eval reward

    @property
    def filename(self) -> str:
        return f"{self.value}_model.zip"


# Prefix for the game's native .rpl replays recorded per training episode.
REPLAY_PREFIX = "drift"
# steps between deterministic evals: 5 min of sim at the 20 FPS tick rate
DEFAULT_EVAL_FREQ = 5 * 60 * 20


def default_device() -> str:
    """The device a run trains on: the GPU when torch can see one, else the CPU.

    Every subcommand uses this as the default for ``--device``, so a machine
    with a GPU never silently trains on the CPU and one without still works.
    """
    return "cuda" if th.cuda.is_available() else "cpu"


def _squashed(policy) -> bool:
    """Whether a policy's network output is tanh-squashed into [-1, 1].

    SB3 gives TD3 `squash_output=True` (the original TD3 assumes actions in
    [-1, 1]) and un-squashes the action on ``predict``; PPO's Gaussian head is
    not squashed. This matters whenever a policy is trained on actions taken
    from the game or from ``predict``: for a TD3 they have to be mapped into the
    network's own domain first, otherwise every action it later sends to the
    env is shifted towards the midpoint of the action bounds.
    """
    return bool(getattr(policy, "squash_output", False))


def _action_bounds(policy, action):
    """The action space bounds as tensors on the same device as ``action``."""
    return (th.as_tensor(policy.action_space.low, dtype=action.dtype,
                         device=action.device),
            th.as_tensor(policy.action_space.high, dtype=action.dtype,
                        device=action.device))


def action_target(policy, action):
    """The value the policy network has to output for the env action ``action``.

    Labels arrive in the env's action domain (what actually drove the car); a
    squashed policy (TD3) needs them in its tanh domain. Takes and returns torch
    tensors, so the gradient path stays intact.
    """
    if not _squashed(policy):
        return action
    action = th.as_tensor(action)
    low, high = _action_bounds(policy, action)
    return 2.0 * ((action - low) / (high - low)) - 1.0


def domain_action(policy, raw):
    """The env action a network output ``raw`` turns into, matching ``predict``.

    Used to report agreement in the same units the game sees: a squashed policy
    un-scales its output, an un-squashed one is clipped to the action bounds.
    """
    raw = th.as_tensor(raw)
    low, high = _action_bounds(policy, raw)
    if _squashed(policy):
        return low + 0.5 * (raw + 1.0) * (high - low)
    return th.clamp(raw, low, high)


def _obs_keys(space):
    """The observation layout of a gymnasium Dict space, as something comparable
    (None if it is not a Dict).

    The keys identify the layout (the beams vs the BEV image, the route channels
    or not), and so does the BEV image's size: a checkpoint trained on the BEV's
    forward half (--half-bev) cannot be resumed into a run observing the whole
    grid, or into one observing only the quarter in front of the car
    (--quarter-bev), or the other way round. Two spaces are resume-compatible iff
    both match.
    """
    if space is None:
        return None
    if not hasattr(space, "spaces"):
        return None
    image = space.spaces.get("bev")
    grid = getattr(image, "shape", (None, None, None))[1:3] if image is not None \
        else (None, None)
    return frozenset(space.spaces.keys()), grid


def _model_obs_keys(path):
    """The observation layout of a saved SB3 model (from the zip's data), or
    None if it cannot be read (the caller then skips the compatibility check and
    lets SB3's own load-time check decide)."""
    try:
        with zipfile.ZipFile(path) as z:
            data = json.loads(z.read("data"))
        obs = data.get("observation_space", {})
        serialized = obs.get(":serialized:")
        if not serialized:
            return None
        space = pickle.loads(base64.b64decode(serialized))
        return _obs_keys(space)
    except Exception:
        return None


def _action_dim(space):
    """The number of action dimensions of a gymnasium space (None if unknown)."""
    if space is None:
        return None
    shape = getattr(space, "shape", None)
    return int(shape[0]) if shape else None


def _model_action_dim(path) -> int | None:
    """The action-space dimension of a saved SB3 model (from the zip's data),
    or None if it cannot be read (the caller then skips the compatibility
    check and lets SB3's own load-time check decide)."""
    try:
        with zipfile.ZipFile(path) as z:
            data = json.loads(z.read("data"))
        serialized = data.get("action_space", {}).get(":serialized:")
        if not serialized:
            return None
        return _action_dim(pickle.loads(base64.b64decode(serialized)))
    except Exception:
        return None


def model_obs_space(path):
    """The observation space a saved SB3 model consumes (from the zip's data),
    or None when it cannot be read (the caller then falls back to loading the
    model). It tells the observation layout - route channels, beams, the frame
    count - before the model (and its game) is built."""
    try:
        with zipfile.ZipFile(path) as z:
            data = json.loads(z.read("data"))
        serialized = data.get("observation_space", {}).get(":serialized:")
        if not serialized:
            return None
        return pickle.loads(base64.b64decode(serialized))
    except Exception:
        return None


def observation_layout(space, base_space=None):
    """What an observation space observes, as ``(beams, route_obs, frames, bev_crop)``.

    ``beams`` is True when the layout carries the 20 derived ultrasonic beams
    instead of the LiDAR BEV image, ``route_obs`` when it carries the route
    channels (attack/turn/speed), ``frames`` how many frames it stacks, read off
    ``base_space`` (the unstacked env space), and ``bev_crop`` how much of the BEV
    image it carries ("full", "half" or "quarter", see :func:`infer_bev_crop`). A
    beams-only model has no image channel to compare against, so its frame count
    falls back to its beam channel's length over the 20 beams. This is what tells
    a run which flags a saved model needs before the model, and the game, are
    built.
    """
    keys = set(getattr(space, "spaces", {}))
    frames = infer_frames(space, base_space) if base_space is not None else 1
    if frames == 1 and "beams" in keys:
        shape = space.spaces["beams"].shape
        if shape and shape[0] % N_BEAMS == 0:
            frames = shape[0] // N_BEAMS
    return ("beams" in keys, {"attack", "turn", "speed"} <= keys, frames,
           infer_bev_crop(space, base_space))


def infer_bev_crop(model_space, base_space=None) -> str:
    """How much of the BEV a saved model consumes: "full", "half" or "quarter".

    ``--half-bev`` keeps the image's columns and drops its back rows, and
    ``--quarter-bev`` drops those rows plus a quarter of the columns off each
    side, so a model trained that way carries a "bev" channel smaller than the
    one the env produces. With no base space to compare against, the env's own
    grid (BEV_N by BEV_N) is the reference. A layout with no image channel, or an
    image that is neither of those two cuts, reads as the full BEV.
    """
    image = getattr(model_space, "spaces", {}).get("bev")
    if image is None or len(image.shape) != 3:
        return "full"
    base = getattr(base_space, "spaces", {}).get("bev")
    rows = base.shape[1] if base is not None else BEV_N
    cols = base.shape[2] if base is not None else BEV_N
    if image.shape[1] * 2 != rows:
        return "full"
    return "quarter" if image.shape[2] * 2 == cols else "half"


def online_flags(algo: str, use_beams: bool = False, route_obs: bool = True,
                 frames: int = 1, bev_crop: str = "full",
                 road3d: bool = False, lidar_beams: bool = False) -> str:
    """The `online` flags that build a given observation layout.

    A model only loads into an env with the observation space it was trained on,
    so this is how a run says "train on this layout": the beams instead of the
    BEV image, no route channels, N stacked frames, the BEV cut to its
    forward half (--half-bev) or to the quarter in front of the car
    (--quarter-bev), and the road as geometry (--road-3d), which takes the BEV
    image out of the observation. The beams can ride along with the road, since
    they are read off the road's margin points; --lidar-beams says they were read
    off the LiDAR picture instead.
    """
    flags = f"--algo {algo}"
    if road3d:
        flags += " --road-3d"
    if use_beams:
        flags += " --beams"
        if lidar_beams:
            flags += " --lidar-beams"
    if not route_obs:
        flags += " --no-route-obs"
    if frames > 1:
        flags += f" --frames {frames}"
    if bev_crop == "half":
        flags += " --half-bev"
    elif bev_crop == "quarter":
        flags += " --quarter-bev"
    return flags


def find_latest_model(models_root: Path, resume_from: ResumeFrom,
                      observation_space=None, action_space=None) -> Path | None:
    """Newest run dir (timestamps sort chronologically) holding a checkpoint.

    Resolution order: (1) ``resume_from``, (2) the other checkpoint type
    (LAST<->BEST), (3) ``None`` -> the caller trains from scratch. Training
    from scratch is only the last resort, reached when neither checkpoint
    exists in any run.

    When ``observation_space`` is given, checkpoints whose observation space
    keys do not match it are skipped (a model saved with a different
    observation layout - e.g. beams vs the BEV image - cannot be loaded into
    this env). The same applies to ``action_space``: a checkpoint trained with
    a different action layout (e.g. the old steering vocabulary) is skipped
    rather than silently resumed into an incompatible env."""
    fallback = ResumeFrom.BEST if resume_from is ResumeFrom.LAST else ResumeFrom.LAST
    env_keys = _obs_keys(observation_space)
    env_action_dim = _action_dim(action_space)
    for choice in (resume_from, fallback):
        for run_dir in sorted(models_root.glob("*/"), reverse=True):
            candidate = run_dir / choice.filename
            if not candidate.is_file():
                continue
            if env_keys is not None:
                model_keys = _model_obs_keys(candidate)
                if model_keys is not None and model_keys != env_keys:
                    continue   # incompatible observation space; try the next
            if env_action_dim is not None:
                model_action_dim = _model_action_dim(candidate)
                if model_action_dim is not None and model_action_dim != env_action_dim:
                    print(f"skipping {candidate}: its action space has "
                          f"{model_action_dim} dims, this env expects {env_action_dim}")
                    continue   # incompatible action space; try the next
            if choice is not resume_from:
                print(f"no {resume_from.value} found; falling back to {choice.value}")
            return candidate
    return None


def _latest_bc_model(models_root: Path, algo: str) -> Path | None:
    """Most recently saved offline (BC) model for an algorithm.

    BC saves to ``models/bc/<algo>/<dataset>_steps<N>.zip``; the newest by
    modification time is the most recently trained one."""
    bc_dir = models_root / "bc" / algo
    if not bc_dir.is_dir():
        return None
    models = list(bc_dir.glob("*.zip"))
    if not models:
        return None
    return max(models, key=lambda p: p.stat().st_mtime)


# -- a feature extractor that fits a cut-down BEV --------------------------
class BevFeatureExtractor(th.nn.Module):
    """A small convolutional stack over the BEV image, sized to the grid it is
    handed.

    SB3's own CNN feature extractor is built for a 64x64 image: on a BEV cut to
    its forward half (32 rows) its kernels run out of input. This one keeps the
    same shape of computation - a couple of convolutions, then a flat vector for
    the policy's MLP - but counts the output size from the grid it is given, so
    a whole and a half BEV both train a convolutional policy.
    """

    def __init__(self, observation_space, features_dim: int = 64,
                 normalized_image: bool = False):
        super().__init__()
        channels, rows, cols = observation_space.shape
        self.normalized_image = normalized_image
        self.features_dim = features_dim
        layers, width = [], channels
        for kernel, stride, out in ((5, 2, 32), (3, 2, 64)):
            layers += [th.nn.Conv2d(width, out, kernel, stride), th.nn.ReLU()]
            width = out
            rows = (rows - kernel) // stride + 1
            cols = (cols - kernel) // stride + 1
        layers.append(th.nn.Flatten())
        self.features = th.nn.Sequential(*layers)
        self.network = th.nn.Linear(width * rows * cols, features_dim)

    def forward(self, observations):
        if self.normalized_image:
            observations = observations / 255.0
        return self.network(self.features(observations))


class BevCombinedExtractor(BaseFeaturesExtractor):
    """SB3's CombinedExtractor with the BEV-sized CNN in place of its NatureCNN.

    A Dict observation mixes vector channels (flattened straight into the MLP)
    with the BEV image, which SB3 always runs through a CNN built for a 64x64
    image; only that one extractor is swapped, so a shorter BEV still trains a
    convolutional policy.
    """

    def __init__(self, observation_space, features_dim: int = 64,
                 normalized_image: bool = False):
        super().__init__(observation_space, features_dim)
        extractors = {}
        total_dim = 0
        for key, subspace in observation_space.spaces.items():
            if is_image_space(subspace, normalized_image=normalized_image):
                extractors[key] = BevFeatureExtractor(subspace, features_dim,
                                                     normalized_image)
                total_dim += features_dim
            else:
                extractor = FlattenExtractor(subspace)
                extractors[key] = extractor
                total_dim += extractor.features_dim
        self.extractors = th.nn.ModuleDict(extractors)
        # the policy's MLP takes the concatenation of every channel's features
        self._features_dim = total_dim

    def forward(self, observations):
        return th.cat([self.extractors[key](observations[key])
                       for key in self.extractors], dim=-1)


def _bev_needs_own_cnn(space) -> bool:
    """True when a Dict observation carries a BEV image SB3's default CNN cannot
    run: an image shorter than the env's full 64x64 grid (a --half-bev or
    --quarter-bev one)."""
    image = getattr(space, "spaces", {}).get("bev")
    return bool(is_image_space(image) and image.shape[1] < BEV_N)


def bev_policy_kwargs(space) -> dict:
    """The SB3 policy kwargs a BEV observation layout needs.

    Empty when there is no BEV image to extract (the beams) or when the image is
    the env's full 64x64 grid, which SB3's own CNN handles; any shorter image -
    a --half-bev or --quarter-bev one, stacked frames of it included - gets the
    extractor sized to its grid instead.
    """
    return {"features_extractor_class": BevCombinedExtractor} \
        if _bev_needs_own_cnn(space) else {}


# -- frame stacking (the SB3 convention) ------------------------------------
def frame_offsets(frames: int) -> tuple[int, ...]:
    """How far back in time each of the ``frames`` stacked frames sits.

    The spacing between consecutive frames is the growth rate (Fibonacci), not
    the offset itself: one frame back, then two more, then three more, five
    more, eight more ... so the offsets are the running sums - the current step,
    one back, three back, six, eleven, nineteen, thirty-two ... The same frame
    count then spans a much longer stretch of the episode, with the fine detail
    right where the car is and the coarse context further behind it. The offsets
    are ascending, so the current step comes first.
    """
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames}")
    gaps = [0, 1, 2]
    while len(gaps) < frames:
        gaps.append(gaps[-1] + gaps[-2])
    offsets = []
    running = 0
    for gap in gaps[:frames]:
        running += gap
        offsets.append(running)
    return tuple(offsets)


def frame_stack(venv, frames: int):
    """Stack ``frames`` frames of every observation channel, sampled at the
    growth-rate offsets (see :func:`frame_offsets`).

    An image channel (the BEV) grows along its channel axis - (1, n, n)
    becomes (frames, n, n), oldest frame first - so SB3 keeps recognising it as
    an image and runs the CNN on it; every other channel grows along its last
    axis, so a (1,) vector becomes (frames,). A frame reaching back past the
    start of the episode is zero. ``frames == 1`` returns the vec env
    unchanged, so a run without stacking keeps the plain observation.
    """
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames}")
    return GrowthFrameStack(venv, frames) if frames > 1 else venv


class GrowthFrameStack(VecEnvWrapper):
    """Frame stacking at the growth-rate offsets, in SB3's stacking layout.

    Like SB3's ``VecFrameStack`` (image channels stacked on their channel axis,
    everything else on the last axis, oldest frame first, zero padding before
    the start of an episode) but the frames are spaced by the growth rate rather
    than taken as the last ``frames`` consecutive steps: ``--frames 6`` sees the
    current step and the ones 1, 3, 6, 11 and 19 back, reaching 0.95 s into the
    episode at 20 Hz instead of the 0.25 s six consecutive frames reach.
    """

    def __init__(self, venv, frames: int):
        if frames < 1:
            raise ValueError(f"frames must be at least 1, got {frames}")
        self.n_stack = frames
        self.offsets = frame_offsets(frames)
        self.base_space = venv.observation_space
        super().__init__(venv, observation_space=stacked_space(venv.observation_space,
                                                               frames))
        # the last `deepest + 1` observations of every env, oldest first
        self.history = [deque(maxlen=self.offsets[-1] + 1)
                       for _ in range(venv.num_envs)]

    def _single(self, observations, env_idx):
        """One env's observation out of what the vec env returned: a batched
        dict (one array per channel, leading env axis) or a per-env list."""
        if isinstance(observations, dict):
            return {key: value[env_idx] for key, value in observations.items()}
        return observations[env_idx]

    def _frame(self, env_idx, offset):
        """The observation ``offset`` steps back for one env, or zeros when the
        episode is not that old yet."""
        history = self.history[env_idx]
        if offset < len(history):
            return history[-1 - offset]
        latest = history[-1]
        if isinstance(latest, dict):
            return {key: np.zeros_like(value) for key, value in latest.items()}
        return np.zeros_like(latest)

    def _stacked(self, env_idx):
        """One env's stacked observation: the frames at the growth-rate offsets,
        oldest first, concatenated along each channel's stack axis."""
        latest = self.history[env_idx][-1]
        frames = [self._frame(env_idx, offset) for offset in reversed(self.offsets)]
        if isinstance(latest, dict):
            return {key: np.concatenate([frame[key] for frame in frames],
                                        axis=_stack_axis(self.base_space.spaces[key]))
                    for key in latest}
        return np.concatenate(frames, axis=_stack_axis(self.base_space))

    def _batched(self, per_env):
        frames = list(per_env)
        if isinstance(frames[0], dict):
            return {key: np.stack([frame[key] for frame in frames])
                    for key in frames[0]}
        return np.stack(frames)

    def reset(self):
        observations = self.venv.reset()
        for env_idx, history in enumerate(self.history):
            history.clear()
            history.append(self._single(observations, env_idx))
        return self._batched(self._stacked(i) for i in range(self.num_envs))

    def _stacked_terminal(self, env_idx, terminal):
        """A finished episode's last observation in the stacked layout.

        SB3 swaps ``info["terminal_observation"]`` into the transition it
        writes to the replay buffer, so it has to be stacked like every other
        observation or the buffer's assignment fails on a size mismatch.
        """
        history = self.history[env_idx]
        # the terminal frame is not in the history yet (the vec env already
        # replaced it with the next episode's first observation)
        history.append(terminal)
        try:
            return self._stacked(env_idx)
        finally:
            history.pop()

    def step_wait(self):
        observations, rewards, dones, infos = self.venv.step_wait()
        for env_idx in range(self.num_envs):
            if dones[env_idx]:
                terminal = infos[env_idx].get("terminal_observation")
                if terminal is not None:
                    infos[env_idx]["terminal_observation"] = self._stacked_terminal(
                        env_idx, terminal)
                # the observation of a finished episode is the first frame of
                # the next one: its history starts over, and the offsets that
                # reach past it read as zeros
                self.history[env_idx].clear()
            self.history[env_idx].append(self._single(observations, env_idx))
        return (self._batched(self._stacked(i) for i in range(self.num_envs)),
                rewards, dones, infos)


def stacked_space(space, frames: int):
    """The observation space of a frame-stacked env (computed by SB3, so the
    offline path builds exactly the space the online path trains with).
    ``frames == 1`` returns the space unchanged."""
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames}")
    if frames == 1:
        return space
    return StackedObservations(num_envs=1, n_stack=frames,
                               observation_space=space).stacked_observation_space


def _stack_axis(space: gym.spaces.Box) -> int:
    """The axis a channel stacks along: SB3 concatenates an image channel on
    its channel axis (0) and anything else on its last axis."""
    return 0 if is_image_space(space) else -1


def stack_window(steps: list[dict], index: int, frames: int, space) -> dict:
    """The frame-stacked observation of step ``index`` of a recorded episode
    (``steps``: the per-step single-frame observation dicts of one episode,
    ``space``: the unstacked observation space they are observed through).

    The recorded episodes stay single-frame and the window is built per step,
    exactly as the online stack does it (see :func:`frame_stack`): the steps at
    the growth-rate offsets, concatenated along each channel's stack axis,
    oldest frame first, and zero where the episode has no history yet.
    """
    stacked = dict(steps[index])
    for key, channel in space.spaces.items():
        if key not in stacked:
            continue
        latest = np.asarray(stacked[key])
        blocks = [np.asarray(steps[index - offset][key])
                  if index - offset >= 0 else np.zeros_like(latest)
                  for offset in reversed(frame_offsets(frames))]
        stacked[key] = np.concatenate(blocks, axis=_stack_axis(channel))
    return stacked


def infer_frames(model_space, env_space) -> int:
    """The frame count a saved model consumes (1 = no stacking).

    Stacking multiplies one axis of every channel by the frame count, so the
    count is that ratio between a model channel and the same channel of the
    unstacked env space - the largest ratio over the channels the two share. An
    unstacked model, or a channel whose layout does not match, reads as 1.
    """
    frames = 1
    model_spaces = getattr(model_space, "spaces", {})
    env_spaces = getattr(env_space, "spaces", {})
    for key, base in env_spaces.items():
        space = model_spaces.get(key)
        if space is None or not isinstance(space, gym.spaces.Box) \
                or not base.shape:
            continue
        axis = _stack_axis(base) % len(base.shape)
        if space.shape[:axis] != base.shape[:axis] \
                or space.shape[axis + 1:] != base.shape[axis + 1:]:
            continue   # a different channel layout: nothing to infer here
        if base.shape[axis] and space.shape[axis] % base.shape[axis] == 0:
            frames = max(frames, space.shape[axis] // base.shape[axis])
    return frames


def load_training_dataset(args):
    """The ``--data`` argument resolved to a dataset, plus the synthetic
    launch folder when present (and not disabled), plus the synthetic AI
    driving data when --ai-data. A split dataset trains on its ``train``
    split by default (``args.split`` overrides). Returns (dataset, data_dir)."""
    data_dir = resolve_dataset(args.data)
    data_dirs = [data_dir]
    # the synthetic launch folder lives at the data root, a sibling of the
    # datasets (e.g. data/synthetic, not data/human/synthetic)
    synthetic = data_dir.parent / "synthetic"
    if synthetic.is_dir() and not args.no_synthetic:
        data_dirs.append(synthetic)
        print(f"including synthetic launch data: {synthetic}")
    # the synthetic AI driving data (data/ai), opt-in via --ai-data
    if args.ai_data:
        ai = data_dir.parent / "ai"
        if ai not in data_dirs:
            if ai.is_dir():
                data_dirs.append(ai)
                print(f"including synthetic AI data: {ai}")
            else:
                print(f"warning: --ai-data is set but {ai} does not exist")
    # a split dataset (train/ + validation/ subfolders) uses its train split
    # by default, so training never sees the held-out episodes
    split = getattr(args, "split", None)
    if split is None and split_subdirs(data_dir):
        split = "train"
        print(f"using the train split of {data_dir} (pass --split to change)")
    dataset = load_dataset(data_dirs, split=split)
    print(dataset.summary())
    return dataset, data_dir
