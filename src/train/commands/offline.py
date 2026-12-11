"""Offline training on a recorded dataset (no game required).

The observation is the dataset's channels: the env's float channels plus the
LiDAR BEV image and the route channels (next/attack/turns) when the dataset
carries them; ``--beams`` swaps the BEV image for 20 derived ultrasonic beams
instead, and ``--road-beams`` measures those beams from the edge of the road
surface the recorded pose sits on (the cached navigraph, see ``--roads``) - the
frames recorded off the episode's route keep their LiDAR beams, exactly like the
live ``--road-beams`` wrapper. ``--frames N`` feeds the policy the last N frames
of every channel (the recorded episodes stay single-frame; the window is built
per step, exactly as SB3's VecFrameStack does it online).

``train.py offline --algo {ppo,td3}`` - behavior cloning (SB3): PPO imitates
the recorded actions by maximising their log-likelihood; TD3 is deterministic,
so it regresses its action output onto them (MSE) instead. Needs no reward
signal; it can only match the quality of the data, never exceed it.

When the dataset carries a ``validation/`` split (``data.curate split``), the
loss and action RMSE are measured on those held-out episodes too - every
``--log-every`` steps and once at the end - so the printed numbers show
generalisation instead of how well the policy memorised what it trained on.
"""
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from beamng_tech_env.core.constants import DEFAULT_LEVEL, LIDAR_MAX_DIST, N_BEAMS
from beamng_tech_env.core.roads import Route
from beamng_tech_env.wrappers import beams_space, obs_to_beams

from data.dataset import load_dataset, resolve_dataset, split_subdirs
from data.regenerate import load_navigraph
from train.common import (
    ALGOS,
    DEFAULT_STEPS,
    action_target,
    domain_action,
    load_training_dataset,
    stack_window,
    stacked_space,
)


def make_dummy_env(obs_space: gym.spaces.Space, act_space: gym.spaces.Space) -> gym.Env:
    """A do-nothing env with the dataset's spaces.

    Only used to instantiate an SB3 model (which reads the spaces and builds
    the policy); it is never stepped, so the dynamics are irrelevant.
    """

    class _Dummy(gym.Env):
        observation_space = obs_space
        action_space = act_space

        def reset(self, seed=None, options=None):
            return self.observation_space.sample(), {}

        def step(self, action):
            return self.observation_space.sample(), 0.0, True, False, {}

    return _Dummy()


def episode_beams(ep, navigraph):
    """The 20 road-edge beams for every frame of one recorded episode, or None
    when the episode carries no recorded pose/route geometry to derive them from
    (older datasets), in which case the caller falls back to the LiDAR beams.

    The episode's own route is rebuilt from the geometry the collector saved
    with it (see data.collector._route_payload), so a frame counts as being on
    the road only while its pose is still on that route - the same test the env
    truncates on - and every frame recorded after the car left it keeps the
    beams derived from its recorded LiDAR BEV.
    """
    geo = ep.get("geo") or {}
    pos, fwd, left = geo.get("bev_pos"), geo.get("bev_fwd"), geo.get("bev_left")
    centerline = geo.get("route_centerline")
    if pos is None or fwd is None or left is None or centerline is None:
        return None
    route = Route.from_geometry(navigraph, centerline,
                                geo.get("route_waypoints"),
                                geo.get("route_gate_s"))
    lidar = obs_to_beams(ep["obs"])
    beams = np.empty((len(pos), N_BEAMS), np.float32)
    # the search is anchored on the previous step's progress, so a route that
    # passes close to a part of itself further along does not put the car on it
    near_s = 0.0
    for i in range(len(pos)):
        s = route.progress_on_route(pos[i], near_s=near_s)
        if not np.isfinite(s):
            beams[i] = lidar[i]
            continue
        near_s = float(s)
        beams[i] = navigraph.beam_edge_distances(
            pos[i], fwd=fwd[i], left=left[i]) / LIDAR_MAX_DIST
    return beams


def build_replay_buffer(dataset, use_beams: bool = True, frames: int = 1,
                        navigraph=None):
    """An SB3 DictReplayBuffer from a dataset, in the requested observation
    mode: "beams" (20 floats, the default) or the raw "bev" image, with every
    step observed as the last ``frames`` frames of each channel (1 = no
    stacking). ``done`` is the terminated flag and each info carries
    TimeLimit.truncated so SB3 bootstraps across truncations.

    When ``navigraph`` is given the beams come from the edge of the road surface
    (see :func:`episode_beams`) instead of the LiDAR BEV; episodes whose
    recording has no pose/route geometry still use the LiDAR beams.

    The buffer is the whole dataset and stays on the CPU: the training loop
    moves each sampled batch to the training device, so a run on the GPU never
    has to fit the dataset in VRAM.
    """
    from stable_baselines3.common.buffers import DictReplayBuffer

    float_keys = [k for k in dataset.observation_space.spaces.keys()
                  if k != "bev"]
    base = beams_space(dataset.observation_space, use_beams)
    space = stacked_space(base, frames)
    act_space = dataset.action_space
    buffer = DictReplayBuffer(len(dataset), space, act_space, device="cpu")
    no_geometry = 0
    for ep in dataset.episodes:
        t = len(ep["reward"])
        beams = None
        if use_beams:
            if navigraph is not None:
                beams = episode_beams(ep, navigraph)
                if beams is None:
                    no_geometry += 1
            if beams is None:
                beams = obs_to_beams(ep["obs"])
        bev_keys = ["bev"] if "bev" in ep["obs"] else []
        steps = []
        for s in range(t):
            obs = {k: ep["obs"][k][s] for k in float_keys}
            if use_beams:
                obs["beams"] = beams[s]
            else:
                for key in bev_keys:
                    obs[key] = ep["obs"][key][s]
            steps.append(obs)
        for s in range(t):
            # the episode's last step has no successor: SB3's convention is to
            # repeat the terminal observation
            obs = stack_window(steps, s, frames, base)
            next_obs = stack_window(steps, min(s + 1, t - 1), frames, base)
            buffer.add(
                obs=obs,
                next_obs=next_obs,
                action=ep["action"][s],
                reward=np.asarray(float(ep["reward"][s]), dtype=np.float32),
                done=np.asarray([bool(ep["terminated"][s])], dtype=np.float32),
                infos=[{"TimeLimit.truncated": bool(ep["truncated"][s])}],
            )
    buffer.full = True
    if no_geometry:
        print(f"[bc] {no_geometry} of {len(dataset.episodes)} episodes carry no "
              "recorded pose/route geometry: their beams came from the LiDAR BEV")
    return buffer


def _move(batch_obs, device):
    if isinstance(batch_obs, dict):
        return {k: v.to(device) for k, v in batch_obs.items()}
    return batch_obs.to(device)


def _eval_metrics(policy, buffer, stochastic: bool, device: str,
                  batch_size: int = 512):
    """The policy's loss and action RMSE over every transition in a buffer,
    measured with the policy in eval mode (no gradient, no entropy bonus).

    Returns ``(loss, rmse)``: the loss is the mean negative log-likelihood for
    a stochastic policy and the MSE for a deterministic one, and the RMSE is
    the gap between the policy's mean action and the recorded one, in
    normalized action units ([-1, 1]). The batches come from the buffer's own
    sampler, so they are shaped exactly like the training batches."""
    n = buffer.size()
    if n == 0:
        return None
    loss_sum = sq_sum = 0.0
    policy.set_training_mode(False)
    try:
        with th.no_grad():
            for start in range(0, n, batch_size):
                batch = buffer._get_samples(
                    np.arange(start, min(start + batch_size, n)))
                obs = _move(batch.observations, device)
                recorded = batch.actions.to(device)
                # a squashed policy (TD3) has to be measured in its own output
                # domain, see action_target
                target = action_target(policy, recorded)
                if stochastic:
                    dist = policy.get_distribution(obs)
                    loss = -dist.log_prob(target).mean()
                    pred = dist.mode()
                else:
                    pred = policy.forward(obs, deterministic=True)
                    loss = th.nn.functional.mse_loss(pred, target)
                count = recorded.shape[0]
                loss_sum += loss.item() * count
                sq_sum += ((domain_action(policy, pred) - recorded) ** 2).mean().item() * count
    finally:
        policy.set_training_mode(True)
    return loss_sum / n, float(th.sqrt(th.as_tensor(sq_sum / n)))


def train_bc(args, buffer, obs_space, act_space, val_buffer=None) -> None:
    """Behavior cloning: imitate the recorded actions.

    Uses the policy's own objective. A Gaussian policy (PPO) has a
    distribution over actions, so it maximises the log-likelihood of the
    recorded actions. A deterministic policy (TD3) has no distribution, so it
    regresses its action output onto the recorded actions (MSE) instead.

    When ``val_buffer`` is given, the same loss and RMSE are also measured on
    it (the held-out split) every ``--log-every`` steps and once at the end,
    so the printed numbers say how well the policy generalises rather than how
    well it memorised the training episodes.
    """
    MODEL, POLICY = ALGOS[args.algo]
    print(f"Training config: {MODEL} {POLICY}")
    model = MODEL(POLICY, make_dummy_env(obs_space, act_space),
                  verbose=0, tensorboard_log=None, device=args.device)
    if args.init:
        model = MODEL.load(args.init, env=make_dummy_env(obs_space, act_space),
                           verbose=0, device=args.device)
    policy = model.policy
    policy.to(args.device)
    # PPO policies expose a Gaussian distribution; TD3 is deterministic and
    # only has forward(), so the cloning objective differs
    stochastic = hasattr(policy, "get_distribution")
    # weight decay on the deterministic (TD3) policy: its tanh actor drifts to
    # the action bounds, where its gradient is exactly zero and it stops
    # learning; decay is the term that still acts there (see DEFAULT_WEIGHT_DECAY)
    optimizer = th.optim.Adam(
        policy.parameters(), lr=args.lr,
        weight_decay=0.0 if stochastic else args.weight_decay)
    policy.set_training_mode(True)

    def val_report():
        """The held-out loss and RMSE, or an empty string without a split."""
        if val_buffer is None:
            return ""
        loss, rmse = _eval_metrics(policy, val_buffer, stochastic, args.device)
        return f"  | val loss={loss:.4f}  val rmse={rmse:.4f}"

    if val_buffer is not None:
        print(f"[bc] holding out {val_buffer.size()} transitions "
              "for validation")
        print(f"[bc] step {0:7d}/{args.steps}  {val_report()}")

    step = 0
    try:
        for step in range(1, args.steps + 1):
            batch = buffer.sample(args.batch_size)
            obs = _move(batch.observations, args.device)
            actions = batch.actions.to(args.device)
            target = action_target(policy, actions)
            if stochastic:
                dist = policy.get_distribution(obs)
                log_prob = dist.log_prob(target)
                # optional entropy bonus keeps the policy from collapsing early
                entropy = dist.entropy()
                loss = -log_prob.mean() - args.entropy_coef * entropy.mean()
                pred = dist.mode()
            else:
                pred = policy.forward(obs, deterministic=True)
                loss = th.nn.functional.mse_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % args.log_every == 0:
                # rmse between the action the policy would send to the game and
                # the recorded one, in the env's action units
                rmse = th.sqrt(((domain_action(policy, pred) - actions) ** 2).mean()).item()
                if stochastic:
                    print(f"[bc] step {step:7d}/{args.steps}  "
                          f"nll={-log_prob.mean().item():.4f}  "
                          f"entropy={entropy.mean().item():.4f}  rmse={rmse:.4f}"
                          f"{val_report()}")
                else:
                    print(f"[bc] step {step:7d}/{args.steps}  "
                          f"mse={loss.item():.4f}  rmse={rmse:.4f}"
                          f"{val_report()}")
    except KeyboardInterrupt:
        out = _save(model, _out_path(args, step))
        print(f"[bc] final validation{val_report()}")
        print(f"[bc] interrupted at step {step}; resume with "
              f"--init {out} --steps <remaining>")
        return
    print(f"[bc] final validation{val_report()}")
    _save(model, _out_path(args))


def _out_path(args, step=None) -> Path:
    """Model output path; the default name tags the algo and (partial) steps."""
    if args.out:
        return Path(args.out)
    total = step if step is not None else args.steps
    return Path(f"models/bc/{args.algo}/{resolve_dataset(args.data).name}"
                f"_steps{total}.zip")


def _save(model, out) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"saved model -> {out}")
    return out


def _validation_buffer(args, data_dir, use_beams: bool, frames: int,
                       navigraph=None):
    """A replay buffer of the held-out split, or None when there is none.

    A dataset with no ``train/`` + ``validation/`` subdirectories has nothing
    to hold out, and when the user trains on the eval split itself
    (``--split validation --val-split validation``) the two would be the same
    episodes, so the evaluation is skipped rather than leaking."""
    split = args.val_split
    if args.no_val or not split:
        return None
    splits = {sub.name for sub in split_subdirs(data_dir)}
    if split not in splits:
        print(f"[bc] no {split}/ split in {data_dir}: reporting training "
              "numbers only")
        return None
    if (args.split or "train") == split:
        print(f"[bc] training on the {split} split: nothing left to validate "
              "against")
        return None
    val_dataset = load_dataset(data_dir, split=split)
    return build_replay_buffer(val_dataset, use_beams=use_beams, frames=frames,
                              navigraph=navigraph)


def cmd_offline(args) -> None:
    args.steps = args.steps or DEFAULT_STEPS[args.algo]
    use_beams = args.beams or args.road_beams
    frames = args.frames
    dataset, data_dir = load_training_dataset(args)
    # --road-beams reads the road network the episode was driven on, fetched
    # from the game and cached the first time it is asked for
    navigraph = None
    if args.road_beams:
        roads = Path(args.roads) if args.roads else (
            Path("data/roads") / f"{DEFAULT_LEVEL}.npz")
        navigraph = load_navigraph(roads, DEFAULT_LEVEL, label="bc")
        print(f"[bc] road beams from {roads} "
              f"({navigraph.num_segments} segments)")
    # SB3 behavior cloning: the observation is the dataset's channels (the BEV
    # image by default, the 20 beams with --beams/--road-beams), each step seen
    # as the last ``frames`` frames of every channel
    buffer = build_replay_buffer(dataset, use_beams=use_beams, frames=frames,
                                 navigraph=navigraph)
    obs_space = stacked_space(beams_space(dataset.observation_space, use_beams),
                             frames)
    val_buffer = _validation_buffer(args, data_dir, use_beams, frames, navigraph)
    train_bc(args, buffer, obs_space, dataset.action_space, val_buffer)
