"""Offline training on a recorded dataset (no game required).

The observation is the dataset's channels: the env's float channels plus the
LiDAR BEV image and the route channels (attack/turn/speed) when the dataset
carries them; ``--beams`` swaps the BEV image for 20 derived ultrasonic beams
instead, each one the distance to the first raised LiDAR return along its
bearing. ``--road-3d`` trades the picture of the road for its geometry: the
recorded ``road_front``/``road_back`` channels where the episodes carry them,
otherwise the road read off the corridor painted on their recorded BEV. ``--frames N`` feeds the policy N
frames of every channel, taken at
the growth-rate offsets back from each step (0, 1, 2, 3, 5, 8 ...); the
recorded episodes stay single-frame and the window is built per step, exactly
as the online stack does it.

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
from beamng_tech_env.core.constants import REAR_BEAMS
from beamng_tech_env.wrappers import (
    beams_space,
    bev_crop_space,
    bev_to_road,
    crop_bev,
    obs_to_beams,
    road_space,
)

from data.dataset import load_dataset, resolve_dataset, split_subdirs
from train.common import (
    ALGOS,
    DEFAULT_STEPS,
    action_target,
    bev_policy_kwargs,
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


def _on_road_mask(ep: dict):
    """Which steps of an episode were on the road the route runs on, or None.

    The recorded `on_road` channel is the same test the reward's off-road penalty
    uses, so the filter keeps the steps the car was actually driving on the road
    and drops the ones where it was off it. An episode with no such channel, or
    with one that reads zero everywhere, has nothing to filter on - that is what a
    run with no route records - and is kept whole rather than emptied.
    """
    channel = ep["obs"].get("on_road")
    if channel is None:
        return None
    mask = np.asarray(channel, dtype=float).reshape(-1) > 0.5
    return mask if mask.any() else None


def _base_space(dataset, use_beams: bool, bev_crop: str, road3d: bool):
    """The unstacked observation space a dataset is read through.

    The road-as-geometry layout drops the BEV image and adds the road's margin
    points; the beams can ride along with it, since they are read off the road's
    own margin points rather than off the image. Everything else is the beams or
    the (possibly cut) BEV.
    """
    if road3d:
        return beams_space(road_space(dataset.observation_space), use_beams)
    return bev_crop_space(beams_space(dataset.observation_space, use_beams),
                          bev_crop)


def build_replay_buffer(dataset, use_beams: bool = True, frames: int = 1,
                        bev_crop: str = "full", on_road_only: bool = False,
                        road3d: bool = False, lidar_beams: bool = False):
    """An SB3 DictReplayBuffer from a dataset, in the requested observation
    mode: "beams" (20 floats, the default) or the raw "bev" image, with every
    step observed as the ``frames`` frames at the growth-rate offsets back from
    it (spaced by the growth rate: 0, 1, 3, 6, 11, 19, ...; 1 = no stacking).
    ``bev_crop`` keeps only part of the image ("half" its forward half, "quarter"
    that half cut to its middle columns) the way the online env's --half-bev and
    --quarter-bev do, and with it every step also carries the five beams pointing
    behind the car, measured on the whole recorded grid: the cut image keeps no
    ground behind the car, so those readings are the only rear awareness the
    policy has. Both read the road the route runs on by default, the corridor the
    env painted on the recorded BEV being that road; ``lidar_beams`` reads them off
    the LiDAR returns instead, the way the beams did before the road was carried as
    geometry. ``on_road_only`` drops the steps recorded off the road the route
    runs on, so the policy is imitated only on the driving the dataset shows on
    that road. ``road3d`` hands the policy the road as geometry instead of the
    picture of it: the recorded ``road_front``/``road_back`` channels when the
    episode carries them, otherwise the road read off the corridor painted on the
    recorded BEV (see :func:`bev_to_road`), since the raster is the only trace of the
    route's road an episode collected without the channels kept. ``done``
    is the terminated flag and each info carries TimeLimit.truncated so SB3
    bootstraps across truncations.

    The buffer is the whole dataset and stays on the CPU: the training loop
    moves each sampled batch to the training device, so a run on the GPU never
    has to fit the dataset in VRAM.
    """
    from stable_baselines3.common.buffers import DictReplayBuffer

    if road3d:
        # the road channel takes the BEV image out of the observation outright,
        # so there is no image left to cut; the beams stay, read off the road
        bev_crop = "full"
    float_keys = [k for k in dataset.observation_space.spaces.keys()
                  if k not in ("bev", "road_front", "road_back")]
    base = _base_space(dataset, use_beams, bev_crop, road3d)
    space = stacked_space(base, frames)
    # the grid the buffer's image keeps: the recorded episodes usually still carry
    # the whole BEV, so the cut is made as each step is read
    bev_grid = base.spaces["bev"].shape[1:] if "bev" in base.spaces else None
    if road3d and not any("road_front" in ep["obs"] or "bev" in ep["obs"]
                          for ep in dataset.episodes):
        raise SystemExit(
            "--road-3d needs the road the route runs on, and this dataset has "
            "neither recorded road channels nor a BEV to read them off"
        )
    act_space = dataset.action_space
    # which steps of each episode make it into the buffer, decided before the
    # buffer is sized so it holds exactly the transitions the policy trains on
    live = []
    for ep in dataset.episodes:
        mask = _on_road_mask(ep) if on_road_only else None
        live.append([s for s in range(len(ep["reward"]))
                     if mask is None or mask[s]])
    total = sum(len(keep) for keep in live)
    buffer = DictReplayBuffer(max(total, 1), space, act_space, device="cpu")
    for ep, keep in zip(dataset.episodes, live):
        if not keep:
            continue
        beams = obs_to_beams(ep["obs"], lidar=lidar_beams) if use_beams else None
        bev_keys = ["bev"] if "bev" in ep["obs"] else []
        # a dataset collected with --road-3d carries the geometry; one that did not
        # has only the corridor painted on its BEV to read the road from
        recorded = {key: ep["obs"].get(key) for key in ("road_front", "road_back")}
        derived_road = (bev_to_road(ep["obs"]["bev"], ep["obs"].get("drift_angle"),
                                    ep["obs"].get("airspeed"), ep["obs"].get("gear"))
                        if road3d and recorded["road_front"] is None and bev_keys
                        else None)
        # the cut drops the rows behind the car, so the rear arc of the beams is
        # carried as its own channel, read off the grid as recorded
        rear = None
        if not use_beams and bev_crop != "full" and bev_keys \
                and "rear_beams" not in ep["obs"]:
            rear = obs_to_beams(ep["obs"], lidar=lidar_beams)[..., REAR_BEAMS]
        steps = []
        for s in keep:
            obs = {k: ep["obs"][k][s] for k in float_keys}
            if use_beams:
                obs["beams"] = beams[s]
            else:
                for key in bev_keys:
                    image = np.asarray(ep["obs"][key][s])
                    obs[key] = image if image.shape[-2:] == bev_grid \
                        else crop_bev(image, bev_crop)
                if rear is not None:
                    obs["rear_beams"] = rear[s]
            if road3d:
                for key in ("road_front", "road_back"):
                    obs[key] = (recorded[key][s] if recorded[key] is not None
                                else derived_road[key][s])
            steps.append(obs)
        for i, s in enumerate(keep):
            # the episode's last kept step has no successor among the kept steps:
            # SB3's convention is to repeat the terminal observation
            obs = stack_window(steps, i, frames, base)
            next_obs = stack_window(steps, min(i + 1, len(steps) - 1), frames, base)
            buffer.add(
                obs=obs,
                next_obs=next_obs,
                action=ep["action"][s],
                reward=np.asarray(float(ep["reward"][s]), dtype=np.float32),
                done=np.asarray([bool(ep["terminated"][s])], dtype=np.float32),
                infos=[{"TimeLimit.truncated": bool(ep["truncated"][s])}],
            )
    buffer.full = True
    if on_road_only:
        print(f"[bc] on-road filter: {total} of {len(dataset)} recorded steps "
              "are on the road the route runs on, and those are what the policy "
              "is cloned on")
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
                  verbose=0, tensorboard_log=None, device=args.device,
                  policy_kwargs=bev_policy_kwargs(obs_space))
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
                       bev_crop: str = "full", on_road_only: bool = False,
                       road3d: bool = False, lidar_beams: bool = False):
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
                               bev_crop=bev_crop, on_road_only=on_road_only,
                               road3d=road3d, lidar_beams=lidar_beams)


def cmd_offline(args) -> None:
    args.steps = args.steps or DEFAULT_STEPS[args.algo]
    use_beams = args.beams
    frames = args.frames
    bev_crop = ("quarter" if args.quarter_bev
                else "half" if args.half_bev else "full")
    road3d = getattr(args, "road_3d", False)
    lidar_beams = getattr(args, "lidar_beams", False)
    if road3d and bev_crop != "full":
        # the road as geometry takes the BEV image out of the observation, so
        # there is no image left to cut
        print("note: --road-3d takes the BEV image out of the observation, so "
            "--half-bev and --quarter-bev have no effect on this run")
        bev_crop = "full"
    # a beam is cut where its ray leaves the route's road, and the road geometry
    # describes a road the car is not on: either way, cloning by default imitates
    # only the steps the car was actually driving on that road
    on_road_only = (use_beams or road3d) \
        and not getattr(args, "no_onroad_filter", False)
    dataset, data_dir = load_training_dataset(args)
    # SB3 behavior cloning: the observation is the dataset's channels (the BEV
    # image by default, the 20 beams with --beams, the road's margin points with
    # --road-3d), each step seen as the last ``frames`` frames of every channel
    buffer = build_replay_buffer(dataset, use_beams=use_beams, frames=frames,
                                 bev_crop=bev_crop, on_road_only=on_road_only,
                                 road3d=road3d, lidar_beams=lidar_beams)
    obs_space = stacked_space(_base_space(dataset, use_beams, bev_crop, road3d),
                             frames)
    val_buffer = _validation_buffer(args, data_dir, use_beams, frames, bev_crop,
                                    on_road_only, road3d, lidar_beams)
    train_bc(args, buffer, obs_space, dataset.action_space, val_buffer)
