"""Regenerate dataset episodes from BeamNG ``.rpl`` replays.

Two modes:

- **offline** (the default): no game. Each episode is rebuilt from its
  ``.rpl`` (the recorded pose/electrics are the ground truth for the
  driving): the pose/electrics-derived channels (drift, airspeed, gear, rpm,
  IMU, action) and the reward (the current formula) are recomputed, while the
  channels the ``.rpl`` doesn't carry (the force feedback, the per-step
  damage) are reused from the original episode. The ``bev`` channel is the corrected
  LiDAR: the original episode's LiDAR BEV, corrected against the road
  network (a bare ``.rpl`` has no LiDAR returns, so there the road BEV is
  the LiDAR: road surface = road level, off-road = obstacle). The route is the
  one a live pass recorded with the episode (its centerline and gates, rebuilt
  verbatim), so the route channels (attack, turn, speed, the route's target
  speed, the distance off the centerline and the on-road flag) and the
  route-based part of the reward are the real ones; an episode with no recorded
  route reads neutral. The
  episode's step grid (20 Hz) is kept; the ``.rpl`` is aligned to it first,
  since a curated episode may start part-way into its ``.rpl`` (the leading
  idle is truncated away). The game is used once, only to fetch the road
  network into the cache (``--roads``) when it is missing.
- **live** (``--lidar``): plays each ``.rpl`` in the game with the
  :class:`~beamng_tech_env.envs.replay_env.BeamNGReplayEnv` (which sources
  the pose/electrics from the ``.rpl`` and reads the LiDAR BEV live) and
  records the regenerated observation/action/reward with the
  :class:`~data.collector.TrajectoryCollector`. This is also where the route is
  generated: the replay env plans it with the game's own pathfinding between the
  replay's first and last pose, splitting a leg wherever the driving leaves it
  (see :func:`beamng_tech_env.core.roads.recording_route`), and the collector
  saves that geometry with the episode - a recording no planned route matches
  within ROUTE_DIVERGENCE_MAX gets no route at all. The FFB is reused from the
  source episode, as in offline mode: the replayed vehicle is a clone the
  game's hydros module doesn't drive, so the live read is always 0.

The ``.rpl`` files must be playable in-game (live mode), so each is copied
into the game's ``replays/`` folder (if not already there) and referenced by
its game-relative path. In live mode the game must be launchable (BNG_HOME
set); in offline mode only the road-network fetch needs it (and only when
the cache is missing).

``--data`` is the dataset directory (e.g. ``data/human``): the replays to
regenerate are taken from the dataset itself, each episode's recorded
``replay`` path, in episode order, so the regenerated dataset corresponds
1:1 to the curated one (episodes without a usable ``.rpl`` are skipped).
A folder of ``.rpl`` files (or a single ``.rpl``) is also accepted, but
pointing it at the game's ``replays/`` folder would pick up replays from
other sessions.

    python -m data.regenerate --data data/human --out data/human-regen
    python -m data.regenerate --data data/human --out data/human-regen --lidar
    python -m data.regenerate --data <one.rpl> --out data/regen --limit 1

The output directory is appended to (episode indices continue past any
existing ``episode_*.npz``), so re-running after an interruption resumes.
"""

import argparse
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    ANGLE_MAX,
    BEV_LEVELS,
    BEV_N,
    BEV_ROAD_LEVEL,
    DEFAULT_LEVEL,
    DEFAULT_STEERING_WHEEL_LOCK,
    MAX_GEAR,
    TICK_DT,
    gear_to_action,
    steering_action_from_position,
    wheel_position_deg,
)
from beamng_tech_env.core.obs import (
    bev_rotation_angle,
    correct_lidar_bev,
    derive_imu,
    draw_route_corridor,
    drift_from_state,
    reanchor_bev,
    state_snapshot,
)
from beamng_tech_env.core.reward import compute_reward
from beamng_tech_env.core.roads import (
    Navigraph,
    Route,
    car_grid_axes,
)
from beamng_tech_env.core.rpl import RplTrajectory, game_save_dir, quat_to_axes
from beamng_tech_env.wrappers import (
    neutral_route_obs,
    route_channels,
)

from data.collector import DEFAULT_STEERING_LAG, TrajectoryCollector, _route_payload, _stack_poses
from data.curate import _find_replay, _load_episode
from data.dataset import episode_paths

ENV_ID = "beamng_tech_env/BeamNGReplay-v0.39"
LEVEL = DEFAULT_LEVEL
# a .rpl is only trusted for an episode when the alignment is this good
ALIGN_MIN_CORR = 0.9


def _dataset_pairs(data_dir: Path) -> list:
    """The ``(episode_path, rpl_path)`` of a dataset's episodes, in episode
    order.

    Each ``episode_*.npz`` stores the game-relative path of the ``.rpl`` that
    recorded it (``meta["replay"]``); each is resolved against the dataset's
    ``replays/`` subfolder, the shared ``replays/`` folder beside the dataset,
    then the game's replays folder. Episodes
    without a usable ``.rpl`` are skipped with a note."""
    pairs = []
    for path in episode_paths(data_dir):
        with np.load(path, allow_pickle=True) as d:
            replay = str(d["replay"].item()) if "replay" in d.files else ""
        if not replay:
            print(f"[regenerate] {path.name}: no replay recorded; skipping")
            continue
        src = _find_replay(data_dir, replay)
        if src is None:
            print(f"[regenerate] {path.name}: replay {replay!r} not found; skipping")
            continue
        pairs.append((path, src))
    return pairs


def _find_pairs(folder) -> list:
    """The ``(episode_path, rpl_path)`` pairs to regenerate: a dataset
    directory (each episode's recorded ``.rpl``, in episode order), a folder
    of ``.rpl`` (or a single ``.rpl``, no episode), or a directory with a
    ``replays/`` subfolder."""
    folder = Path(folder)
    if folder.suffix == ".rpl":
        return [(None, folder)]
    if episode_paths(folder):
        return _dataset_pairs(folder)
    candidates = sorted(folder.glob("*.rpl"))
    if not candidates:
        candidates = sorted(folder.glob("replays/*.rpl"))
    return [(None, c) for c in candidates if c.is_file()]


def _game_relative(replay: Path) -> str:
    """Ensure ``replay`` is in the game's ``replays/`` folder (the ``.rpl``
    must be there for both the in-game playback and the offline parse); return
    its game-relative path (``replays/<name>.rpl``)."""
    game_replays = game_save_dir() / "replays"
    game_replays.mkdir(parents=True, exist_ok=True)
    dest = game_replays / replay.name
    if dest.resolve() != replay.resolve():
        shutil.copy2(replay, dest)
    return f"replays/{replay.name}"


def _episode_index(path) -> int | None:
    """The index encoded in an ``episode_NNNNNN.npz`` filename, or None when
    the name doesn't match (e.g. a bare ``.rpl`` has no source episode)."""
    stem = Path(path).stem
    prefix = "episode_"
    if stem.startswith(prefix) and stem[len(prefix) :].isdigit():
        return int(stem[len(prefix) :])
    return None


def _out_index(ep_path, next_index: int) -> tuple:
    """The output index for a regenerated episode: the source episode's index
    (so a dataset keeps its numbering, gaps and all) or the next free index
    for a bare ``.rpl``. Returns ``(index, new_next_index)``."""
    idx = _episode_index(ep_path)
    if idx is None:
        idx = next_index
    return idx, max(next_index, idx + 1)


# -- offline regeneration ----------------------------------------------------
def _align_episode(air_ep, air_rpl) -> tuple:
    """The offset (s) at which the episode's airspeed series matches the
    ``.rpl``'s (resampled to the episode's 20 Hz grid), by sliding-window
    correlation. Returns ``(offset_s, corr)``; ``(None, 0.0)`` when the ``.rpl``
    is shorter than the episode.

    The ``.rpl`` recording starts at the episode's start in the game, but a
    curated episode may begin later (the leading idle is truncated away), so
    the episode sits at some offset inside the ``.rpl``. A (nearly)
    stationary episode has no signal to align on: offset 0 is assumed."""
    T = len(air_ep)
    if len(air_rpl) < T:
        return None, 0.0
    a = air_ep - air_ep.mean()
    an = float(np.linalg.norm(a))
    if an < 1e-9:
        return 0.0, 1.0
    a /= an
    win = np.lib.stride_tricks.sliding_window_view(air_rpl, T)
    w = win - win.mean(axis=1, keepdims=True)
    wn = np.linalg.norm(w, axis=1)
    corr = np.zeros(len(win))
    ok = wn > 1e-9
    corr[ok] = (w[ok] @ a) / wn[ok]
    i = int(np.argmax(corr))
    return i * TICK_DT, float(corr[i])


def _resample_rpl(rpl, times):
    """The ``.rpl``'s state/electrics on an explicit time grid (seconds).

    pos/vel are linearly interpolated; dir/up (from the quaternion) and the
    electrics come from the nearest frame. Returns ``(states, electrics)``
    where ``states`` is a list of State-sensor-shaped dicts (pos/vel/dir/up/
    time) and ``electrics`` a list of the raw recorded dicts (or None)."""
    pos = np.stack([np.interp(times, rpl.t, rpl.pos[:, k]) for k in range(3)], axis=1)
    vel = np.stack([np.interp(times, rpl.t, rpl.vel[:, k]) for k in range(3)], axis=1)
    idx = np.clip(np.searchsorted(rpl.t, times), 0, len(rpl.t) - 1)
    states = []
    for i in range(len(times)):
        fwd, _left, up = quat_to_axes(rpl.quat[idx[i]])
        states.append({"pos": pos[i], "vel": vel[i], "dir": fwd, "up": up, "time": float(times[i])})
    return states, [rpl.electrics[i] for i in idx]


def _route_from_geometry(geometry, navigraph=None):
    """The route as it was recorded: rebuilt from the geometry the collector
    saved with an episode (``centerline`` / ``waypoints`` / ``gate_s`` /
    ``half_widths``), or None when there is none.

    Routes are generated by the live pass (``--lidar``), where the replay env
    plans them with the game (see
    :func:`beamng_tech_env.core.roads.recording_route`); offline regeneration
    only carries over the route an episode already has, so it stays route-aware
    without needing the game. ``navigraph`` is the cached road network: an
    episode recorded before the road widths were stored gets its surface widths
    read off it, so the on-road test still uses the road's edges.
    """
    if geometry is None:
        return None
    centerline = geometry.get("centerline")
    if centerline is None or len(centerline) < 2:
        return None
    try:
        return Route.from_geometry(navigraph, centerline,
                                   geometry.get("waypoints"),
                                   geometry.get("gate_s"),
                                   geometry.get("half_widths"))
    except Exception as exc:
        print(f"[regenerate] could not rebuild the route: {exc}")
        return None


def _regenerate_offline(ep, rpl, navigraph, steering_lag=DEFAULT_STEERING_LAG):
    """Rebuild one episode offline from its ``.rpl``. ``ep`` is a loaded
    episode (the :func:`data.curate._load_episode` layout) or None (a bare
    ``.rpl`` with no original episode to reuse); ``rpl`` its RplTrajectory;
    ``navigraph`` the cached road network. Returns the rebuilt episode dict
    (same layout), or None when the ``.rpl`` can't be aligned to the episode.

    The ``.rpl`` is the ground truth for the driving: the
    pose/electrics-derived channels, the road BEV and the reward are
    recomputed from it. The channels the ``.rpl`` doesn't carry (the force
    feedback, the per-step damage) are reused from ``ep``. The ``bev``
    channel is the corrected LiDAR: the original episode's LiDAR BEV,
    corrected against the road network (its step i is the same physics tick
    as this one), or - for a bare ``.rpl`` with no LiDAR - synthesized from
    the road BEV (road surface = road level, off-road = obstacle), the same
    convention the env's corrected LiDAR produces. The route is the one a live
    pass recorded with the episode (the game plans it, see _run_live), so the
    route channels, the route progress and the route-based part of the reward
    are recomputed per step; an episode with no recorded route stays neutral.
    The rebuilt episode is cut at the first pose that leaves the route (no
    perpendicular through it meets the route, see Route.progress_on_route), the
    same cut the live env makes."""
    obs_in = ep["obs"] if ep is not None else {}
    bev_in = obs_in.get("bev")  # the original LiDAR BEV (T, 1, n, n) or None
    if ep is not None:
        T = len(ep["reward"])
        air_ep = np.asarray(obs_in.get("airspeed", np.zeros(T))).reshape(-1) * AIRSPEED_MAX_KPH
    else:
        T = int(round(rpl.t[-1] / TICK_DT)) + 1
        air_ep = None
    # the .rpl's airspeed on the episode's 20 Hz grid, for the alignment
    air_rpl = np.interp(
        np.arange(0, rpl.t[-1] + TICK_DT, TICK_DT), rpl.t, np.linalg.norm(rpl.vel, axis=1) * 3.6
    )
    if air_ep is None:
        offset, corr = 0.0, 1.0
    else:
        offset, corr = _align_episode(air_ep, air_rpl)
        if offset is None or corr < ALIGN_MIN_CORR:
            print(f"[regenerate] no reliable .rpl alignment (corr {corr:.2f}); skipping")
            return None
    times = np.minimum(offset + np.arange(T) * TICK_DT, rpl.t[-1])
    states, electrics = _resample_rpl(rpl, times)
    # the route the episode was driven on: the .rpl carries no route, so offline
    # regeneration can only carry the one a live pass recorded with the episode
    # (the route itself is planned by the game - see _run_live)
    route = _route_from_geometry((ep or {}).get("route"), navigraph)

    obs = {
        k: []
        for k in ("rpm", "imu_acc", "imu_angvel", "drift_angle", "airspeed",
                  "is_shifting", "gear", "steering",
                  "attack", "turn", "speed",
                  "target_speed", "centerline_dist", "on_road")
    }
    ffb, bev = [], []
    action_hist, reward_hist, info_hist = [], [], []
    pose_hist, progress_hist = [], []
    wheel_hist = []  # the wheel angle per step, for the delayed steering channel
    prev_state = None
    prev_pos = None
    # the route progress and attack angle of the previous step, for the reward's
    # route terms (None / NaN when there is no route): the progress is the
    # strict one, the arc length where the perpendicular through the car meets
    # the route, so a step that left the route has no delta to carry over
    prev_progress = None
    prev_attack = float("nan")
    # the car's arc length along the route as of the previous step: the stretch
    # of route it is on is found near this, so a route that comes back close to
    # a stretch it drove long ago does not read the car as kilometres into its
    # own route (see Route.progress_on_route's near_s)
    track_s = 0.0
    # whether the rebuilt episode was cut where the driving left the route
    left_route = False
    # the BEV grid rotation of the previous step, reused by a step that
    # registers a hit (the same travel-direction freeze the live env applies,
    # see VehicleRig._bev_rotation_angle)
    prev_angle = 0.0
    for i in range(T):
        state = states[i]
        e = electrics[i] or {}
        drift = drift_from_state(state)
        acc, angvel = derive_imu(prev_state, state)
        if drift["airSpeed"] <= 1.0:  # mirrors rig.get_obs
            acc = np.zeros(3, dtype=np.float32)
            angvel = np.zeros(3, dtype=np.float32)
        acc, angvel = acc, angvel
        prev_state = state_snapshot(state)
        is_shifting = bool(e.get("is_shifting", e.get("isShifting", 0)))
        gear = float(e.get("gear", 0.0))
        pb = float(e.get("parkingbrake_input", 0.0))
        th = float(e.get("throttle_input", 0.0))
        brake = float(e.get("brake_input", 0.0))
        obs["rpm"].append(
            np.clip(e.get("rpm", 0.0) / e["maxrpm"], 0.0, 1.0) if e.get("maxrpm") else 0.0
        )
        obs["imu_acc"].append(acc)
        obs["imu_angvel"].append(angvel)
        obs["drift_angle"].append(np.clip(drift["angle"] / ANGLE_MAX, -1.0, 1.0))
        obs["airspeed"].append(min(AIRSPEED_MAX_KPH, drift["airSpeed"]) / AIRSPEED_MAX_KPH)
        obs["is_shifting"].append(1.0 if is_shifting else 0.0)
        obs["gear"].append((gear + 1.0) / (MAX_GEAR + 1.0))
        # on-road determination (mirrors the live env): the car's position
        # against the road the route runs on - its centerline widened to the
        # road edges and rasterized - and the strict navigraph check when there
        # is no route. Read before the route channels so the channels and the
        # reward use the same answer for this step
        if route is not None:
            on_road = route.on_road(state["pos"])
        else:
            try:
                on_road = navigraph.is_on_road(state["pos"])
            except Exception:
                on_road = None
        # the route channels at this step, from the rebuilt route evaluated at
        # the .rpl pose - the same math the live env uses (wrappers.route_channels)
        if route is None:
            channels = neutral_route_obs()
            progress = float("nan")
            on_route = float("nan")
            attack = float("nan")
            centerline_dist = float("nan")
            ideal_speed = float("nan")
        else:
            # the strict progress: NaN when the perpendicular through the car
            # meets no part of the route, i.e. the car has left it (see reward).
            # Anchored on the previous step's progress, so the reward and the
            # attack angle use the stretch the car is actually driving
            on_route = route.progress_on_route(state["pos"], near_s=track_s)
            if np.isfinite(on_route):
                track_s = float(on_route)
            progress = float(route.progress(state["pos"]))
            attack = route.attack_angle(state["pos"], state["dir"], track_s)
            # how far this pose sits from the route's centerline: the reward fades
            # to 0 across CENTERLINE_CORRIDOR metres of it, and the drift term
            # across the narrower DRIFT_CORRIDOR (see reward.corridor_factor)
            centerline_dist = route.centerline_distance(state["pos"])
            # the speed the route asks for at this pose (core.roads.Route.ideal_speed):
            # the reward pays for matching it, so an offline episode has to be
            # scored with the same ideal speed the car observed
            ideal_speed = route.ideal_speed(state["pos"], drift["airSpeed"],
                                           on_route)
            channels = route_channels(route, state["pos"], state["dir"], track_s,
                                      airspeed=drift["airSpeed"],
                                      ideal_speed=ideal_speed,
                                      centerline_dist=centerline_dist,
                                      on_road=on_road)
        for key in ("attack", "turn", "speed", "target_speed",
                    "centerline_dist", "on_road"):
            obs[key].append(channels[key])
        progress_hist.append(progress)
        # the wheel position the replay actually had, in the steering axes'
        # convention (the recorded electrics angle is negated
        # relative to the steering input), normalised by the wheel lock - the
        # same channel the live env observes
        wheel_deg = wheel_position_deg(e.get("steering", 0.0))
        wheel = float(np.clip(wheel_deg / DEFAULT_STEERING_WHEEL_LOCK, -1.0, 1.0))
        wheel_hist.append(wheel)
        # written ``steering_lag`` steps older than this step, so a regenerated
        # episode carries the same delayed steering channel the collector writes
        obs["steering"].append(wheel_hist[-1 - steering_lag]
                               if len(wheel_hist) > steering_lag else wheel)
        # the recorded action (the drive env's human-mode applied_action): the
        # two steering axes encode that wheel position, as a fraction of the
        # wheel lock on the axis of its direction; the brake pedal is its own
        # axis and the throttle rides on the gear the driver was in
        steering = steering_action_from_position(wheel_deg, DEFAULT_STEERING_WHEEL_LOCK)
        action = np.concatenate(
            [
                steering,
                np.array(
                    [
                        float(np.clip(brake, 0.0, 1.0)),
                        float(np.clip(pb, 0.0, 1.0)),
                    ],
                    dtype=np.float32,
                ),
                gear_to_action(int(round(gear)), th),
            ]
        )
        # the per-step damage is reused from the original episode (the .rpl
        # does not record it): it feeds both the reward and the travel-direction
        # freeze below
        dmg_delta = 0.0
        if ep is not None:
            dmg_delta = float(ep["info"][i].get("reward_components", {}).get("dmg_delta", 0.0))
        # the grid rotation for this step, frozen to the previous step's on a
        # hit: a crash pose has no reliable travel direction
        angle = bev_rotation_angle(drift, gear, damage_delta=dmg_delta, prev_angle=prev_angle)
        prev_angle = angle
        # the road grid (1.0 = drivable) around the car, from the cached
        # network (used to correct the LiDAR BEV below); an all-zero grid
        # when the rasterization fails
        try:
            fwd, left = car_grid_axes(state, gear, angle=angle)
            road = navigraph.to_bev(state["pos"], fwd=fwd, left=left)
        except Exception:
            fwd, left = None, None
            road = np.zeros((BEV_N, BEV_N), float)
        road = road
        # the BEV pose of this step, recorded with the episode so the offline
        # video can place the route geometry in the BEV (see _save_offline)
        pose_hist.append((state["pos"], fwd, left)
                         if fwd is not None else None)
        # the reward, with the per-step damage reused from the original episode
        # (the .rpl doesn't record it); the signed route-progress delta and the
        # attack-angle delta come from the rebuilt route, and are 0.0 when the
        # episode has no recorded route - exactly as the live env with no route
        distance = 0.0 if prev_pos is None else float(np.linalg.norm(state["pos"] - prev_pos))
        prev_pos = state["pos"]
        wp_delta = 0.0
        if (prev_progress is not None and np.isfinite(on_route)
                and np.isfinite(prev_progress)):
            wp_delta = on_route - float(prev_progress)
        # a step is off the route when a route exists but the perpendicular
        # through the car meets no part of it: no route reward at all
        off_route = route is not None and not np.isfinite(on_route)
        attack_delta = 0.0
        if np.isfinite(prev_attack) and np.isfinite(attack):
            # the attack angle's magnitude closing on the centerline: positive
            # when the car rotates back toward the route (see compute_reward)
            attack_delta = abs(float(prev_attack)) - abs(float(attack))
        prev_progress = on_route
        prev_attack = attack
        reward, comps = compute_reward(
            distance,
            drift["scoreAdded"],
            dmg_delta,
            wp_delta,
            offroad=on_road is False,
            reversing=drift["reversing"],
            attack_delta=attack_delta,
            off_route=off_route,
            centerline_dist=centerline_dist,
            airspeed=drift["airSpeed"],
            ideal_speed=ideal_speed,
            # the pedals and the gear the replay had, so a car parked on the
            # route is charged the idle penalty the live env charges; a
            # recording with no electrics at all is not read as idling
            throttle=th if e else None,
            brake=brake if e else None,
            parking_brake=pb if e else None,
            gear=int(round(gear)) if e else None,
        )
        if "ffb" in obs_in:
            ffb.append(obs_in["ffb"][i])
        else:
            ffb.append(np.array([0.0], np.float32))
        # the corrected LiDAR BEV: the original episode's LiDAR, corrected
        # against the road network (step i is the same physics tick), or -
        # for a bare .rpl with no LiDAR - the road network itself (road
        # surface = road level, off-road = obstacle)
        lidar = (
            reanchor_bev(bev_in[i]) if bev_in is not None
            else np.where(road > 0.5, BEV_ROAD_LEVEL, BEV_LEVELS).astype(np.uint8)[None, ...]
        )
        # the corrected LiDAR BEV, exactly as the live env builds it
        # (core.rig.get_obs): the road-corrected grid, then the road the route
        # runs on painted on it as the corridor gradient, nothing painted
        # behind that
        corrected = correct_lidar_bev(lidar, road)
        if route is not None:
            corrected = draw_route_corridor(
                corrected,
                route.road_surface().corridor_grid(state["pos"], fwd, left))
        bev.append(corrected)
        action_hist.append(action)
        reward_hist.append(reward)
        info_hist.append({"reward_components": comps, "applied_action": action})
        if off_route:
            # the driving has left the route: the rebuilt episode ends here, the
            # same cut the live env makes (see BeamNGBaseEnv._off_route)
            info_hist[-1]["off_route"] = True
            left_route = True
            break

    # the episode spans only the steps up to the cut
    T = len(reward_hist)
    if T == 0:
        print("[regenerate] the .rpl never drives the recorded route; skipping")
        return None
    terminated = ep["terminated"][:T].copy() if ep is not None else np.zeros(T, bool)
    truncated = ep["truncated"][:T].copy() if ep is not None else np.ones(T, bool)
    if left_route:
        # the cut is where the driving left the route: the episode ends there
        # (truncated - the driving could go on, just not on this route)
        terminated[-1] = False
        truncated[-1] = True
    out_obs = {
        "rpm": np.array(obs["rpm"], np.float32).reshape(T, 1),
        "imu_acc": np.array(obs["imu_acc"], np.float32),
        "imu_angvel": np.array(obs["imu_angvel"], np.float32),
        "drift_angle": np.array(obs["drift_angle"], np.float32).reshape(T, 1),
        "airspeed": np.array(obs["airspeed"], np.float32).reshape(T, 1),
        "is_shifting": np.array(obs["is_shifting"], np.float32).reshape(T, 1),
        "gear": np.array(obs["gear"], np.float32).reshape(T, 1),
        "ffb": np.array(ffb, np.float32).reshape(T, 1),
        "steering": np.array(obs["steering"], np.float32).reshape(T, 1),
        "bev": np.array(bev, np.uint8),
        # the route channels recomputed from the rebuilt route at each .rpl
        # pose; neutral when the source episode recorded no route
        "attack": np.array(obs["attack"], np.float32),
        "turn": np.array(obs["turn"], np.float32),
        "speed": np.array(obs["speed"], np.float32),
        "target_speed": np.array(obs["target_speed"], np.float32),
        "centerline_dist": np.array(obs["centerline_dist"], np.float32),
        "on_road": np.array(obs["on_road"], np.float32),
    }
    meta = {}
    if ep is not None:
        meta = {
            k: v for k, v in ep["meta"].items() if k not in ("space_obs", "space_act", "env_meta")
        }
    meta["ep_reward"] = float(np.sum(reward_hist))
    meta["ep_length"] = T
    meta["ep_terminated"] = np.bool_(bool(terminated[-1]))
    meta["ep_truncated"] = np.bool_(bool(truncated[-1]))
    meta["steering_lag"] = np.int32(steering_lag)
    bev_pos, bev_fwd, bev_left = _stack_poses(pose_hist, T)
    geometry = (None if route is None else {
        "centerline": route.centerline,
        "waypoints": route.waypoints,
        "gate_s": route.gate_s,
        # the road widths the rebuilt route used, recorded so a later replay
        # measures the same road without needing the navigraph
        "half_widths": route.road_half_widths,
    })
    return {
        "obs": out_obs,
        "action": np.array(action_hist, np.float32),
        "reward": np.array(reward_hist, np.float32),
        "terminated": terminated,
        "truncated": truncated,
        "info": info_hist,
        "meta": meta,
        # the route and the per-step pose/progress, saved with the episode so
        # the offline video can render the route (see _save_offline)
        "route_geometry": geometry,
        "bev_pos": bev_pos,
        "bev_fwd": bev_fwd,
        "bev_left": bev_left,
        "route_progress": np.array(progress_hist, np.float32),
    }


def _save_offline(path, ep, space_obs, space_act, env_meta):
    """Write a rebuilt episode in the collector's layout (self-contained: the
    current observation/action spaces are embedded)."""
    payload = {f"obs_{k}": v for k, v in ep["obs"].items()}
    payload.update(
        {
            "action": ep["action"],
            "reward": ep["reward"],
            "terminated": ep["terminated"],
            "truncated": ep["truncated"],
            "info": np.array(ep["info"], dtype=object),
        }
    )
    for k, v in ep["meta"].items():
        payload[k] = v if isinstance(v, np.ndarray) else np.array(v)
    # the route geometry + the per-step BEV pose / progress, in the same layout
    # the collector writes (see data.collector._route_payload)
    payload.update(_route_payload(ep))
    payload.update(
        {
            "space_obs": np.frombuffer(pickle.dumps(space_obs), np.uint8),
            "space_act": np.frombuffer(pickle.dumps(space_act), np.uint8),
            "env_meta": np.frombuffer(pickle.dumps(env_meta), np.uint8),
        }
    )
    np.savez_compressed(path, **payload)


def load_navigraph(path, level, label: str = "regenerate"):
    """The cached road network at ``path``; fetched from the game (and cached)
    when the file is missing - the only game use in offline mode."""
    path = Path(path)
    if path.is_file():
        return Navigraph.load(path)
    print(f"[{label}] no road cache at {path}; fetching from the game")
    from beamng_tech_env.core.game import GameDriver

    driver = GameDriver()
    try:
        driver.connect()
        driver.load_scenario(level, "Regenerate")
        driver.start_scenario()
        nav = Navigraph.from_beamng(driver.beamng)
        path.parent.mkdir(parents=True, exist_ok=True)
        nav.save(path)
        print(f"[{label}] cached the road network "
              f"({nav.num_segments} segments) -> {path}")
        return nav
    finally:
        driver.close()


def _run_offline(pairs, args) -> None:
    # the spaces are read from a game-free env construction (the constructor
    # only builds the spaces and the driver/rig objects); the route channels
    # are part of the default observation, so the wrapper's space
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv
    from beamng_tech_env.wrappers import RouteObsWrapper

    env = RouteObsWrapper(BeamNGTechEnv())
    space_obs, space_act = env.observation_space, env.action_space
    roads = (
        Path(args.roads) if args.roads else Path(args.data).parent / "roads" / f"{args.level}.npz"
    )
    navigraph = load_navigraph(roads, args.level)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    next_index = len(episode_paths(out_dir))
    done = skipped = 0
    try:
        for ep_path, rpl_path in pairs:
            print(f"[{done + skipped + 1}/{len(pairs)}] {rpl_path.name}", flush=True)
            ep = _load_episode(ep_path) if ep_path is not None else None
            rpl = RplTrajectory(rpl_path)
            out = _regenerate_offline(ep, rpl, navigraph, args.steering_lag)
            if out is None:
                skipped += 1
                continue
            # keep the source episode's numbering when regenerating a dataset;
            # a bare .rpl has no source index, so it takes the next free one
            idx, next_index = _out_index(ep_path, next_index)
            path = out_dir / f"episode_{idx:06d}.npz"
            _save_offline(path, out, space_obs, space_act, {"env_id": ENV_ID})
            done += 1
            print(
                f"    len={len(out['reward']):5d} "
                f"reward={float(out['reward'].sum()):10.2f} -> {path.name}",
                flush=True,
            )
    except KeyboardInterrupt:
        print(
            f"\n[regenerate] interrupted; keeping the {done} completed "
            f"episode(s) (the in-progress one is discarded)"
        )
    print(
        f"[regenerate] {done}/{len(pairs)} episodes -> {args.out} ({skipped} skipped)", flush=True
    )


def _reuse_ffb(out_path, ep_path):
    """Replace a regenerated episode's FFB with the source episode's,
    aligned by airspeed, in place.

    The live FFB read is always 0: the replayed vehicle is a clone the
    game's hydros module doesn't drive, so forceAtDriverNorm has no force to
    report. The source episode's FFB was recorded during the original
    driving the .rpl replays, so its step i is the force at the same
    physics state. A no-op when the source has no usable FFB or the
    alignment is unreliable (the live FFB is kept)."""
    if ep_path is None:
        return
    src = _load_episode(ep_path)
    ffb_src = np.asarray(src["obs"].get("ffb"), dtype=np.float32).reshape(-1)
    if ffb_src.size == 0 or not np.any(ffb_src):
        return
    with np.load(out_path, allow_pickle=True) as d:
        if "obs_ffb" not in d.files:
            return
        air_out = np.asarray(d["obs_airspeed"]).reshape(-1) * AIRSPEED_MAX_KPH
        payload = {k: d[k] for k in d.files}
    air_src = np.asarray(src["obs"]["airspeed"]).reshape(-1) * AIRSPEED_MAX_KPH
    # the offset (steps) of the shorter series inside the longer one: the
    # source may start part-way into the live episode (the leading idle is
    # truncated away) or precede it by a few ticks (the reset observation is
    # recorded before the first tick)
    if len(air_out) >= len(air_src):
        offset, corr = _align_episode(air_src, air_out)
        delta = -int(round(offset / TICK_DT)) if offset is not None else None
    else:
        offset, corr = _align_episode(air_out, air_src)
        delta = int(round(offset / TICK_DT)) if offset is not None else None
    if delta is None or corr < ALIGN_MIN_CORR:
        print(
            f"[regenerate] {Path(out_path).name}: no reliable FFB "
            f"alignment (corr {corr:.2f}); keeping the live FFB"
        )
        return
    j = np.arange(len(air_out))
    i = j + delta
    ffb_out = np.zeros(len(air_out), dtype=np.float32)
    mask = (i >= 0) & (i < ffb_src.size)
    ffb_out[mask] = ffb_src[i[mask]]
    payload["obs_ffb"] = ffb_out.reshape(-1, 1)
    np.savez_compressed(out_path, **payload)



def _run_live(pairs, args) -> None:
    import beamng_tech_env  # noqa: F401  (registers the env ids)
    from beamng_tech_env.envs.replay_env import BeamNGReplayEnv
    from beamng_tech_env.wrappers import RouteObsWrapper

    # the route channels are part of the default observation, and this is where
    # the route is generated: the replay env plans it with the game from the
    # replay's own poses (see core.roads.recording_route), so the regenerated
    # channels and the route-based part of the reward are the real ones
    env = RouteObsWrapper(BeamNGReplayEnv())
    collector = TrajectoryCollector(env, out_dir=args.out, env_meta={"env_id": ENV_ID},
                                    steering_lag=args.steering_lag)
    stats = []
    try:
        for ep_path, replay in pairs:
            rel = _game_relative(replay)
            print(f"[{len(stats) + 1}/{len(pairs)}] {replay.name}", flush=True)
            # keep the source episode's numbering when regenerating a dataset;
            # a bare .rpl has no source index, so the collector's own counter
            # is left to run on
            idx = _episode_index(ep_path)
            if idx is not None:
                collector._episode_index = idx
            # human=True: the replay drives the car, so the recorded action is
            # read back from info["applied_action"] (the electrics sensor)
            result = collector.collect_episode(
                None, max_steps=args.max_steps, human=True,
                options={"replay": rel},
                replay=rel
            )
            stats.append(result)
            # the live FFB read is always 0 (the replayed vehicle is a clone
            # the hydros module doesn't drive): reuse the source episode's
            # FFB, aligned by airspeed, like offline mode does
            _reuse_ffb(result["path"], ep_path)
            tag = "term" if result["terminated"] else "trunc"
            print(
                f"    {tag} len={result['length']:5d} "
                f"reward={result['reward']:10.2f} -> {Path(result['path']).name}",
                flush=True,
            )
    except KeyboardInterrupt:
        print(
            f"\n[regenerate] interrupted; keeping the {len(stats)} completed "
            f"episode(s) (the in-progress replay is discarded)"
        )
    finally:
        env.close()
    print(f"[regenerate] {len(stats)}/{len(pairs)} episodes -> {args.out}", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate dataset episodes from .rpl replays: offline "
        "by default (the .rpl drives the rebuild, the FFB is "
        "reused from the original episode, the beams come from "
        "the road network sensor, and the road BEV and reward "
        "are recomputed); --lidar plays each .rpl in the game "
        "and reads the LiDAR live"
    )
    parser.add_argument(
        "--data",
        required=True,
        help="the dataset directory (each episode's npz "
        "records its .rpl; resolved in episode order); "
        "a folder of .rpl files (or a single .rpl) is "
        "also accepted",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="output directory for the regenerated episodes "
        "(appended to: indices continue past existing files)",
    )
    parser.add_argument(
        "--lidar",
        action="store_true",
        help="play each .rpl in the game and read the LiDAR "
        "BEV live (the FFB is reused from the original "
        "episode in both modes: the replayed vehicle is "
        "a clone the hydros module doesn't drive, so "
        "the live read is always 0; the default is "
        "offline: the pose/electrics come from the "
        ".rpl, the beams come from the road network "
        "sensor, and only the road network comes from "
        "the game)",
    )
    parser.add_argument(
        "--roads",
        default=None,
        help="the cached road network .npz (default: "
        "<data root>/roads/<level>.npz); fetched from "
        "the game and cached when missing (offline mode)",
    )
    parser.add_argument(
        "--level", default=LEVEL, help=f"the level the road network is for (default: {LEVEL})"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10_000,
        help="max steps per replay, --lidar mode only (default: 10000)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="only regenerate the first N replays (default: all)"
    )
    parser.add_argument(
        "--steering-lag",
        type=int,
        default=DEFAULT_STEERING_LAG,
        help="how many steps the steering observation is delayed by, matching "
        "what the collector records (default: 1; 0 keeps the wheel of the "
        "step itself)",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="only regenerate the episode with this index "
        "(the source episode_NNNNNN.npz number; "
        "default: all)",
    )
    args = parser.parse_args(argv)

    # make the sibling packages importable when run from the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    pairs = _find_pairs(args.data)
    if not pairs:
        parser.error(f"no episodes or .rpl files found in {args.data}")
    if args.episode is not None:
        pairs = [p for p in pairs if _episode_index(p[0]) == args.episode]
        if not pairs:
            parser.error(f"episode {args.episode} not found in {args.data}")
    if args.limit:
        pairs = pairs[: args.limit]
    print(
        f"[regenerate] {len(pairs)} episodes -> {args.out}{' (lidar)' if args.lidar else ''}",
        flush=True,
    )

    if args.lidar:
        _run_live(pairs, args)
    else:
        _run_offline(pairs, args)


if __name__ == "__main__":
    main()
