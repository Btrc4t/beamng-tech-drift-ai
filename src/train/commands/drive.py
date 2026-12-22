"""Drive the game with a saved SB3 model and report the reward per episode.

``train.py drive`` loads a saved PPO/TD3 model (.zip) and drives the game
with it, deterministically. The env is wrapped to match the model's
observation: RouteObsWrapper (the route channels attack/turn/speed) when the
model consumes them (the default training observation), BeamsWrapper when it
consumes the 20 derived beams instead of the BEV image, BEVCropWrapper when its
BEV image is only part of the grid (the forward half, or the quarter in front of
the car), and the same frame stacking it was trained
with (read off the model's observation space, so a model trained without
stacking drives on single frames).
With ``--episodes N`` it drives N scenarios back to back, each a fresh reset on
a different (reproducible) pin of the road network.
"""
from pathlib import Path

# Importing the package registers the env id used by gym.make below.
import beamng_tech_env  # noqa: F401
import gymnasium as gym
import numpy as np
from beamng_tech_env.wrappers import BeamsWrapper, BEVCropWrapper, Road3DWrapper, RouteObsWrapper
from stable_baselines3.common.vec_env import DummyVecEnv

from train.common import detect_algo, frame_stack, infer_bev_crop, infer_frames, model_obs_space


def cmd_drive(args) -> None:
    from beamng_tech_env.core.constants import FPS

    model_path = Path(args.model)
    # SB3 stores no algo name in the zip; the algorithm is read off its
    # saved hyperparameters (see detect_algo)
    algo, _ = detect_algo(model_path)
    # the observation layout is read off the saved space (not the loaded model):
    # it decides the wrappers, and the env has to exist before the model loads
    # into it (a model trained with several games can only be re-sized by a
    # load with env=..., not by set_env)
    space = model_obs_space(model_path)
    if space is None:
        space = algo.load(model_path, verbose=0).observation_space
    use_beams = "beams" in space.spaces
    use_route_obs = "attack" in space.spaces or "speed" in space.spaces
    use_road3d = "road_front" in space.spaces
    # the frame count the model was trained with: stacking multiplies one axis
    # of every channel by that count, so it is readable off the saved space
    from beamng_tech_env.envs.base import make_observation_space
    base_space = make_observation_space()
    frames = infer_frames(space, base_space)
    # a model trained on a cut BEV only loads into an env that cuts the image
    # the same way
    bev_crop = infer_bev_crop(space, base_space)

    env = gym.make("beamng_tech_env/BeamNGTech-v0.39", render_mode="human",
                   off_road_termination=not args.no_off_road_termination,
                   off_road_mult=args.off_road_mult,
                   route_walk=args.route_walk)
    if use_route_obs:
        env = RouteObsWrapper(env)
    if use_beams:
        env = BeamsWrapper(env, lidar=args.lidar_beams)
    if bev_crop != "full":
        env = BEVCropWrapper(env, bev_crop, lidar=args.lidar_beams)
    if args.road_3d or use_road3d:
        # the model was trained with the road as geometry, so the env has to hand
        # it the same channel; --road-3d also turns the window's BEV panel into
        # the 3D view of that road
        env = Road3DWrapper(env)
    if args.debug_window:
        # the display thread gets every frame the agent sees; the agent loop
        # only pays for a non-blocking queue put (see debug.py); it wraps the
        # env before the vec env is built, so it shows the single frames
        from beamng_tech_env.debug import DebugWindowWrapper
        env = DebugWindowWrapper(env)
    # SB3 stacks frames at the vec-env layer, so the rollout runs on a
    # single-env vector env whose batched observation the model consumes
    venv = frame_stack(DummyVecEnv([lambda: env]), frames)
    model = algo.load(model_path, env=venv, verbose=0, device=args.device)

    # eval=True spawns on a random pin of the road network (no checkpoint
    # resume), so with a fixed --seed every model starts from the same spot;
    # each scenario uses a
    # derived seed (base + index) so the episodes differ but stay reproducible
    rewards = []
    try:
        for ep in range(args.episodes):
            seed = None if args.seed is None else args.seed + ep
            if seed is not None:
                venv.seed(seed)
            venv.set_options({"eval": True})
            obs = venv.reset()
            total, t = 0.0, 0
            while t < args.steps:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, info = venv.step(
                    np.asarray(action, dtype=np.float32))
                total += float(np.sum(reward))
                t += 1
                if t % 200 == 0:
                    print(f"[drive] ep {ep + 1}/{args.episodes} "
                          f"step {t}/{args.steps}  reward {total:.1f}")
                if np.any(dones):
                    break
            rewards.append(total)
            print(f"[drive] ep {ep + 1}/{args.episodes}  {t} steps "
                  f"({t / FPS:.1f} sim s)  reward {total:.2f}")
    except KeyboardInterrupt:
        print("[drive] interrupted")
    finally:
        venv.close()
    if rewards:
        print(f"[drive] {len(rewards)}/{args.episodes} episodes  "
              f"mean reward {sum(rewards) / len(rewards):.2f}  "
              f"total {sum(rewards):.2f}")
