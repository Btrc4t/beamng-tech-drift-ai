"""Train the drift policy.

The single entry point for all training work; one subcommand per mode:

``online`` - PPO (default) or TD3 against the live game (needs BNG_HOME and a
display). Resumes automatically from the newest checkpoint under
``models/<ALGO>/``, and saves the latest weights on interrupt or when the run
completes normally. ``--algo td3`` switches to off-policy TD3 (replay buffer,
deterministic policy, exploration via ``--action-noise``); ``--init`` starts
from a saved model (e.g. a BC warm start). Replay recording is off by default
(replays are for human mode); ``--replays`` records the game's native ``.rpl``
replay per episode. ``--distance-cap-kmh`` limits how much route progress one
step can be credited for (default 50 kph worth, 0.69 m; ``0`` removes the cap).

    python train.py online
    python train.py online --timesteps 500000 --resume-from best --replays
    python train.py online --algo td3 --init models/bc/td3/....zip

``offline`` - behavior cloning on a recorded dataset (no game required): PPO
imitates the recorded actions by maximising their log-likelihood; TD3 is
deterministic, so it regresses its action output onto them (MSE) instead.
Needs no reward signal and is the safe baseline: it can only match the
quality of the data, never exceed it. Interrupting (CTRL+C) saves the current
weights; resume with ``--init <saved zip>`` (the step counter restarts, so
pass the remaining steps in ``--steps``).

The observation is the env's float channels plus the LiDAR BEV image and the
route channels (attack/turn/speed - the attack angle on the centerline, the
turn of the next `TURN_AHEAD_M` metres of route, and the car's difference from
the speed the route asks for at this pose; the default). ``--beams``
observes the 20 derived ultrasonic beams instead of the BEV image - a policy
reads one or the other, never both, since the beams come from the image.
``--no-route-obs`` (online) drops the route channels, and ``--frames N`` adds
frame history: every channel carries N frames, spaced by the growth rate (0, 1,
3, 6, 11, 19 ... steps back) rather than the last N
consecutive steps, so the same count covers a longer stretch of driving (the
layout is SB3's stacking, saved in the model, so ``drive`` picks it up by
itself). ``--half-bev`` cuts the BEV image to its forward half - the top rows,
the ground the car is heading into - so the policy's image is half as tall while
the env still renders the whole grid. ``--quarter-bev`` cuts that half down to
its middle columns as well, leaving the 32x32 square straight in front of the
car. ``--ai-data`` also
trains on the synthetic AI driving data (``data/ai``, collected with
``data.collect --ai``). A split dataset (one split into ``train/`` and
``validation/`` by ``data.curate split``) trains on its ``train`` split by
default; ``--split`` selects another one. Offline training also reports the
loss and action RMSE of the held-out ``--val-split`` (default ``validation``)
alongside the training numbers; ``--no-val`` turns that off.

    python train.py offline --data data
    python train.py offline --data data --ai-data
    python train.py offline --algo td3 --data data
    python train.py offline --data data --frames 4
    python train.py offline --data data --init models/.../best_model.zip

``bootstrap`` - make an offline (BC) model ready to continue online. Loads the
BC model and writes it as ``last_model.zip`` into a fresh online run dir under
``models/<ALGO>/``, so a subsequent ``online --algo <algo>`` auto-resumes from
the cloned weights instead of training from scratch. This is the no-``--init``
way to do the BC -> online warm start.

    python train.py bootstrap --algo td3
    python train.py online --algo td3

``distill`` - shrink a saved policy by imitating it in the live game. The
teacher labels every observation with the action it would take and a student
(smaller, and possibly the other algorithm: TD3 into PPO or PPO into TD3) is
cloned onto those labels. The student drives by default, so it is taught the
states it actually reaches (``--student-mix 0`` makes the teacher drive
instead). ``--teacher ai`` uses the game's own built-in driver as the teacher:
no model file, the car is handed to BeamNG's AI and the pedal inputs it applies
are read back every step as the labels. ``--dest-obs beams|bev|road3d`` sets what
the student observes (default: the teacher's own layout) and the teacher's
channels are re-derived from it, so a beams-only policy can distil into a
convolutional student and vice versa. The student lands in ``models/<STUDENT>/`` so ``online``
can resume from it for RL fine-tuning.

    python train.py distill --teacher models/bc/td3/human_steps140000.zip \
        --algo ppo --arch 32 32 --steps 100000
    python train.py distill --teacher ai --algo ppo --arch 64 64 --steps 20000
    python train.py distill --teacher models/TD3/.../best_model.zip \
        --algo ppo --dest-obs bev --arch 128 64

``drive`` - drive the game with a saved model (SB3 .zip) and report the reward
for each episode. The env is wrapped to match the model's observation (the
route channels and/or the 20 beams instead of the BEV, and the frame stacking
the model was trained with). ``--episodes N``
drives N scenarios back to back, each a fresh reset on a different
(reproducible) pin of the road network; with a fixed ``--seed`` every model
starts from the same spot.

    python train.py drive --model models/bc/td3/<...>.zip --episodes 5 --seed 44

The implementation is split into submodules - commands/ (one module per
subcommand: online, offline, drive, bootstrap) and common.py (shared
helpers). The 20-beam observation lives in the env package
(beamng_tech_env/wrappers.py). This file only parses the CLI and dispatches.

Further reading on the SB3 callbacks and checkpointing used here:
https://stable-baselines3.readthedocs.io/en/v2.9.0/guide/callbacks.html
"""
import argparse
import sys
from pathlib import Path

# Make the sibling ``data`` package (and this package, for the submodules)
# importable no matter where this is run from.
_SRC = str(Path(__file__).resolve().parent.parent)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from train.commands.bootstrap import cmd_bootstrap
from train.commands.distill import AI_MODES, cmd_distill
from train.commands.drive import cmd_drive
from train.commands.offline import cmd_offline
from train.commands.online import cmd_online
from train.common import (
    DEFAULT_EVAL_FREQ,
    DEFAULT_STEPS,
    DEFAULT_WEIGHT_DECAY,
    default_device,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the drift policy (one entry point; see the subcommands)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("online", help="PPO or TD3 against the live game")
    p.add_argument("--algo", choices=["ppo", "td3"], default="ppo",
                   help="algorithm (default: ppo). TD3 is off-policy: it learns "
                        "from a replay buffer and can warm-start from a BC model "
                        "via --init")
    p.add_argument("--timesteps", type=int, default=250_000)
    p.add_argument("--eval-freq", type=int, default=DEFAULT_EVAL_FREQ,
                   help="steps between deterministic evals. The eval resets "
                        "the shared game env, which also caps training "
                        "episodes at this length (default: 5 min of sim)")
    p.add_argument("--resume-from", choices=["last", "best"], default="last",
                   help="checkpoint to resume from (last_model.zip or best_model.zip)")
    p.add_argument("--replays", action="store_true",
                   help="record the game's native .rpl replay per episode (off "
                        "by default; replays are for human mode)")
    p.add_argument("--ent-coef", type=float, default=0.0,
                   help="PPO-only entropy bonus coefficient; a small positive "
                        "value keeps exploration up so the policy can escape the "
                        "spawn stall (default: 0.0, the SB3 default)")
    p.add_argument("--action-std", type=float, default=None,
                   help="PPO-only: std of the Gaussian action distribution. The "
                        "steering and gear axes live in [0, 1], so SB3's "
                        "default of 1.0 clips nearly every action to a bound and "
                        "the policy spends its time saturated at full lock; "
                        "0.25-0.5 keeps exploration inside the range (unset = "
                        "SB3's default)")
    p.add_argument("--lr", type=float, default=None,
                   help="PPO-only: learning rate (unset = SB3's 3e-4, which is "
                        "also what a resumed checkpoint carries)")
    p.add_argument("--n-epochs", type=int, default=None,
                   help="PPO-only: passes over each rollout before the next one "
                        "is collected. Many passes over one rollout drift the "
                        "policy far past the clip range; unset = SB3's 5, or "
                        "whatever the resumed checkpoint recorded")
    p.add_argument("--init", type=str, default=None,
                   help="optional path to an SB3 model to start from (e.g. a "
                        "BC model); takes priority over --resume-from")
    p.add_argument("--train-freq", type=int, default=1,
                   help="TD3-only: run one batch of gradient updates every N env "
                        "steps (default: 1, SB3's default: an update per step)")
    p.add_argument("--gradient-steps", type=int, default=1,
                   help="TD3-only: batches sampled per update (default: 1)")
    p.add_argument("--batch-size", type=int, default=1024,
                   help="TD3-only: replay-buffer batch per gradient step "
                        "(default: 1024, four times SB3's default)")
    p.add_argument("--learning-starts", type=int, default=512,
                   help="TD3-only: env steps of this run before the first "
                        "gradient update. The replay buffer is not saved in a "
                        "checkpoint, so a resumed run needs this warm-up to fill "
                        "it (default: 512)")
    p.add_argument("--action-noise", type=float, default=0.1,
                   help="TD3-only: std of the exploration noise. TD3 is "
                        "deterministic, so this is its only way to explore "
                        "(default: 0.1; 0 = no exploration)")
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY,
                   help="TD3-only: weight decay on the actor and critic "
                        "(default: 0, SB3's behaviour). TD3's actor ends in a tanh "
                        "squashed into the action bounds, and maximising the critic "
                        "can drive its logits into the flat tail, where the tanh "
                        "derivative is exactly 0 and the actor stops learning; decay "
                        "is the one term that still acts there (1e-3 is the value "
                        "that has worked here)")
    p.add_argument("--beams", action="store_true",
                   help="observe the 20 derived ultrasonic beams instead of "
                        "the LiDAR BEV image (the BEV is the default)")
    p.add_argument("--lidar-beams", action="store_true",
                   help="with --beams, read the beams off the LiDAR BEV raster "
                        "instead of off the road: by default a beam reports how "
                        "far its bearing runs along the road the route is on "
                        "before leaving it, which reads the same whatever else "
                        "the observation carries; this flag brings back the older "
                        "reading, the distance to the first LiDAR return, cut at "
                        "the edge of the road (default: the road's own beams)")
    p.add_argument("--half-bev", action="store_true",
                   help="observe only the forward half of the BEV image (its "
                        "top BEV_N // 2 rows, the ground the car is heading "
                        "into) instead of the whole 64x64 grid. The env still "
                        "computes the full BEV; only the observation is cut, so "
                        "the CNN input is half as tall. Only means anything with "
                        "the BEV image, so it does nothing with --beams. The "
                        "layout is stored in the model, so drive/eval read it "
                        "back (default: the full BEV)")
    p.add_argument("--quarter-bev", action="store_true",
                   help="observe only the BEV's top-centre quarter: the forward "
                        "half of the rows, with BEV_N // 4 columns cut off each "
                        "side, leaving a BEV_HALF x BEV_QUARTER (32x32) image of "
                        "the ground straight in front of the car. It includes "
                        "the --half-bev cut, so giving it makes --half-bev "
                        "redundant. Like --half-bev it only means anything with "
                        "the BEV image, and the env still computes the whole "
                        "grid (default: the full BEV)")
    p.add_argument("--distance-cap-kmh", type=float, default=None,
                   help="the speed (kph) beyond which the route-progress reward "
                        "stops growing: one step pays for at most the metres "
                        "covered at that speed (default 50; 0 removes the cap)")
    p.add_argument("--idle-spawn-chance", type=float, default=None,
                   help="when an episode is cut because the car has been idling "
                        "(mean reward under REWARD_MIN_PER_STEP for "
                        "REWARD_WINDOW_SECONDS), the chance it also gives up its "
                        "respawn pose and starts the next episode on a fresh "
                        "pin of the road network (default 0.05; 0 keeps the "
                        "pose it stopped at)")
    p.add_argument("--off-road-mult", type=float, default=None,
                   help="what a step taken off the road the route runs on keeps of "
                        "its driving reward: 0 (OFFROAD_REWARD_MULT, the default) "
                        "pays nothing for it, 1 pays it as if the car were on the "
                        "road; a damage penalty is charged either way")
    p.add_argument("--no-off-road-termination", action="store_true",
                   help="do not end an episode when the car has been off the road "
                        "it is meant to drive for OFFROAD_TERMINATION_STEPS steps "
                        "in a row: it keeps driving, those steps still pay nothing, "
                        "and the episode still ends on damage or the route and "
                        "reward timeouts (default: leaving the road ends it)")
    p.add_argument("--route-walk", action="store_true",
                   help="build each episode's route by walking connected road "
                        "sections from the spawn, turning left or right at every "
                        "junction and going straight on where there is no turn, "
                        "skipping the links the graph draws between roads running "
                        "side by side, until ROUTE_WALK_LENGTH (1800 m) of road is "
                        "covered; the game is shown the stretch of road ahead of "
                        "the car, pinned to the sections the walk took")
    p.add_argument("--no-route-obs", action="store_true",
                   help="don't add the route channels (attack/turn/speed) to "
                        "the observation (they are on by default)")
    p.add_argument("--frames", type=int, default=1,
                   help="observe N frames of every channel, spaced by the "
                        "growth rate back from the current step (0, 1, "
                        "3, 6, 11, 19, ...) instead of the last N consecutive "
                        "steps (the BEV gains one image channel per frame, the "
                        "vector channels grow along axis 0). 1 = no stacking "
                        "(default). The frame count is stored in the model, so "
                        "drive/eval read it back")
    p.add_argument("--debug-window", action="store_true",
                   help="show a live cv2 debug window (BEV + beams + "
                        "telemetry) on a background thread, so the agent "
                        "loop is not slowed (needs a display)")
    p.add_argument("--road-3d", action="store_true",
                   help="observe the road the route runs on as geometry: the "
                        "route sampled on a ladder of metres around the car - the "
                        "line through the car, then 1, 2, 4, 7, 12, 20, 33 and 54 m "
                        "ahead of it and 1, 2 and 4 m behind, the front side "
                        "starting with the cross-section the road makes through the "
                        "middle of the car's base, each waypoint carrying the road's "
                        "left and right margin point in the car's own frame (adds "
                        "the road_front and road_back observation channels)")
    p.add_argument("--endpoints", type=str, default=None,
                   help="comma-separated host:port list of game hosts to "
                        "train against in parallel (e.g. "
                        "1.2.3.4:5555,6.7.8.9:5556); the port is each host's "
                        "ZeroMQ port (its tcom port is port+1, internal); when "
                        "set, training uses a vector env with one ZeroMQ "
                        "client sub-env per host instead of a single local "
                        "game (launch each with host_game.py)")
    p.add_argument("--device", type=str, default=default_device(),
                   help="compute device (default: cuda if available, else cpu)")
    p.add_argument("--buffer-size", type=int, default=None,
                   help="TD3-only: replay buffer capacity (default: SB3's "
                        "1,000,000). With --frames N every stored observation "
                        "carries N frames, so the buffer costs N times as much "
                        "memory: lower it if the GPU runs out of memory")
    p.set_defaults(func=cmd_online)

    p = sub.add_parser("offline",
                       help="behavior cloning on a recorded dataset (no game)")
    p.add_argument("--algo", choices=["ppo", "td3"], default="ppo",
                   help="ppo: behavior cloning via the Gaussian log-likelihood; "
                        "td3: deterministic, so it regresses its action output "
                        "(MSE) instead (default: ppo)")
    p.add_argument("--data", required=True,
                   help="dataset directory, or the data root (e.g. data/) "
                        "to auto-resolve the dataset (prefers 'human')")
    p.add_argument("--split", default=None,
                   help="dataset split to train on (e.g. train, validation); "
                        "default: the 'train' split when the dataset has "
                        "splits, else all episodes")
    p.add_argument("--val-split", default="validation",
                   help="split held out for the loss/action RMSE printed "
                        "alongside the training numbers (default: validation)")
    p.add_argument("--no-val", action="store_true",
                   help="skip the held-out evaluation and print training "
                        "numbers only")
    p.add_argument("--no-synthetic", action="store_true",
                   help="don't include the <data>/synthetic launch folder "
                        "(created by `data.curate synthetic`)")
    p.add_argument("--ai-data", action="store_true",
                   help="also train on the synthetic AI driving data "
                        "(data/ai, collected with `data.collect --ai`)")
    p.add_argument("--steps", type=int, default=None,
                   help=f"gradient steps (default: per-algo, {DEFAULT_STEPS})")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY,
                   help="TD3-only: weight decay on the cloned policy (default: "
                        "0, SB3's behaviour), which can keep TD3's tanh actor from "
                        "drifting into the saturated corner where it can no longer "
                        "move")
    p.add_argument("--entropy-coef", type=float, default=0.0,
                   help="PPO-only entropy bonus coefficient (unused for TD3)")
    p.add_argument("--init", type=str, default=None,
                   help="optional path to an SB3 model to initialise from")
    p.add_argument("--out", type=str, default=None, help="where to save the model")
    p.add_argument("--device", type=str, default=default_device(),
                   help="compute device (default: cuda if available, else cpu)")
    p.add_argument("--log-every", type=int, default=1000,
                   help="steps between progress prints")
    p.add_argument("--beams", action="store_true",
                   help="observe the 20 derived ultrasonic beams instead of "
                        "the LiDAR BEV image (the BEV is the default)")
    p.add_argument("--lidar-beams", action="store_true",
                   help="with --beams, read the beams off the recorded LiDAR BEV "
                        "raster instead of off the road the route runs on "
                        "(default: the road's own beams)")
    p.add_argument("--no-onroad-filter", action="store_true",
                   help="with --beams or --road-3d, also clone the steps recorded "
                        "off the road the route runs on; by default only the steps "
                        "the car was on that road are trained on, since a beam is "
                        "cut where its ray leaves that road and the road geometry "
                        "describes a road the car is not on")
    p.add_argument("--half-bev", action="store_true",
                   help="imitate with only the forward half of the BEV image "
                        "(its top BEV_N // 2 rows) as the observation; the "
                        "recorded episodes keep the whole grid and the cut is "
                        "made when the buffer is built (default: the full BEV)")
    p.add_argument("--quarter-bev", action="store_true",
                   help="imitate with only the BEV's top-centre quarter (the "
                        "forward half of the rows, BEV_N // 4 columns off each "
                        "side) as the observation; it includes the --half-bev "
                        "cut, and the cut is made when the buffer is built "
                        "(default: the full BEV)")
    p.add_argument("--road-3d", action="store_true",
                   help="imitate on the road as geometry (the road_front and "
                        "road_back channels: the route sampled on the ladder of "
                        "metres around the car, 1 to 54 m ahead and 1 to 4 m "
                        "behind it) instead of "
                        "the BEV image or the beams; a dataset recorded with "
                        "--road-3d carries it, otherwise it is read off the corridor "
                        "painted on the recorded BEV")
    p.add_argument("--frames", type=int, default=1,
                   help="imitate with N frames of every channel as the "
                        "observation, spaced by the growth rate back from each "
                        "step (0, 1, 3, 6, 11, 19, ...). The recorded episodes "
                        "stay single-frame; the window is built per step, "
                        "exactly as online training stacks it. 1 = no stacking")
    p.set_defaults(func=cmd_offline)

    p = sub.add_parser("drive", help="drive the game with a saved model")
    p.add_argument("--model", required=True,
                   help="SB3 model file (.zip, PPO or TD3)")
    p.add_argument("--steps", type=int, default=1200,
                   help="max steps per episode (default: 1200 = 60 sim s)")
    p.add_argument("--episodes", type=int, default=1,
                   help="scenarios (resets) to drive back to back; each uses a "
                        "derived seed (--seed + index) so they differ but stay "
                        "reproducible (default: 1)")
    p.add_argument("--seed", type=int, default=None,
                   help="reset seed for a reproducible spawn; with "
                        "--episodes > 1 each scenario uses seed + index "
                        "(default: random)")
    p.add_argument("--device", type=str, default=default_device(),
                   help="compute device for inference (default: cuda if "
                        "available, else cpu)")
    p.add_argument("--debug-window", action="store_true",
                   help="show a live cv2 debug window (BEV + beams + "
                        "telemetry) on a background thread, so the agent "
                        "loop is not slowed (needs a display)")
    p.add_argument("--road-3d", action="store_true",
                   help="observe the road as geometry (the road_front and "
                        "road_back channels: the route sampled on the ladder of "
                        "metres around the car, each line with its left and right "
                        "margin point in the "
                        "car's frame), and draw it as a 3D view in the debug window "
                        "instead of the top-down BEV")
    p.add_argument("--lidar-beams", action="store_true",
                   help="read the beams of a beams model off the LiDAR BEV raster "
                        "instead of off the road's margin points (default: the "
                        "road's own beams)")
    p.add_argument("--off-road-mult", type=float, default=None,
                   help="what a step taken off the road the route runs on keeps of "
                        "its reward (0 pays nothing, 1 pays it like an on-road "
                        "step)")
    p.add_argument("--no-off-road-termination", action="store_true",
                   help="let the model drive off the road without the episode "
                        "ending (those steps still pay nothing)")
    p.add_argument("--route-walk", action="store_true",
                   help="drive a walked route: connected road sections from the "
                        "spawn, turning left or right at every junction and going "
                        "straight on where there is no turn, skipping the links the "
                        "graph draws between roads running side by side, until "
                        "ROUTE_WALK_LENGTH (1800 m) of road is covered, shown in "
                        "game as the stretch of road ahead of the car")
    p.set_defaults(func=cmd_drive)

    p = sub.add_parser("bootstrap",
                       help="make an offline (BC) model ready to continue online")
    p.add_argument("--algo", choices=["ppo", "td3"], required=True,
                   help="algorithm of the BC model to bootstrap")
    p.add_argument("--model", type=str, default=None,
                   help="BC model to bootstrap (default: the newest under "
                        "models/bc/<algo>/)")
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("distill",
                       help="distil a saved model into a smaller one, live")
    p.add_argument("--teacher", required=True,
                   help="the model to imitate (SB3 .zip, PPO or TD3), or "
                        "'ai' for the game's own built-in driver")
    p.add_argument("--ai-mode", default="route", choices=list(AI_MODES),
                   help="with --teacher ai: which built-in AI mode drives the "
                        "car (default route: the env's planned route; "
                        "random/span/traffic wander the road network)")
    p.add_argument("--ai-speed", type=float, default=None, metavar="MS",
                   help="with --teacher ai: the built-in AI's speed limit in "
                        "m/s (default: no limit)")
    p.add_argument("--ai-aggression", type=float, default=0.3,
                   help="with --teacher ai: the built-in AI's aggression, 0.3 "
                        "(normal driving) to 1 (limit of traction; default 0.3)")
    p.add_argument("--no-route-obs", action="store_true",
                   help="with --teacher ai: leave the route channels out of the "
                        "student's observation (they are included by default)")
    p.add_argument("--lidar-beams", action="store_true",
                   help="read the beams of either side off the LiDAR BEV raster "
                        "instead of off the road the route runs on (default: the "
                        "road's own beams)")
    p.add_argument("--frames", type=int, default=1,
                   help="frames of history the student sees per step, sampled "
                        "at the growth-rate offsets (a saved teacher's own "
                        "frame count is used automatically; this only applies "
                        "to --teacher ai). 1 = no stacking")
    p.add_argument("--algo", choices=["ppo", "td3"], default="td3",
                   help="student algorithm; the teacher's own is fine, and the "
                        "other one works too (default: td3)")
    p.add_argument("--arch", type=int, nargs="+", default=None,
                   help="student MLP widths, e.g. --arch 32 32 (default: the "
                        "widths the teacher actually has, or 64 64 with "
                        "--teacher ai)")
    p.add_argument("--dest-obs", choices=["beams", "bev", "road3d"], default=None,
                   help="the observation the student is trained on: the 20 "
                        "derived ultrasonic beams, the LiDAR BEV image (SB3 "
                        "runs a CNN over the image), or the road as geometry "
                        "(the road_front and road_back channels, the same as "
                        "--road-3d). Default: whatever the teacher itself "
                        "observes. The teacher's own channels are re-derived from "
                        "the student's layout, so a beams-only teacher can teach a "
                        "convolutional student and the other way round")
    p.add_argument("--half-bev", action="store_true",
                   help="train the student on only the forward half of the BEV "
                        "image (its top BEV_N // 2 rows); needs the student to "
                        "observe the image, so a beams teacher distilling into "
                        "a half-BEV student is not possible (default: the full "
                        "BEV)")
    p.add_argument("--quarter-bev", action="store_true",
                   help="train the student on only the BEV's top-centre quarter "
                        "(the forward half of the rows, BEV_N // 4 columns off "
                        "each side); it includes the --half-bev cut and, like "
                        "it, needs the student to observe the image (default: "
                        "the full BEV)")
    p.add_argument("--distance-cap-kmh", type=float, default=None,
                   help="the speed (kph) beyond which the route-progress reward "
                        "stops growing (default 50; 0 removes the cap)")
    p.add_argument("--idle-spawn-chance", type=float, default=None,
                   help="chance that an episode cut by the reward floor starts "
                        "the next one on a fresh pin of the road network instead "
                        "of respawning where it stalled (default 0.05)")
    p.add_argument("--off-road-mult", type=float, default=None,
                   help="what a step taken off the road the route runs on keeps of "
                        "its reward (0 pays nothing, 1 pays it like an on-road "
                        "step)")
    p.add_argument("--no-off-road-termination", action="store_true",
                   help="do not end an episode when the student has been off the "
                        "road it is meant to drive for OFFROAD_TERMINATION_STEPS "
                        "steps in a row (default: leaving the road ends it)")
    p.add_argument("--route-walk", action="store_true",
                   help="build each episode's route by walking connected road "
                        "sections from the spawn, turning left or right at every "
                        "junction and going straight on where there is no turn, "
                        "skipping the links the graph draws between roads running "
                        "side by side, until ROUTE_WALK_LENGTH (1800 m) of road is "
                        "covered; the game is shown the stretch of road ahead of "
                        "the car, pinned to the sections the walk took")
    p.add_argument("--fixed-route", action="store_true",
                   help="route every episode to the farthest pin of the road "
                        "network instead of drawing a random goal, so "
                        "consecutive episodes repeat the same route (default: a "
                        "different route each episode)")
    p.add_argument("--steps", type=int, default=100_000,
                   help="env steps to drive while distilling")
    p.add_argument("--student-mix", type=float, default=1.0,
                   help="probability the student drives the game (1 = DAgger, "
                        "the student's own states get labelled; 0 = the teacher "
                        "drives and the student only watches)")
    p.add_argument("--student-std", type=float, default=0.1,
                   help="how far the untrained student explores when it drives "
                        "(PPO action std / TD3 action noise; 0 = act exactly as "
                        "the copied policy does)")
    p.add_argument("--train-freq", type=int, default=1,
                   help="one gradient step every N env steps (default: 1)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY,
                   help="weight decay on the student's cloned weights (default: "
                        "0, SB3's behaviour), which can keep a TD3 student's tanh "
                        "actor out of the saturated corner where it can no longer "
                        "move")
    p.add_argument("--memory", type=int, default=20_000,
                   help="size of the rolling label buffer on the CPU; with "
                        "--frames N every stored observation carries N frames, "
                        "so it costs N times the memory")
    p.add_argument("--log-every", type=int, default=500,
                   help="steps between progress prints")
    p.add_argument("--seed", type=int, default=None,
                   help="seed for which steps the student gets to drive")
    p.add_argument("--init", type=str, default=None,
                   help="optional student checkpoint to start from")
    p.add_argument("--out", type=str, default=None, help="where to save the student")
    p.add_argument("--device", type=str, default=default_device(),
                   help="compute device (default: cuda if available, else cpu)")
    p.add_argument("--debug-window", action="store_true",
                   help="show a live cv2 debug window (BEV + beams + telemetry) "
                        "on a background thread (needs a display)")
    p.add_argument("--road-3d", action="store_true",
                   help="give the student the road as geometry (the road_front and "
                        "road_back channels: the route sampled on the ladder of "
                        "metres around the car, each line with its left and right "
                        "margin point in the car's "
                        "frame), and draw it as a 3D view in the debug window "
                        "instead of the top-down BEV")
    p.set_defaults(func=cmd_distill)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
