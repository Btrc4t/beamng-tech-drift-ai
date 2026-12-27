# BeamNG.tech Drift AI

BeamNG.tech machine learning project that focuses on teaching drifting.
The project provides a Gymnasium environment ([`beamng_tech_env/BeamNGTech-v0.39`](https://github.com/Btrc4t/beamng-tech-drift-env),
checked out as the `src/env/gymnasium` submodule), a recorded human
playthrough dataset ([`data/human`](https://huggingface.co/datasets/daringeyes/beamng-tech-drift), a git submodule), and supporting tools for training policies online (PPO, TD3) or offline (behavior cloning), recording driving data, curating recorded data and driving pre-trained models (letting them act in the game).

## Published models

Trained model weights are public under the `published/` directory 
(for example `published/models/TD3/2026.12.23-16.20/best_model.zip`), so a fresh git clone
can drive a trained policy without training one first. To see it in action, use the `drive` subcommand of the train module (with `env-drift-tools` sourced; first complete the [Setup](#setup)):

```bash
uv run src/train/train.py drive \
  --model published/models/TD3/2026.12.23-16.20/best_model.zip --seed 78 --episodes 10
```

## Documentation

The notebooks in `docs/` are meant to be a beginner friendly introduction into machine learning.
They are structured to explain concepts simply, in relation to the environment built, as it evolved.

The relevant code for each notebook represents the commit where it was introduced.

- `01_drift_setup.ipynb` - BeamNG drifting Deep RL setup
- `02_environment_setup.ipynb` - creating the training environment
- `03_vector_env.ipynb` - parallelizing the training environment
- `04_learning.ipynb` - the first PPO training iteration
- `05_realistic_env.ipynb` - summary of env improvements, behavior cloning and TD3 adoption

## Setup

The repo has two git submodules: the gymnasium environment package
([`src/env/gymnasium`](https://github.com/Btrc4t/beamng-tech-drift-env))
and the recorded human dataset
([`data/human`](https://huggingface.co/datasets/daringeyes/beamng-tech-drift)).
Clone with `--recurse-submodules` so both are checked out.  
The dataset submodule stores its episodes with git-lfs; run `git lfs pull` inside it to download the real
data (needs the `git-lfs` tool).  
The `published/` artifacts are stored with git-lfs as well; with the tool installed, a clone fetches them
automatically.

You need [uv](https://docs.astral.sh/uv/) installed and a licensed copy of
BeamNG.tech on disk. `uv` manages the virtualenv (`.venv` in the repo root) and
installs the local packages editable.

1. Clone the repo with its submodules (or update an existing clone), then
   fetch the dataset's git-lfs files (optionally):

   ```bash
   git clone --recurse-submodules <repo-url>
   # or, in an existing clone:
   git submodule update --init
   git -C data/human lfs pull
   ```

2. Create the virtualenv and install every dependency (Python 3.12 or newer;
   `uv` picks an interpreter that satisfies `pyproject.toml`):

   ```bash
   uv venv
   uv sync
   ```

   `uv sync` reads `pyproject.toml`, pins the versions from the committed
   `uv.lock`, and installs the two local packages (`src/env/gymnasium` and
   `src/data`) editable, so there is no extra step.

3. Create the `env-drift-tools` file from the example then place your
   machine's paths in the `env-drift-tools` file (the BeamNG.tech install
   folder), then load it before running commands:

   ```bash
   cp env-drift-tools.example env-drift-tools
   source env-drift-tools
   ```

   The code that launches the game also reads `env-drift-tools` directly, so
   the BeamNG.tech install folder is found even when the file is not sourced.

## Observation processing

The env processes observations (LiDAR point clouds, BEV rasterisation, road
masks) with CPU numpy.

## Commands

Run all commands from the repo root (`drift-ai/`) after loading `env-drift-tools`.
`$BNG_HOME` comes from that file; `uv run` uses the `.venv` that `uv sync` created.

### Training

`train.py` is the single entry point for all training work, with one
subcommand per mode. Every subcommand runs on the GPU when torch can see one;
`--device cpu` forces the CPU and `--device cuda:1` picks a specific card. For
online TD3 the replay buffer lives on that device too, so a big
`--buffer-size` or `--frames N` can outgrow the GPU's memory. `--frames N` spaces
the frames by the growth rate instead of taking the last N consecutive steps -
the current one and the ones 1, 3, 6, 11, 19, ... back - so the same count
reaches further into the recent history.

- `online`  
Runs PPO or TD3 against the live game; it resumes automatically from the newest checkpoint under `models/PPO/` or
`models/TD3/`, and saves on interrupt or when an eval identifies the current model as the best model.  
```bash
# online PPO (the default)
uv run src/train/train.py online
uv run src/train/train.py online --timesteps 500000 --resume-from best

# online TD3
uv run src/train/train.py online --algo td3

# evals run every 5 min of sim by default; each eval resets the shared game,
# so a smaller --eval-freq also caps training episode length
uv run src/train/train.py online --eval-freq 1000

# continue an offline trained model online by using --init 
uv run src/train/train.py online --algo td3 \
  --init models/bc/td3/human_steps100000.zip --steps 250000
```

The observation is the LiDAR BEV image plus the route channels by default. The route channels are the attack angle on the route centerline (`attack`, ±180 deg -> -1..1), the turn of the stretch of centerline just ahead of the car (`turn`: the heading the centerline gains across the next `TURN_AHEAD_M` (10 m), metre by metre, so a straight reads 0, a 20 m bend reads ~29 deg, a 90 deg corner never reads more than 90 however tight its radius is, and a hairpin saturates at 180; positive is a left turn), and the car's difference from the speed the route asks for at this pose (`speed`: divided by that speed times `SPEED_TOLERANCE`, so it reaches its limit exactly where the speed reward for the mismatch does). The observation also carries the route's own context: `target_speed` (that speed itself, divided by `IDEAL_SPEED_MAX_KPH`, so a straight reads 1 and a bend its share of it), `centerline_dist` (metres off the centerline, divided by `CENTERLINE_CORRIDOR`, so 1 is the edge of the corridor the route reward fades across) and `on_road` (1 when the car sits on the road the route runs on, the same surface the reward's off-road penalty tests). With no route they read 0. The BEV is a height map centred on the street under the car: 128 is the road surface, 255 is 3 m above it, and the lowest a LiDAR return can read is 48, about 1.9 m below the street, so the bottom of the scale belongs to nothing the sensor can see. The road the planned route runs on is painted there as a corridor gradient: `BEV_CORRIDOR_MIN` (8) on the centerline, `BEV_CORRIDOR_MAX` (32) at the edge of that road, and the cells between them shading from one to the other, so the image carries how far off the line the car is and how near the edge of the road it is. The corridor is stamped only inside the street's Z band, `BEV_ROAD_Z_BAND` (1 m) centred on the frame's street level: a route running on an elevated street does not paint its road onto the ground under it. The corridor is stamped on a cell whose LiDAR reading is at most `BEV_ROAD_LIDAR_MAX` (140, about 0.3 m above the street): where the sensor and the rasterized road disagree, the road wins up to that ceiling, so a stray return, a low curb or a road-surface leftover over the street is flattened to the corridor, while anything standing higher than a curb still shows. The corridor is the same raster the on-road test uses, so what the policy sees and what the reward believes are one and the same road. `--beams` replaces the BEV with the 20 ultrasonic beams, and by default those beams are the road's: each bearing reports how far it runs along the road the route is on before leaving it, cut at the 40 m LiDAR range, taken from the road's margin points rather than from the picture of it, so the same 20 readings come out whatever else the observation carries. `--lidar-beams` asks for the older reading instead: the distance to the first raised LiDAR return along each bearing, measured on the same 64x64 BEV the observation uses (so an edge lands on a 1.25 m boundary) and cut where the ray leaves the corridor the route's road rasterizes - it sees the obstacles beside the road as well as the road. Same bearings, same range, same observation space, so a policy trained either way sees the same channels. Either way a reading is rounded down to the nearest `QUANT_STEP_M` (0.1 m), the same grid the road's margin points are reported on, instead of reported exactly: the 20 values sit on a 400-step ladder from 0 to the full range, so nothing finer than a tenth of a metre reaches the policy, and rounding down means a beam never claims more free ground than it measured. `offline` and `drive` take the same flags. `--half-bev` keeps only the forward half of the BEV: the 32 rows ahead of the car, since row 0 is the row the car looks down. `--quarter-bev` cuts that half's sides off as well, dropping `BEV_SIDE_CUT` (16) columns at each edge, leaving the 32x32 square of ground straight in front of the car; it includes the half cut, so giving it makes `--half-bev` redundant. Only the observation is cut, so the corridor, the reward, the debug window and recorded datasets still use the whole grid, and a cut image is still a uint8 image of 0..255, so SB3's CNN still runs - on a feature extractor sized to the shorter grid, since its own is built for 64x64. A cut observation also carries `rear_beams`, the five bearings that point behind the car, still measured on the whole grid: the cut drops the rows behind the car, so those readings are the only thing the policy has left to tell it what is behind it. The debug window draws the whole bird's-eye view either way and shades the cells the policy dropped in translucent red, so the part of the grid the policy is blind to is still on screen. A model saved with a cut is read back off its observation space, so `drive` and `online --init` cut the same way without the flag; the flags are meaningless next to `--beams`, which are measured on the whole grid, so a run asking for both gets the beams and is told so.

`--road-3d` adds the road the route runs on as geometry instead of as a picture: two channels, `road_front` and `road_back`, sampled on a ladder of route metres around the car - the cross-section the road makes where the middle of the car's base projects onto it, then lines 1, 2, 4, 7, 12, 20, 33 and 54 m (`SPINE_AHEAD_OFFSETS`) ahead of it and 1, 2 and 4 m (`SPINE_BEHIND_OFFSETS`) behind, the gaps widening 1, 1, 2, 3, 5, 8, 13, 21 ahead and 1, 1, 2 behind so the road is sampled closely where steering is decided and more loosely further out. Row 0 of `road_front` is that cross-section and row n of `road_front` sits `SPINE_AHEAD_OFFSETS[n - 1]` metres of route ahead of it while row n of `road_back` sits `SPINE_BEHIND_OFFSETS[n - 1]` metres behind, whichever way the road points: every line is the road's own pair of margins, square to the road and tilted with its bank, never a line invented across the car with the road's width put on it - a car that has cut a corner is drawn standing on ground the reward's on-road test has just called off-road. Each waypoint carries its two road margin points - the left edge and the right edge of the road at that point - as x, y, z metres in the car's own frame, so the point at the origin is the middle of the bottom face of the car's box, x runs forward, y to the left and z up. The two chains joined margin-to-margin make the quads of the road surface, so the whole road around the car is one connected ribbon rather than a raster. A route that ends before the ladder reaches it simply stops early and leaves the spare rows at zero - an empty line is its two margin points set to 0, which the debug window skips when it joins the points into quads, so the ribbon stops where the road stops instead of running back through the car - and the points are read from the cached navigraph the route was built from, not from the LiDAR. Every coordinate is rounded to `QUANT_STEP_M` (0.1 m) and then divided by `SPINE_SCALE_M` (54 m, the furthest line the ladder reaches), so a point at the end of the ladder reads 1.0, the model is handed the road on a tenth-of-a-metre grid rather than to the last decimal the navigraph carries, and no coordinate is larger in magnitude than `ROAD3D_LIMIT_M` (1.0); a run with no route gets all zeros. For a hosted game the channels are built on the game host (`host_game.py --road-3d`), where the rig lives, and travel with the observation. The wrapper is the outer one, and it takes the raster out of the observation with it: `--road-3d` drops the BEV image and the rear beams, so what the policy gets is the road as geometry plus the car's own telemetry - the env stops building the BEV underneath at all - the LiDAR cloud is no longer binned onto a grid and the corridor is no longer painted on it - because nothing in that mode reads a raster; the reward's on-road test is the route's own road surface, a separate raster, and it still runs. `--beams` still works with it, since those beams come off the road itself rather than off the image; `--half-bev` and `--quarter-bev` are refused where the env is built rather than silently ignored, since they cut an image that is no longer produced, and `--lidar-beams` has nothing to read in that mode. A model saved with road channels is read back as one, so `drive` and `online --init` build the same layout without the flag. `offline --road-3d` needs no game: episodes that recorded the channels are read straight off them, and ones that did not have the road read off the corridor painted on their recorded BEV - the same margin points, interpolated onto the same ladder of metres and rounded to the same tenth of a metre, and flat, since a raster carries no height; the grid only reaches `LIDAR_MAX_DIST` (40 m) in every direction, so the lines past that stay empty. In the debug window it replaces the top-down BEV square with a true 3D view of the same points - a camera behind and above the car, aimed along the direction it is actually travelling (the heading turned by the drift angle, the same alignment the BEV grid uses), drawing the road quads and a car standing on that face: the low-poly hull of the CC0 "LowPolyCar" model (https://blendswap.com/blend/34099), baked into the env as a few dozen vertices and stretched along each axis to the box the game reports for the vehicle, with its greenhouse in glass, the wheel wells cut into its flanks and the front tyres turned by the steering - nothing over tcom delivers the driving vehicle's own mesh, so this is the closest thing to a real car the view can show - with a near plane so nothing behind the camera is drawn. The car's faces are settled pixel by pixel against a depth buffer rather than by drawing order, so a tyre standing proud of a panel covers it and a panel behind a tyre cannot show through it. The panel joins the ladder lines along the road's own curve every `SPINE_DRAW_STEP_M` (1 m) of route instead of with a chord: lines up to 21 metres of route apart cut the corner off a hairpin, and the ground inside that corner is exactly the ground the reward calls off-road. The channels the policy is handed stay the 13-line ladder; only the drawing is denser. The road's height comes from the navigraph and need not match where the game rests the car on it, so the ribbon is levelled at the car: the surface under it is exactly the plane the car stands on, and the car never sinks into the road it is drawn driving on. The road is painted far to near and the car last, so the stretch of road between the camera and the car cannot cut a slice off the car it is standing on. Beam rays are drawn over that view only when the run actually reads beams - the policy's own beams channel, or a distillation whose teacher reads beams, where the readings are derived from the road's footprint - then as rays out of the car, red where a reading is short and green where it runs the full range. An ordinary `--road-3d` run is handed no beams, so its panel shows the road alone. An episode that has no route at all still gets that view: the panel draws the car on empty sky and says so in its label, rather than falling back to the top-down BEV the policy is not handed.

PPO's exploration and update rate are set with `--action-std`, `--ent-coef`, `--lr` and `--n-epochs`. A resumed or `--init` model keeps the hyperparameters recorded in its zip, so these are re-applied after the load: `--action-std` pins the std of the Gaussian action head, and `--ent-coef`, `--lr` and `--n-epochs` replace whatever an earlier run saved. A near-deterministic policy (std well under 0.1) makes PPO's ratio leave the clip range on the very first gradient step, so the surrogate loss saturates and the policy stops learning; `train/std`, `train/clip_fraction` and `train/approx_kl` in TensorBoard are the tell. An episode cut because the car has been idling for `REWARD_WINDOW_SECONDS` keeps its respawn pose by default; `--idle-spawn-chance` sets the (5%) probability that it instead starts the next episode on a fresh pin of the road network, and `host_game.py` takes the same flag for hosted games.

TD3's actor ends in a tanh squashed into the action bounds, so the critic can push its logits into the flat tail where the tanh derivative is exactly zero and the policy freezes on one action forever (an always-full-right steering policy is the usual symptom). Weight decay is the term that still acts there, and it is off by default (`--weight-decay 0`, the same as SB3); `--weight-decay 1e-3` is the value that has helped when the actor saturates.


`--train-freq` (default 1, SB3's default), `--gradient-steps`, `--batch-size` (default 1024) and `--buffer-size` (default: SB3's 1,000,000) set how often TD3 trains and on how much data; they are re-applied even when resuming, because SB3 otherwise restores the hyperparameters stored in the checkpoint. `--learning-starts` (default 512) is how many steps of the *current run* are collected before the first update: TD3 acts randomly during that warm-up, and since the replay buffer is not part of the checkpoint, a resumed run needs it to refill the buffer.

- `offline`  
Trains on a recorded dataset with no game: behavior cloning for PPO/TD3.  
`offline` logs `nll`, `entropy`, and `rmse` (mean-action error in normalized action units) for the cloning models, saves on interrupt, and resumes with `--init`.  
`--data` accepts the data root (`data`), which resolves to the [`data/human`](https://huggingface.co/datasets/daringeyes/beamng-tech-drift) submodule, or a dataset folder. A `<data>/synthetic` folder, if present, is included automatically (disable with `--no-synthetic`).  
With `--beams` or `--road-3d`, only the steps recorded on the road the route runs on are cloned: a beam is cut where its ray leaves that road, and the road geometry describes a road the car is not on, so off it the action recorded there is not driving the policy should imitate. The dataset's own `on_road` channel is the test, the same one the reward's off-road penalty uses; `--no-onroad-filter` keeps every step, and episodes that carry no road channel at all (a run with no route) are kept whole. The held-out validation split is filtered the same way, so the reported val loss and RMSE measure the same distribution the policy trained on.  
```bash
# behavior cloning, PPO or TD3 (no game needed)
# - PPO
uv run src/train/train.py offline --data data
# - TD3
uv run src/train/train.py offline --algo td3 --data data
# resume an interrupted run (pass the remaining steps)
uv run src/train/train.py offline --data data \
  --init models/bc/ppo/human_steps37000.zip --steps 163000
```

- `drive`  
Loads a saved model (SB3 `.zip`) and drives the game with it.  
With a fixed `--seed` it starts every run from the same pin
so results are comparable. The game closes when one episode ends, unless you pass `--episodes` with a higher count.
```bash
uv run src/train/train.py drive \
  --model models/bc/td3/human_steps100000.zip --seed 42 --episodes 1
```

- `bootstrap`  
Makes an offline trained model ready to continue training online by copying between directory structures which are normally separate between `online` and `offline` modes.  
An alternative for doing this is using `--init`.  

- `distill`  
Runs a saved policy in the game and trains a smaller or differently-typed student on its actions, one state at a time. The student drives by default, so it is taught the states it actually reaches (`--student-mix 0` makes the teacher drive instead). TD3 into PPO and PPO into TD3 both work: what is copied is behaviour, not weights.  
```bash
uv run src/train/train.py distill \
  --teacher models/bc/td3/human_steps100000.zip --algo ppo --arch 32 32
```
The student is saved under `models/<STUDENT>/` like an online run, so `online --algo <student>` resumes from it for RL fine-tuning. Each episode runs between pins dropped on the road network, so the student is labelled on many different routes; `--fixed-route` plans every one to the farthest pin instead.

`--teacher ai` needs no model file: the car is handed to BeamNG's own built-in driver and the pedal inputs that driver applies are read back off the electrics sensor every step, exactly as `data.collect --ai` records them. The labels are then the game's driving, which is a cheap way to get a first student without any human data. `--ai-mode route|random|span|traffic` chooses how the built-in AI drives (default: the route the env planned), `--ai-speed` and `--ai-aggression` tune it, and `--frames` sets the student's history depth, since an AI teacher has no saved observation space to read it from. The built-in AI stays at the wheel, so `--student-mix` does nothing with this teacher: every label comes from a state the AI chose.

```bash
uv run src/train/train.py distill \
  --teacher ai --algo ppo --arch 64 64 --steps 20000
```

Teacher and student do not have to observe the same way: `--dest-obs beams|bev|road3d` sets what the student is trained on (default: the teacher's own layout), and the teacher's channels are re-derived from the student's observation - a beams-only teacher gets its beams from the road painted on the same BEV frames the student is looking at (with `--lidar-beams`, from the returns in those frames instead), and from the road's own margin points when the student carries the road as geometry: each of the 20 bearings is cut where its ray leaves the road's outline, drawn in the car's ground plane and measured from the direction the car is travelling rather than its nose - the same alignment the env's own beams use - so the road's height does not enter the reading, a road that runs past the beam range reads the full range, and a car standing off the road reads nothing on any beam. What still cannot work is a BEV-image teacher with a road-geometry student: the image is the LiDAR's returns, and margin points say where the road is, not what the sensor saw, so the run stops before the game is launched. To distil into a road-geometry student, use a teacher trained with `--road-3d`, one trained on `--beams` (its beams are then read off the road's footprint, so its labels describe the road rather than whatever stands beside it), or `--teacher ai`, whose labels come from the game's own driver and need no observation at all. `--road-3d` is the same as `--dest-obs road3d`. SB3 runs a CNN feature extractor over any image-shaped channel, so a beams-only policy can teach a convolutional student (the frame count comes from the teacher's saved space):

```bash
uv run src/train/train.py distill \
  --teacher models/TD3/2026.12.06-23.30/best_model.zip \
  --algo ppo --dest-obs bev --arch 128 64 --student-std 0.1
```
The distilled student keeps the layout you chose, so fine-tuning it needs the same one: `online --algo ppo` for an image student, `online --algo ppo --beams` for a beams one. `--half-bev` gives the student the forward half of the BEV and `--quarter-bev` the 32x32 square in front of the car; a beams teacher can label either, since its beams are re-derived from the part of the grid the student is given and the rear arc of them comes from the `rear_beams` channel the cut keeps. `online --init <model.zip>` reads that layout off the model itself, so `--beams`, `--no-route-obs`, `--frames`, `--half-bev` and `--quarter-bev` are applied for you, and a flag that contradicts the model stops the run with the flags that fit instead of failing inside SB3.





#### Parallelized training

A ZeroMQ game hosting option was created to help speed up training.

`/!\` **You need to have a license for each individual machine hosting an instance of BeamNG.tech**

It uses the request - response pattern where a request is a command, such as `step`, `reset`, and the expected response is made up of [obs, reward, terminated, truncated, info] for `step` or made up of [obs, info] for `reset`.

When training, it's possible to use multiple endpoints by passing a csv of `host:port` entries as the `--endpoints` argument (ex: `--endpoints 127.0.0.1:25252,192.168.1.2:25252`):

```bash
# host the game in a terminal
#on the local machine
./host_game.py 127.0.0.1 25252
#and on a machine you expect to access remotely (bind a visible IP).
./host_game.py 192.168.1.2 25252
# train using both game instances
uv run src/train/train.py online --algo td3 --action-noise 0.05 --timesteps 600000 --endpoints localhost:25252,192.168.1.2:25252
```

If you don't use `--endpoints`, one environment instance is started automatically.

### Training data videos

`data.curate video` renders an episode as an `.mp4` so you can watch what
the driver (or policy) did without the game: the BEV the beams imply (the road
network corrected LiDAR grid, with the space behind every surface a beam hits
filled in as an obstacle, the road the car is on excepted) on the
left, with the 20 ultrasonic beams overlaid (distance to the first raised return), a readout of step, gear, drift angle, speed, force feedback, and reward, the route context the policy is given - the speed the route asks for (`TARGET`), how far off the centerline the car is (`CENTER`) and whether it sits on the road the route runs on (`ONROAD`) - plus drift angle / airspeed / force feedback telemetry panels on the
right. The route lines come from the episode itself: its `target_speed` /
`centerline_dist` / `on_road` channels when it has them, otherwise the per-step
reward components and the recorded route geometry. Frames render in parallel.

```bash
# render episode 6 (writes episode_000006.mp4 next to the data)
uv run python -m data.curate video --data data --episode 6

# render every episode in the dataset - takes a long time!
uv run python -m data.curate video --data data

# control the output: path, frame rate, BEV width, parallel workers
uv run python -m data.curate video --data data \
  --episode 6 --out episode6.mp4 --fps 20 --width 384 --workers 4
```

`data.curate play` is for reviewing replays in the actual game: it launches the game
(if it isn't running), loads the level, and plays the episode's `.rpl`
replay - saving you from menu navigation or replay searches. The replay drives the car in
real time; when it ends the command exits and closes the game.

```bash
# launch the game and play episode 6's replay
uv run python -m data.curate play --data data --episode 6

# or play a .rpl file directly
uv run python -m data.curate play --replay <path/to/file.rpl>
```

### Tests

The test suite lives in `src/env/gymnasium/tests`. The pure-math and data
tests run without the game; the env and benchmark tests launch BeamNG.drive
once per session (about 48 s) and need `BNG_HOME` plus a display. Scratch probes
in `src/investigation` are not part of the suite, and a run that selects no
`game` test refuses to connect to BeamNG at all, so it cannot disturb a game a
training run is using.

```bash
# fast tests only (no game)
uv run pytest -m "not game" src/env/gymnasium/tests

# everything, including the game tests
uv run pytest src/env/gymnasium/tests
uv run pytest src/data/tests
```

### Linting

`ruff` is the lint baseline and its configuration (target version, line length,
selected rules) lives in `pyproject.toml`, so it applies to the whole repo:

```bash
uv run ruff check src
```

Commit hooks run the same rules: `uv run pre-commit install` once, then `ruff`
checks every commit. Formatting is left to the author (the aligned
observation-space literals are deliberate), so `ruff format` is configured but
not enforced.

### Data collection

`data.collect` records trajectories (one self-contained `.npz` per episode;
the observation/action spaces are embedded in each file) and, in `--human`
and `--ai` mode, the game's native `.rpl` replays. `--ai` collects from the
game's built-in AI driving the spawned vehicle (synthetic data, no wheel or
keyboard needed; `--ai-mode`, `--ai-speed` and `--ai-aggression` tune it).
`--drive` launches the game in human mode to drive it yourself, but collects
nothing and records no replay (a pure debug/inspection mode; `--debug` adds
the live window): the car respawns on crash/timeout and keeps going until
Ctrl+C.

```bash
# drive it yourself: random spawn each episode, until Ctrl+C
uv run python -m data.collect --out data --human

# let the game's built-in AI drive and collect (synthetic data)
uv run python -m data.collect --out data/ai --ai --episodes 20

# 20 random episodes (no policy)
uv run python -m data.collect --out data/random --episodes 20

# roll out a trained PPO model (replays are only recorded in --human/--ai mode)
uv run python -m data.collect --out data/ppo --episodes 10 \
  --model models/PPO/<run>/best_model.zip --algo ppo

# watch a recorded drift in-game (no collection)
uv run python -m data.collect --play <file.rpl>

# drive it yourself with no collection (debug/inspection; --debug adds the live window)
uv run python -m data.collect --drive
```

### Data curation

`data.curate` cleans a collected dataset: cut or delete damaged episodes,
drop short ones, pull in replays, split into train/validation, and build
synthetic launch data from TensorBoard spawn observations.

```bash
# list episode lengths, damage, spawn, and file paths
uv run python -m data.curate list --data data

# preview, then cut each episode at its first damage step
# (--margin also cuts that many steps before the damage)
uv run python -m data.curate truncate-damage \
  --data data --dry-run
uv run python -m data.curate truncate-damage \
  --data data --margin 5

# cut the last N steps off the short episodes (under 1190 steps,
# usually damage-ended); --margin is required
uv run python -m data.curate truncate-short \
  --data data --margin 20

# delete episodes shorter than 10 s
uv run python -m data.curate delete-short \
  --data data --min-seconds 10

# copy this dataset's .rpl replays out of the game folder
uv run python -m data.curate collect-replays --data data

# ...or into one replays/ folder shared by every dataset under data/
uv run python -m data.curate collect-replays --data data/human --dest data/replays

# list episodes with the path of the replay each one recorded
uv run python -m data.curate list --data data/human

# split into train/ and validation/ (the Hugging Face Hub layout; the
# assignment is a deterministic hash of the episode name + seed, so
# re-running is a no-op and new episodes don't reshuffle the splits)
uv run python -m data.curate split \
  --data data/human --val-ratio 0.1 --seed 42

# build synthetic launch data from the newest TensorBoard run: each spawn
# observation (episode_start/bev image + episode_start/* scalars) is paired
# with a launch action that engages a gear (80% 1st, 20% reverse) + throttle.
# Output goes to <data>/synthetic, which offline training picks up
# automatically; --data may be the data root (data/) to auto-resolve the dataset
uv run python -m data.curate synthetic --data data
```

### Data regeneration

`data.regenerate` rebuilds a dataset's episodes from the game's `.rpl`
replays.

Use it to refresh a curated dataset after the env, the reward, or
the observations change: the driving comes from the recorded `.rpl`, so the
episodes stay faithful to what actually happened, while the derived
channels (the BEV, the reward, the beams) are recomputed with the
current code. The route channels (`attack`, `turn`, `speed`, `target_speed`,
`centerline_dist`, `on_road`) are among them: an episode recorded before they
existed picks them up when it is regenerated, from the route it already carries.

By default it runs offline (no game). Each episode is rebuilt from its
`.rpl` (the recorded pose and electrics are the ground truth for the
driving): the pose/electrics-derived channels (drift, airspeed, gear, rpm,
IMU, action) and the reward (the current formula) are recomputed, while the
channels the `.rpl` doesn't carry (the force feedback, the per-step damage)
are reused from the original episode. The road network, rasterized from the
cached navigraph, is recomputed too, as the reference that corrects the BEV.

The `bev` channel is the corrected LiDAR: the original episode's LiDAR BEV,
corrected against the road network (road cells reading below the curb level
become the street level, curbs and walls stay), with the episode's route
centerline widened to the road's edges, painted on it as the corridor gradient
(8 on the line, 32 at the road's edge) wherever the road is clear. The beams are
re-computed on the result, each cut where that corridor's road ends.
The `--lidar` option plays each `.rpl` in the game and reads the LiDAR sensor again live to re-create the BEV - it needs the game.

For the road network data, the game is used once to place the road network
into the cache when it is missing.

`--data` is the dataset directory: each episode's `.npz` records the `.rpl`
that captured it, and the replays are resolved from those, in episode order
(episodes without a usable `.rpl` are skipped). A folder of `.rpl` files
(or a single `.rpl`) is also accepted. Regenerated episodes keep the source
dataset's numbering (a skipped episode leaves a gap, not a shift).

```bash
# offline (the default): no game, the road network comes from the cache
uv run python -m data.regenerate \
  --data data/human-original --out data/human

# live: play each .rpl in the game and read the LiDAR BEV (FFB not possible)
uv run python -m data.regenerate \
  --data data/human-original --out data/human --lidar

# a single .rpl, only the first N episodes, or one episode by its index
uv run python -m data.regenerate --data <one.rpl> --out data/regen
uv run python -m data.regenerate \
  --data data/human-original --out data/human --limit 10
uv run python -m data.regenerate \
  --data data/human-original --out data/human --episode 17
```

The road network is cached at `<data root>/roads/<level>.npz` (the default
`--roads`, where `<data root>` is the parent of `--data`); delete the file
to force a fresh fetch from the game. `--max-steps` caps the live-mode
episode length.

### Route planning

The environment fetches the game's navigraph once (a tcom `GetRoadGraph` round trip), caches it in `core.roads.Navigraph` for the route geometry, and plans routes with the game's own `map.getPointToPointPath` (the same function the in-game route planner and navigation use).

An episode's route is built between pins dropped on that network rather than between the scenario's waypoints. `Navigraph.route_pins()` samples every road segment longer than `PIN_MIN_SEGMENT` (10 m) every `PIN_SPACING` m along its centerline, and `Navigraph.pin_road_distances(start)` scores each pin with the road distance to it (one Dijkstra over the same graph and one-way costs the game's pathfinding uses). The car is dropped on a random pin, and the route is one path from it to a pin drawn from that ranking, far pins likelier (`route_random`, off with `--fixed-route`): the planner never joins legs, because a joined leg takes the route back over ground it has already driven. A route that doubles back is repaired before the pin is given up on: `Route.trim` cuts the fold off whichever end of the route removes it - stopping the route where it doubles back, or starting it where the doubled stretch begins - and keeps the longest cut that still leaves at least `ROUTE_MIN_LENGTH` (1800 m) to drive, so a fold costs a few array operations instead of another pathfinding round trip. Only a route that cannot be trimmed, or one shorter than `ROUTE_MIN_LENGTH` after the start skip, is passed over for the next pin in the ranking (`ROUTE_PLAN_ATTEMPTS` (10) pins at most), and when none of them is clean the least doubled, longest one is kept. Scenario waypoints are only the spawn fallback when the navigraph cannot be fetched.

`--route-walk` builds the episode's route from the road graph instead of asking the game to pathfind between two pins: `Navigraph.walk_route` starts at the spawn pin and walks connected road sections, taking a left or a right turn at every junction, carrying straight on along the road it is on where there is no turn to take, and never turning back along the road just walked, until `ROUTE_WALK_LENGTH` (1800 m) of road is covered, `ROUTE_WALK_MAX_SECTIONS` (120) sections at most. No road is walked twice, and neither is a section running over one the walk has already walked, which would fold the route back over ground the car has driven; a road passing over another at a different height is a real road and stays open. A turn counts as a turn only up to `ROUTE_WALK_MAX_TURN_DEG` (120 deg): anything sharper is the road doubling back on itself, which the car cannot drive as a left or a right, so the walk never takes it. A turn also needs room to be made in: an arc turning `ang` deg at radius r runs r * ang metres of road, so a junction with less than `ROUTE_WALK_MIN_TURN_RADIUS_M` (6 m) of road on either side of it is a corner cut into too little space, and the walk does not take it either. The graph also draws links between roads that are not joined - the two carriageways of a divided road, a street and the one next to it, a link laid clean over a road it never meets - and taking one would put the car on a road it has no way to reach, so the walk skips them: a link is one when it joins two roads pointing the same way (within `ROUTE_WALK_PARALLEL_DEG` (20 deg)) across a gap wider than a lane (`ROUTE_WALK_PARALLEL_GAP_M` (5 m)), meeting neither road (at least `ROUTE_WALK_ACROSS_DEG` (15 deg) off each), or when it crosses another road at the same height with no graph node within `ROUTE_WALK_CROSSING_NODE_M` (3 m) of the crossing. A link that runs on along a road at either end is that road continuing, so a real cross street, a branch, and a road bent into short sections are all kept. Turns come before going straight on, a road the walk can go on along from the junction it reaches comes before one that ends there, and within each group the order is random; when a junction has nothing left to walk, the walk steps back to the last junction that has a road open and continues from there, so it fills in around itself rather than running out of road early. A road cut into many short sections is therefore walked whole instead of ending at its first junction. A walk that still ends short of the length is retried from the same start (`ROUTE_WALK_ATTEMPTS` (6) times) and the longest is kept. A spawn pin is drawn only from the pins with enough road around it to walk: `Navigraph.walkable_pin_indices` drops the pins whose road the walk could never cover `ROUTE_WALK_MIN_ACCEPT_M` (600 m) of - a street the graph joins to the network only by links it would skip, or a stretch the one-way roads only lead into - and a walk that still comes back with less than that hands the spawn to the game's own planner, so the episode still gets a real route rather than a few tens of metres of stub. `--fixed-route` and `route_random` do nothing with `--route-walk`, and for hosted or vector training the flag belongs on `host_game.py`, where the route is planned.

A walked route cannot be shown in game whole: `core_groundMarkers.setPath` plans its own way to the goal it is given, so handing it the far end of a walked route draws the road the game would have chosen to get there, not the sections the walk took. The display is therefore fed to the game a stretch at a time: the road within `ROUTE_DISPLAY_LOOKAHEAD_M` (400 m) of the car's route progress is set as the route, pinned to the ends of the sections it covers (`lockFixedNodes`) so the game draws the road walked rather than pathfinding its own, and it is re-set whenever the car moves that stretch forward (`BeamNGTechEnv._advance_route_sections`), one round trip per update. A stretch reaching over `ROUTE_DISPLAY_MAX_WAYPOINTS` (24) junctions is cut short at the cap rather than thinned, so every junction of the part shown stays pinned: a junction dropped out of the middle would leave the game to pathfind its own road between the two that remain, drawing a route the walk never took. The decals are also asked to reach `ROUTE_DISPLAY_DECAL_DISTANCE_M` (300 m) ahead of the car instead of the game's own 120 m, which is only a second or two of driving at speed, and to stay solid out to `ROUTE_DISPLAY_DECAL_BLEND_M` (240 m) rather than fading from 100 m as the game does by default. The rig keeps the whole walked route, so the road surface, gates, progress and ideal-speed queries are unaffected and only the in-game route decals follow the sections.

`core.roads.plan_route_game(start, end)` returns a `Route` including the centerline of the route, its waypoints (a target every 10 m plus one at every game graph node), its length, `route.next_waypoint(pos)` (the nearest waypoint and the distance to it), and `route.progress(pos)` (the arc length along the route of the nearest point on it).

The reward uses `route.progress_on_route(pos)` instead: the arc length of the point where the line through the car perpendicular to the route meets the route. That perpendicular meets nothing when the car is past either end of the route or further from it than `ROUTE_PROGRESS_MAX_DIST` (20 m, the same corridor a recording is rejected for exceeding), and then the step has no route progress to credit: it earns nothing but the damage penalty. At a corner the perpendicular can miss both adjacent segments while the car sits at that corner of the route, so an interior vertex still counts as being on the route.

How far the car sits from the route's centerline fades that reward on top of it: `route.centerline_distance(pos, progress)` is the true distance to the densely sampled centerline (not to the coarser waypoint polyline `route.distance` uses), measured only against the stretch of route still in play - `ROUTE_MEMORY_BEHIND_M` (40 m) behind the car's progress and `ROUTE_MEMORY_AHEAD_M` (40 m) ahead of it - so a route that passes near ground it drove long ago, or near ground it only reaches much later, is not mistaken for the line the car is following, and `CENTERLINE_CORRIDOR` (15 m) is the distance at which the distance, alignment and speed terms reach 0. The fade is a quarter cosine - still most of the reward a couple of metres off the line, half of it at 7.5 m, nothing at 15 m - and it does not touch the damage penalty, since a crash costs the same wherever it happens. Drifting is faded across the narrower `DRIFT_CORRIDOR` (5 m) instead: a car that slides with its tail out but stays within 5 m of the line earns its drift in full, and earns nothing for it once it is that far off, so drifting cannot be farmed by swinging wide of the route while still inside the corridor. A step with no route to measure against is not faded at all. For an agent-driven episode the corridor is also a hard limit: once the car is further than it from the centerline the episode ends as a failure (`info["failure_reason"]` names the distance) and the saved respawn pose is dropped, so the next one does not start off the line it is meant to drive. Human and built-in-AI runs are not held to it - a recording that swings wide of the planned route is still a recording - and keep the wider 20 m corridor for the reward. A step that takes any damage at all is scored on the hit alone: the drift, distance, alignment and speed terms are suppressed, so the step pays only the damage penalty (capped at -1.0), which the off-road rule never scales: a crash costs the same on the road, off it, or off the route, while a step where the damage sensor reports the car being repaired is not a hit and pays normally.

Being on the road is decided by the road itself, not by how near the line the car is: `Route.road_surface()` widens the dense centerline sideways to the half-width of the road each of its metres runs on (read off the navigraph segment the route follows, interpolated along it, and stored with the episode as `route_half_widths` so an offline replay sees the same road), rasterizes that ribbon into `ROUTE_SURFACE_CELL` (0.25 m) cells, filling it half of `ROUTE_SURFACE_MERGE` (0.25 m) wider than the road on each side, so patches whose edges are that close or closer become one surface - the gap between two lanes of the same road, an out-and-back pair, the joint where two segments of one road meet. `rig.on_road()` is a lookup in that raster, and the reward's off-road rule (`OFFROAD_REWARD_MULT`, 0) uses it: a step taken off that road pays nothing for its driving, and a car on a road beside the route is off-road even when it is a couple of metres from the line. There is no centerline-distance shortcut. `--off-road-mult` relaxes that rule: it sets what an off-road step keeps of its reward - `0` (`OFFROAD_REWARD_MULT`, the default) pays nothing, `1` pays it as if the car were on the road - and for hosted or vector training it belongs on `host_game.py`, where the reward is computed. The same raster is painted on the BEV as the corridor gradient (`BEV_CORRIDOR_MIN` 8 on the centerline, `BEV_CORRIDOR_MAX` 32 at the road's edge), cut to the stretch of route the car's progress keeps in play, so the policy sees the road it is being scored on and how close the edge is without a leg the route reached long ago or will reach much later showing up as road. With no route to build a surface from, the strict navigraph test still applies (within `ON_ROAD_TOL`, 1 m past the nearest segment's edge), and the BEV keeps flattening whatever street the car is standing on, route or not. The debug window paints the surface translucent amber with its edge stroked, so the road the reward believes in is visible, and its `ONROAD` line is that same test. An agent-driven episode ends as a failure once the car has been off that road for `OFFROAD_TERMINATION_STEPS` (4) steps in a row, and an off-road pose is dropped as a respawn point the same way an off-route one is; human and built-in-AI runs are not held to it. `--no-off-road-termination` switches that ending off, so a car that drops off the road keeps driving: those steps still pay nothing, and damage, the route and the reward timeout still cut the episode. Driving through it is only worth it when the road the route runs on is the thing being tested, since the episode then ends on the timeout instead, and for a hosted game the flag belongs on `host_game.py`, where the termination is decided. The car is also dropped further along the route rather than on its very first point: `SPAWN_ROUTE_OFFSET_M` (1 m) of a route the game planned. A walked route has no cut opening to start in, so it is always advanced along it - to the junction where the road section the spawn pin sits on ends and the next one begins. A pin sits part way along a section rather than on a graph node, so the walk's opening leg is a straight line that need not be road, and a car dropped part way down it can end up beside the street rather than on it; the junction is where the route's road actually is. Only a walked route with no junction before its end - one straight stretch of road - is advanced by `ROUTE_WALK_SPAWN_OFFSET_M` (5 m) instead, since running to the end of it would leave the car nothing to drive. The surface starts at the route's first point, so a car sitting exactly on it has nothing behind it, and on a banked or sloping pin gravity alone can slide it past the edge in a single step and end the episode before the car has done anything (`BeamNGTechEnv._spawn_on_route`).

The reward pays for the speed the route asks for, not for going as fast as possible, the way the game's own AI slows for a bend. `route.ideal_speed(pos, airspeed)` is the speed the car can still get to the tightest radius within a lookahead that reaches as far ahead as that speed needs to brake down to the slowest corner speed the route can ask for (`LOOKAHEAD_MIN_M` plus that braking distance at `BRAKE_ACCEL`, capped at `LOOKAHEAD_MAX_M`, so a faster car sees the corner sooner): for a bend `d` metres away, `sqrt(corner speed^2 + 2 * BRAKE_ACCEL * d)`, the corner speed being `sqrt(CORNER_LAT_ACCEL * radius)`, clamped to `IDEAL_SPEED_MIN_KPH`..`IDEAL_SPEED_MAX_KPH` (15..100 kph), where the radius is fitted, for every metre of route in that window, to the three centerline samples `CORNER_READ_M` (10 m) apart. `BRAKE_ACCEL` (3.5 m/s^2) is what the car is assumed to be able to brake at, taken from the recorded driving rather than from a nominal hard braking: the median step that slows the car decelerates 2.3 m/s^2 and only one in seven reaches 6, so a target built on a harder brake than the car has starts falling too late for the corner to be reached in time. A long straight reads as the ceiling and the hairpin the car is in as the floor, and the target ramps down as the car closes on a bend and back up as it drives out of one rather than snapping to the corner speed the moment the bend enters or leaves the window. The step earns `SPEED_REWARD_MAX` (0.5) when its airspeed equals that ideal and less the further apart they are, falling linearly to nothing at `SPEED_TOLERANCE` (half the ideal) in either direction, so flooring it through a bend and crawling down a straight cost the same. Drifting is still paid for on its own, so a car that slides through a corner at the speed the route wants keeps both terms; the speed term is dropped for a reversing car and for one off the route, and faded by the corridor like the rest. The debug window shows it as `TARGET`, green when the car is inside the tolerance and amber when it is not, and `reward/speed_reward` in TensorBoard tracks the term.

Forward route progress is credited only up to `DISTANCE_REWARD_MAX_DELTA` per step - the distance one 20 Hz physics tick covers at `DISTANCE_REWARD_MAX_KMH` (50 kph, 0.69 m) - so past that speed driving faster earns no extra distance reward instead of ever more of it. Backward progress is charged in full, and while the car is reversing - when it is not driving the route at all - it is charged at `REVERSE_PROGRESS_MULT` (0.5) of that rate, so backing out of a hairpin costs something but is not charged as hard as driving the wrong way down it. `--distance-cap-kmh` changes the limit (`0` removes it); for hosted/vector training it is set on the game host with `host_game.py --distance-cap-kmh`, where the reward is computed.

A step in which the car is actually being driven is paid for it: with a gear selected (anything but neutral, reverse included) and the throttle open past `DRIVING_THROTTLE_MIN` (0.05), the step earns the fixed `DRIVING_REWARD` (0.03) whatever its speed or route progress, so a car crawling out of a hairpin - where there is no distance progress and no speed matching left to earn - is still credited for driving. It reads the pedals rather than the route, but the off-road rule still multiplies it, so a car driving off the route's road earns nothing for it, and a throttle or a gear a recording never carried is not paid. and the spawn grace still floors the total for the first `SPAWN_GRACE_STEPS` (5) steps. `reward/drive_reward` in TensorBoard tracks the term.

The step's progress - and the attack angle measured against the centerline - is anchored on the previous step's progress (`progress_on_route(pos, near_s=...)`, searching within `ROUTE_PROGRESS_TRACK_WINDOW`, 50 m of it). A step moves the car a couple of metres, so its progress has to be near the last one; without the anchor, a route that comes back close to a stretch it drove long ago (a hairpin, a road it returns onto) puts the car a kilometre into its own route and measures the attack angle against the wrong stretch of it.

The planned route starts at the spawn, and the car is turned to face the direction of its first `ROUTE_ORIENT_DIST` metres of centerline (`Route.start_direction`, used by `BeamNGTechEnv._orient_to_route`): the chord from the route's start to the point that far along it, not its second waypoint, which can be a graph node a decimetre from the spawn or the short stitch the pathfinding uses to join the car to the nearest node. `_apply_route_skip` drops a leading stretch only when the route provably doubles back over ground it already covered: a waypoint turning more than `ROUTE_SKIP_TURN_ANGLE` (90°), or the point where the route comes back onto a stretch it drove first, which `Route.overlaps` finds by sampling the centerline every `ROUTE_DOUBLE_SAMPLE` (5 m) and matching every point against every other point within `ROUTE_DOUBLE_DIST` (20 m) of it in the world - at the same height (`ROUTE_DOUBLE_Z_TOL`, 3 m, so a road under a bridge is different ground), more than `ROUTE_DOUBLE_ARC` (30 m) of arc apart, and within `ROUTE_DOUBLE_TURN_ANGLE` (45°) of parallel whichever way each stretch points. That reads a hairpin and a retrace in the same direction as a doubling, while plain gate spacing, a turn made in place, or a route that merely crosses its own path at a right angle is not a return, and the search covers the whole centerline rather than the gates, so a fold that falls between gates is caught too. A cut can leave a tail that doubles back again, so the tail is checked the same way and cut again until the rest of the route runs forward from the spawn, or `ROUTE_SKIP_WAYPOINTS` (29) waypoints in total have been treated as passed. On top of that, a random number of further waypoints is skipped: every cut within the remaining budget that still leaves a tail longer than `ROUTE_MIN_LENGTH` (1800 m) is a candidate, and one is drawn at random, so consecutive episodes start partway down a route instead of always at its beginning. A route that neither doubles back nor has room for such a cut is driven whole: the spawn is not moved and no waypoints are assumed to be behind the car. The same stitch shows up in the attack angle the reversing reward measures: a polyline segment shorter than `ROUTE_STITCH_MAX` (2 m) is a join, not a stretch the route travels, so `Route.tangent` reads the direction off the arc ahead of the car there instead of off the stitch (otherwise a car facing along its own route measures as facing back along it).

Leaving the route also ends the episode: the drive and replay envs truncate as soon as a step has no perpendicular onto the route, and `regenerate.py` cuts a rebuilt episode at the same step. The route's first and last segments are treated as extended - backwards at the start, forwards at the finish - by `ROUTE_PROGRESS_END_MARGIN` (5 m), so a car idling a few metres behind the spawn point, or one that has just crossed the finish, is on the route rather than off it (its progress is clamped to the route's ends); the margin does not apply at the vertices in between, where the car is on the next segment, not past the end of the route. `python -m data.curate truncate-off-route --data data` applies the same cut to episodes already collected.

### Benchmark

Measures headline FPS, a phase breakdown of `step()`, physics
determinism, LiDAR point counts, and drift telemetry parity against the
game's Lua side. The benchmark scripts live in the env's test folder, next
to the pytest suite that asserts the same numbers (`test_benchmark.py`):

```bash
uv run src/env/gymnasium/tests/benchmark_single.py
```

`benchmark_remote.py` (same folder) measures the ZeroMQ hosting path
(`host_game.py`) against the direct env:

```bash
uv run src/env/gymnasium/tests/benchmark_remote.py
```

### TensorBoard

Training and eval metrics land in `logs/`, so to see them in the tensorboard web interface use:

```bash
uv run tensorboard --logdir logs
```

### Jupyter Notebooks

The `docs` are jupyter notebooks, which also can run python code, so host them locally with:

```bash
uv run jupyter notebook
```
