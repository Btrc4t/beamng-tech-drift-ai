# BeamNG.tech Drift AI

BeamNG.tech machine learning project that focuses on teaching drifting.
The project provides a Gymnasium environment ([`beamng_tech_env/BeamNGTech-v0.39`](https://github.com/Btrc4t/beamng-tech-drift-env),
checked out as the `src/env/gymnasium` submodule), a recorded human
playthrough dataset ([`data/human`](https://huggingface.co/datasets/daringeyes/beamng-tech-drift), a git submodule), and supporting tools for training policies online (PPO, TD3) or offline (behavior cloning), recording driving data, curating recorded data and driving pre-trained models (letting them act in the game).

## Watch

[Spatial AI, driving a drift car in BeamNG.tech](https://www.youtube.com/watch?v=KfQ7qjVYyVY) - the agent following a planned route, with the debug overlay showing the beams, the ladder of route gates ahead of the car and the telemetry it is handed.

[![Spatial AI, driving a drift car in BeamNG.tech](https://img.youtube.com/vi/KfQ7qjVYyVY/maxresdefault.jpg)](https://www.youtube.com/watch?v=KfQ7qjVYyVY)

## Documentation

The notebooks in `docs/` are meant to be a beginner friendly introduction into machine learning.
They are structured to explain concepts simply, in relation to the environment built, as it evolved.

If you want an overview of the project as it stands, look at the last notebook (`06_conclusion.ipynb`).

The relevant code for each notebook represents the commit where it was introduced.

- `01_drift_setup.ipynb` - BeamNG drifting Deep RL setup
- `02_environment_setup.ipynb` - creating the training environment
- `03_vector_env.ipynb` - parallelizing the training environment
- `04_learning.ipynb` - the first PPO training iteration
- `05_realistic_env.ipynb` - summary of env improvements, behavior cloning and TD3 adoption
- `06_conclusion.ipynb` - summary of improvements and commentary on the importance of an efficient observation space

## Published models

Trained model weights are public under the `published/` directory 
(for example `published/models/TD3/2026.12.23-16.20/best_model.zip`), so a fresh git clone
can drive a trained policy without training one first. To see it in action, use the `drive` subcommand of the train module (with `env-drift-tools` sourced; first complete the [Setup](#setup)):

```bash
uv run src/train/train.py drive \
  --model published/models/TD3/2026.12.23-16.20/best_model.zip --seed 78 --episodes 10
```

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

# online TD3, with the debug window
uv run src/train/train.py online --algo td3 --debug-window

# evals run every 5 min of sim by default; each eval resets the shared game,
# so a smaller --eval-freq also caps training episode length
uv run src/train/train.py online --eval-freq 1000

# continue an offline trained model online by using --init 
uv run src/train/train.py online --algo td3 \
  --init models/bc/td3/human_steps100000.zip --steps 250000
```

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

`--teacher ai` needs no model file: the car is handed to BeamNG's own built-in driver and the pedal inputs that driver applies are read back off the electrics sensor every step, exactly as `data.collect --ai` records them. The labels are then the game's driving, which is a cheap way to get a first student without any human data. `--ai-mode route|random|span|traffic` chooses how the built-in AI drives (default: the route the env planned, the rest of the modes don't make sense with the current reward formula), `--ai-speed` and `--ai-aggression` tune it, and `--frames` sets the student's history depth, since an AI teacher has no saved observation space to read it from. The built-in AI stays at the wheel, so `--student-mix` does nothing with this teacher: every label comes from a state the AI chose.

```bash
uv run src/train/train.py distill \
  --teacher ai --algo ppo --arch 64 64 --steps 20000
```

Teacher and student do not have to observe the same way: `--dest-obs beams|bev|road3d` sets what the student is trained on (default: the teacher's own layout), and the teacher's channels are re-derived from the student's observation.

This is a powerful feature because you can train a CNN that's significantly harder to train with the behavior of a model that observes beams (distance rays), which are easy to train on.

To distil into a road-geometry student, use a teacher trained with `--road-3d`, one trained on `--beams` (its beams are then read off the road's footprint, so its labels describe the road rather than whatever stands beside it), or `--teacher ai`, whose labels come from the game's own driver and need no observation at all. `--road-3d` is the same as `--dest-obs road3d`. SB3 runs a CNN feature extractor over any image-shaped channel, so a beams-only policy can teach a convolutional student (the frame count comes from the teacher's saved space):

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
the driver (or policy) did without the game. Frames render in parallel.
The videos look like the debug window does when training online.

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

### Linting

`ruff` is the lint baseline and its configuration (target version, line length,
selected rules) lives in `pyproject.toml`, so it applies to the whole repo:
