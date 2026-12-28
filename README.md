# ankyra

**English** | [日本語](README.ja.md)

[![CI](https://github.com/ytworks/ankyra/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ytworks/ankyra/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![Container images](https://img.shields.io/badge/ghcr.io-ytworks%2Fankyra-blue?logo=docker)](https://github.com/ytworks/ankyra/pkgs/container/ankyra)

**ankyra is a molecular docking CLI built to be driven by AI agents and scripts.**
It does three things:

1. **Docking with AutoDock Vina** on CPUs, with one process per compound running in parallel and Vina's default settings
2. **Docking with Uni-Dock2** on GPUs, with automatic batch sizing, multi-GPU parallelism and template docking
3. **Active learning** that uses either engine to decide which compounds to dock next

Every command can print exactly one JSON object on stdout, uses fixed exit codes, and publishes
JSON Schemas for its arguments and results, so an agent can check its own calls before running them.

Binding free-energy methods (GBSA / FEP / MM-PBSA) are out of scope.
Other engines (`qvina`, `smina`, `gnina`) are rejected with exit code 2.

> **Language note:** CLI messages, log lines and the detailed documents under `docs/` are written in
> Japanese. This README, the JSON keys, the error `code` values and the exit codes are what an
> English-speaking user or agent needs to work with the tool.

## Features

- **Vina on CPU.** One Vina process per compound (`--cpu 1`), run in parallel. Measurements showed this is faster than Vina's own `--batch` mode ([docs/engines.md](docs/engines.md) §1.5). Exhaustiveness, number of poses and threads per process are separate options.
- **Uni-Dock2 on GPU.** Uni-Dock2 has no batch-size option, so ankyra controls how many compounds it passes per call. It starts small, grows the batch by 1.5× while runs succeed, halves it and splits the batch on out-of-memory errors, and records a compound that still fails alone as a failure with a reason instead of stopping the run. The learned batch size is cached for the next run. Multiple GPUs run one worker each, fed from a shared queue.
- **Template docking (Uni-Dock2).** The reference compound is checked before the engine starts: exactly one molecule, real 3D coordinates, inside the box. Compounds whose maximum common substructure with the reference is too small are not sent to the engine; they are reported as failures (`no_common_core`).
- **Active learning.** A LightGBM ensemble trained on Morgan fingerprints predicts docking scores and their uncertainty, and each cycle docks a mix of the best-predicted and the most uncertain compounds (see [How active learning works](#how-active-learning-works)). Runs can be resumed with `--resume`.
- **A stable contract for agents.** JSON on stdout, human-readable logs on stderr, fixed exit codes, one-line JSON errors with a hint, JSON Schemas, `--dry-run`, and a `run_manifest.json` in every output directory (see [Using ankyra from an AI agent](#using-ankyra-from-an-ai-agent)).
- **Pinned, verified images.** Base images are pinned by digest, the Vina binary and the Uni-Dock2 packages are checked against sha256 hashes, and Python dependencies come from `uv.lock`.

## Requirements

- **Linux on x86_64.** This is the only platform ankyra is built and tested on. The images are `linux/amd64` only.
- **Docker**, or **Python ≥ 3.10 with [uv](https://docs.astral.sh/uv/)** to run from source.
- **For Uni-Dock2:** an NVIDIA GPU, a driver that supports CUDA 13 (the images use Uni-Dock2's `cuda13` build), and the NVIDIA Container Toolkit when using Docker. It has been run on NVIDIA RTX PRO 6000 Blackwell (sm_120) with one and two GPUs.

## Quick start (Docker)

Prebuilt images are published to the GitHub Container Registry. The `cpu` image runs Vina and
active learning. The `gpu` image adds Uni-Dock2.

The commands below run the container as your own user, so the files it writes belong to you, and
keep ankyra's cache in the working directory. Without `--user`, the container runs as UID 1000
and cannot write to your directory unless your UID is also 1000.

### 1. Check what works on this machine

```bash
docker run --rm --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:cpu doctor --json
```

`capabilities` in the output tells you which engines can run, e.g. `{"unidock2": false, "vina": true}`.
The exit code is 0 when at least one engine is usable and 4 otherwise.

### 2. Dock the bundled test data with Vina

The repository contains a small test set: a streptavidin receptor (PDB 1STP, 901 atoms), five
compounds including its natural ligand biotin, and a box around the biotin binding site.

```bash
git clone https://github.com/ytworks/ankyra.git
cd ankyra
docker run --rm --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:cpu \
  dock --engine vina --pdb tests/fixtures/receptor.pdb \
       --libpath tests/fixtures/compounds.csv --boxfile tests/fixtures/box.csv \
       --resultpath out/ --seed 42 --json
```

This takes about 30 seconds. The JSON on stdout looks like this (shortened):

```json
{
  "engine": "vina",
  "engine_settings": {"cpu_per_worker": 1, "engine": "vina", "exhaustiveness": 8,
                      "num_modes": 9, "seed": 42, "seed_is_auto": false, "workers": 5},
  "failed": [],
  "failure_rate_exceeded": false,
  "n_unprocessed": 0,
  "n_docked": 5,
  "n_failed": 0,
  "output": {"progress": "out/progress.jsonl", "results_csv": "out/docking_results.csv"},
  "summary": {"best_score": -7.46, "mean_best_score": -5.4648, "n_failed": 0,
              "n_succeeded": 5, "n_total": 5, "worst_score": -2.555}
}
```

`out/docking_results.csv` has one row per compound. `Docking` is the best score in kcal/mol:

```csv
ID,SMILES,Docking,mean_score,min_score,max_score,intra,n_poses,pose_path,error
CMP-001,CCO,-2.555,-2.163777777777778,-2.555,-1.779,0.0,9,,
CMP-004,O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12,-7.46,-5.855888888888889,-7.46,-5.423,-0.304,9,,
```

### 3. Dock on GPUs with Uni-Dock2

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:gpu \
  dock --engine unidock2 --pdb receptor.pdb --libpath compounds.csv --boxfile box.csv \
       --resultpath out/ --gpus all --json
```

### 4. Run active learning

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e ANKYRA_CACHE_DIR=/work/.ankyra-cache \
  -v "$PWD:/work" ghcr.io/ytworks/ankyra:gpu \
  al --libpath library.csv --pdb receptor.pdb --boxfile box.csv \
     --sf-name unidock2 --gpus all --batch-size auto --sample-num 500 --max-iter 10 \
     --resultpath out/ --seed 42 --json
```

Use the `cpu` image and `--sf-name vina` to run the same loop on CPUs.

### Image tags

A push to `main` updates `cpu`, `gpu` and `latest`. Only a release tag matching the version
in `pyproject.toml` (for example `v0.1.0`) publishes the versioned images.
Both kinds of push publish the corresponding commit tags.

| Tag | Contents |
|---|---|
| `cpu`, `latest` | Vina 1.2.7 and active learning (about 2 GB) |
| `gpu` | Everything in `cpu` plus Uni-Dock2 0.6.3 (`cuda13` build), about [4 GB of files inside the container](docs/engines.md#54-gpu-イメージのベースは素の-ubuntu-にした実測で決定) |
| `cpu-0.1.0`, `gpu-0.1.0` | A specific ankyra version |
| `cpu-<sha>`, `gpu-<sha>` | A specific commit (short SHA) |

### Other ways to handle file ownership and the cache

Instead of `--user`, you can build the image with your own UID and GID. You can then keep the cache
in a named volume rather than in your working directory:

```bash
docker build -f docker/Dockerfile --target cpu \
  --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t ankyra:cpu .
docker run --rm -v ankyra-cache:/home/ankyra/.cache -v "$PWD:/work" ankyra:cpu doctor --json
```

The cache holds prepared receptors and the learned GPU batch sizes. Its default location is
`~/.cache/ankyra`, and `ANKYRA_CACHE_DIR` overrides it. [docker/compose.yaml](docker/compose.yaml)
contains the same setup for Docker Compose.

Building the `gpu` target requires access to Uni-Dock2's conda channel, which is served over
**plain HTTP only**. If your network blocks it, build on a machine that can reach it, or use the
published image.

## Installing from source

These are the same steps CI runs:

```bash
git clone https://github.com/ytworks/ankyra.git
cd ankyra
uv sync --frozen                                  # pinned dependencies from uv.lock
sudo apt-get install -y --no-install-recommends libgomp1   # OpenMP runtime needed by LightGBM

# AutoDock Vina 1.2.7, a static binary. The hash is recorded in docs/engines.md §1.2.
curl -fsSL -o vina https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64
echo "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644  vina" | sha256sum -c -
chmod 0755 vina && sudo mv vina /usr/local/bin/vina

uv run ankyra doctor --json
```

Meeko, which turns molecules into PDBQT files for Vina, is installed as a Python dependency.
For raw receptor PDBs, check for missing atoms and nonstandard residues. Meeko can add
some missing hydrogens. If conversion fails, clean the structure, add hydrogens as needed,
or supply a prepared PDBQT file. Ankyra does not run PDBFixer.

Uni-Dock2 runs as an external command in its own Python 3.10 environment. If you already have
a verified installation, append its `bin` directory to `PATH` and check `unidock2 --version`.
For a new installation, follow the GPU stage in [docker/Dockerfile](docker/Dockerfile).
It downloads three packages over plain HTTP, checks their pinned SHA256 hashes and installs
those same archives from a local channel. The other dependencies come from conda-forge
over HTTPS. See [docs/engines.md](docs/engines.md) §2.1.

## Commands

| Command | What it does |
|---|---|
| `ankyra doctor` | Checks the environment and reports which engines can run (`capabilities`), the GPUs, and the driver and CUDA versions |
| `ankyra schema [NAME]` | Prints JSON Schemas for every command's arguments and results |
| `ankyra prep receptor` | Converts a receptor PDB to PDBQT (for Vina) or DMS (for Uni-Dock2) and caches the result |
| `ankyra prep ligands` | Converts a compound CSV to PDBQT (one file per compound) or SDF, dropping compounds that cannot be prepared |
| `ankyra dock` | Docks a compound library with `vina` or `unidock2` |
| `ankyra al` | Runs active learning with either engine |

Options shared by most commands:

| Option | Meaning |
|---|---|
| `--json` | Print exactly one JSON object on stdout |
| `--config FILE` | Read options from a YAML or JSON file. Command-line options override the file. Unknown keys are an error |
| `--log-format {text,json}` | Format of the logs on stderr (`json` gives JSON Lines) |
| `--seed N` | Random seed (see [Reproducibility](#reproducibility)) |
| `--dry-run` | Show the resolved settings, the planned commands and an estimate without running anything |
| `--resume` | (`dock`, `al`) Skip work that is already finished in the output directory |

`dock`, `al` and `prep ligands` check `--max-failure-rate` (default 1.0) after
`--failure-rate-min-samples` newly completed compounds (default 20). A limit of 0 stops
on the first failure. When the rate exceeds the limit, Ankyra stops submitting work,
collects in-flight results and exits with code 3. The JSON fields `failure_rate_exceeded`
and `n_unprocessed` also cover runs shorter than the minimum sample count.

`al` counts new results across cycles, including failures after selection. It excludes
reused results and rows rejected before selection. If `stopped_cycle` is set,
`n_unprocessed` counts unfinished compounds in that cycle. Run with `--resume` to
reuse completed results and finish the cycle before training. You can change both limits.

If `dock` or `al` finds existing progress, it exits with code 2. Use `--resume` to continue,
choose a new output directory, or explicitly reset that command’s progress with `--force`.
Only one run can write to the same output directory at a time. If a fresh run exits
with code 4 before recording any results, fix the environment and retry the same command.
Use `dock --resume --dry-run` to check the remaining count without changing any files.
With a raw PDB, counts are provisional until the real run verifies the converted receptor.

### Important `dock` and `al` options

| Option | Engine | Meaning |
|---|---|---|
| `--sf-name` (also `--engine` for `dock`) | both | `vina` or `unidock2` (`unidock` is an alias) |
| `--exhaustiveness` (`--n-repeat` for `al`), `--num-modes` | both | Search effort and number of poses. Defaults are 8 and 9 for Vina, 512 and 10 for Uni-Dock2 |
| `--workers`, `--cpu-per-worker` | Vina | Number of parallel processes (default: number of physical cores) and threads per process (default 1) |
| `--gpus` | Uni-Dock2 | `all` (default), device numbers such as `0,1`, or a count such as `2`. `0` means device 0. Inside `CUDA_VISIBLE_DEVICES` the value refers to the visible devices only |
| `--batch-size`, `--max-batch-size`, `--vram-fraction` | Uni-Dock2 | `auto` (default) or a fixed upper limit for the batch size, the maximum batch size, and a target VRAM fraction for sizing batches on each GPU (default 0.9, no hard memory limit) |
| `--template-sdf`, `--core-atom-mapping`, `--min-core-atoms` | Uni-Dock2 | Template docking |
| `--is-dump` | both | Save pose files |
| `--cache-dir`, `--no-cache` | both | Choose or disable the receptor and GPU batch caches |

The full reference, including every `al` option, is in [docs/cli.md](docs/cli.md).

### Inputs

- **Compound list:** a CSV with a `SMILES` column and an ID column (`ID` by default, set with `--idcol`). All columns are read as strings, so IDs such as `007` or `1e5` stay unchanged. A missing column, an empty cell or a duplicate ID is an error. A SMILES string that RDKit cannot use is not an error at load time: the compound is dropped later and reported with a reason.
- **Box:** either a CSV with the header `X,Y,Z,DX,DY,DZ` (center and edge lengths) and exactly one data row, passed as `--boxfile`, or `--center X Y Z --size DX DY DZ`. Give exactly one of the two. The size has no default, because the box changes the result fundamentally.

### Outputs

`ankyra dock`:

| File | Contents |
|---|---|
| `docking_results.csv` | `ID,SMILES,Docking,mean_score,min_score,max_score,intra,n_poses,pose_path,error`. `Docking` is the best score and is empty for failed compounds |
| `progress.jsonl` | One line per finished compound, read by `--resume`. Append-only, so an interrupted run leaves it intact |
| `poses/` | Pose files, written only with `--is-dump` |
| `run_manifest.json` | Resolved settings, engine versions, SHA256 of the inputs, seed, host, GPUs, start and end time, exit code |

`ankyra al`:

| File | Contents |
|---|---|
| `docked_library_iter_{i}.csv` | Compounds docked so far |
| `predicted_list.csv` | Compounds not docked yet, with their predictions. Overwritten every cycle |
| `lgbm_model_{i}.pkl` | The three models for cycle *i*, only when training succeeds |
| `model_result_{i}.txt` | Correlation, R², error, score range and counts |
| `chart_{i}.csv` | Cumulative table with quartiles, correlation and counts per cycle |
| `activelearning.log` | Log |
| `al_state.json`, `docking_progress.jsonl` | State used by `--resume` |
| `run_manifest.json` | As above |

The `RMSE` line in `model_result_{i}.txt` holds the mean squared error. The root mean squared
error is in the `RMSE_corrected` line. The header of `chart_{i}.csv` spells the correlation
column `coeficient`.

## Using ankyra from an AI agent

ankyra makes these promises to the program that calls it.

**stdout is for machines, stderr is for people.** With `--json`, stdout holds exactly one JSON
object and nothing else. Progress, logs and warnings go to stderr. There are no progress bars,
colors or prompts, and nothing waits for input.

**Exit codes are fixed:**

| Code | Meaning |
|---|---|
| 0 | Every compound succeeded |
| 1 | Unexpected failure |
| 2 | Invalid arguments or configuration |
| 3 | One or more compounds failed. Results for completed work are available |
| 4 | The environment is missing something (no engine, no GPU, an unwritable cache, …) |

**Errors are one line of JSON on stderr.** `code` is a stable identifier you can branch on, and
`hint` always says what to do next. The `message` and `hint` texts are in Japanese.

```json
{"code": "retired_engine", "details": {"retired": ["qvina", "smina", "gnina"], "supported": ["vina", "unidock2"]}, "hint": "--sf-name には vina か unidock2 を指定すること", "message": "エンジン 'gnina' は廃止した"}
```

All codes are listed in `ErrorCode` in [src/ankyra/errors.py](src/ankyra/errors.py). A compound that
fails is listed under `failed` in the result, with its `id`, a `reason` such as `no_common_core`,
and a `detail`.

**Schemas.** `ankyra schema` prints every schema, and `ankyra schema NAME` prints one. The names are
`common`, `box`, `doctor`, `run_manifest`, `dock_result`, `al_result`, `prep_receptor_result`,
`prep_ligands_result`, `dry_run_result`, and `<command>_arguments` for each command. The argument
schemas are generated from the actual parser, and a test checks that they match. Result schemas allow
extra keys, so new output fields do not break callers. The `common` schema lists only
`json_output`, `log_format` and `seed`. Check each command's argument schema for other options.

After the output directory is resolved, an execution error such as a failed conversion is
recorded in `run_manifest.failed.json`. This preserves the previous `run_manifest.json`.
Input validation errors and dry runs leave both files untouched.

**What actually ran.** `engine_settings` in the result holds the resolved engine settings: the
number of Vina workers really started, the GPU numbers really used, the batch sizes, and whether
Vina chose its own seed (`seed_is_auto`). It is `null` when the engine was never called, for example
when `--resume` found everything already done.

**Arguments.** Both `--sample-num` and `--sample_num` work. Abbreviations do not: `--js` is rejected
rather than read as `--json`.

**Timeouts.** Docking and receptor preparation can take hours at production scale. ankyra's own
timeouts for external commands default to at least one hour. Do not wrap it in short timeouts.

A typical sequence for an agent:

1. `ankyra doctor --json`: find out which engines can run.
2. `ankyra schema dock_arguments`: check which options exist.
3. `ankyra dock ... --dry-run --json`: confirm the resolved settings and the planned commands.
4. `ankyra dock ... --json`: run it, then branch on the exit code and read `failed`.

Failed compounds are not retried automatically, and `--resume` treats them as done. To retry them,
build a new compound list from `failed` and run it into a different output directory. A script for
this is in [docs/cli.md](docs/cli.md) §4.4.

## How active learning works

Docking a whole library is expensive, so `ankyra al` docks a small part of it each cycle, trains a
model on the scores it has, and uses the model to choose what to dock next.

1. **Starting values.** One random number is drawn per compound, in the order of the rows, and
   used as its starting score, prediction and uncertainty. Compounds from `--initial-libpath` start at -3.0 and are always
   docked in the first cycle. Compounds from `--restart-path`, a CSV of earlier docking results,
   start from their docking score. A repeated ID with matching SMILES is used once.
   The restart list takes priority over the initial list, then the main list.
   Conflicting SMILES for one ID cause an error.
2. **Selection.** The undocked compounds are sorted by predicted score, lowest (best) first. The
   first `top_n = int((0.5 + 0.5 × r) × n)` of them are taken, where `r` is a fresh random number
   and `n` is `--sample-num`. The rest of the `n` places go to the compounds with the highest
   uncertainty. So every cycle mixes exploitation and exploration.
3. **Filtering.** Compounds that RDKit cannot read, embed in 3D or briefly optimise with MMFF,
   and compounds with elements other than C, H, O, N, F, P, S, Cl and Br, are dropped and counted.
4. **Docking** with Vina or Uni-Dock2. `--n-repeat` sets exhaustiveness (default 8 for Vina, 512 for Uni-Dock2).
5. **Training.** Scores outside the range given by `--min-score-cutoff` and `--max-score-cutoff`
   (-20 and 0 by default, ends excluded) are left out of training. 20% of the docked compounds are
   held out for evaluation, and the rest are split into three folds. Three LightGBM models are
   trained on Morgan fingerprints (`--degrees`, `--nbits`), each validated on a different fold
   and tuned with Optuna's LightGBM Tuner.
6. **Prediction.** The three models predict every compound. The mean becomes `Predict` and the
   standard deviation becomes `Confidence` (the uncertainty).
7. Repeat until `--max-iter` cycles are done.

A few behaviours worth knowing:

- If a cycle has too few docked compounds for LightGBM, the loop does not stop. That cycle is
  marked `"trained": false` in `cycles[]` and the previous predictions are kept.
  The cycle reports a reason in `training_failures`, omits `outputs.model` and leaves no model
  file for that cycle.
- `--resume` requires `al_state.json`, saved before the first selection and after each completed
  cycle. You can increase `--max-iter`. Missing state or incompatible settings cause exit code 2.
  To resume an older file format, use the previous version or start a fresh run in a new directory.
- Model training uses `OMP_NUM_THREADS=8` unless you set it yourself. Without a limit LightGBM uses
  every core and was measured to be about 750 times slower ([docs/model.md](docs/model.md) §3.6).

The selection rule, the order of the steps and the use of random numbers are fixed invariants.
Tests check them against a reference implementation, golden output files and a recorded sequence
of random-number calls. See [PLAN.md](PLAN.md) §4.

## Reproducibility

| What | Reproducible with the same `--seed`? |
|---|---|
| Docking scores (`Docking`) | **Yes**, if the seed is not 0 |
| Which compounds are dropped by the filter | **Yes** (the seed is passed to RDKit's 3D embedding) |
| Random numbers used for selection | **Yes** |
| Predictions (`Predict`, `Confidence`) | **No.** Optuna's LightGBM Tuner is not deterministic even with a fixed seed: in 20 repeated runs, 5 differed, by up to 0.073 kcal/mol |
| Compounds selected from those predictions | **Not always.** Compounds with close predictions can swap places |

- **`--seed 0` does not make Vina reproducible.** Vina 1.2.7 picks a random seed when it receives
  0, and the same happens when `--seed` is omitted. ankyra passes the value through unchanged,
  sets `engine_settings.seed_is_auto` to `true` and logs a warning. Use a positive seed. Negative values are rejected.
- Different versions of `optuna`, `lightgbm`, `scikit-learn`, `numpy` or `rdkit` change the
  numbers. Versions are pinned in `uv.lock`.
- The tuning method is part of the specification and is not changed to make predictions
  deterministic.

Details: [docs/cli.md](docs/cli.md) §3 and [docs/model.md](docs/model.md) §3.8.

## Limitations

- **Do not run under `python -O`.** The selection step contains an `assert` that checks that no
  compound is lost, and that check is part of the specification. `-O` removes it.
- CLI messages, logs and the documents in `docs/` are in Japanese only.
- Only Linux x86_64 is supported.
- GPU tests do not run in CI, because GitHub-hosted runners have no GPU. They were run by hand on
  one and two GPUs (see [Development](#development)).
- Building the `gpu` image needs plain-HTTP access to Uni-Dock2's conda channel.
- Failed compounds are not retried automatically (see the end of
  [Using ankyra from an AI agent](#using-ankyra-from-an-ai-agent)).

## Documentation

All documents are in Japanese.

| File | Contents |
|---|---|
| [docs/cli.md](docs/cli.md) | Command reference, configuration precedence, output formats, limits of reproducibility |
| [docs/engines.md](docs/engines.md) | Behaviour of Vina 1.2.7 and Uni-Dock2 0.6.3 as observed on real hardware, with dates, versions and actual output |
| [docs/model.md](docs/model.md) | Measurements behind the prediction model: thread count, `optuna_seed`, time budget |
| [PLAN.md](PLAN.md) | Implementation plan and design decisions. §4 lists the active-learning invariants and the tests that enforce them |

## Development

```bash
uv sync                    # install dependencies exactly as in uv.lock
uv run ankyra doctor       # check the environment
uv run pytest              # tests whose hardware or tools are missing are skipped
uv run ruff format --check .
uv run ruff check .
uv run mypy                # strict mode, settings in pyproject.toml
```

Test markers indicate hardware or runtime requirements.

| Marker | Needs |
|---|---|
| `gpu` | One GPU with Uni-Dock2 |
| `multigpu` | Two or more GPUs with Uni-Dock2 |
| `slow` | Real Vina and real model training (3 tests, about 23 seconds) |

CI runs `uv run pytest -m "not gpu and not multigpu"`.
The `slow` tests are **skipped silently** when `vina` or Meeko's `mk_prepare_receptor.py` and
`mk_prepare_ligand.py` are not on `PATH`, so check `PATH` if you want them to run.

To run the GPU tests on a machine with Uni-Dock2 installed:

```bash
CUDA_VISIBLE_DEVICES=0   uv run pytest -m gpu -v        # one GPU
CUDA_VISIBLE_DEVICES=0,1 uv run pytest -m multigpu -v   # two GPUs
nvidia-smi                 # check that no process is left holding a GPU
```

The golden files in `tests/golden/` pin the output of the active-learning loop. They can only be
updated through an environment variable, and an update always makes the test run fail. Do not
update them without explaining why the output changed ([tests/golden/README.md](tests/golden/README.md)).

## License

[Apache License 2.0](LICENSE)
