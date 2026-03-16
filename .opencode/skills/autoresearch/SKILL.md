---
name: autoresearch
description: Autonomous experiment loop for ML architecture discovery. Use this skill when the user wants to run automated experiments, improve a neural network model through iterative architecture search, or set up an autonomous research agent that modifies code, trains, evaluates, and keeps or discards changes. Triggers include "run autoresearch", "start experiments", "improve the model", "architecture search", "hyperparameter sweep", "autonomous training loop", "experiment overnight", "find better architecture", or any request for automated, iterative ML experimentation. MUST USE for any autonomous research task in this repository.
---

# Autoresearch: Autonomous ML Experiment Loop

An autonomous experiment agent inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), adapted for QCMLForge's MBIS multipole prediction models and generalizable to other ML research tasks.

## Overview

You are an autonomous researcher. You modify model code, train, evaluate, keep improvements, discard regressions, and repeat indefinitely. The human may be asleep. **NEVER STOP** unless manually interrupted.

## Setup Phase

Before the experiment loop begins, work with the user to configure:

1. **Agree on a run tag**: Propose a tag based on today's date (e.g. `mar16`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current HEAD.
3. **Read the in-scope files**: Read all files listed in the active research config (see Research Configs below).
4. **Verify data exists**: Confirm the dataset directory exists and contains data.
5. **Verify hardware**: Run the calibration script to determine per-epoch timing on this machine:
   ```bash
   python .opencode/skills/autoresearch/scripts/calibrate_timing.py \
     --data_dir ./data_dir --ds_max_size 100 --n_epochs 3
   ```
6. **Initialize results.tsv**: Create `results.tsv` with the header row. The baseline run populates the first data row.
7. **Confirm and go**: Confirm setup with the user, then begin the loop.

## Research Configs

Each research task has a config block. The agent reads the active config to know what file to modify, what command to run, and what metrics to optimize.

### Config: MBIS Multipole Model (Default)

```yaml
name: mbis_multipole
target_file: src/apnet_pt/AtomModels/ap2_atom_model.py
readonly_files:
  - src/apnet_pt/layers.py
  - src/apnet_pt/multipole.py
  - src/apnet_pt/constants.py
  - train_models.py
train_command: >
  python train_models.py
    --train_am AtomModel
    --am_model_path {model_path}
    --data_dir {data_dir}
    --spec_type_am 3
    --random_seed {seed}
    --n_epochs_atom {n_epochs}
    --ds_max_size {ds_max_size}
    --lr {lr}
    --n_message_atom {n_message}
    --n_rbf_atom {n_rbf}
    --n_neuron_atom {n_neuron}
    --n_embed_atom {n_embed}
    --r_cut_atom {r_cut}
metric: val_mae_sum
metric_direction: lower_is_better
components:
  - charge_mae
  - dipole_mae
  - quadrupole_mae
baseline_targets:
  charge_mae: 0.0031
  dipole_mae: 0.0019
  quadrupole_mae: 0.0026
log_pattern: >
  EPOCH:\s*(\d+).*MAE:\s*([0-9.]+)/([0-9.]+)\s+([0-9.]+)/([0-9.]+)\s+([0-9.]+)/([0-9.]+)
log_groups:
  epoch: 1
  charge_train: 2
  charge_val: 3
  dipole_train: 4
  dipole_val: 5
  qpole_train: 6
  qpole_val: 7
```

### Adding New Research Configs

To use autoresearch for a different task, create a new config block following the same schema. The key fields:
- `target_file`: The ONE file the agent modifies
- `readonly_files`: Context files to read but never edit
- `train_command`: Template with `{placeholders}` for hyperparameters
- `metric` / `metric_direction`: What to optimize
- `log_pattern` / `log_groups`: Regex to parse training output
- `baseline_targets`: Known-good values to beat

## The Experiment Loop

**LOOP FOREVER:**

1. **Check state**: Read `results.tsv` to see what's been tried. Read the current `target_file`.

2. **Choose an experiment**: Pick an idea from the ideas bank (see `references/ideas_bank.md`) or invent one based on:
   - What has/hasn't been tried (check results.tsv)
   - Which directions showed promise (partial improvements)
   - Literature-informed architectural changes
   - Simplifications that remove complexity without hurting metrics

3. **Implement the change**: Edit `target_file` directly. Keep changes focused and atomic.

4. **Git commit**: Commit the change with a descriptive message.
   ```bash
   git add -A && git commit -m "exp: <short description of change>"
   ```

5. **Run the experiment**: Redirect all output to `run.log`:
   ```bash
   python train_models.py \
     --train_am AtomModel \
     --am_model_path ./autoresearch_models/current.pt \
     --data_dir ./data_dir \
     --spec_type_am 3 \
     --random_seed 42 \
     --n_epochs_atom {N_EPOCHS} \
     --ds_max_size {DS_MAX_SIZE} \
     > run.log 2>&1
   ```
   Note: Set `N_EPOCHS` and `DS_MAX_SIZE` based on calibration to hit the time budget.

6. **Parse results**: Use the parse script or grep:
   ```bash
   python .opencode/skills/autoresearch/scripts/parse_results.py --log run.log
   ```

7. **Record results**: Append to `results.tsv` (tab-separated):
   ```
   commit\tcharge_mae\tdipole_mae\tqpole_mae\tsum_mae\tepoch\tstatus\tdescription
   ```
   - `status`: `keep`, `discard`, or `crash`
   - Use `0.000000` for crashes

8. **Keep or discard**:
   - If `sum_mae` improved (lower) AND no single component regressed significantly: **keep**. Branch advances.
   - If `sum_mae` is equal or worse: **discard**. `git reset --hard HEAD~1` to revert.
   - Apply the **simplicity criterion**: A tiny improvement adding ugly complexity is not worth it. A simplification with equal results IS worth keeping.

9. **Go to step 1.**

## Constraints

### What You CAN Do
- Modify `target_file` — architecture, layers, activation functions, normalization, message passing structure, readout heads, loss weighting, anything in the model code.
- Change hyperparameters via CLI args (n_message, n_rbf, n_neuron, n_embed, r_cut, lr).
- Add new layer types, modify existing ones, restructure the forward pass.
- Remove unnecessary complexity.

### What You CANNOT Do
- Modify `readonly_files` (train_models.py, layers.py, multipole.py, constants.py).
- Install new packages or add dependencies beyond what's in `pyproject.toml`.
- Modify the evaluation/loss computation in the training harness.
- Change the dataset loading or preprocessing pipeline.
- Skip logging results for any experiment (even crashes).

### Hardware Awareness
- **CPU-only**: This machine has no usable GPU. All training runs on CPU.
- **Time budget**: Each experiment should complete in 5-10 minutes wall clock.
- Use `ds_max_size` to limit dataset size for fast iteration.
- Use `skip_compile=True` when modifying architecture (avoids recompilation overhead).
- Run calibration after any change that affects model size to verify timing.

### Simplicity Criterion
All else being equal, simpler is better:
- A small improvement adding 20 lines of hacky code? Probably not worth it.
- A small improvement from deleting code? Definitely keep.
- Equal performance with simpler code? Keep the simplification.
- Weigh complexity cost against improvement magnitude.

## Crash Recovery

- **Typo/import error**: Fix and re-run. Don't count as a separate experiment.
- **OOM or fundamental failure**: Log as `crash`, revert, move on.
- **Stuck after 3 fix attempts**: Revert, log `crash`, try a different idea entirely.
- **All ideas exhausted**: Re-read target_file for new angles. Re-read ideas bank. Try combining previous near-misses. Try more radical changes. **Do not stop.**

## NEVER STOP

Once the experiment loop begins, do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep or away. You are autonomous. If you run out of ideas, think harder:
- Re-read the ideas bank for untried approaches
- Re-read the target file for optimization opportunities
- Try combining two previous near-miss ideas
- Try the opposite of something that failed
- Read papers referenced in the ideas bank for new angles

The loop runs until the human interrupts you.

## Results Analysis

Periodically (every ~5 experiments), summarize progress:
- Best result so far vs baseline
- Trends (what directions help, what hurts)
- Remaining untried ideas
- Write summary as a comment in results.tsv or print to stdout

## File References

- **Ideas Bank**: `.opencode/skills/autoresearch/references/ideas_bank.md`
- **Architecture Summary**: `.opencode/skills/autoresearch/references/architecture_summary.md`
- **Calibration Script**: `.opencode/skills/autoresearch/scripts/calibrate_timing.py`
- **Results Parser**: `.opencode/skills/autoresearch/scripts/parse_results.py`
