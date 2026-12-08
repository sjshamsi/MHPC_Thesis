# Pricing a WALRUS job in FLOPs: `count_WALRUS_flops.py` + the dataset registry

Give it a run script, get the job's training FLOPs, broken down by dataset and by model part,
without running anything.

Related: `walrus/utils/flops.py` (the per-micro-batch formulas, the same ones `FlopAccountant`
logs to W&B during training).

---

## 1. The files

| file | role |
|---|---|
| `well_registry.py` | Shared library: load the registry, window counts, `encoder_shapes_from_tokens`, and `dataset_geometry()` (registry entry → the `BatchGeometry` that `flops.forward_flops` prices). |
| `build_well_registry.py` | Scans HDF5 metadata and writes `well_dataset_registry.json`. `--verify` checks the registry against real batches. |
| `count_WALRUS_flops.py` | Reads a run script, composes the Hydra config, prices the job. |
| `well_dataset_registry.json` | The registry for the 18 Well datasets used here (built 2026-10-09; paths replaced by `/path/to/well/datasets`). |

Run from the repo root, in an environment with `walrus` installed.

---

## 2. The dataset registry

One JSON entry per dataset under `well_base_path` (18 datasets, 2D and 3D). Per dataset it stores:

- resolution, `n_spatial_dims`, `grid_type`, per-axis BCs (from the_well's own reader);
- native field names, and the model-format field list after 2D→3D padding (fields, then
  constants), whose length is `n_channels_in`, the channel count the encoder actually sees
  (the 3 BC flags come on top);
- token grid (32 per axis in 2D, 16 in 3D, +1 on each non-periodic axis);
- per split: files, bytes on disk, and `(n_steps, n_traj)` groups.

Window counts are **not** stored; they depend on `n_steps_input` / `n_steps_output` /
`min_dt_stride` and are derived when pricing.

```bash
python Tools/flop_planner/build_well_registry.py                    # full rescan, ~3 min
python Tools/flop_planner/build_well_registry.py --datasets MHD_64  # rescan one, keep the others
python Tools/flop_planner/build_well_registry.py --path /some/dir   # an external Well-format dataset
python Tools/flop_planner/build_well_registry.py --verify-only      # check, ~2 min for all 18
python Tools/flop_planner/build_well_registry.py --csv out.csv      # also a flat summary table
```

**`--verify`** loads one real window per dataset through the training pipeline (datamodule →
formatter → a tiny `IsotropicModel`), lets `FlopAccountant` observe the geometry, and checks it
equals what the registry implies (channels, padded encoder input, strides, periodic axes, token
grid), and that both give identical `forward_flops` dicts (every granular term, not just the
total). Axis order is ignored (`RandomRotation90` permutes axes), and so is the BC flag of a
size-1 axis (it never affects cost). All 18 datasets pass. Rerun it after every rebuild.

Rebuild when datasets are downloaded or deleted. The registry header records `built_at`, `root`
and the git SHA.

---

## 3. Pricing a job

```bash
python Tools/flop_planner/count_WALRUS_flops.py <script>
python Tools/flop_planner/count_WALRUS_flops.py <script> --exact           # replay the sampler's dataset draws
python Tools/flop_planner/count_WALRUS_flops.py <script> -H 1408 -L 40 -M 5632 --nodes 4   # what-if
python Tools/flop_planner/count_WALRUS_flops.py <script> --start-epoch 1 --end-epoch 30    # a slice
python Tools/flop_planner/count_WALRUS_flops.py <script> --json
python Tools/flop_planner/count_WALRUS_flops.py --data Leonardo_pretrain9_2d --override trainer.max_epoch=10
```

What it does:

1. Takes the Hydra overrides after `train.py` in the script (shell placeholders `$AUTO_RESUME`,
   `$STAGE_DIR` substituted, `hydra.*` dropped, `server` pinned to `leonardo`) and the
   `#SBATCH --nodes` / `--gpus-per-node`. CLI flags are applied on top; for any key the last
   value wins.
2. Builds the model on the meta device to read its shape (`flops.ModelShape.from_model`) and
   parameter count.
3. For each dataset in the data config: effective batch and `n_steps_input` after the
   per-dataset downsample factors (same flooring as the code), geometry from the registry, then
   `forward_flops` and `training_step_flops`.
4. Counts micro-batches per dataset over epochs 1..`max_epoch` (all ranks):
   - **default**: `max_samples × world_size × epochs / K` each (the sampler is uniform over
     datasets);
   - **`--exact`**: replays `BatchedMultisetSampler`'s dataset-choice generator
     (seed `seed_from(SEED_DATASET_CHOICE, cfg.seed, epoch, sampling_rank)`), one stream per
     distinct sampling rank: 1 under `fsdp`, one per node under `hsdp`, one per GPU under `ddp`.
     It models sub-sampler exhaustion and recycling from the registry's window counts.

FLOP basis: forward + backward (backward = 2 × forward), exactly as `FlopAccountant` logs, with
gradient-checkpointing recompute shown separately. The planner's "total" is measured
(useful + recompute); W&B's `cumulative_flops` is the useful part only. Encoder / processor /
decoder splits are sums of the granular terms (`flops.stage_totals`). **Validation is not
included.**

If the data config names a dataset that isn't in the registry, it stops and prints the builder
command.

---

## 4. Worked example

### Upstream WALRUS pretraining (`1408/40/5632`, `hsdp`, 24 nodes, 201 epochs)

Run with `--override '~data.module_parameters.well_dataset_info.flowbench_FPO_NS_2D_512x128_harmonics'`,
since that external dataset isn't on disk here.

```
total training FLOPs   4873 EF  = 4159 EF useful + 714 EF recompute (gradient_checkpointing_freq=2)
micro-batches          38.6 M   (the paper reports "38M micro-batches")
tokens seen            500 G    repetition 125x (27x gray_scott ... 3840x viscoelastic)
```

3D micro-batches cost 146–182 TF vs ~107–115 TF for 2D, at a similar token count; that is the
attention cost of 4096-token frames. `--exact` (24 streams × 201 epochs, ~1 min) agrees to
0.004 %.

---

## 5. Caveats

- `walrus/utils/flops.py::unique_model_tokens` reads per-axis BCs from each dataset's first file
  (`_dataset_periodic_axes`) and matches the registry on all 18 datasets. If a file can't be
  read, training logs a warning and omits `repetition_factor` (no guess from the set of BC
  types, which can't say which axis is which). FLOPs and `tokens_seen` don't depend on this.
- `n_states` only sizes the stem's weights, never its FLOPs. With the 3-entry `bc_only_override`
  the script assumes 67 for the parameter count.
- `restrict_train_num_*` is ignored (warning printed): windows and unique tokens use the full
  train split.
- `--exact` mirrors `BatchedMultisetSampler.__iter__` and the sampling-rank logic in
  `training.py` at the time of writing, including the hashed dataset-choice seed (keyed on
  `cfg.seed`, epoch and sampling rank); if those change, the default (expected) mode is
  unaffected.
- What-if shapes must still build: the planner instantiates the model on the meta device, so
  e.g. `-H 512` with the default `model.groups` fails with `num_channels must be divisible by
  num_groups`. Pass the run's `model.groups` / `num_heads` too.

---

## 6. Checks

- `--exact` against real training (`fsdp`, 1 node x 4 GPUs, including a resume): the logged
  useful FLOPs, recompute, tokens, encoder/processor/decoder split, `flops_per_microbatch` and
  `repetition_factor` equal the planner's to $10^{-9}$ in every epoch.
- Upstream WALRUS pretraining (`hsdp`, 24 nodes, 201 epochs): 38,592,000 micro-batches, against
  the paper's ~38 M; expected and `--exact` totals agree to $4 \times 10^{-5}$.
- The registry against the real model: all 18 datasets give the same geometry and every
  granular `forward_flops` term.
- Unit tests: `tests/test_flops.py`.

Not yet checked: `--start-epoch` slices other than one epoch at a time; the
`restrict_train_num_*` warning; `hsdp` against real training (only the replay).
