"""GPU smoke test for the grid's shapes: one real training step per (hidden, mlp) pair.

For each of the 16 (hidden_dim, mlp_dim) pairs, at the grid's deepest processor (12
blocks; depth repeats blocks and changes no tensor shape), builds the model on one GPU
and, for one real batch of each of the 9 PT9 datasets, runs forward, backward and an AdamW
step. Prints peak memory and step time per shape. One unsharded GPU holds more than a
4-GPU fsdp rank does, so a shape that fits here fits in training.

Inputs are not normalized (no RevIN), so the loss values mean nothing; this checks that
every shape runs, not what it learns.
"""

import itertools
import os
import sys
import time

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter

GRID_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GRID_DIR)
sys.path.insert(0, os.path.dirname(GRID_DIR))
from gen_pt9_grid_runs import GRID  # noqa: E402
from pt9_substrate import SUBSTRATE, WALRUS_DIR, shape_overrides  # noqa: E402

DEPTH = max(GRID["processor_blocks"])


def main():
    device = torch.device("cuda")
    fmt = ChannelsFirstWithTimeFormatter()
    with initialize_config_dir(config_dir=f"{WALRUS_DIR}/configs", version_base=None):
        base = compose(config_name="config", overrides=SUBSTRATE)
        cfgs = {
            (h, m): compose(config_name="config", overrides=SUBSTRATE + shape_overrides(h, DEPTH, m, 0))
            for h, m in itertools.product(GRID["hidden_dim"], GRID["mlp_dim"])
        }
    dm = instantiate(
        base.data.module_parameters, world_size=1, rank=0, data_workers=0,
        well_base_path=base.data.well_base_path,
        field_index_map_override=base.data.get("field_index_map_override", {}),
        transform=base.data.get("transform", None),
    )
    mixed = dm.train_dataset
    n_states = max(mixed.field_to_index_map.values()) + 1
    batch_size = base.data.module_parameters.batch_size
    batches = []
    for i, sub in enumerate(mixed.sub_dsets):
        start = max(mixed.offsets[i], 0)
        batches.append((sub.metadata.dataset_name, mixed[list(range(start, start + batch_size))]))
    print(f"{len(batches)} datasets: " + ", ".join(name for name, _ in batches))

    failed = []
    print(f"{'shape':>16} {'params':>9} {'peak GB':>8} {'step s':>7}  (step = mean over datasets, after one warm-up)")
    for (h, m), cfg in cfgs.items():
        shape = f"{h}/{DEPTH}/{m}"
        try:
            model = instantiate(cfg.model, n_states=n_states).to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
            torch.cuda.reset_peak_memory_stats()
            times = []
            for j, (name, batch) in enumerate([batches[0]] + batches):  # first: warm-up
                batch = {k: v if k in ("metadata", "boundary_conditions") else v.to(device) for k, v in batch.items()}
                inputs, y_ref = fmt.process_input(batch, causal_in_time=True, predict_delta=True, train=True)
                x, labels, bcs = inputs[:3]
                torch.cuda.synchronize()
                t = time.time()
                y = model(x, labels, bcs.tolist(), metadata=batch["metadata"])
                loss = (y - y_ref).abs().mean() if y.shape == y_ref.shape else y.abs().mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if j > 0:
                    times.append(time.time() - t)
            params = sum(p.numel() for p in model.parameters())
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"{shape:>16} {params / 1e6:8.1f}M {peak:8.2f} {sum(times) / len(times):7.3f}")
        except Exception as e:  # keep going: report every broken shape, not just the first
            print(f"{shape:>16}  FAIL {type(e).__name__}: {str(e).splitlines()[0][:150]}")
            failed.append(shape)
        finally:
            model = opt = None
            torch.cuda.empty_cache()
    print("ALL SHAPES OK" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
