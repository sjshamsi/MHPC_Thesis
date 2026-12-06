"""Diagnostics at initialisation (u1_experiment/PLAN.md, section 8.3).

For one variant and a list of sigma_w values, build the model exactly as train.py
does, take one training batch, and record per processor block:
- order parameter: mean length of the channel pairs (2i, 2i+1);
- token similarity: mean cosine similarity between different spatial tokens of
  the same sample and frame (1 means rank collapse);
- two-sample overlap C between different samples, |C| and arg C;
- rotated-input overlap: C between a sample's hidden states and those of the
  same sample with the processor input rotated by `angle` (equivariant blocks
  give |C| = 1 and arg C = angle at every depth);
- attention entropy per head, normalised by log(number of keys), space and time;
- alpha: fraction of value power that survives the attention average (risk 1);
- gradient norm of each block's parameters after one backward pass of the
  training loss.

Usage (a Hydra app on Walrus's configs; give the same overrides as train.py,
plus the variant's overrides from `python -m walrus.models.u1.variants D`):
    python u1_experiment/diagnostics/init_diagnostics.py <train.py overrides> \
        ++diag.variant=D ++diag.sigmas=[0.5,1,2] ++diag.output=/path/out.jsonl
See run_init_diagnostics.sh.
"""

import json
import math
import pathlib
import time

import hydra
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig, open_dict

import walrus
from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter
from walrus.models.u1.layers import rotate_pairs
from walrus.utils.experiment_utils import seed_all

CONFIG_DIR = str(pathlib.Path(walrus.__file__).parent / "configs")
ORIGINAL_SDPA = F.scaled_dot_product_attention
# Process the attention batch in chunks of this many rows to bound memory.
ATTENTION_CHUNK = 64


# --- Recording attention -----------------------------------------------------


class AttentionRecorder:
    """Wraps scaled_dot_product_attention and accumulates statistics per sub-block.

    `current` is set to e.g. "3/space" by a pre-hook on that sub-block, so each
    call is filed under the right block. Statistics are computed on detached
    copies and do not change the forward pass.
    """

    def __init__(self):
        self.current = None
        self.enabled = False
        self.sums = {}

    def wrapper(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
        if self.enabled and self.current is not None:
            with torch.no_grad():
                self.accumulate(query.detach(), key.detach(), value.detach(), attn_mask, is_causal, scale)
        return ORIGINAL_SDPA(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    def accumulate(self, query, key, value, attn_mask, is_causal, scale):
        # query, key, value: (..., heads, L, head_dim) -> (rows, heads, L, head_dim)
        heads = query.shape[-3]
        query = query.reshape(-1, heads, query.shape[-2], query.shape[-1]).float()
        key = key.reshape(-1, heads, key.shape[-2], key.shape[-1]).float()
        value = value.reshape(-1, heads, value.shape[-2], value.shape[-1]).float()
        if scale is None:
            scale = 1.0 / math.sqrt(query.shape[-1])
        mask = build_mask(attn_mask, is_causal, query.shape[-2], key.shape[-2], query.device)

        entry = self.sums.setdefault(self.current, new_attention_sums(heads, query.device))
        for start in range(0, query.shape[0], ATTENTION_CHUNK):
            stop = start + ATTENTION_CHUNK
            add_chunk_statistics(entry, query[start:stop], key[start:stop], value[start:stop], mask, scale)

    def results(self):
        output = {}
        for name, entry in self.sums.items():
            entropy = (entry["entropy"] / entry["queries"]).tolist()
            alpha = (entry["mixed_power"].sum() / entry["value_power"].sum()).item()
            output[name] = {"entropy_per_head": entropy, "alpha": alpha}
        return output


def build_mask(attn_mask, is_causal, query_length, key_length, device):
    """Additive mask (heads or 1, Lq, Lk) with -inf where attention is not allowed."""
    if attn_mask is not None:
        mask = attn_mask.float()
        return mask.reshape(-1, query_length, key_length)
    mask = torch.zeros(1, query_length, key_length, device=device)
    if is_causal:
        future = torch.ones(query_length, key_length, device=device, dtype=torch.bool).triu(1)
        mask[0][future] = float("-inf")
    return mask


def new_attention_sums(heads, device):
    return {
        "entropy": torch.zeros(heads, device=device),
        "queries": torch.zeros(heads, device=device),
        "mixed_power": torch.zeros(heads, device=device),
        "value_power": torch.zeros(heads, device=device),
    }


def add_chunk_statistics(entry, query, key, value, mask, scale):
    """Add one chunk's normalised entropy and value powers to `entry`.

    Normalised entropy of a query: H / log(n_allowed), skipping queries that see
    only one key. alpha = sum |sum_j p_j v_j|^2 / sum sum_j p_j |v_j|^2.
    """
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale + mask
    probabilities = torch.softmax(scores, dim=-1)
    log_probabilities = torch.log(probabilities.clamp(min=1e-30))
    entropy = -(probabilities * log_probabilities).sum(dim=-1)  # (rows, heads, Lq)
    allowed = torch.isfinite(mask).sum(dim=-1).float()  # (heads or 1, Lq)
    allowed = allowed.expand(entropy.shape[1], -1)  # (heads, Lq)
    usable = allowed > 1
    normalised = entropy / torch.log(allowed.clamp(min=2.0))
    normalised = normalised * usable
    entry["entropy"] += normalised.sum(dim=(0, 2))
    entry["queries"] += usable.sum(dim=-1).float() * entropy.shape[0]

    mixed = torch.matmul(probabilities, value)
    value_square = value.pow(2).sum(dim=-1, keepdim=True)
    weighted_value_power = torch.matmul(probabilities, value_square)
    entry["mixed_power"] += mixed.pow(2).sum(dim=(0, 2, 3))
    entry["value_power"] += weighted_value_power.sum(dim=(0, 2, 3))


# --- Hidden-state statistics -------------------------------------------------


def as_complex(x):
    """(T, B, C, H, W, D) real -> (B, T, C/2, H, W, D) complex, pairing (2i, 2i+1)."""
    T, B, C = x.shape[:3]
    pairs = x.float().reshape(T, B, C // 2, 2, *x.shape[3:])
    z = torch.complex(pairs[:, :, :, 0], pairs[:, :, :, 1])
    return z.transpose(0, 1)


def order_parameter(x):
    return as_complex(x).abs().mean().item()


def token_similarity(x):
    """Mean cosine similarity between different spatial tokens, per sample and frame."""
    T, B, C = x.shape[:3]
    tokens = x.float().reshape(T, B, C, -1)  # (T, B, C, n)
    count = tokens.shape[-1]
    unit = tokens / tokens.norm(dim=2, keepdim=True).clamp(min=1e-12)
    summed = unit.sum(dim=-1)  # (T, B, C)
    # sum over i != j of u_i . u_j = |sum_i u_i|^2 - n
    off_diagonal = summed.pow(2).sum(dim=-1) - count
    return (off_diagonal / (count * (count - 1))).mean().item()


def overlap(z_a, z_b):
    """C = sum conj(z_a) z_b / (|z_a| |z_b|) over everything in the two tensors."""
    inner = (z_a.conj() * z_b).sum()
    return inner / (z_a.abs().pow(2).sum().sqrt() * z_b.abs().pow(2).sum().sqrt())


def two_sample_overlaps(x):
    z = as_complex(x)
    magnitudes = []
    angles = []
    for a in range(z.shape[0]):
        for b in range(a + 1, z.shape[0]):
            c = overlap(z[a], z[b])
            magnitudes.append(c.abs().item())
            angles.append(torch.angle(c).item())
    return magnitudes, angles


def rotated_overlaps(x_plain, x_rotated):
    z_plain = as_complex(x_plain)
    z_rotated = as_complex(x_rotated)
    magnitudes = []
    angles = []
    for sample in range(z_plain.shape[0]):
        c = overlap(z_plain[sample], z_rotated[sample])
        magnitudes.append(c.abs().item())
        angles.append(torch.angle(c).item())
    return magnitudes, angles


# --- Hooks -------------------------------------------------------------------


class StateRecorder:
    """Keeps the processor input and every block's output from the last forward."""

    def __init__(self, rotate_angle=None):
        self.rotate_angle = rotate_angle
        self.states = {}

    def before_first_block(self, module, args):
        x = args[0]
        if self.rotate_angle is not None:
            x = rotate_pairs(x, self.rotate_angle, channel_dim=2)
        self.states[0] = x.detach()
        return (x,) + tuple(args[1:])


def make_block_hook(recorder, index):
    def hook(module, args, output):
        recorder.states[index] = output[0].detach()

    return hook


def make_label_hook(attention, label):
    def hook(module, args):
        attention.current = label

    return hook


def attach_hooks(model, recorder, attention):
    handles = [model.blocks[0].register_forward_pre_hook(recorder.before_first_block)]
    for index, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(make_block_hook(recorder, index + 1)))
        handles.append(block.space_mixing.register_forward_pre_hook(make_label_hook(attention, f"{index + 1}/space")))
        handles.append(block.time_mixing.register_forward_pre_hook(make_label_hook(attention, f"{index + 1}/time")))
    return handles


def remove_hooks(handles):
    for handle in handles:
        handle.remove()


# --- One model, one sigma ----------------------------------------------------


def build_trainer(cfg, model, datamodule, device):
    return instantiate(
        cfg.trainer,
        experiment_name="init_diagnostics",
        batch_aggregation_fns=[torch.mean],
        viz_folder="/dev/null",
        model=model,
        datamodule=datamodule,
        optimizer=None,
        lr_scheduler=None,
        checkpointer=None,
        device=device,
        device_mesh=None,
        distribution_type="local",
        rank=0,
        world_size=1,
        seed=cfg.seed,
        formatter=ChannelsFirstWithTimeFormatter,
        wandb_logging=False,
        start_epoch=1,
        start_val_loss=torch.tensor(float("inf")),
    )


def training_loss(trainer, model, batch):
    """The loss train_one_epoch computes, without the multiplier and accumulation."""
    metadata = batch["metadata"]
    y_pred, y_ref = trainer.rollout_model(model, batch, trainer.formatter_dict[metadata.dataset_name])
    if y_pred.shape[1] > trainer.minimum_context:
        y_ref = y_ref[:, trainer.minimum_context :]
        y_pred = y_pred[:, trainer.minimum_context :]
    return trainer.loss_fn(y_pred, y_ref, metadata, eps=trainer.model_epsilon).mean()


def block_gradient_norms(model):
    norms = []
    for block in model.blocks:
        total = 0.0
        for parameter in block.parameters():
            if parameter.grad is not None:
                total = total + parameter.grad.float().pow(2).sum().item()
        norms.append(math.sqrt(total))
    return norms


def set_sigma(cfg, sigma):
    """Set init_sigma_w on both mixing configs, if they take it (U(1) blocks do)."""
    processor = cfg.model.processor
    with open_dict(cfg):
        for name in ["space_mixing", "time_mixing"]:
            if "init_sigma_w" in processor[name]:
                processor[name].init_sigma_w = sigma


def diagnose_one_sigma(cfg, sigma, datamodule, batch, n_states, device):
    set_sigma(cfg, sigma)
    seed_all(cfg.seed)
    model = instantiate(cfg.model, n_states=n_states).to(device)
    model.train()
    trainer = build_trainer(cfg, model, datamodule, device)
    attention = AttentionRecorder()
    F.scaled_dot_product_attention = attention.wrapper
    try:
        # Pass 1: plain input, with attention statistics and a backward pass.
        plain = StateRecorder()
        handles = attach_hooks(model, plain, attention)
        attention.enabled = True
        seed_all(cfg.seed + 7)
        loss = training_loss(trainer, model, batch)
        attention.enabled = False
        loss.backward()
        remove_hooks(handles)
        gradient_norms = block_gradient_norms(model)

        # Pass 2: same randomness, processor input rotated by `angle`.
        rotated = StateRecorder(rotate_angle=cfg.diag.angle)
        handles = attach_hooks(model, rotated, attention)
        seed_all(cfg.seed + 7)
        with torch.no_grad():
            training_loss(trainer, model, batch)
        remove_hooks(handles)
    finally:
        F.scaled_dot_product_attention = ORIGINAL_SDPA

    blocks = []
    for index in sorted(plain.states):
        x = plain.states[index]
        sample_c, sample_angle = two_sample_overlaps(x)
        rotated_c, rotated_angle = rotated_overlaps(x, rotated.states[index])
        entry = {
            "block": index,
            "order_parameter": order_parameter(x),
            "rms": x.float().pow(2).mean().sqrt().item(),
            "token_similarity": token_similarity(x),
            "two_sample_abs_c": sample_c,
            "two_sample_arg_c": sample_angle,
            "rotated_abs_c": rotated_c,
            "rotated_arg_c": rotated_angle,
        }
        if index > 0:
            entry["grad_norm"] = gradient_norms[index - 1]
        blocks.append(entry)
    return {
        "variant": cfg.diag.variant,
        "sigma_w": sigma,
        "angle": cfg.diag.angle,
        "loss": loss.item(),
        "hidden_shape": list(plain.states[0].shape),
        "blocks": blocks,
        "attention": attention.results(),
    }


def print_summary(result):
    print(f"\nvariant {result['variant']}, sigma_w {result['sigma_w']}, loss {result['loss']:.4f}")
    print("block  order    rms   tok_sim  |C|_ab  |C|_rot  argC_rot  grad")
    for entry in result["blocks"]:
        mean_ab = sum(entry["two_sample_abs_c"]) / max(len(entry["two_sample_abs_c"]), 1)
        mean_rot = sum(entry["rotated_abs_c"]) / len(entry["rotated_abs_c"])
        mean_arg = sum(entry["rotated_arg_c"]) / len(entry["rotated_arg_c"])
        grad = entry.get("grad_norm", float("nan"))
        print(
            f"{entry['block']:>5} {entry['order_parameter']:6.3f} {entry['rms']:6.3f} "
            f"{entry['token_similarity']:8.3f} {mean_ab:7.3f} {mean_rot:8.3f} {mean_arg:9.3f} {grad:9.2e}"
        )
    for name in sorted(result["attention"]):
        stats = result["attention"][name]
        mean_entropy = sum(stats["entropy_per_head"]) / len(stats["entropy_per_head"])
        print(f"  {name:>8}: entropy/log n {mean_entropy:.3f}, alpha {stats['alpha']:.3f}")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    datamodule = instantiate(
        cfg.data.module_parameters,
        world_size=1,
        rank=0,
        seed=cfg.seed,
        data_workers=cfg.data_workers,
        well_base_path=cfg.data.well_base_path,
        field_index_map_override=cfg.data.get("field_index_map_override", {}),
        transform=cfg.data.get("transform", None),
    )
    n_states = max(datamodule.train_dataset.field_to_index_map.values()) + 1
    seed_all(cfg.seed)
    batch = next(iter(datamodule.train_dataloader()))

    output_path = pathlib.Path(cfg.diag.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for sigma in cfg.diag.sigmas:
        start = time.time()
        result = diagnose_one_sigma(cfg, float(sigma), datamodule, batch, n_states, device)
        result["seconds"] = time.time() - start
        print_summary(result)
        with open(output_path, "a") as handle:
            handle.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
