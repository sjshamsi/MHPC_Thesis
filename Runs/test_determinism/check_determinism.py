"""Judge test_determinism.sh's launches. Runs at the end of the job; also on the login node.

    python Runs/test_determinism/check_determinism.py <ROOT> [train|eval]   # ROOT = logs/test_determinism/<RUN>

`train` judges the resume only (the validation_mode launches haven't run yet); `eval` judges both.
"""

import re
import sys
import tempfile
from pathlib import Path

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

LOSS_LINE = re.compile(r"Epoch \d+/\d+: ((?:rollout )?(?:valid|test)) loss (\S+)")


def weights(step_dir: Path) -> torch.Tensor:
    with tempfile.TemporaryDirectory() as tmp:
        dcp_to_torch_save(step_dir, f"{tmp}/w.pt")
        model = torch.load(f"{tmp}/w.pt", weights_only=False)["app"]["model"]
    return torch.cat([v.flatten().double() for _, v in sorted(model.items())])


def dist(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x - y).norm() / y.norm())


def losses(log: Path) -> dict[str, float]:
    """{'valid': .., 'rollout valid': .., 'test': .., 'rollout test': ..} from a validation_mode log."""
    found = {m[1]: float(m[2]) for m in LOSS_LINE.finditer(log.read_text())}
    assert len(found) == 4, f"{log}: expected 4 loss lines, found {found}"
    return found


def main(root: Path, phase: str = "eval") -> bool:
    ck = root / "B" / "checkpoints"
    a = weights(root / "A" / "checkpoints" / "step_2")
    first, resumed = weights(ck / "step_2_first"), weights(ck / "step_2")
    floor, d_res = dist(a, first), dist(resumed, first)
    print(f"float-noise floor  |A - B_first|         = {floor:.3e}")
    print(f"resume             |B_resumed - B_first| = {d_res:.3e}")
    print(f"resume vs A        |B_resumed - A|       = {dist(resumed, a):.3e}")
    resume_ok = d_res <= 2 * floor + 1e-7
    print("PASS resume: within float noise of the uninterrupted run" if resume_ok else
          "FAIL resume: the resumed epoch differs by more than float noise (different draws?)")
    if phase == "train":
        return resume_ok

    v0a, v0b, v1 = (losses(root / f"{tag}.log") for tag in ("V0a", "V0b", "V1"))
    print(f"{'metric':<14} {'seed 0':>12} {'seed 0 again':>12} {'seed 1':>12}")
    for key in v0a:
        print(f"{key:<14} {v0a[key]:>12.6g} {v0b[key]:>12.6g} {v1[key]:>12.6g}")
    same = max(abs(v0a[k] - v0b[k]) for k in v0a)
    other = max(abs(v0a[k] - v1[k]) for k in v0a)
    print(f"max |seed 0 - seed 0| = {same:.3e}, max |seed 0 - seed 1| = {other:.3e}")
    eval_ok = same < other
    print("PASS eval: repeating a seed reproduces it more closely than changing it" if eval_ok else
          "FAIL eval: `seed` does not control validation_mode's random draws")

    ok = resume_ok and eval_ok
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(Path(sys.argv[1]), *sys.argv[2:3]) else 1)
