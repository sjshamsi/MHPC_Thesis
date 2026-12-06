#!/bin/bash
#SBATCH --job-name=u1_gpucheck
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=u1_experiment/logs/gpucheck_%j.out

# Report the GPU and driver, then check that the venv's torch can use them.
# Submit from the repository root: sbatch -p gpu2 u1_experiment/check_gpu.sh

hostname
nvidia-smi

PYTHON=$HOME/sw/envs/walrus_u1/bin/python
export PYTHONNOUSERSITE=1
unset PYTHONPATH

$PYTHON - <<'EOF'
import torch
import torch.nn.functional as functional

print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
properties = torch.cuda.get_device_properties(0)
print(properties.name, properties.total_memory / 1e9, "GB")
print("compute capability", properties.major, properties.minor)

# One matrix product, one 3D convolution and one attention call, all in fp32.
matrix = torch.randn(2048, 2048, device="cuda")
print("matmul ok", (matrix @ matrix).isfinite().all().item())

convolution = torch.nn.Conv3d(8, 8, 3, padding=1).cuda()
volume = torch.randn(2, 8, 16, 32, 32, device="cuda")
convolution(volume).sum().backward()
print("conv3d forward and backward ok")

tokens = torch.randn(2, 4, 3072, 32, device="cuda")
attended = functional.scaled_dot_product_attention(tokens, tokens, tokens)
print("attention ok", attended.isfinite().all().item())
EOF

echo "--- internet from the compute node"
curl -sS -m 10 -o /dev/null -w "%{http_code}\n" https://api.wandb.ai || echo "no connection"
