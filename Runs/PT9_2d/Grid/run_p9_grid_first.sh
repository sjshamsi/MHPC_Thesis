#!/bin/bash -l
set -euo pipefail
cd "$(dirname "$0")"
sbatch --dependency=singleton p9_grid_H416_L6_M768_E100.sh
sbatch --dependency=singleton p9_grid_H416_L6_M768_E100.sh
sbatch --dependency=singleton p9_grid_H416_L6_M768_E100.sh
sbatch --dependency=singleton p9_grid_H768_L12_M1360_E100.sh
sbatch --dependency=singleton p9_grid_H768_L12_M1360_E100.sh
sbatch --dependency=singleton p9_grid_H768_L12_M1360_E100.sh
