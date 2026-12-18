#!/usr/bin/env bash
# SO-101 project launcher: activates the conda env `lerobot` and opens the menu of run.py
#   Phase 1  forward kinematics          (tests, MuJoCo validation, real arm)
#   Phase 2  Jacobian + inverse kinematics (tests, targets, validation, real arm)
#   Phase 3  trajectories + robot control (tests, simulation, final demo, GUI)
#   tests and robot tools                (all tests, port, robot, PoE, DH figure)
# Run from anywhere:  ./run.sh
set -e
cd "$(dirname "$0")"

CONDA_EXEC=$(command -v conda || true)
if [ -z "$CONDA_EXEC" ]; then
    for path in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "/opt/conda/bin/conda"; do
        if [ -x "$path" ]; then
            CONDA_EXEC="$path"
            break
        fi
    done
fi

if [ "$CONDA_DEFAULT_ENV" != "lerobot" ]; then
    if [ -z "$CONDA_EXEC" ]; then
        echo -e "\033[0;31m[ERROR]\033[0m conda not found: install conda, then run ./setup.sh"
        exit 1
    fi
    source "$("$CONDA_EXEC" info --base)/etc/profile.d/conda.sh"
    if ! conda activate lerobot 2>/dev/null; then
        echo -e "\033[0;31m[ERROR]\033[0m conda environment 'lerobot' not found:"
        echo "        conda create -n lerobot python=3.12 -y && ./setup.sh"
        exit 1
    fi
fi

python run.py "$@"