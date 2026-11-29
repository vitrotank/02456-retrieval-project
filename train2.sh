#!/bin/bash
#BSUB -q gpuv100
#BSUB -J train_main_10ep
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=5GB]"
#BSUB -o train_%J.out
#BSUB -e train_%J.err

REPO=${LS_SUBCWD:-$(pwd)}

module load python3/3.12.4
module load cuda/12.1
source "${REPO}/venv/bin/activate"

python3 "${REPO}/main.py" device=cuda