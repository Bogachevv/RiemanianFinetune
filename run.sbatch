#! /bin/bash
#SBATCH --job-name="Llama3-Mixed-ft-cfg0"
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --time=0-16:0
#SBATCH --constraint="type_e"
#SBATCH --mail-user=vabogachev@hse.ru
#SBATCH --mail-type=ALL


module load CUDA/12.2 Python/Anaconda_v02.2024 gnu10/10.1
module list

echo Activate

source deactivate
source activate nlp 

echo "Date = $(date)" 
echo "Hostname = $(hostname -s)" 
echo "Working Directory = $(pwd)" 
echo "" 
echo "Number of Nodes Allocated = $SLURM_JOB_NUM_NODES" 
echo "Number of Tasks Allocated = $SLURM_NTASKS" 
echo "Number of Cores/Task Allocated = $SLURM_CPUS_PER_TASK"
echo "Assigned GPUs: $CUDA_VISIBLE_DEVICES"

python3 --version

export WANDB_API_KEY=830f43e012220b186827bb89dbb3c1fd3080e52a
export HF_TOKEN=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
export HF_HUB_CACHE=/home/anaumov/FTTest/OrthogonalFineTune/hf_cache
export WANDB_MODE=offline
export CONFIG_PTH=/home/anaumov/FTTest/OrthogonalFineTune/runs/Llama-3-8b-Mixed-cfg0/config.yaml

echo "Run with config at $CONFIG_PTH"

python3 run.py $CONFIG_PTH

echo Finish
