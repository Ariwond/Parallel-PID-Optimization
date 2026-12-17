#!/bin/bash
#SBATCH --job-name=pid_de
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=experiment.log
set -eo pipefail
cd "$HOME/_scratch/pid_project"
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
echo "order,np,generations,steps,seed,threads,time,kp,ki,kd,iae" > results.csv
for np in 256 1024 4096; do
    for p in 1 2 4 8; do
        for rep in 1 2 3; do
            echo "Population=$np Threads=$p Repeat=$rep"
            OMP_NUM_THREADS=$p ./pid_de plant.txt "$np" 100 10000 42 | tee -a results.csv
        done
    done
done
