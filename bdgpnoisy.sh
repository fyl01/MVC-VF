#!/bin/bash

LOGFILE="bdgpnoisy_experiment.log"

echo "===== Experiment start at $(date) =====" >> $LOGFILE

timeout 3h bash -c '

seed=10

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="BDGP2V_N" \
        --gpu=6 \
        --we=1 \
        --seed=$seed

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Experiment finished at $(date) =====" >> $LOGFILE
