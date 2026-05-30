#!/bin/bash

LOGFILE="cora_experiment.log"

echo "===== Experiment start at $(date) =====" >> $LOGFILE

timeout 8h bash -c '

seed=1

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="Cora" \
        --gpu=6 \
        --we=0 \
        --seed=$seed \
        --main_epochs=3000

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Experiment finished at $(date) =====" >> $LOGFILE
