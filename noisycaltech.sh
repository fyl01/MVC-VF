#!/bin/bash

LOGFILE="noisycaltech_lr0.0003.log"

echo "===== Experiment start at $(date) =====" >> $LOGFILE

timeout 10h bash -c '

seed=5

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="NoisyCaltech" \
        --gpu=6 \
        --we=0 \
        --seed=$seed \
        --main_epochs=8000 \
        --interval_epoch=800 \
        --lr=0.0003

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Experiment finished at $(date) =====" >> $LOGFILE
