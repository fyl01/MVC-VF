#!/bin/bash

LOGFILE="caltech5v_we0.log"

echo "===== Experiment start at $(date) =====" >> $LOGFILE

timeout 5h bash -c '

seed=1

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="Caltech-5V" \
        --gpu=1 \
        --we=0 \
        --seed=$seed \
        --main_epochs=3000 \
        --interval_epoch=300 \
        --lr=0.0003

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Experiment finished at $(date) =====" >> $LOGFILE
