#!/bin/bash

LOGFILE="stl10_alpha0.1_interval100.log"

echo "===== Experiment start at $(date) =====" >> $LOGFILE

timeout 8h bash -c '

seed=1

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="STL10" \
        --gpu=6 \
        --we=0 \
        --seed=$seed \
        --main_epochs=1500 \
        --interval_epoch=100 \
        --alpha=0.1

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Experiment finished at $(date) =====" >> $LOGFILE
