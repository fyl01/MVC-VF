#!/bin/bash

LOGFILE="noisywiki_lr0.0001_iep1500.log"

echo "===== Experiment start at $(date) =====" >> $LOGFILE

timeout 10h bash -c '

seed=43

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="NoisyWiki" \
        --gpu=5 \
        --we=1 \
        --seed=$seed \
        --lr=0.0001 \
        --interval_epoch=1500 \
        --main_epochs=9000

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Experiment finished at $(date) =====" >> $LOGFILE
