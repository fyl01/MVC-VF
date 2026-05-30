#!/bin/bash

LOGFILE="cifar10_interval200_bs3000.log"

echo "===== Experiment start at $(date) =====" >> $LOGFILE

timeout 10h bash -c '

seed=1

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="Cifar10" \
        --gpu=7 \
        --we=0 \
        --seed=$seed \
        --main_epochs=2000 \
        --interval_epoch=200 \
        --batch_size=3000

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Experiment finished at $(date) =====" >> $LOGFILE
