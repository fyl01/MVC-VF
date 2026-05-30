#!/bin/bash

LOGFILE="night_experiment.log"

echo "===== Night experiment start at $(date) =====" >> $LOGFILE

timeout 3h bash -c '

seed=1

while true
do
    echo "----------------------------------------"
    echo "Running with seed = $seed at $(date)"
    echo "----------------------------------------"

    python VFMVC.py \
        --dataset="BDGP" \
        --gpu=5 \
        --we=1 \
        --seed=$seed

    seed=$((seed+1))
done

' >> $LOGFILE 2>&1

echo "===== Night experiment finished at $(date) =====" >> $LOGFILE
