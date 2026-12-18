#!/usr/bin/env bash

# --- CONFIGURAZIONE PERCORSI ---
DATASET_PATH="/home/l.fezza/data"
WEIGHTS_PATH="./networks/weights/GoogLeNet.pt"
RESULTS_DIR="./results"
COMMON_ARGS="-dataset cifar10 -dataset_path $DATASET_PATH -net googlenet -weights_path $WEIGHTS_PATH -results_path $RESULTS_DIR -e_goal 0.005 -conf 0.95 -seed 0"

echo "--- Inizio Iterative FI ---"

for i in {1..10} 50 100 150
do
    echo "[Iterative] k=$i"
    python3 iterative_fi.py $COMMON_ARGS -e_start 0.05 -p0 0.5 -k $i
done

echo "--- Inizio One Step FI ---"

for i in {1..10} 50 100 150
do
    echo "[One-Step] k=$i"
    python3 one_step_fi.py $COMMON_ARGS -p 0.5 -k $i
done

COMMON_ARGS="-dataset cifar10 -dataset_path $DATASET_PATH -net googlenet -weights_path $WEIGHTS_PATH -results_path $RESULTS_DIR"

python3 flip_all.py $COMMON_ARGS

echo "--- Tutti i test sono stati completati ---"