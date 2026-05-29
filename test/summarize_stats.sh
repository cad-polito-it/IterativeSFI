#!/usr/bin/env bash

# PREFIX="one_step_net_vgg11_data_cifar10_egoal_0.001"
PREFIX="iterative_fi_net_vgg11_data_cifar10_estart_0.05_egoal_0.0001"
RESULTS_DIR="./results"
WEIGHTS_PATH="/home/l.fezza/IterativeSFI/networks/weights/Vgg11_bn.pt"

# Estrai i layer
mapfile -t LAYER_NAMES < <(
    python3 ./utils/extract_layers.py -weights_path "$WEIGHTS_PATH" | grep -v 'bn$'
)

printf "layer;N_pop;FRcrit_avg;steps;injections_used\n"

for layer in "${LAYER_NAMES[@]}"; do

    file="${RESULTS_DIR}/${PREFIX}_layer_${layer}.txt"

    if [[ ! -f "$file" ]]; then
        echo "$layer;;;;"
        continue
    fi

    N_pop=$(grep -m1 "N_pop=" "$file" | sed -E 's/.*N_pop=([0-9]+).*/\1/')
    FRcrit_avg=$(grep -m1 "FRcrit_avg=" "$file" | sed -E 's/.*FRcrit_avg=([0-9.]+).*/\1/')
    FRcrit_avg="${FRcrit_avg//./,}"
    steps=$(grep -m1 "steps=" "$file" | sed -E 's/.*steps=([0-9]+).*/\1/')
    injections=$(grep -m1 "injections_used=" "$file" | sed -E 's/.*injections_used=([0-9]+).*/\1/')

    echo "$layer;$N_pop;$FRcrit_avg;$steps;$injections"

done