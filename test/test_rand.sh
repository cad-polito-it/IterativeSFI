#!/usr/bin/env bash

DATASET_PATH="/home/l.fezza/data"
WEIGHTS_PATH="./networks/weights/Vgg11_bn_GTSRB.pt"
RESULTS_DIR="./results"
COMMON_ARGS="-dataset gtsrb -dataset_path $DATASET_PATH -net vgg11_gtsrb -weights_path $WEIGHTS_PATH -results_path $RESULTS_DIR -seed 0"

for i in {1..10} 50 100 150
do
    for j in 1 100
    do
        echo "[RAND N_SIM] k=$i n_sim=$j"
        python3 rand_fi.py $COMMON_ARGS -k $i -n_sim $j
    done
done


WEIGHTS_PATH="./networks/weights/Vgg11_bn.pt"
COMMON_ARGS="-dataset cifar10 -dataset_path $DATASET_PATH -net vgg11 -weights_path $WEIGHTS_PATH -results_path $RESULTS_DIR -seed 0"

for i in {1..10} 50 100 150
do
    for j in 1 100
    do
        echo "[RAND N_SIM] k=$i n_sim=$j"
        python3 rand_fi.py $COMMON_ARGS -k $i -n_sim $j
    done
done

WEIGHTS_PATH="./networks/weights/ResNet20_GTSRB.pt"
COMMON_ARGS="-dataset gtsrb -dataset_path $DATASET_PATH -net resnet20_gtsrb -weights_path $WEIGHTS_PATH -results_path $RESULTS_DIR -seed 0"

for i in {1..10} 50 100 150
do
    for j in 1 100
    do
        echo "[RAND N_SIM] k=$i n_sim=$j"
        python3 rand_fi.py $COMMON_ARGS -k $i -n_sim $j
    done
done

WEIGHTS_PATH="./networks/weights/GoogLeNet.pt"
COMMON_ARGS="-dataset cifar10 -dataset_path $DATASET_PATH -net googlenet -weights_path $WEIGHTS_PATH -results_path $RESULTS_DIR -seed 0"

for i in {1..10} 50 100 150
do
    for j in 1 100
    do
        echo "[RAND N_SIM] k=$i n_sim=$j"
        python3 rand_fi.py $COMMON_ARGS -k $i -n_sim $j
    done
done

WEIGHTS_PATH="./networks/weights/DenseNet121.pt"
COMMON_ARGS="-dataset cifar10 -dataset_path $DATASET_PATH -net densenet -weights_path $WEIGHTS_PATH -results_path $RESULTS_DIR -seed 0"

for i in {1..10} 50 100 150
do
    for j in 1 100
    do
        echo "[RAND N_SIM] k=$i n_sim=$j"
        python3 rand_fi.py $COMMON_ARGS -k $i -n_sim $j
    done
done