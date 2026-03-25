#!/bin/bash
echo "Esecuzione task 4/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.0
echo "Esecuzione task 8/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.8
echo "Esecuzione task 12/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.15
echo "Esecuzione task 16/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.22
echo "Esecuzione task 20/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name classifier.0
echo "Esecuzione task 24/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name classifier.6
echo "Esecuzione task 28/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.0
echo "Esecuzione task 32/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.8
echo "Esecuzione task 36/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.15
echo "Esecuzione task 40/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.22
echo "Esecuzione task 44/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name classifier.0
echo "Esecuzione task 48/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name classifier.6
echo "Esecuzione task 52/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.0
echo "Esecuzione task 56/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.8
echo "Esecuzione task 60/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.15
echo "Esecuzione task 64/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.22
echo "Esecuzione task 68/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name classifier.0
echo "Esecuzione task 72/72 (Worker 3)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name classifier.6
