#!/bin/bash
echo "Esecuzione task 2/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99
echo "Esecuzione task 6/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.4
echo "Esecuzione task 10/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.11
echo "Esecuzione task 14/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.18
echo "Esecuzione task 18/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name features.25
echo "Esecuzione task 22/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -layer_name classifier.3
echo "Esecuzione task 26/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99
echo "Esecuzione task 30/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.4
echo "Esecuzione task 34/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.11
echo "Esecuzione task 38/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.18
echo "Esecuzione task 42/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name features.25
echo "Esecuzione task 46/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.001 -conf 0.99 -layer_name classifier.3
echo "Esecuzione task 50/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99
echo "Esecuzione task 54/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.4
echo "Esecuzione task 58/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.11
echo "Esecuzione task 62/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.18
echo "Esecuzione task 66/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name features.25
echo "Esecuzione task 70/72 (Worker 1)"
python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal 0.0001 -conf 0.99 -layer_name classifier.3
