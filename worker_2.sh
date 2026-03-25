#!/bin/bash
echo "Esecuzione task 3/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.0
echo "Esecuzione task 7/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.8
echo "Esecuzione task 11/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.15
echo "Esecuzione task 15/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.22
echo "Esecuzione task 19/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name classifier.0
echo "Esecuzione task 23/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name classifier.6
echo "Esecuzione task 27/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.0
echo "Esecuzione task 31/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.8
echo "Esecuzione task 35/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.15
echo "Esecuzione task 39/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.22
echo "Esecuzione task 43/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name classifier.0
echo "Esecuzione task 47/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name classifier.6
echo "Esecuzione task 51/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.0
echo "Esecuzione task 55/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.8
echo "Esecuzione task 59/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.15
echo "Esecuzione task 63/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.22
echo "Esecuzione task 67/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name classifier.0
echo "Esecuzione task 71/72 (Worker 2)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name classifier.6
