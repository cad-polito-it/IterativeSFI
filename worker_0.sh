#!/bin/bash
echo "Esecuzione task 1/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99
echo "Esecuzione task 5/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.4
echo "Esecuzione task 9/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.11
echo "Esecuzione task 13/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.18
echo "Esecuzione task 17/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name features.25
echo "Esecuzione task 21/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -layer_name classifier.3
echo "Esecuzione task 25/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99
echo "Esecuzione task 29/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.4
echo "Esecuzione task 33/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.11
echo "Esecuzione task 37/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.18
echo "Esecuzione task 41/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name features.25
echo "Esecuzione task 45/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.001 -conf 0.99 -layer_name classifier.3
echo "Esecuzione task 49/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99
echo "Esecuzione task 53/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.4
echo "Esecuzione task 57/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.11
echo "Esecuzione task 61/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.18
echo "Esecuzione task 65/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name features.25
echo "Esecuzione task 69/72 (Worker 0)"
python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal 0.0001 -conf 0.99 -layer_name classifier.3
