#!/bin/bash

WEIGHTS_PATH="./networks/weights/Vgg11_bn.pt"

mapfile -t LAYER_NAMES < <(python3 ./utils/extract_layers.py -weights_path "$WEIGHTS_PATH")

COMMANDS=()

for i in 0.01 0.001 0.0001
do
    COMMANDS+=("python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal $i -conf 0.99")
    COMMANDS+=("python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal $i -conf 0.99")
    
    for layer in "${LAYER_NAMES[@]}"; do
        COMMANDS+=("python one_step_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_goal $i -conf 0.99 -layer_name $layer")
        COMMANDS+=("python iterative_fi.py -dataset cifar10 -dataset_path ./data -net vgg11 -weights_path ./networks/weights/Vgg11_bn.pt -results_path ./results -e_start 0.05 -e_goal $i -conf 0.99 -layer_name $layer")
    done    
done

echo "Trovati ${#COMMANDS[@]} task totali da eseguire."

for w in {0..3}; do
    echo "#!/bin/bash" > "worker_${w}.sh"
    chmod +x "worker_${w}.sh"
done

for idx in "${!COMMANDS[@]}"; do
    worker_id=$((idx % 4))
    echo "echo \"Esecuzione task $((idx + 1))/${#COMMANDS[@]} (Worker ${worker_id})\"" >> "worker_${worker_id}.sh"
    echo "${COMMANDS[$idx]}" >> "worker_${worker_id}.sh"
done

for w in {0..3}; do
    screen_name="esperimento_vgg_$w"
    screen -dmS "$screen_name" ./worker_${w}.sh
    echo "Lanciato screen: $screen_name (esegue './worker_${w}.sh')"
done

echo "Tutti i task sono stati distribuiti ed avviati in background."
echo "Usa 'screen -ls' per vedere le sessioni attive."