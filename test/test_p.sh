#!/usr/bin/env bash

# python one_step_fi_parallel.py -dataset banknote -dataset_path ./data -net banknote_mlp -weights_path ./networks/weights/best_banknote_mlp.pt -results_path ./results -e_goal 0.01 -conf 0.99 -num_chunks 4 -chunk_id 0 &
# python one_step_fi_parallel.py -dataset banknote -dataset_path ./data -net banknote_mlp -weights_path ./networks/weights/best_banknote_mlp.pt -results_path ./results -e_goal 0.01 -conf 0.99 -num_chunks 4 -chunk_id 1 &
# python one_step_fi_parallel.py -dataset banknote -dataset_path ./data -net banknote_mlp -weights_path ./networks/weights/best_banknote_mlp.pt -results_path ./results -e_goal 0.01 -conf 0.99 -num_chunks 4 -chunk_id 2 &
# python one_step_fi_parallel.py -dataset banknote -dataset_path ./data -net banknote_mlp -weights_path ./networks/weights/best_banknote_mlp.pt -results_path ./results -e_goal 0.01 -conf 0.99 -num_chunks 4 -chunk_id 3 &

python aggregate.py -pattern "*_of_4_*.pkl" -out_name "one_step_parallel_net_banknote_mlp_data_banknote_egoal_0.01.txt"