#!/usr/bin/env bash
RESULTS_DIR="./results"
OUTPUT_DIR="./tables"

# Crea la cartella di output se non esiste
mkdir -p "$OUTPUT_DIR"

# Definizione delle costanti fisse
ESTART="0.05"
EGOAL="0.005"
CONF="0.95"

# Array unificato con tutte le combinazioni "NET DATA"
esperimenti=(
    "googlenet cifar10"
    "densenet cifar10"
    "vgg11 cifar10"
    "vgg11_gtsrb gtsrb"
    "resnet20_gtsrb gtsrb"
    "banknote_mlp banknote"
    "vit_cifar10 cifar10"
)

echo "Inizio estrazione dati combinati..."

# Ciclo principale sulle combinazioni
for esp in "${esperimenti[@]}"; do
    # Estrai NET e DATA
    read -r NET DATA <<< "$esp"
    
    # Nome del file di output unificato
    OUTPUT_FILE="${OUTPUT_DIR}/risultati_completi_${NET}_${DATA}.csv"
    
    echo "Elaborazione: NET=$NET | DATA=$DATA -> Salvataggio in $OUTPUT_FILE"

    # Header completo con tutte le colonne nell'ordine richiesto
    printf "K;Fault List Size (N);Inj Faults rand nsim=1;Inj Faults rand nsim=100;Inj Faults OneStep;Inj Faults Iterative;steps;Failure Rate rand nsim=1;Failure Rate rand nsim=100;Failure Rate OneStep;Failure Rate Iterative\n" > "$OUTPUT_FILE"

    {
        # 1. Trova tutti i valori 'k' unici analizzando tutti i tipi di file
        k_values=$(ls "${RESULTS_DIR}"/*_fi_k_*_net_${NET}_data_${DATA}_*.txt 2>/dev/null | sed -E 's/.*_k_([0-9]+)_net_.*/\1/' | sort -nu)
        
        # Se non trova nessun valore k salta
        if [[ -z "$k_values" ]]; then
            echo "  -> Nessun file trovato per ${NET}_${DATA}, salto." >&2
            continue
        fi

        # 2. Cicliamo sui valori di k trovati
        for k in $k_values; do
            
            # Percorsi dei possibili file per questo k
            iter_file="${RESULTS_DIR}/iterative_fi_k_${k}_net_${NET}_data_${DATA}_estart_${ESTART}_egoal_${EGOAL}_conf_${CONF}.txt"
            onestep_file="${RESULTS_DIR}/one_step_fi_k_${k}_net_${NET}_data_${DATA}_egoal_${EGOAL}_conf_${CONF}.txt"
            rand100_file="${RESULTS_DIR}/rand_fi_k_${k}_net_${NET}_data_${DATA}_nsim_100.txt"
            rand1_file="${RESULTS_DIR}/rand_fi_k_${k}_net_${NET}_data_${DATA}_nsim_1.txt"

            # Inizializzazione variabili vuote ad ogni ciclo
            N_pop=""
            steps=""
            inj_iterative=""
            FRcrit_avg_iterative=""
            inj_onestep=""
            FRcrit_avg_onestep=""
            inj_rand_100=""
            FRcrit_avg_rand_100=""
            inj_rand_1=""
            FRcrit_avg_rand_1=""

            # Estrazione da ITERATIVE
            if [[ -f "$iter_file" ]]; then
                N_pop=$(grep -m1 "N_pop=" "$iter_file" | sed -E 's/.*N_pop=([0-9]+).*/\1/')
                steps=$(grep -m1 "steps=" "$iter_file" | sed -E 's/.*steps=([0-9]+).*/\1/')
                inj_iterative=$(grep -m1 "injections_used=" "$iter_file" | sed -E 's/.*injections_used=([0-9]+).*/\1/')
                FRcrit_avg_iterative=$(grep -m1 "FRcrit_avg=" "$iter_file" | sed -E 's/.*FRcrit_avg=([0-9.]+).*/\1/')
                FRcrit_avg_iterative="${FRcrit_avg_iterative//./,}"
            fi

            # Estrazione da ONESTEP
            if [[ -f "$onestep_file" ]]; then
                inj_onestep=$(grep -m1 "injections_used=" "$onestep_file" | sed -E 's/.*injections_used=([0-9]+).*/\1/')
                FRcrit_avg_onestep=$(grep -m1 "FRcrit_avg=" "$onestep_file" | sed -E 's/.*FRcrit_avg=([0-9.]+).*/\1/')
                FRcrit_avg_onestep="${FRcrit_avg_onestep//./,}"
                [[ -z "$N_pop" ]] && N_pop=$(grep -m1 "N_pop=" "$onestep_file" | sed -E 's/.*N_pop=([0-9]+).*/\1/' 2>/dev/null)
            fi

            # Estrazione da RAND NSIM_100
            if [[ -f "$rand100_file" ]]; then
                inj_rand_100=$(grep -m1 "injections_used=" "$rand100_file" | sed -E 's/.*injections_used=([0-9]+).*/\1/')
                FRcrit_avg_rand_100=$(grep -m1 "FRcrit_avg=" "$rand100_file" | sed -E 's/.*FRcrit_avg=([0-9.]+).*/\1/')
                FRcrit_avg_rand_100="${FRcrit_avg_rand_100//./,}"
                [[ -z "$N_pop" ]] && N_pop=$(grep -m1 "N_pop=" "$rand100_file" | sed -E 's/.*N_pop=([0-9]+).*/\1/' 2>/dev/null)
            fi

            # Estrazione da RAND NSIM_1
            if [[ -f "$rand1_file" ]]; then
                inj_rand_1=$(grep -m1 "injections_used=" "$rand1_file" | sed -E 's/.*injections_used=([0-9]+).*/\1/')
                FRcrit_avg_rand_1=$(grep -m1 "FRcrit_avg=" "$rand1_file" | sed -E 's/.*FRcrit_avg=([0-9.]+).*/\1/')
                FRcrit_avg_rand_1="${FRcrit_avg_rand_1//./,}"
                [[ -z "$N_pop" ]] && N_pop=$(grep -m1 "N_pop=" "$rand1_file" | sed -E 's/.*N_pop=([0-9]+).*/\1/' 2>/dev/null)
            fi

            # Stampa la riga (le colonne dei file mancanti restano vuote)
            echo "$k;$N_pop;$inj_rand_1;$inj_rand_100;$inj_onestep;$inj_iterative;$steps;$FRcrit_avg_rand_1;$FRcrit_avg_rand_100;$FRcrit_avg_onestep;$FRcrit_avg_iterative"
            
        done | sort -t';' -k1,1n # Ordina numericamente per la colonna K
    } >> "$OUTPUT_FILE"

done

echo "Estrazione completata! I file si trovano in: $OUTPUT_DIR"