import subprocess
import concurrent.futures
import os

# --- ⚙️ CONFIGURAZIONE PRINCIPALE ⚙️ ---
# !!! IMPORTANTE: Modifica questo valore in base alla tua RAM !!!
# Se un esperimento occupa 4GB di RAM e hai 16GB totali, imposta MAX_WORKERS = 3 o 4.
MAX_WORKERS = 15

DATASET_PATH = "./data"
RESULTS_DIR = "./results"
WEIGHTS_DIR = "./networks/weights"
LOGS_DIR = "./logs"

# Crea la cartella per i log se non esiste (evita che gli output si sovrappongano nel terminale)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- CONFIGURAZIONE RETI E DATASET ---
# Modifica la voce "net_arg" se i nomi richiesti dai tuoi script per il parametro -net sono diversi.
models_config = [
    {"net_arg": "resnet20_gtsrb",   "dataset": "gtsrb",   "weights": "ResNet20_GTSRB.pt"},
    {"net_arg": "densenet",   "dataset": "cifar10", "weights": "DenseNet121.pt"},
    {"net_arg": "vgg11",   "dataset": "cifar10", "weights": "Vgg11_bn.pt"},
    {"net_arg": "googlenet",  "dataset": "cifar10", "weights": "GoogLeNet.pt"},
    {"net_arg": "vgg11_gtsrb",   "dataset": "gtsrb",   "weights": "Vgg11_bn_GTSRB.pt"},
]

k_values = list(range(1, 11)) + [50, 100, 150]

# --- CREAZIONE DELLA CODA DI LAVORO ---
tasks_iterative = [] # Lista dedicata agli iterativi
tasks_one_step = []  # Lista dedicata ai one-step

for i, model in enumerate(models_config):
    base_args = [
        "-dataset", model["dataset"],
        "-dataset_path", DATASET_PATH,
        "-net", model["net_arg"],
        "-weights_path", os.path.join(WEIGHTS_DIR, model["weights"]),
        "-results_path", RESULTS_DIR,
        "-e_goal", "0.005",
        "-conf", "0.95",
        "-seed", "0"
    ]

    for k in k_values:
        # 1. Creiamo e aggiungiamo il task Iterative nella sua lista
        if i >=3:
            if i == 3 and k >= 36:
                cmd_iter = ["python3", "iterative_fi.py"] + base_args + ["-e_start", "0.05", "-p0", "0.5", "-k", str(k)]
                tasks_iterative.append({
                    "type": "Iterative", 
                    "net": model["net_arg"], 
                    "dataset": model["dataset"], 
                    "k": k, 
                    "cmd": cmd_iter
                })
            elif i > 3:
                cmd_iter = ["python3", "iterative_fi.py"] + base_args + ["-e_start", "0.05", "-p0", "0.5", "-k", str(k)]
                tasks_iterative.append({
                    "type": "Iterative", 
                    "net": model["net_arg"], 
                    "dataset": model["dataset"], 
                    "k": k, 
                    "cmd": cmd_iter
                })

        # 2. Creiamo e aggiungiamo il task One-Step nella sua lista
        cmd_one = ["python3", "one_step_fi.py"] + base_args + ["-p", "0.5", "-k", str(k)]
        tasks_one_step.append({
            "type": "One-Step", 
            "net": model["net_arg"], 
            "dataset": model["dataset"], 
            "k": k, 
            "cmd": cmd_one
        })

# Uniamo le due liste: TUTTI gli iterativi avranno la precedenza assoluta
tasks = tasks_iterative + tasks_one_step

# --- FUNZIONE DI ESECUZIONE ---
def run_experiment(task):
    task_name = f"{task['type']}_{task['dataset']}_{task['net']}_k{task['k']}"
    log_path = os.path.join(LOGS_DIR, f"{task_name}.log")
    
    print(f"🚀 Avvio: {task_name} | (Log: {log_path})")
    
    # Eseguiamo il comando e reindirizziamo stdout e stderr nel file di log
    with open(log_path, "w") as log_file:
        result = subprocess.run(task["cmd"], stdout=log_file, stderr=subprocess.STDOUT)
    
    if result.returncode == 0:
        print(f"✅ Completato: {task_name}")
    else:
        print(f"❌ ERRORE in {task_name}! Controlla il log: {log_path}")

# --- LANCIO DEL MULTIPROCESSING ---
if __name__ == "__main__":
    print(f"🏁 Inizio esperimenti. Totale task da eseguire: {len(tasks)}")
    print(f"⚙️  Massimo job contemporanei (MAX_WORKERS): {MAX_WORKERS}\n")
    
    # ThreadPoolExecutor lancia i processi limitandone il numero a MAX_WORKERS
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        executor.map(run_experiment, tasks)
        
    print("\n🎉 Tutti gli esperimenti sono stati completati!")