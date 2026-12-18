import subprocess
import concurrent.futures
import os

# --- ⚙️ CONFIGURAZIONE PRINCIPALE ⚙️ ---
MAX_WORKERS = 40

DATASET_PATH = "/home/l.fezza/data"
RESULTS_DIR = "./results"
WEIGHTS_DIR = "./networks/weights"
LOGS_DIR = "./logs"

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- CONFIGURAZIONE RETI E DATASET ---
models_config = [
    {"net_arg": "densenet",       "dataset": "cifar10", "weights": "DenseNet121.pt"},
    {"net_arg": "vgg11",          "dataset": "cifar10", "weights": "Vgg11_bn.pt"},
    {"net_arg": "googlenet",      "dataset": "cifar10", "weights": "GoogLeNet.pt"},
    {"net_arg": "vgg11_gtsrb",      "dataset": "gtsrb",   "weights": "Vgg11_bn_GTSRB.pt"},
    {"net_arg": "resnet20_gtsrb", "dataset": "gtsrb",   "weights": "ResNet20_GTSRB.pt"},
]

k_values_iter = list(range(1, 51)) + [60, 70, 80, 90, 100, 150]
k_values_os = list(range(1, 11)) + [50, 100, 150]
n_sim_values = [1, 100]   # per rand_fi.py

k_values_iter = list(range(1, 51)) + [60, 70, 80, 90, 100, 150]   # Iterative
k_values_os = list(range(1, 11)) + [50, 100, 150]                  # One Step e Random
n_sim_values = [1, 100]                                            # rand_fi.py


def common_args(model):
    return [
        "-dataset", model["dataset"],
        "-dataset_path", DATASET_PATH,
        "-net", model["net_arg"],
        "-weights_path", os.path.join(WEIGHTS_DIR, model["weights"]),
        "-results_path", RESULTS_DIR,
        "-seed", "0",
    ]


# --- CREAZIONE DELLA CODA DI LAVORO ---
tasks_iterative = []
tasks_one_step = []
tasks_random = []

# 1. Iterative
for k in k_values_iter:
    for model in models_config:
        tasks_iterative.append({
            "type": "Iterative",
            "net": model["net_arg"],
            "dataset": model["dataset"],
            "k": k,
            "extra": "",
            "cmd": ["python3", "iterative_fi.py"] + common_args(model)
                   + ["-e_goal", "0.005", "-conf", "0.95",
                      "-e_start", "0.05", "-p0", "0.5", "-k", str(k)],
        })

# 2. One Step e 3. Random
for k in k_values_os:
    for model in models_config:
        tasks_one_step.append({
            "type": "OneStep",
            "net": model["net_arg"],
            "dataset": model["dataset"],
            "k": k,
            "extra": "",
            "cmd": ["python3", "one_step_fi.py"] + common_args(model)
                   + ["-e_goal", "0.005", "-conf", "0.95",
                      "-p", "0.5", "-k", str(k)],
        })

        for n_sim in n_sim_values:
            tasks_random.append({
                "type": "Random",
                "net": model["net_arg"],
                "dataset": model["dataset"],
                "k": k,
                "extra": f"_nsim{n_sim}",
                "cmd": ["python3", "rand_fi.py"] + common_args(model)
                       + ["-k", str(k), "-n_sim", str(n_sim)],
            })

# Ordine di priorità: Iterative -> One Step -> Random
tasks = tasks_iterative + tasks_one_step + tasks_random

# --- FUNZIONE DI ESECUZIONE ---
def run_experiment(task):
    task_name = f"{task['type']}_{task['dataset']}_{task['net']}_k{task['k']}{task['extra']}"
    log_path = os.path.join(LOGS_DIR, f"{task_name}.log")

    print(f"🚀 Avvio: {task_name} | (Log: {log_path})", flush=True)

    with open(log_path, "w") as log_file:
        result = subprocess.run(task["cmd"], stdout=log_file, stderr=subprocess.STDOUT)

    if result.returncode == 0:
        print(f"✅ Completato: {task_name}", flush=True)
    else:
        print(f"❌ ERRORE in {task_name}! Controlla il log: {log_path}", flush=True)

# --- LANCIO DEL MULTIPROCESSING ---
if __name__ == "__main__":
    print(f"🏁 Inizio esperimenti. Totale task: {len(tasks)} "
          f"({len(tasks_iterative)} iterative, {len(tasks_one_step)} one-step, {len(tasks_random)} random)")
    print(f"⚙️  Massimo job contemporanei (MAX_WORKERS): {MAX_WORKERS}\n")

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        list(executor.map(run_experiment, tasks))

    print("\n🎉 Tutti gli esperimenti sono stati completati!")