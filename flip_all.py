import csv
import os
import argparse
import torch
from datasets import get_dataloaders, datasets
from networks import get_network
from injector import WeightFaultInjector, WeightFault, _evaluate_faulty_model
from utils import _z_from_conf, fpc_factor, halfwidth_normal_fpc, \
    _initial_n_infinite, plan_n_with_fpc, ep_next_error, wald_ci, \
        _next_wor_faults, simple_random_sampling, decide_sampling_policy, \
            _sci_format_comb, FaultIndexer, _unpack_half
import numpy as np
from tqdm import tqdm
import random
import math
import heapq
import time

parser = argparse.ArgumentParser(description="Argparse")

available_datasets = datasets.keys()

parser.add_argument("-dataset", choices=available_datasets, required=True, help=f"{','.join(available_datasets)}")
parser.add_argument("-dataset_path", type=str, help="dataset path", default="./data/")
parser.add_argument("-net", type=str, help="network", default=None)
parser.add_argument("-weights_path", help="weights_path", default="./networks/weights")
parser.add_argument("-layer_name", type=str, help="layer for layerwise", default=None)
parser.add_argument("-results_path", help="results_path", default="./results/")

def main(args):
    
    # dataset and network loading
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dataset_name = args.dataset
    data_root = args.dataset_path
    network_name = args.net
    weights_path = args.weights_path
    
    if dataset_name=="cifar10" or dataset_name=="gtsrb":
        train_loader, test_loader, _ = get_dataloaders(dataset_name, root=data_root, train_batch_size=128, eval_batch_size=128)
    elif dataset_name=="banknote":
        train_loader, val_loader, test_loader = get_dataloaders(dataset_name)
    elif dataset_name=='mnist':
        train_loader, val_loader, test_loader = get_dataloaders(dataset_name, root=data_root)
    
    model = get_network(network_name, load_path=weights_path, train_loader=train_loader, test_loader=test_loader)
    model.to(device)
    model.eval()
    
    clean_by_batch = []
    with torch.inference_mode():
        for xb, _ in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            clean_by_batch.append(torch.argmax(logits, dim=1).cpu())

    clean_flat = torch.cat(clean_by_batch, dim=0) if len(clean_by_batch) else torch.tensor([], dtype=torch.long)
    golden_preds = clean_flat
    num_classes = int(clean_flat.max().item()) + 1 if clean_flat.numel() > 0 else 2
    baseline_hist = np.bincount(clean_flat.numpy(), minlength=num_classes) if clean_flat.numel() > 0 else np.zeros(2, dtype=int)
    baseline_dist = baseline_hist / max(1, baseline_hist.sum())
    
    print(f"[BASELINE] predictions disttribution = {baseline_dist.tolist()}")
    
    # - Build the fault list
    # - Automatically determine FPC based on n_inf / N_pop (> 5% rule)
    # - Run the iterative campaign (+FPC if enabled) and saves results
    
    t0 = time.time()
    
    indexer = FaultIndexer(model)
    fault_sites = indexer
    num_faults = len(indexer)
    if num_faults == 0:
        raise RuntimeError("Empty fault list: cannot proceed.")
    
    K = num_faults  # Flip all bits
    BER = K/num_faults
    print(f"BER: {BER}")
    print(f"K: {K}")
    print(f"Tot Bits: {num_faults}")
    
    nome_file = f"exhaustive_fi_k_{K}_net_{network_name}_data_{dataset_name}.txt"
    os.makedirs(args.results_path, exist_ok=True)
    output_file = os.path.join(args.results_path, nome_file)    
    
    # ckpt_file = os.path.join(args.checkpoints_path, nome_file.replace('.txt', '.pt'))  
    
    # Injector & basic checks
    injector = WeightFaultInjector(model)
    total_samples = len(golden_preds)
    if total_samples == 0:
        raise RuntimeError("Empty test loader.")

    N_pop = 1
    sum_fr, n_inj, inj_id = 0.0, 0, 0
    
    global_fault_hist = np.zeros_like(baseline_hist, dtype=np.int64)
    mism_by_clean_sum = np.zeros(num_classes, dtype=np.int64)
    cnt_by_clean_sum  = np.zeros(num_classes, dtype=np.int64)
    global_cm_cf      = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    mean_frcrit = 0.0
    m2_frcrit   = 0.0
    count_fr    = 0
    
    injected = 0
    selected_fs = None
    inj_id += 1
    frcrit, _, bias, fh, mbc, cbc, cm = _evaluate_faulty_model(
        model, device, test_loader, clean_by_batch, injector, selected_fs, inj_id, total_samples,
        baseline_hist, baseline_dist, num_classes, flip_all=True
    )
    sum_fr += frcrit
    n_inj  += 1
    injected += 1
    count_fr += 1
    delta = frcrit - mean_frcrit
    mean_frcrit += delta / count_fr
    m2_frcrit += delta * (frcrit - mean_frcrit)

    global_fault_hist += fh
    mism_by_clean_sum += mbc
    cnt_by_clean_sum  += cbc
    global_cm_cf      += cm
    
    # ------------------ FINAL STATS & SAVE ------------------
    avg_frcrit = ((np.float64(sum_fr)) / (np.float64(n_inj))) if n_inj else 0.0
    sample_std = math.sqrt(m2_frcrit / (count_fr - 1)) if count_fr > 1 else 0.0

    total_preds = int(global_fault_hist.sum())
    global_fault_dist = (global_fault_hist / total_preds) if total_preds > 0 else baseline_dist
    tiny = 1e-12
    global_delta_max = float(np.max(np.abs(global_fault_dist - baseline_dist)))
    global_kl = float(np.sum(global_fault_dist * np.log((global_fault_dist + tiny)/(baseline_dist + tiny))))
    global_tv = 0.5 * float(np.sum(np.abs(global_fault_dist - baseline_dist)))
    H = lambda p: float(-np.sum(p * np.log(p + tiny)))
    entropy_baseline = H(baseline_dist)
    entropy_global   = H(global_fault_dist)
    entropy_drop     = entropy_baseline - entropy_global
    ber_per_class = []
    for c in range(num_classes):
        ber_c = (mism_by_clean_sum[c] / max(1, cnt_by_clean_sum[c]))
        ber_per_class.append(float(ber_c))
    BER = float(np.mean(ber_per_class)) if ber_per_class else 0.0
    agree_global = float(np.trace(global_cm_cf)) / max(1, int(global_cm_cf.sum()))
    off_sum = int(global_cm_cf.sum() - np.trace(global_cm_cf))
    diff = np.abs(global_cm_cf - global_cm_cf.T)
    asym_num = int(diff[np.triu_indices(num_classes, k=1)].sum())
    flip_asym_global = float(asym_num) / max(1, off_sum)
    
    with open(output_file, "w") as f:
        f.write(f"[EXHAUSTIVE] K={K}  FRcrit_avg={avg_frcrit:.8f}  n={n_inj}\n")
        f.write(f"SampleStdDev_FRcrit_across_injections: s={sample_std:.8f} (n={n_inj})\n")
        f.write(f"injections_used={n_inj}\n")
        f.write(f"baseline_pred_dist={baseline_dist.tolist()}\n")
        f.write(
            "global_summary_over_injections: "
            f"fault_pred_dist = {global_fault_dist.tolist()} "
            f"Δmax = {global_delta_max:.3f} KL = {global_kl:.3f} TV = {global_tv:.3f} "
            f"H_baseline = {entropy_baseline:.3f} H_global = {entropy_global:.3f} ΔH = {entropy_drop:.3f} "
            f"BER = {BER:.4f} per_class = {ber_per_class} "
            f"agree = {agree_global:.3f} flip_asym = {flip_asym_global:.3f}\n"
        )
    
    avg_w, n_w, out_w = avg_frcrit, n_inj, output_file
    print(f"[DONE/WALD] N={K} | FR={avg_w:.6g} | injections={n_w} | file={out_w}")

    
if __name__ == "__main__":
    args = parser.parse_args()
    main(args)