import os
import glob
import pickle
import numpy as np
import math
import argparse

# Importa le funzioni di utilità che usi anche nello script principale
from utils import halfwidth_normal_fpc, wald_ci

def merge_welford(n_a, mu_a, m2_a, n_b, mu_b, m2_b):
    """Fonde due calcoli di media e devianza (algoritmo di Welford parallelo)"""
    if n_a == 0: return n_b, mu_b, m2_b
    if n_b == 0: return n_a, mu_a, m2_a
    n = n_a + n_b
    delta = mu_b - mu_a
    mu = mu_a + delta * n_b / n
    m2 = m2_a + m2_b + (delta ** 2) * n_a * n_b / n
    return n, mu, m2

def main():
    parser = argparse.ArgumentParser(description="Aggrega i chunk dei fault injection")
    parser.add_argument("-results_path", default="./results/", help="Cartella con i risultati")
    parser.add_argument("-pattern", required=True, help="Pattern file, es: '*_one_step_net_resnet_*.pkl'")
    parser.add_argument("-out_name", default="FINAL_aggregated_results.txt", help="Nome file di output")
    args = parser.parse_args()

    search_path = os.path.join(args.results_path, args.pattern)
    chunk_files = glob.glob(search_path)
    
    if not chunk_files:
        print(f"Nessun file trovato con il pattern: {search_path}")
        return

    print(f"Trovati {len(chunk_files)} chunk da aggregare...")

    # Variabili globali accumulate
    tot_sum_fr = 0.0
    tot_n_inj = 0
    tot_count_fr = 0
    tot_mean_frcrit = 0.0
    tot_m2_frcrit = 0.0
    
    tot_global_fault_hist = None
    tot_mism_by_clean_sum = None
    tot_cnt_by_clean_sum = None
    tot_global_cm_cf = None
    
    tot_maj_shares = []
    tot_kls = []
    merged_top_heap = []
    
    # Dati costanti (si assumono uguali per tutti i chunk)
    ctx = {}

    for file in sorted(chunk_files):
        print(f"  -> Carico: {os.path.basename(file)}")
        with open(file, "rb") as f:
            data = pickle.load(f)
            
        if not ctx:
            ctx = data # Salva i parametri di contesto dal primo file
            tot_global_fault_hist = np.zeros_like(data['global_fault_hist'])
            tot_mism_by_clean_sum = np.zeros_like(data['mism_by_clean_sum'])
            tot_cnt_by_clean_sum = np.zeros_like(data['cnt_by_clean_sum'])
            tot_global_cm_cf = np.zeros_like(data['global_cm_cf'])

        # Somme semplici
        tot_sum_fr += data['sum_fr']
        tot_n_inj += data['n_inj']
        
        # Merge Liste
        tot_maj_shares.extend(data['maj_shares'])
        tot_kls.extend(data['kls'])
        merged_top_heap.extend(data['top_heap'])
        
        # Merge Matrici e Array
        tot_global_fault_hist += data['global_fault_hist']
        tot_mism_by_clean_sum += data['mism_by_clean_sum']
        tot_cnt_by_clean_sum += data['cnt_by_clean_sum']
        tot_global_cm_cf += data['global_cm_cf']
        
        # Merge Statistiche Welford (Varianza/StdDev esatta)
        tot_count_fr, tot_mean_frcrit, tot_m2_frcrit = merge_welford(
            tot_count_fr, tot_mean_frcrit, tot_m2_frcrit,
            data['count_fr'], data['mean_frcrit'], data['m2_frcrit']
        )

    # Ordina il super-heap combinato per FRcrit (dal peggiore al migliore) e tieni i top 100
    merged_top_heap.sort(key=lambda x: x[0], reverse=True)
    final_top = merged_top_heap[:100]

    print("\n--- Ricalcolo delle Metriche Finali ---")
    
    # === RICALCOLO ESATTO (Stesso codice del tuo main script) ===
    n_inj = tot_n_inj
    use_fpc = ctx['use_fpc']
    conf = ctx['conf']
    N_pop = ctx['N_pop']
    num_classes = ctx['num_classes']
    baseline_dist = ctx['baseline_dist']
    e_goal = ctx['e_goal']
    ep_control = ctx['ep_control']
    K = ctx['K']
    design = ctx['design']
    pilot = ctx['pilot'] * len(chunk_files) # Pilot complessivo

    avg_frcrit = (tot_sum_fr / n_inj) if n_inj else 0.0
    half_norm = halfwidth_normal_fpc(avg_frcrit, n_inj, conf, (N_pop if use_fpc else None))
    w_low, w_high, w_half, w_se = wald_ci(avg_frcrit, n_inj, conf, (N_pop if use_fpc else None))
    sample_std = math.sqrt(tot_m2_frcrit / (tot_count_fr - 1)) if tot_count_fr > 1 else 0.0

    total_preds = int(tot_global_fault_hist.sum())
    global_fault_dist = (tot_global_fault_hist / total_preds) if total_preds > 0 else baseline_dist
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
        ber_c = (tot_mism_by_clean_sum[c] / max(1, tot_cnt_by_clean_sum[c]))
        ber_per_class.append(float(ber_c))
    BER = float(np.mean(ber_per_class)) if ber_per_class else 0.0
    
    agree_global = float(np.trace(tot_global_cm_cf)) / max(1, int(tot_global_cm_cf.sum()))
    off_sum = int(tot_global_cm_cf.sum() - np.trace(tot_global_cm_cf))
    diff = np.abs(tot_global_cm_cf - tot_global_cm_cf.T)
    asym_num = int(diff[np.triu_indices(num_classes, k=1)].sum())
    flip_asym_global = float(asym_num) / max(1, off_sum)
    
    maj_shares_arr = np.array(tot_maj_shares) if tot_maj_shares else np.array([])
    
    # Scrittura del file finale
    out_file = os.path.join(args.results_path, args.out_name)
    with open(out_file, "w") as f:
        f.write(f"[PROP/{ep_control}] K={K}  FRcrit_avg={avg_frcrit:.8f}  conf={conf}  n={n_inj}\n")
        f.write(f"half_norm={half_norm:.8f}  e_goal={e_goal:.8f}  FPC={'on' if use_fpc else 'off'}  DESIGN={design}  N_pop={N_pop}\n")
        f.write(f"EP_control={ep_control}  E_wald_final={half_norm:.8f}\n")
        f.write(f"Wald_CI({int(conf*100)}%):   [{w_low:.8f}, {w_high:.8f}]   half={w_half:.8f}   se={w_se:.8f}   FPC={'on' if use_fpc else 'off'}\n")
        f.write(f"SampleStdDev_FRcrit_across_injections: s={sample_std:.8f} (n={n_inj})\n")
        f.write(f"injections_used={n_inj}  pilot={pilot}\n")
        f.write(f"baseline_pred_dist={baseline_dist.tolist()}\n")
        f.write(
            "global_summary_over_injections: "
            f"fault_pred_dist = {global_fault_dist.tolist()} "
            f"Δmax = {global_delta_max:.3f} KL = {global_kl:.3f} TV = {global_tv:.3f} "
            f"H_baseline = {entropy_baseline:.3f} H_global = {entropy_global:.3f} ΔH = {entropy_drop:.3f} "
            f"BER = {BER:.4f} per_class = {ber_per_class} "
            f"agree = {agree_global:.3f} flip_asym = {flip_asym_global:.3f}\n"
        )
        f.write(f"\n[E_seq] n, E_wald\n{n_inj},{half_norm:.8f}\n")
        f.write(f"\n[E_final] E_wald={half_norm:.8f}\n\n")

        f.write(f"Top-{min(100, len(final_top))} worst injections\n")
        for rank, (frcrit, inj, fault, bias) in enumerate(final_top, 1):
            desc = f"{fault.layer_name} {[int(tdx) for tdx in fault.tensor_index]} bit {fault.bit}"
            f.write(
                f"{rank:3d}) Inj {inj:6d} | FRcrit={frcrit:.6f} | "
                f"maj={bias['maj_cls']}@{bias['maj_share']:.2f} Δmax={bias['delta_max']:.3f} "
                f"KL={bias['kl']:.3f} | {desc}\n"
            )

    print(f"\nAggregazione completata! Risultato salvato in: {out_file}")

if __name__ == "__main__":
    main()