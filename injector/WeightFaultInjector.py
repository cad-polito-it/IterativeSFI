import struct
import numpy as np
import torch
from .WeightFault import WeightFault
from copy import deepcopy
from collections import defaultdict

DEBUG = False

class WeightFaultInjector:
    def __init__(self, network):
        self.network = network
        self.golden_state_dict = deepcopy(network.state_dict())
        
    def bitflip_all(self):
        state_dict = self.network.state_dict()

        for layer_name, weight_tensor in state_dict.items():
            if not layer_name.endswith(".weight"):
                continue

            int_weights = weight_tensor.view(torch.int32)

            if DEBUG:
                first_val_float = weight_tensor.flatten()[0].item()
                first_val_int = int_weights.flatten()[0].item()
                print(f"\n--- [DEBUG BITFLIP ALL] Layer: {layer_name} ---")
                print(f"Prima   : Float = {first_val_float} | Int = {first_val_int}")
                print(f"          Bin   = {first_val_int & 0xFFFFFFFF:032b}")

            int_weights.bitwise_not_()
        
            if DEBUG:
                new_val_float = weight_tensor.flatten()[0].item()
                new_val_int = int_weights.flatten()[0].item()
                print(f"Dopo    : Float = {new_val_float:.6f} | Int = {new_val_int}")
                print(f"          Bin   = {new_val_int & 0xFFFFFFFF:032b}")
                print(f"Modificati {weight_tensor.numel()} pesi nel layer.")
    
    def __inject_faults(self, faults, values=None):
        if values is not None and len(faults) != len(values):
            raise ValueError("The number of faults and values must be the same")
        
        layer_faults = defaultdict(list)
        if values is None:
            for fault in faults:
                layer_faults[fault.layer_name].append((fault, None))
        else:
            for fault, value in zip(faults, values):
                layer_faults[fault.layer_name].append((fault, value))

        state_dict = self.network.state_dict()

        for layer_name, f_list in layer_faults.items():
            # weight_key = f"{layer_name}.weight"
            # if weight_key not in state_dict:
            #     print(f"[WARNING] Livello {weight_key} non trovato nel state_dict.")
            #     continue

            # weight_tensor = state_dict[weight_key]
            param_name = layer_name

            if param_name not in state_dict:
                print(f"[WARNING] Parametro {param_name} non trovato nel state_dict.")
                continue

            if param_name.endswith(".bias"):
                raise ValueError(f"I bias non possono essere corrotti: {param_name}")

            weight_tensor = state_dict[param_name]
        
            int_weights = weight_tensor.view(torch.int32)
            xor_masks = defaultdict(int)
            or_masks = defaultdict(int)
            and_masks = defaultdict(lambda: -1)
            
            for fault, val in f_list:
                mask = 1 << fault.bit 
                
                if val is None:
                    xor_masks[fault.tensor_index] ^= mask
                else:
                    if val == 1:
                        or_masks[fault.tensor_index] |= mask
                    else:
                        and_masks[fault.tensor_index] &= ~mask
            
            for idx, mask in xor_masks.items():
                
                if DEBUG:
                    print(f"\n--- [DEBUG XOR] Layer: {layer_name} | Indice: {idx} ---")
                    print(f"Maschera: {mask & 0xFFFFFFFF:032b}")
                    print(f"Prima   : Float = {weight_tensor[idx].item()} | Int = {int_weights[idx].item()}")
                    print(f"          Bin   = {int_weights[idx].item() & 0xFFFFFFFF:032b}")
                
                int_weights[idx] ^= mask
                
                if DEBUG:
                    print(f"Dopo    : Float = {weight_tensor[idx].item():.6f} | Int = {int_weights[idx].item()}")
                    print(f"          Bin   = {int_weights[idx].item() & 0xFFFFFFFF:032b}")
            
            for idx in set(or_masks.keys()).union(and_masks.keys()):
                if DEBUG:
                    print(f"\n--- [DEBUG AND/OR] Layer: {layer_name} | Indice: {idx} ---")
                    print(f"Prima   : Float = {weight_tensor[idx].item()} | Int = {int_weights[idx].item()}")
                    print(f"          Bin   = {int_weights[idx].item() & 0xFFFFFFFF:032b}")
                
                if idx in and_masks:
                    int_weights[idx] &= and_masks[idx]
                if idx in or_masks:
                    int_weights[idx] |= or_masks[idx]
                    
                if DEBUG:
                    print(f"Dopo    : Float = {weight_tensor[idx].item():.6f} | Int = {int_weights[idx].item()}")
                    print(f"          Bin   = {int_weights[idx].item() & 0xFFFFFFFF:032b}")
    

    def verify_faults(self):
        """
        Confronta lo stato attuale della rete con il golden_state_dict
        per verificare quali pesi sono stati effettivamente modificati.
        """
        current_state = self.network.state_dict()
        faults_found = 0
        
        print("\n=== VERIFICA INIEZIONE GUASTI ===")
        for layer_name, golden_tensor in self.golden_state_dict.items():
            if layer_name not in current_state:
                continue
                
            current_tensor = current_state[layer_name]
            
            diff_mask = current_tensor != golden_tensor
            num_diffs = diff_mask.sum().item()
            
            if num_diffs > 0:
                faults_found += num_diffs
                print(f"-> Layer '{layer_name}': trovati {num_diffs} pesi modificati.")
                
                indices = diff_mask.nonzero(as_tuple=False)
                
                for idx in indices:
                    idx_tuple = tuple(idx.tolist())
                    
                    val_orig = golden_tensor[idx_tuple].item()
                    val_corr = current_tensor[idx_tuple].item()
                    
                    print(f"   Indice {idx_tuple}:")
                    print(f"     Originale = {val_orig}")
                    print(f"     Corrotto  = {val_corr}")
                    
        if faults_found == 0:
            print("Nessun guasto rilevato! I pesi sono identici al golden state.")
        else:
            print(f"Totale guasti verificati: {faults_found}")
        print("=================================\n")
    
    def restore_golden(self):
        self.network.load_state_dict(self.golden_state_dict)

    def inject_bit_flips(self, faults):
        """
        Inietta una lista di bit-flips in modo vettorizzato.
        """
        self.__inject_faults(faults)
            
    def inject_stuck_ats(self, faults, values: list):
        """
        Inietta una lista di stuck-at faults in modo vettorizzato.
        """
        self.__inject_faults(faults, values=values)
        
        

def _evaluate_faulty_model(model, device, test_loader, clean_by_batch, injector, selected_fault_sites, inj_id,
                    total_samples, baseline_hist, baseline_dist, num_classes, flip_all=False):
    if not flip_all:
        faults = []
        for selected_fs in selected_fault_sites:
            # print(selected_fs)
            ln, ti, bt = selected_fs
            fault = WeightFault(injection=inj_id, layer_name=ln, tensor_index=ti, bit=bt)
            faults.append(fault)
        # print("---------------")

    try:
        if not flip_all:
            injector.inject_bit_flips(faults)
        else:
            injector.bitflip_all()   
             
        if DEBUG:
            injector.verify_faults()
            print("-------------------------------------------------------------")
        
        mismatches = 0
        fault_hist = np.zeros_like(baseline_hist, dtype=np.int64)
        mism_by_clean = np.zeros(num_classes, dtype=np.int64)
        cnt_by_clean  = np.zeros(num_classes, dtype=np.int64)
        cm_cf = np.zeros((num_classes, num_classes), dtype=np.int64)

        with torch.inference_mode():
            for (batch_i, (xb, _)) in enumerate(test_loader):
                xb = xb.to(device)
                logits_f = model(xb)
                try:
                    pred_f = torch.argmax(logits_f, dim=1).cpu().numpy()
                except:
                    pred_f = logits_f.logits.argmax(dim=-1).cpu().numpy()
                np.add.at(fault_hist, pred_f, 1)

                clean_pred = clean_by_batch[batch_i].numpy()
                mism = (pred_f != clean_pred)
                mismatches += int(mism.sum())

                np.add.at(cm_cf, (clean_pred, pred_f), 1)

                for c in range(num_classes):
                    msk = (clean_pred == c)
                    cnt_by_clean[c]  += int(msk.sum())
                    if msk.any():
                        mism_by_clean[c] += int((pred_f[msk] != c).sum())

        # frcrit = mismatches / float(total_samples)
        frcrit = np.float64(mismatches) / np.float64(total_samples)
        
        fault_total = max(1, int(fault_hist.sum()))
        fault_dist = fault_hist / fault_total
        maj_cls = int(fault_hist.argmax()) if fault_hist.size > 0 else -1
        maj_share = float(fault_hist.max()) / fault_total if fault_hist.size > 0 else 0.0
        delta_max = float(np.max(np.abs(fault_dist - baseline_dist))) if fault_hist.size > 0 else 0.0
        eps = 1e-12
        kl = float(np.sum(fault_dist * np.log((fault_dist + eps) / (baseline_dist + eps)))) if fault_hist.size > 0 else 0.0

        off_sum = int(cm_cf.sum() - np.trace(cm_cf))
        asym_num = 0
        if num_classes >= 2:
            diff = np.abs(cm_cf - cm_cf.T)
            asym_num = int(diff[np.triu_indices(num_classes, k=1)].sum())
        flip_asym = float(asym_num) / max(1, off_sum)
        agree = float(np.trace(cm_cf)) / max(1, int(cm_cf.sum()))

        bias = {
            "maj_cls": maj_cls,
            "maj_share": maj_share,
            "delta_max": delta_max,
            "kl": kl,
            "flip_asym": flip_asym,
            "agree": agree
        }

    finally:
        injector.restore_golden()
    if flip_all:
        faults = None
    return frcrit, faults, bias, fault_hist, mism_by_clean, cnt_by_clean, cm_cf
    