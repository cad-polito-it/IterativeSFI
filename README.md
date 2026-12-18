# Fault Injection Tool for the Reliability Assessment of Deep Learning Algorithms

This is the code repository for the paper **Statistically Accurate Estimation of DNN Failure Rates under Multiple Faults**, published on IEEE Transactions on Computers ([project page](...), [ieee](...)).


## Overview
**Iterative SFI** is an open-source software designed to test the resilience of deep learning algorithms against the occurrence of multiple random-hardware faults. The intent of the framework is to execute advanced statistical fault injection analyses by extending the available and known fault models in the literature.

## Projects structure

This project is structured as follows:

- `requirements.txt`: Python dependencies required to run the framework
- `iterative_fi.py`: Main script for the **Iterative** statistical FI campaign, which saves relevant statistics over iterations
- `one_step_fi.py`: Main script for the **One-Step** statistical FI campaign, which saves relevant statistics of the campaign
- `datasets/`: Contains the dataloaders and functions to fetch the supported datasets
- `injector/`: Contains the core logic for fault injection campaigns on single bits of the model's parameters
- `networks/`: Contains the network definitions, pretrained weights, and getter functions
- `results/`: Default directory where the FI campaign logs and results are saved
- `test/`: Example scripts to test FI campaigns on GoogLeNet trained on CIFAR10
- `utils/`: Helper modules for fault generation, sampling, and utility scripts (e.g., layer name extraction for the LayerWise FI campaign)

---

# Setup

To get started, first clone the repository from GitHub:

```bash
git clone https://github.com/cad-polito-it/IterativeSFI.git
```

## Creating a Python Environment
It is recommended to create a virtual environment to manage your dependencies. You can do this using venv:

```bash
python3 -m venv environment_name
source environment_name/bin/activate
```

## Installing Dependencies

Once your virtual environment is activated, install the required packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```
---

# Usage

The framework provides two main execution modes for conducting statistical multiple fault injection (SMFI) campaigns:

* **One-Step SMFI** (`one_step_fi.py`): Executes a traditional fault injection campaign with a single-pass statistical evaluation.
* **Iterative SMFI** (`iterative_fi.py`): Executes the proposed iterative methodology, progressively refining the estimation and sampling size until the target error (`e_goal`) is reached.

You can run these Python scripts directly from the root directory using the command-line arguments detailed in the sections below.

> **Quick Start:** If you want to see the tool in action immediately, the `test/` folder contains ready-to-use sample bash scripts to evaluate the iterative and one-step approaches on GoogLeNet with an error of 0.5% and 95% of confidence. You can run it from the `IterativeSFI/` directory with the following command: `bash ./test/test_base.sh`

## Supported Datasets & Networks
To run an injection campaign, you must specify which dataset and network architecture you want to evaluate. Below are the currently supported options (use the exact names in the **Argument** columns when launching scripts):

| Dataset | Argument (`-dataset`) | Supported Networks | Argument (`-net`) |
| :--- | :--- | :--- | :--- |
| **CIFAR-10** | `cifar10` | GoogLeNet, VGG-11, DenseNet-121 | `googlenet`, `vgg11`, `densenet` |
| **GTSRB** | `gtsrb` | VGG-11, ResNet-20 | `vgg11_gtsrb`, `resnet20_gtsrb` |


## Networkwise vs. Layerwise Injection

Before running a campaign, it's important to understand how to target specific parts of your network using the optional `-layer_name` argument:

* **Networkwise Injection**: To inject faults across the entire network randomly, you must not set `-layer_name` parameter.

* **Layerwise Injection**: To target a specific layer, pass its exact name (e.g., `-layer_name conv1.conv`).

**How do I know the layer names?** If you are unsure of the internal layer names of a specific network, you can extract them using our utility script:

```bash
python3 utils/extract_layers.py -weights_path ./networks/weights/GoogLeNet.pt
```

## Running Campaigns



### One step SFI

To run the **One step SMFI** run the following command using the proper arguments:


**1. Networkwise:**

```bash

python3 one_step_fi.py -dataset cifar10 -dataset_path ./data -net googlenet -weights_path ./networks/weights/GoogLeNet.pt -results_path ./results -e_goal 0.005 -conf 0.95 -seed 0 -p 0.5 -seed 0 -k 2

```

**2. Layerwise:**

```bash

python3 one_step_fi.py -dataset cifar10 -dataset_path ./data -net googlenet -weights_path ./networks/weights/GoogLeNet.pt -layer_name conv1.conv -results_path ./results -e_goal 0.005 -conf 0.95 -seed 0 -p 0.5 -seed 0 -k 2

```

| Argument | Description | Example |
| :--- | :--- | :--- |
| `-dataset` | **Dataset Name**<br>See [Supported Datasets & Networks](#supported-datasets-networks) | `cifar10` |
| `-net` | **Network Architecture**<br>Architecture to be loaded | `cifar10` |
| `-layer_name` | <kbd>Optional</kbd> **Target Layer**<br>If omitted, injections are performed on the entire network.*<br>See [Networkwise vs. Layerwise Injection](#networkwise-vs-layerwise-injection)  | `conv1.conv` |
| `-dataset_path` | **Dataset Root**<br>Path to the dataset directory | `./data` |
| `-weights_path` | **Model Weights**<br>Path to the pretrained `.pt` file | `./weights/GoogLeNet.pt` |
| `-results_path` | **Output Directory**<br>where results will be saved | `./results` |
| `-e_goal` | **Target Error**<br>on estimation for SFI procedure (`0.5% -> 0.005`) | `0.005` |
| `-conf` | **Confidence Level**<br>required for estimation | `0.95` |
| `-p` | **Sampling Probability**<br>parameter for the sampling process | `0.5` |
| `-seed` | **Random Seed**<br>For reproducibility | `0` |
| `-k` | **Number of multiple faults**<br> to inject for a sigle inference | `2` |

### Iterative SFI

To run the proposed **Iterative SMFI** campaign, use the `iterative_fi.py` script. The setup is almost identical to **One-Step SMFI**, with the addition of a starting error (`-e_start`) and an initial proportion estimate (`-p0`, which replaces the argument `-p`):


**1. Networkwise:**

```bash

python3 iterative_fi.py -dataset cifar10 -dataset_path ./data -net googlenet -weights_path ./networks/weights/GoogLeNet.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -p0 0.5 -seed 0 -k 2

```

**2. Layerwise:**

```bash

python3 iterative_fi.py -dataset cifar10 -dataset_path ./data -net googlenet -weights_path ./networks/weights/GoogLeNet.pt -layer_name conv1.conv -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -p0 0.5 -seed 0 -k 2

```


(Refer to the [One-Step](#one-step-sfi) table for common arguments).

* `-e_start`: Initial estimation error used to bootstrap the iterative procedure (e.g., 0.05).

* `-p0`: Initial proportion estimate used for sample size computation (e.g., 0.5).


## Output Understanding

After execution, the expected output contains a statistical summary of the SFI experiment. The output is organized as following:

### Statistical Estimation

```txt
[PROP/wald] K=2  FRcrit_avg=0.02657656  conf=0.95  steps=1  n=4113
```

- `FRcrit_avg` is the estimated average critical fault rate (proportion of injections that cause a critical failure).
- `conf` is the selected confidence level.
- `n` is the total number of performed injections.


```txt
half_norm=0.00491561  e_goal=0.00500000  FPC=off  DESIGN=WR  N_pop=15356895244512256
```

- `half_norm` is the half-width of the confidence interval (margin of error).
- `e_goal` is the target estimation error specified by the user.
- `FPC` indicates whether Finite Population Correction is applied.
- `DESIGN=WR` denotes sampling with replacement (WR) or without replacement (WOR).
- `N_pop` is the size of the theoretical injection population.

```txt
EP_control=wald  E_wald_final=0.00491561
Wald_CI(95%):   [0.02166096, 0.03149217]   half=0.00491561   se=0.00250796   FPC=off
```

This is the Wald confidence interval for the critical fault rate:

- [`lower`, `upper`] are the confidence bounds.
- `half` is the interval half-width.
- `se` is the standard error of the proportion estimator.

```txt
SampleStdDev_FRcrit_across_injections: s=0.15128179 (n=4113)
```

- `s` is the sample standard deviation across injections.
- `injections_used` is the number of injections effectively used for estimation.
- `pilot` corresponds to the number injections effectively used.

### Distributional Shifts

```txt
baseline_pred_dist=[0.0996, 0.103, 0.0992, 0.1022, 0.0957, 0.0979, 0.104, 0.0988, 0.098, 0.1016]
global_summary_over_injections: fault_pred_dist = [0.09778725990761002, 0.10981893994651107, 0.10106321419888159, 0.10119496717724288, 0.09512523705324581, 0.09779754437150498, 0.10271816192560175, 0.09663695599319232, 0.09801928033065889, 0.0998384390955507] Δmax = 0.007 KL = 0.000 TV = 0.009 H_baseline = 2.302 H_global = 2.302 ΔH = 0.000 BER = 0.0266 per_class = [0.02839097698843026, 0.019524170343145932, 0.024876130365560026, 0.02781167821184607, 0.027291705251412487, 0.02695283173733251, 0.027660653836802634, 0.02887580703427761, 0.026413760252459846, 0.02814056065748893] agree = 0.973 flip_asym = 0.447
```

- `baseline_pred_dist` is the prediction distribution without faults.
- `fault_pred_dist` is the global average prediction distribution across all injections.

The following metrics quantify distributional shifts:

- `Δmax`: maximum per-class probability shift.
- `KL`: Kullback–Leibler divergence.
- `TV`: Total Variation distance.
- `H_baseline`, `H_global`: entropy values.
- `ΔH`: entropy variation.
- `BER`: observed bit error rate.
- `per_class`: per-class critical fault rate.
- `agree`: agreement rate between fault-free and faulty predictions.
- `flip_asym`: asymmetry in class flips.


### Sequential Error Monitoring

```txt
[E_seq] n, E_wald
385,0.01652366
4113,0.00491561

[E_final] E_wald=0.00491561
```
Tracks the evolution of the Wald estimation error.


> **Note**: While the output structure is identical for iterative and one step modes, the **Iterative SMFI** could display multiple entries in the [E_seq] section. Each entry represents a refinement step where the tool dynamically recalculates the required sample size; this allows you to observe the estimation error evolve and decrease progressively until the e_goal is satisfied. In contrast, the **One-Step SMFI** will report only the final statistical snapshot of the single injection campaign.

### Vulnerability Analysis (Worst-case Injections)

```txt
Top-100 worst injections (proposed iter EP)
  1) Inj   2065 | FRcrit=0.930100 | maj=1@0.59 Δmax=0.483 KL=1.591 | inception4c.branch2.1.conv[(188, 38, 0, 0)] bit 30, inception5a.branch1.conv[(236, 597, 0, 0)] bit 6
  2) Inj    777 | FRcrit=0.924700 | maj=1@0.52 Δmax=0.414 KL=1.573 | inception4c.branch2.1.conv[(152, 40, 1, 0)] bit 30, inception4a.branch2.0.conv[(35, 280, 0, 0)] bit 0
  3) Inj   2050 | FRcrit=0.913300 | maj=4@0.40 Δmax=0.304 KL=1.025 | inception4b.branch2.0.conv[(28, 218, 0, 0)] bit 24, inception4d.branch2.1.conv[(128, 69, 0, 1)] bit 30

  ...
```
This section lists the combination of fault injections that produced the highest critical fault rate.  
For each injection, the output reports:

- Injection identifier.
- Observed critical fault rate.
- Majority class and its probability.
- Distribution shift metrics (`Δmax`, `KL`).
- Target layers, tensors coordinates, and flipped bits.

These entries highlight the most sensitive combinations of locations in the network.

# Acknowledgments

This study was carried out within the FAIR - Future Artificial Intelligence Research and received funding from the European Union Next-GenerationEU (PIANO NAZIONALE DI RIPRESA E RESILIENZA (PNRR) – MISSIONE 4 COMPONENTE 2, INVESTIMENTO 1.3 – D.D. 1555 11/10/2022, PE00000013). This manuscript reflects only the authors’ views and opinions, neither the European Union nor the European Commission can be considered responsible for them.

# Main Contributors

- Lorenzo Fezza (lorenzo.fezza@polito.it)
- Federica Terramagra (federica.terramagra@polito.it)
- Annachiara Ruospo (annachiara.ruospo@polito.it)
