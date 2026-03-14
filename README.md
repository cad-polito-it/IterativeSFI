# Fault Injection Tool for the Reliability Assessment of Deep Learning Algorithms

This is the code repository for the paper **An Effective Iterative Statistical Fault Injection Methodology for Deep Neural Networks**, published on IEEE Transactions on Computers ([project page](https://github.com/cad-polito-it/IterativeSFI), [ieee](https://ieeexplore.ieee.org/document/10985784)).


## Overview
**IterativeSFI** is an open-source software designed to test the resilience of deep learning algorithms against the occurrence of random-hardware faults. The intent of the framework is to execute advanced statistical fault injection analyses by extending the available and known fault models in the literature.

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

The framework provides two main execution modes for conducting statistical fault injection (SFI) campaigns:

* **One-Step SFI** (`one_step_fi.py`): Executes a traditional fault injection campaign with a single-pass statistical evaluation.
* **Iterative SFI** (`iterative_fi.py`): Executes the proposed iterative methodology, progressively refining the estimation and sampling size until the target error (`e_goal`) is reached.

You can run these Python scripts directly from the root directory using the command-line arguments detailed in the sections below.

> **Quick Start:** If you want to see the tool in action immediately, the `test/` folder contains ready-to-use sample bash scripts to evaluate the iterative and one-step approaches on GoogLeNet with an error of 1%, 0.1% and 0.01% and 99% of confidence. You can run it from the `IterativeSFI/` directory with the following command: `bash ./test/test.sh`

## Supported Datasets & Networks
To run an injection campaign, you must specify which dataset and network architecture you want to evaluate. Below are the currently supported options (use the exact names in the **Argument** columns when launching scripts):

| Dataset | Argument (`-dataset`) | Supported Networks | Argument (`-net`) |
| :--- | :--- | :--- | :--- |
| **MNIST** | `mnist` | Custom CNN and MLP | `mnist_cnn`, `mnist_mlp` |
| **CIFAR-10** | `cifar10` | GoogLeNet | `googlenet` |
| **Banknote** | `banknote` | Custom MLP | `banknote_mlp` |

## Networkwise vs. Layerwise Injection

Before running a campaign, it's important to understand how to target specific parts of your network using the optional `-layer_name` argument:

* **Networkwise Injection**: To inject faults across the entire network randomly, you must not set `-layer_name` parameter.

* **Layerwise Injection**: To target a specific layer, pass its exact name (e.g., `-layer_name conv1`).

**How do I know the layer names?** If you are unsure of the internal layer names of a specific network, you can extract them using our utility script:

```bash
python3 utils/extract_layers.py -weights_path ./networks/weights/best_mnist_cnn.pt
```

## Running Campaigns



### One step SFI

To run the **One step SFI** run the following command using the proper arguments:

**1. Networkwise:**

```bash

python3 one_step_fi.py -dataset mnist -dataset_path ./data -net mnist_cnn -weights_path ./networks/weights/best_mnist_cnn.pt -results_path ./results -e_goal 0.01 -conf 0.99 -p 0.5 -seed 0

```

**2. Layerwise:**

```bash

python3 one_step_fi.py -dataset mnist -dataset_path ./data -net mnist_cnn -weights_path ./networks/weights/best_mnist_cnn.pt -layer_name conv1 -results_path ./results -e_goal 0.01 -conf 0.99 -p 0.5 -seed 0

```

| Argument | Description | Example |
| :--- | :--- | :--- |
| `-dataset` | **Dataset Name**<br>See [Supported Datasets & Networks](#supported-datasets--networks) | `mnist` |
| `-net` | **Network Architecture**<br>Architecture to be loaded | `mnist_cnn` |
| `-layer_name` | <kbd>Optional</kbd> **Target Layer**<br>If omitted, injections are performed on the entire network.*<br>See [Networkwise vs. Layerwise Injection](#networkwise-vs-layerwise-injection)  | `conv1` |
| `-dataset_path` | **Dataset Root**<br>Path to the dataset directory | `./data` |
| `-weights_path` | **Model Weights**<br>Path to the pretrained `.pt` file | `./weights/best.pt` |
| `-results_path` | **Output Directory**<br>Where results will be saved | `./results` |
| `-e_goal` | **Target Error**<br>Estimation goal for SFI procedure | `0.01` |
| `-conf` | **Confidence Level**<br>Required level for estimation | `0.99` |
| `-p` | **Sampling Probability**<br>Parameter for the sampling process | `0.5` |
| `-seed` | **Random Seed**<br>For reproducibility | `0` |

### Iterative SFI

To run the proposed **Iterative SFI** campaign, use the `iterative_fi.py` script. The setup is almost identical to **One-Step SFI**, with the addition of a starting error (`-e_start`) and an initial proportion estimate (`-p0`, which replaces the argument `-p`):


**1. Networkwise:**

```bash

python3 iterative_fi.py -dataset mnist -dataset_path ./data -net mnist_cnn -weights_path ./networks/weights/best_mnist_cnn.pt -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -p0 0.5 -seed 0

```

**2. Layerwise:**

```bash

python3 iterative_fi.py -dataset mnist -dataset_path ./data -net mnist_cnn -weights_path ./networks/weights/best_mnist_cnn.pt -layer_name conv1 -results_path ./results -e_start 0.05 -e_goal 0.01 -conf 0.99 -p0 0.5 -seed 0

```

(Refer to the [One-Step](#one-step-sfi) table for common arguments).

* `-e_start`: Initial estimation error used to bootstrap the iterative procedure (e.g., 0.05).

* `-p0`: Initial proportion estimate used for sample size computation (e.g., 0.5).


## Output Understanding

After execution, the expected output contains a statistical summary of the SFI experiment. The output is organized as following:

### Statistical Estimation

```txt
[PROP/wald] K=1  FRcrit_avg=0.00275632  conf=0.99  n=16590
```

- `FRcrit_avg` is the estimated average critical fault rate (proportion of injections that cause a critical failure).
- `conf` is the selected confidence level.
- `n` is the total number of performed injections.


```txt
half_norm=0.00104855  e_goal=0.01000000  FPC=off  DESIGN=WR  N_pop=54420480
```

- `half_norm` is the half-width of the confidence interval (margin of error).
- `e_goal` is the target estimation error specified by the user.
- `FPC` indicates whether Finite Population Correction is applied.
- `DESIGN=WR` denotes sampling with replacement (WR) or without replacement (WOR).
- `N_pop` is the size of the theoretical injection population.

```txt
EP_control=wald  E_wald_final=0.00104855
Wald_CI(99%):   [0.00170777, 0.00380487]   half=0.00104855   se=0.00040705   FPC=off
```

This is the Wald confidence interval for the critical fault rate:

- [`lower`, `upper`] are the confidence bounds.
- `half` is the interval half-width.
- `se` is the standard error of the proportion estimator.

```txt
SampleStdDev_FRcrit_across_injections: s=0.03727662 (n=16590)
injections_used=16590  pilot=16590
```

- `s` is the sample standard deviation across injections.
- `injections_used` is the number of injections effectively used for estimation.
- `pilot` corresponds to the number injections effectively used.

### Distributional Shifts

```txt
baseline_pred_dist=[0.098, 0.114, 0.1037, 0.1014, 0.0988, 0.0897, 0.0952, 0.1026, 0.0969, 0.0997]
global_summary_over_injections: fault_pred_dist = [0.09789007836045811, 0.11411031946955998, 0.10371057866184448, 0.10130705244122966, 0.09897595539481616, 0.08965216395418928, 0.09511476190476191, 0.10269871609403255, 0.09700842073538277, 0.09953195298372514] Δmax = 0.000 KL = 0.000 TV = 0.001 H_baseline = 2.301 H_global = 2.301 ΔH = 0.000 BER = 0.0028 per_class = [0.0028305716499981547, 0.0022834512441441157, 0.0029156879601809596, 0.002686737691606241, 0.0026857552840231056, 0.002951973727978131, 0.0026365609534953222, 0.0027104799034623596, 0.0029540841430953906, 0.0029922800347999996] agree = 0.997 flip_asym = 0.230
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
16590,0.00104855

[E_final] E_wald=0.00104855
```
Tracks the evolution of the Wald estimation error. 

**Note:** In Iterative SFI, you will probably see multiple lines, showing how the error progressively decreases until it reaches your `e_goal`.

### Vulnerability Analysis (Worst-case Injections)

```txt
Top-100 worst injections
  1) Inj   9108 | FRcrit=0.913400 | maj=3@0.39 Δmax=0.290 KL=0.806 | conv3 [25, 27, 2, 2] bit 30
  2) Inj  15104 | FRcrit=0.910500 | maj=3@0.63 Δmax=0.528 KL=1.342 | conv3 [44, 43, 2, 2] bit 30
  3) Inj   1069 | FRcrit=0.903100 | maj=8@1.00 Δmax=0.903 KL=2.334 | conv2 [45, 24, 2, 0] bit 30
  ...
```
This section lists the injections that produced the highest critical fault rate.  
For each injection, the output reports:

- Injection identifier.
- Observed critical fault rate.
- Majority class and its probability.
- Distribution shift metrics (`Δmax`, `KL`).
- Target layer, tensor coordinates, and flipped bit.

These entries highlight the most sensitive locations in the network.


**Note**: While the output structure is identical for both modes, the **Iterative SFI** could display multiple entries in the [E_seq] section. Each entry represents a refinement step where the tool dynamically recalculates the required sample size; this allows you to observe the estimation error evolve and decrease progressively until the e_goal is satisfied. In contrast, the **One-Step SFI** will report only the final statistical snapshot of the single injection campaign.

# Acknowledgments

This study was carried out within the FAIR - Future Artificial Intelligence Research and received funding from the European Union Next-GenerationEU (PIANO NAZIONALE DI RIPRESA E RESILIENZA (PNRR) – MISSIONE 4 COMPONENTE 2, INVESTIMENTO 1.3 – D.D. 1555 11/10/2022, PE00000013). This manuscript reflects only the authors’ views and opinions, neither the European Union nor the European Commission can be considered responsible for them.

# Main Contributors

- Annachiara Ruospo (annachiara.ruospo@polito.it)
- Lorenzo Fezza (lorenzo.fezza@polito.it)
- Federica Terramagra (federica.terramagra@polito.it)
