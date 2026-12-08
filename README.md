# Bilevel Price–Flexibility Coordination (LBBD)

This repository contains the Python implementations and case study data associated with the paper:

**A Decomposition Algorithm for Bilevel Price–Flexibility Coordination Between a Distribution System Operator and Energy Communities with a Mixed-Integer Follower**

Fernando García-Muñoz, José Pablo Chaves-Ávila, and Matteo Tronci.

## Citation

If you use these implementations or case study data in your research, please cite the associated paper and the corresponding Zenodo release.

## Overview

The proposed framework coordinates flexibility between a medium-voltage distribution network operated by a distribution system operator (DSO) and multiple energy communities (ECs) connected to downstream low-voltage distribution networks.

The coordination problem is formulated as a bilevel optimization model and solved through a logic-based Benders decomposition (LBBD) algorithm that preserves the discrete operational decisions of the follower problems.

Three formulations are implemented:

- **LBBD:** Original logic-based Benders decomposition.
- **LBBD-I:** Scalable formulation based on a lossless DistFlow approximation at the EC level.
- **LBBD-II:** Scalable formulation incorporating piecewise McCormick relaxations of the bilinear price–flexibility terms.

## Repository Structure

### Case I

IEEE 13-bus medium-voltage distribution network with CIGRE 18-bus low-voltage energy communities.

| Python script | Formulation |
|---|---|
| `EC_MV_Stage4_2EC_Binivel_EXACT.py` | Original LBBD |
| `EC_MV_Stage4_2EC_Binivel_SOC.py` | LBBD-I |
| `EC_MV_Stage4_2EC_Binivel_McK.py` | LBBD-II |

The scripts implement the four-stage coordination framework, including baseline operation, flexibility assessment, bilevel coordination, and internal EC energy and flexibility allocation.

The number and location of participating ECs can be configured through `EC_IDS` and `EC_MV_BUS` at the beginning of each script.

### Case II

IEEE 33-bus medium-voltage distribution network with four candidate energy communities based on reduced IEEE European and CIGRE low-voltage distribution networks.

| Python script | Description |
|---|---|
| `EC_MV_4EC_SOC_15escenarios.py` | LBBD-I |
| `EC_MV_4EC_McK_15escenarios.py` | LBBD-II |
| `Run_15_Escenarios_V6.py` | Automated execution and comparison of EC configurations |

The execution script supports the 15 possible non-empty combinations of four ECs, resulting in up to 30 independent runs across both formulations.

## Input Data

Each case study folder includes the Excel input files containing:

- Distribution network topology and electrical parameters.
- Demand and photovoltaic generation profiles.
- Electricity purchasing and selling prices.
- Distributed energy resource capacities and operational parameters.

## Requirements

- Python 3
- NumPy
- pandas
- Pyomo
- openpyxl
- Gurobi Optimizer with a valid license

Python dependencies can be installed using:

```bash
pip install numpy pandas pyomo openpyxl
```

## Execution

Run the scripts from their corresponding case study directories.

### Case I

```bash
cd Case_I

python EC_MV_Stage4_2EC_Binivel_EXACT.py
python EC_MV_Stage4_2EC_Binivel_SOC.py
python EC_MV_Stage4_2EC_Binivel_McK.py
```

### Case II

```bash
cd Case_II

python Run_15_Escenarios_V6.py
```

The scenarios to be executed can be selected by modifying `SCENARIO_ORDER` in the execution script.

Individual formulations can also be selected using:

```bash
python Run_15_Escenarios_V6.py --alg Exacto
python Run_15_Escenarios_V6.py --alg McK
```

Here, `Exacto` and `McK` correspond to LBBD-I and LBBD-II, respectively.

## Results

The implementations export computational results in Excel format, including:

- Baseline EC operation.
- MV flexibility activation.
- Flexibility remuneration prices and quantities.
- Objective function values.
- Algorithm convergence history.
- Computational times.

Case I additionally exports the internal EC market allocation results.


