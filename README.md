# SPro-sieving-ISD

This repository provides numerical optimization code, related data, and plotting scripts for the paper **Towards the Asymptotic Analysis of Progressive Sieving-Style Information-Set Decoding**.

The repository includes the following SPro_sieving_ISD variants:

- `sPRO-GJN`
- `sPRO-CH` / `sPRO-CH-OPT`
- `sPRO-RPC` / `sPRO-RPC-OPT`

## Repository Structure

```text
.
├── SPro_sieving_ISD.ipynb       # SPro-sieving-ISD
├── SPro_sievingISD_OPT.ipynb    # SPro-sieving-ISD-OPT
├── Heuristics_validation/        # Heuristics validation
└── data_and_figure/
    ├── full-distance/            # Full-distance decoding data and plotting scripts
    ├── half-distance/            # Half-distance decoding data
    ├── quarter-distance/         # Quarter-distance decoding data
    └── memory-optimized/         # Comparison data and plotting scripts for memory-optimized variants
```

## Environment Setup

Python 3.10 or later is recommended. Create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install numpy scipy matplotlib progressbar2 notebook
```

The `import progressbar` statement in the code is provided by the `progressbar2` package.
The occupancy experiments additionally require GNU Make and a C++14 compiler.

## Using the Notebooks

Start Jupyter:

```bash
jupyter notebook
```

## Heuristics validation

The experiments in `Heuristics_validation/` follow the quadratic-sieve implementation used in Section 6.2 of DEEK24. For a fixed guess, they sample the two weight-$\hat\omega_0$ input lists independently and uniformly from the two sets determined by that guess. The experiments compare the numbers of generated, distinct, and colliding final vectors with the occupancy prediction on $\mathcal S_{\mathbf r}$.

Build the C++ library and run the occupancy experiment reported in Table E.1:

```bash
cd Heuristics_validation
make LENGTH=64
python3 comparison.py \
  --instances 10 \
  --repetitions 100 \
  --output results_extended
```

Run the experiment reported in Table E.2:

```bash
python3 target_inclusion.py \
  --instances 10 \
  --repetitions 1000 \
  --output results_extended
```

Regenerate the summaries from the existing raw CSV files without rerunning the experiments:

```bash
python3 comparison.py --output results_extended --summarize-only
python3 target_inclusion.py --output results_extended --summarize-only
```

The reported CSV files, tables, and a description of the results are in
`Heuristics_validation/results_extended/`.

## Reproducing the Figures

```bash
python3 data_and_figure/full-distance/plot_full_distance.py
python3 data_and_figure/memory-optimized/plot_opt_compare.py
```
