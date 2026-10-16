# More Progressive Stages

This folder contains the numerical results and corresponding code for SPro-sieving-ISD with two, three, and four progressive jumps. 

## Environment

From the repository root, run:

```bash
cd more_progressive
python3 -m pip install -r reproducibility/requirements.txt
```

## Reproduce the released parameter sets

```bash
python3 reproduce.py
```

This reads the 36 final parameter sets from `reproducibility/final_parameters.json`, re-evaluates the constraints, and reproduces the reported worst-case time and memory exponents for one to four progressive jumps. 

## Reoptimization

```bash
python3 optimization.py
```

For each code rate in `0.01, ..., 0.99`, this script generates feasible random starts, runs SLSQP, and retains the feasible point with the smallest time exponent, using a base seed. It then reports the largest time exponent over the code-rate grid and the memory exponent of that same point. The search is a heuristic numerical optimization and it is not guaranteed to recover the released parameter sets or their displayed results, because different numerical libraries or convergence to another local optimum can yield slightly different results. In addition, The default all-rate search can take a substantial amount of time. 

Adding progressive jumps introduces additional intermediate weights, LSF parameters, syndrome restrictions, and list-size constraints. These coupled parameters make the numerical optimization substantially harder as the number of stages grows. Consequently, the reoptimization can return worse results as the number of jumps increases, and a short search can return a point worse than the released one, especially for three or four jumps.
