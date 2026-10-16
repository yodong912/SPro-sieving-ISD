"""
    python3 optimization.py

For each code rate, the script uses fixed-seed random starts and SLSQP restarts,
then reports the largest optimized time exponent and its memory exponent. The
one-jump model is read from the repository root, while the two- to four-jump
models are read from this directory. The default rate grid is 0.01,...,0.99.
"""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import random
import sys
import warnings

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "spro-mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent
DISTANCES = ("full-distance", "half-distance", "quarter-distance")
VARIANTS = ("sPRO-GJN", "sPRO-CH", "sPRO-RPC")
TOLERANCE = 1e-7


def load_model(jumps):
    path = (ROOT.parent / "SPro_sieving_ISD.ipynb" if jumps == 1
            else ROOT / f"SPro_sieving_ISD_{jumps}progressive.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    definitions = []
    allowed = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef,
               ast.Assign, ast.AnnAssign)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            definitions.extend(node for node in ast.parse("".join(cell["source"])).body
                               if isinstance(node, allowed))
    module = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    model = {"__name__": "spro_notebook", "__file__": str(path)}
    exec(compile(module, str(path), "exec"), model)
    return model


def rounded(value, digits=5):
    quantum = Decimal(1).scaleb(-digits)
    return format(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP),
                  f".{digits}f")


def target_weight(model, rate, distance):
    divisor = (1, 2, 4)[DISTANCES.index(distance)]
    return model["Hi"](1 - rate) / divisor


def set_problem(model, jumps, distance, variant, rate):
    weight = target_weight(model, rate, distance)
    settings = model["versions"][variant]
    constraints = model["set_env"](settings["sieve"], rate, weight, settings["constraints"])
    bounds = ([(0, 1 - rate), (0, weight)] + [(0, weight)] * jumps
              + [(0, 1 - rate)] * jumps + [(0, weight), (0, 1)] * (jumps + 1))
    return weight, constraints, bounds


def evaluate(model, constraints, bounds, point):
    if not all(math.isfinite(value) for value in point):
        return None
    if any(value < lower - TOLERANCE or value > upper + TOLERANCE
           for value, (lower, upper) in zip(point, bounds)):
        return None
    residuals = model["check_constraints"](constraints, point)
    if (not all(math.isfinite(value) for _, value in residuals)
            or not model["validity"](constraints, point)):
        return None
    time = float(model["time"](point))
    memory = float(model["memory"](point))
    if not (math.isfinite(time) and math.isfinite(memory)
            and -TOLERANCE <= time < 99 and -TOLERANCE <= memory < 99):
        return None
    fields = model["set_vars"]._fields
    return {"time": time, "memory": memory,
            "parameters": {field: float(value) for field, value in zip(fields, point)},
            "min_constraint": float(min(value for _, value in residuals))}


def random_start(model, jumps, variant, rate, weight, constraints, bounds, rng):
    fields = model["set_vars"]._fields
    for _ in range(10_000):
        lamda = rng.uniform(0, min(0.009, 1 - rate))
        pai = rng.uniform(0, min(0.009, rate + lamda, weight))
        parameters = {"lamda": lamda, "pai": pai}
        output_weight = pai
        for i in range(jumps):
            name = "deltapai" if i == 0 else f"deltapai{i}"
            parameters[name] = rng.uniform(0, output_weight / 2)
            output_weight = output_weight / 2 + parameters[name]
        syndrome = 0
        for i in range(jumps):
            syndrome = rng.uniform(syndrome, lamda)
            parameters[f"s{i}"] = syndrome
        partial = model["set_vars"](*(parameters.get(field, 0) for field in fields))
        weights = [model[f"p{i}"](partial) for i in range(1, jumps + 1)]
        input_weights = [weights[0]] + weights
        overlaps = [weights[0] / 2] + [
            parameters["deltapai" if jumps - i == 0 else f"deltapai{jumps - i}"]
            for i in range(1, jumps + 1)
        ]
        for i, (input_weight, overlap) in enumerate(zip(input_weights, overlaps)):
            vname = "v" if i == 0 else f"v{i}"
            aname = "alpha" if i == 0 else f"alpha{i}"
            parameters[vname] = rng.uniform(0, overlap)
            if variant == "sPRO-CH":
                lower = model["binomH"](overlap, parameters[vname])
                upper = model["binomH"](input_weight, parameters[vname])
                parameters[aname] = rng.uniform(lower, upper)
            else:
                parameters[aname] = rng.uniform(0, parameters[vname])
        point = [parameters[field] for field in fields]
        if evaluate(model, constraints, bounds, point) is not None:
            return point
    raise RuntimeError(f"could not generate a feasible start for {jumps} jumps, {variant}, R={rate}")


def rate_seed(seed, jumps, distance, variant, rate):
    return (seed + jumps * 1_000_000 + DISTANCES.index(distance) * 100_000
            + VARIANTS.index(variant) * 10_000 + round(rate * 100))


def optimize_rate(model, jumps, distance, variant, rate, previous, restarts, seed, maxiter):
    weight, constraints, bounds = set_problem(model, jumps, distance, variant, rate)
    current_seed = rate_seed(seed, jumps, distance, variant, rate)
    random.seed(current_seed)
    model["np"].random.seed(current_seed)
    rng = random.Random(current_seed)
    starts = []
    candidates = []
    if previous is not None:
        point = [previous["parameters"][field] for field in model["set_vars"]._fields]
        candidate = evaluate(model, constraints, bounds, point)
        if candidate is not None:
            starts.append(point)
            candidates.append(candidate)
    for _ in range(restarts):
        point = random_start(model, jumps, variant, rate, weight, constraints, bounds, rng)
        starts.append(point)
        candidates.append(evaluate(model, constraints, bounds, point))
    for point in starts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = model["opt"].minimize(
                    model["time"], point, method="SLSQP", bounds=bounds,
                    constraints=constraints, options={"ftol": 1e-9, "maxiter": maxiter})
                candidate = evaluate(model, constraints, bounds, result.x)
        except (ValueError, ZeroDivisionError, OverflowError, FloatingPointError):
            continue
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        raise RuntimeError(f"no feasible result for {jumps} jumps, {distance}, {variant}, R={rate}")
    return {"rate": rate, **min(candidates, key=lambda row: (row["time"], row["memory"]))}


def optimize(task):
    jumps, distance, variant, rates, restarts, seed, maxiter = task
    model = load_model(jumps)
    rows = []
    previous = None
    for rate in rates:
        best = optimize_rate(model, jumps, distance, variant, rate,
                             previous, restarts, seed, maxiter)
        rows.append(best)
        previous = best
    worst = max(rows, key=lambda row: row["time"])
    return {"distance": distance, "variant": variant, "progressive_jumps": jumps,
            "worst": worst}


def positive_integer(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6022)
    parser.add_argument("--restarts", type=positive_integer, default=20)
    parser.add_argument("--maxiter", type=positive_integer, default=2000)
    parser.add_argument("--workers", type=positive_integer, default=4)
    parser.add_argument("--digits", type=int, choices=range(5, 13), default=5)
    parser.add_argument("--jumps", type=int, nargs="+", choices=(1, 2, 3, 4),
                        default=[1, 2, 3, 4])
    parser.add_argument("--distances", nargs="+", choices=DISTANCES,
                        default=list(DISTANCES))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=list(VARIANTS))
    parser.add_argument("--rates", type=float, nargs="+",
                        help="optional subset of the 0.01,...,0.99 rate grid")
    parser.add_argument("--output", type=Path,
                        help="save unrounded final results and parameters")
    args = parser.parse_args()
    grid = [i / 100 for i in range(1, 100)]
    rates = sorted(set(args.rates)) if args.rates is not None else grid
    if not rates or any(rate not in grid for rate in rates):
        parser.error("rates must belong to the 0.01,...,0.99 grid")
    tasks = [(jumps, distance, variant, rates, args.restarts, args.seed, args.maxiter)
             for distance in DISTANCES if distance in args.distances
             for variant in VARIANTS if variant in args.variants
             for jumps in (1, 2, 3, 4) if jumps in args.jumps]
    if args.workers == 1:
        results = [optimize(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(optimize, tasks))
    for row in results:
        worst = row["worst"]
        print(f"{row['distance']:16} {row['variant']:8} jumps={row['progressive_jumps']} "
              f"rate={worst['rate']:.2f} time={rounded(worst['time'], args.digits)} "
              f"memory={rounded(worst['memory'], args.digits)}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
