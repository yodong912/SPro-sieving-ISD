"""
    python3 reproduce.py

The script prints the worst-case time and memory exponents stored in
reproducibility/final_parameters.json after re-evaluating them and checking all constraints.
The one-jump model is read from the repository root, while the two- to
four-jump models are read from this directory.
"""

import ast
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "spro-mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "reproducibility" / "final_parameters.json"
DISTANCES = ("full-distance", "half-distance", "quarter-distance")
VARIANTS = ("sPRO-GJN", "sPRO-CH", "sPRO-RPC")
TOLERANCE = 1e-8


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


def rounded(value):
    return format(Decimal(str(value)).quantize(Decimal("0.00001"),
                                                rounding=ROUND_HALF_UP), ".5f")


def decoding_weight(model, rate, distance):
    divisor = (1, 2, 4)[DISTANCES.index(distance)]
    return model["Hi"](1 - rate) / divisor


def evaluate(model, jumps, distance, variant, reported):
    fields = model["set_vars"]._fields
    expected_fields = reported["parameters"].keys()
    if tuple(expected_fields) != fields:
        raise RuntimeError(f"parameter mismatch for {jumps}progressive_{distance}_{variant}")
    rate = reported["rate"]
    weight = decoding_weight(model, rate, distance)
    settings = model["versions"][variant]
    constraints = model["set_env"](settings["sieve"], rate, weight, settings["constraints"])
    point = model["set_vars"](*(reported["parameters"][field] for field in fields))
    residuals = model["check_constraints"](constraints, point)
    time = float(model["time"](point))
    memory = float(model["memory"](point))
    if (not model["validity"](constraints, point)
            or not all(math.isfinite(value) for _, value in residuals)
            or not math.isfinite(time) or not math.isfinite(memory)):
        raise RuntimeError(f"infeasible reported parameters for {jumps}progressive_{distance}_{variant}")
    if abs(time - reported["time"]) > TOLERANCE or abs(memory - reported["memory"]) > TOLERANCE:
        raise RuntimeError(f"reported result mismatch for {jumps}progressive_{distance}_{variant}")
    return rate, time, memory


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    models = {jumps: load_model(jumps) for jumps in range(1, 5)}
    for jumps in range(1, 5):
        for distance in DISTANCES:
            for variant in VARIANTS:
                key = f"{jumps}progressive_{distance}_{variant}"
                rate, time, memory = evaluate(models[jumps], jumps, distance, variant,
                                              data["results"][key])
                print(f"{distance:16} {variant:8} jumps={jumps} rate={rate:.2f} "
                      f"time={rounded(time)} memory={rounded(memory)}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
