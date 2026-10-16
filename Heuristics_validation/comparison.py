"""Validate the occupancy model for the final fixed-guess pairing."""
import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np

from middleware import FixedGuessSieve
import misc
import theory_predict as theory


PARAMETER_CASES = [
    {"case": "n28_g_1", "n": 28, "w0": 6, "w": 8,
     "s1": 6, "s0": 12, "l": 14, "input_sizes": [28]},
    {"case": "n28_g_2", "n": 28, "w0": 6, "w": 8,
     "s1": 6, "s0": 14, "l": 16, "input_sizes": [14]},
    {"case": "n28_g_3", "n": 28, "w0": 6, "w": 8,
     "s1": 6, "s0": 15, "l": 17, "input_sizes": [7]},
    {"case": "n32_g_1", "n": 32, "w0": 6, "w": 8,
     "s1": 6, "s0": 13, "l": 15, "input_sizes": [34]},
    {"case": "n32_g_2", "n": 32, "w0": 6, "w": 8,
     "s1": 6, "s0": 15, "l": 17, "input_sizes": [18]},
    {"case": "n32_g_4", "n": 32, "w0": 6, "w": 8,
     "s1": 6, "s0": 16, "l": 18, "input_sizes": [9]},
]


def vector_from_positions(n, positions):
    value = np.zeros(n, dtype=np.int8)
    value[list(positions)] = 1
    return value


def vector_to_int(vector):
    return sum(int(bit) << index for index, bit in enumerate(vector))


def syndrome_of(vector, matrix):
    return (matrix @ vector) & 1


def enumerate_fixed_guess_sets(parameter, matrix, syndrome, guess):
    n = parameter["n"]
    w0 = parameter["w0"]
    s1 = parameter["s1"]
    s0 = parameter["s0"]
    a = np.zeros(s0, dtype=np.int8)
    for bit in range(s0 - s1):
        a[s1 + bit] = (guess >> bit) & 1
    candidates0 = []
    candidates1 = []
    syndrome0 = syndrome[:s0]
    for positions in itertools.combinations(range(n), w0):
        vector = vector_from_positions(n, positions)
        partial = syndrome_of(vector, matrix[:s0])
        if np.array_equal(partial, a):
            candidates0.append(vector)
        if np.array_equal(partial, syndrome0 ^ a):
            candidates1.append(vector)
    return candidates0, candidates1


def enumerate_output_set(parameter, matrix, syndrome, candidates0, candidates1):
    result = {}
    representation_counts = {}
    for x in candidates0:
        for y in candidates1:
            z = x ^ y
            if int(z.sum()) != parameter["w"]:
                continue
            if np.array_equal(syndrome_of(z, matrix), syndrome):
                value = vector_to_int(z)
                result[value] = z
                representation_counts[value] = representation_counts.get(value, 0) + 1
    return result, representation_counts


def random_instance(parameter, rng):
    max_input_size = max(parameter["input_sizes"])
    for _ in range(1000):
        matrix = rng.integers(
            0, 2, size=(parameter["l"], parameter["n"]), dtype=np.int8
        )
        syndrome = rng.integers(0, 2, size=parameter["l"], dtype=np.int8)
        guess = int(rng.integers(0, 2 ** (parameter["s0"] - parameter["s1"])))
        candidates0, candidates1 = enumerate_fixed_guess_sets(
            parameter, matrix, syndrome, guess
        )
        if min(len(candidates0), len(candidates1)) < max_input_size:
            continue
        output_set, representation_counts = enumerate_output_set(
            parameter, matrix, syndrome, candidates0, candidates1
        )
        return (
            matrix, syndrome, guess, candidates0, candidates1,
            output_set, representation_counts
        )
    raise RuntimeError("Unable to construct a fixed-guess instance")


def choose_output_size(parameter, input_size, expected_set_size):
    expected_samples = theory.expected_found(
        parameter["n"], parameter["w0"], parameter["w"], input_size,
        parameter["l"] - parameter["s0"]
    )
    expected_distinct = theory.expected_unique(expected_samples, expected_set_size)
    return max(1, math.floor(expected_distinct / 2))


def run_experiments(instances, repetitions, seed, output_directory):
    rng = np.random.default_rng(seed)
    raw_rows = []
    for parameter in PARAMETER_CASES:
        g = theory.guess_count(
            parameter["n"], parameter["w0"], parameter["w"], parameter["s0"]
        )
        expected_set_size = theory.expected_solution_set(
            parameter["n"], parameter["w"], parameter["l"], g
        )
        for instance in range(instances):
            (matrix, syndrome, guess, candidates0, candidates1,
             output_set, representation_counts) = random_instance(parameter, rng)
            fixed_set_size = len(output_set)
            valid_pair_count = sum(representation_counts.values())
            for input_size in parameter["input_sizes"]:
                output_size = choose_output_size(
                    parameter, input_size, expected_set_size
                )
                for repetition in range(repetitions):
                    input0_indices = rng.choice(
                        len(candidates0), size=input_size, replace=False
                    )
                    input1_indices = rng.choice(
                        len(candidates1), size=input_size, replace=False
                    )
                    input0 = np.array([candidates0[index] for index in input0_indices])
                    input1 = np.array([candidates1[index] for index in input1_indices])
                    run_seed = int(rng.integers(1, 2 ** 63))
                    sieve = FixedGuessSieve(matrix, syndrome, run_seed)
                    row = sieve.run(
                        input0, input1, parameter["w"], output_size
                    )
                    output_values = row.pop("output_values")
                    assert row["found"] == row["ufound"] + row["collision"]
                    assert row["stored"] == (output_size if row["success"] else 0)
                    assert set(output_values).issubset(output_set)
                    row.update(parameter)
                    row.pop("input_sizes")
                    row.update({
                        "instance": instance,
                        "repetition": repetition,
                        "seed": run_seed,
                        "guess": guess,
                        "g": g,
                        "input_size": input_size,
                        "output_size": output_size,
                        "candidate_set0_size": len(candidates0),
                        "candidate_set1_size": len(candidates1),
                        "fixed_set_size": fixed_set_size,
                        "expected_set_size": expected_set_size,
                        "valid_pair_count": valid_pair_count,
                    })
                    raw_rows.append(row)
            print(
                f"{parameter['case']}: instance {instance + 1}/{instances}, "
                f"|A_r|={len(candidates0)}, |B_r|={len(candidates1)}, "
                f"|S_r|={fixed_set_size}, E|S_r|={expected_set_size:.2f}"
            )

    misc.write_csv(
        output_directory / "raw_results.csv", raw_rows, list(raw_rows[0])
    )
    return raw_rows


def read_raw_results(path):
    integer_fields = {
        "success", "tried", "found", "ufound", "collision", "removed",
        "stored", "n", "w0", "w", "s1", "s0", "l", "instance",
        "repetition", "seed", "guess", "g", "input_size", "output_size",
        "candidate_set0_size", "candidate_set1_size", "fixed_set_size",
        "valid_pair_count",
    }
    float_fields = {"expected_set_size"}
    with Path(path).open(newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for field in integer_fields:
            row[field] = int(row[field])
        for field in float_fields:
            row[field] = float(row[field])
    return rows


def summarize(raw_rows, output_directory):
    summary = []
    keys = sorted({(row["case"], row["input_size"]) for row in raw_rows})
    for case, input_size in keys:
        rows = [row for row in raw_rows
                if row["case"] == case and row["input_size"] == input_size]
        parameter = rows[0]
        found = np.array([row["found"] for row in rows], dtype=float)
        ufound = np.array([row["ufound"] for row in rows], dtype=float)
        collision = np.array([row["collision"] for row in rows], dtype=float)
        set_sizes = np.array([row["fixed_set_size"] for row in rows], dtype=float)
        found_theory = theory.expected_found(
            parameter["n"], parameter["w0"], parameter["w"], input_size,
            parameter["l"] - parameter["s0"]
        )
        found_exact = np.array([
            input_size ** 2 * row["valid_pair_count"]
            / (row["candidate_set0_size"] * row["candidate_set1_size"])
            for row in rows
        ])
        ufound_from_actual = np.array([
            theory.expected_unique(row["found"], row["fixed_set_size"])
            for row in rows
        ])
        ufound_from_expected = np.array([
            theory.expected_unique(row["found"], row["expected_set_size"])
            for row in rows
        ])
        successful = [row for row in rows if row["success"]]
        found_exact_mean = float(found_exact.mean())
        ufound_from_actual_mean = float(ufound_from_actual.mean())
        summary.append({
            "case": case,
            "g": parameter["g"],
            "input_size": input_size,
            "output_size": parameter["output_size"],
            "executions": len(rows),
            "successful_executions": len(successful),
            "execution_success_rate": len(successful) / len(rows),
            "fixed_set_size_mean": float(set_sizes.mean()),
            "fixed_set_size_std": float(set_sizes.std(ddof=1)),
            "expected_set_size": parameter["expected_set_size"],
            "found_mean": float(found.mean()),
            "found_std": float(found.std(ddof=1)),
            "found_theory": found_theory,
            "found_exact_mean": found_exact_mean,
            "found_relative_error_exact": float(
                (found.mean() - found_exact_mean) / found_exact_mean
            ),
            "ufound_mean": float(ufound.mean()),
            "ufound_std": float(ufound.std(ddof=1)),
            "ufound_from_actual_found": ufound_from_actual_mean,
            "distinct_excess_over_occupancy": float(
                ufound.mean() - ufound_from_actual_mean
            ),
            "ufound_from_expected_set": float(ufound_from_expected.mean()),
            "collision_mean": float(collision.mean()),
            "collision_theory_from_actual": float((found - ufound_from_actual).mean()),
            "collision_reduction_from_occupancy": float(
                (found - ufound_from_actual).mean() - collision.mean()
            ),
            "collision_theory_from_expected_set": float(
                (found - ufound_from_expected).mean()
            ),
        })
    misc.write_csv(output_directory / "summary.csv", summary, list(summary[0]))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--output", type=Path, default=Path("results_extended"))
    parser.add_argument("--summarize-only", action="store_true")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    if arguments.summarize_only:
        raw_rows = read_raw_results(arguments.output / "raw_results.csv")
    else:
        raw_rows = run_experiments(
            arguments.instances, arguments.repetitions, arguments.seed,
            arguments.output
        )
    summary = summarize(raw_rows, arguments.output)
    for row in summary:
        print(
            f"{row['case']} N={row['input_size']}: "
            f"found={row['found_mean']:.2f}/{row['found_exact_mean']:.2f}, "
            f"distinct={row['ufound_mean']:.2f}/"
            f"{row['ufound_from_actual_found']:.2f}"
        )


if __name__ == "__main__":
    main()
