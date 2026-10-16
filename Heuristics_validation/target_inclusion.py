"""Test target-vector inclusion in the final fixed-guess output list."""
import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np

from comparison import (
    PARAMETER_CASES,
    choose_output_size,
    enumerate_fixed_guess_sets,
    enumerate_output_set,
    syndrome_of,
    vector_from_positions,
    vector_to_int,
)
from middleware import FixedGuessSieve
import misc
import theory_predict as theory


def fixed_target(parameter):
    return vector_from_positions(parameter["n"], range(parameter["w"]))


def enumerate_target_representations(parameter, target):
    support = np.flatnonzero(target)
    complement = np.flatnonzero(1 - target)
    inside_size = parameter["w"] // 2
    outside_size = parameter["w0"] - inside_size
    result = []
    for inside in itertools.combinations(support, inside_size):
        for outside in itertools.combinations(complement, outside_size):
            result.append(
                vector_from_positions(parameter["n"], inside + outside)
            )
    return result


def random_target_instance(parameter, target, representations, rng):
    max_input_size = max(parameter["input_sizes"])
    guess = 0
    target_value = vector_to_int(target)
    zero = np.zeros(parameter["s0"], dtype=np.int8)
    for _ in range(10000):
        matrix = rng.integers(
            0, 2, size=(parameter["l"], parameter["n"]), dtype=np.int8
        )
        compatible = [
            vector for vector in representations
            if np.array_equal(syndrome_of(vector, matrix[:parameter["s0"]]), zero)
        ]
        if not compatible:
            continue
        syndrome = syndrome_of(target, matrix)
        candidates0, candidates1 = enumerate_fixed_guess_sets(
            parameter, matrix, syndrome, guess
        )
        if min(len(candidates0), len(candidates1)) < max_input_size:
            continue
        output_set, representation_counts = enumerate_output_set(
            parameter, matrix, syndrome, candidates0, candidates1
        )
        assert target_value in output_set
        assert representation_counts[target_value] == len(compatible)
        candidate1_values = {vector_to_int(vector) for vector in candidates1}
        target_pairs = [
            (vector_to_int(vector), vector_to_int(vector ^ target))
            for vector in candidates0
            if vector_to_int(vector ^ target) in candidate1_values
        ]
        assert len(target_pairs) == len(compatible)
        return (
            matrix, syndrome, guess, candidates0, candidates1, output_set,
            representation_counts, target_pairs
        )
    raise RuntimeError("Unable to construct a target-compatible instance")


def run_experiments(instances, repetitions, seed, output_directory):
    rng = np.random.default_rng(seed)
    raw_rows = []
    representations_by_parameters = {}
    for parameter in PARAMETER_CASES:
        target = fixed_target(parameter)
        target_value = vector_to_int(target)
        representation_key = (
            parameter["n"], parameter["w0"], parameter["w"]
        )
        if representation_key not in representations_by_parameters:
            representations_by_parameters[representation_key] = (
                enumerate_target_representations(parameter, target)
            )
        representations = representations_by_parameters[representation_key]
        g = theory.guess_count(
            parameter["n"], parameter["w0"], parameter["w"], parameter["s0"]
        )
        expected_set_size = theory.expected_solution_set(
            parameter["n"], parameter["w"], parameter["l"], g
        )
        for instance in range(instances):
            (matrix, syndrome, guess, candidates0, candidates1, output_set,
             representation_counts, target_pairs) = random_target_instance(
                parameter, target, representations, rng
            )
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
                    input0_values = {vector_to_int(vector) for vector in input0}
                    input1_values = {vector_to_int(vector) for vector in input1}
                    target_generated = any(
                        left in input0_values and right in input1_values
                        for left, right in target_pairs
                    )
                    run_seed = int(rng.integers(1, 2 ** 63))
                    sieve = FixedGuessSieve(matrix, syndrome, run_seed)
                    row = sieve.run(
                        input0, input1, parameter["w"], output_size
                    )
                    output_values = row.pop("output_values")
                    target_stored = target_value in output_values
                    assert row["found"] == row["ufound"] + row["collision"]
                    assert row["stored"] == (output_size if row["success"] else 0)
                    assert set(output_values).issubset(output_set)
                    assert not target_stored or target_generated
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
                        "fixed_set_size": len(output_set),
                        "expected_set_size": expected_set_size,
                        "target_representation_count": len(target_pairs),
                        "target_generated": int(target_generated),
                        "target_stored": int(target_stored),
                    })
                    raw_rows.append(row)
            print(
                f"{parameter['case']}: instance {instance + 1}/{instances}, "
                f"|S_r|={len(output_set)}, "
                f"target representations={len(target_pairs)}"
            )
    misc.write_csv(
        output_directory / "target_raw_results.csv", raw_rows,
        list(raw_rows[0])
    )
    return raw_rows


def read_raw_results(path):
    integer_fields = {
        "success", "tried", "found", "ufound", "collision", "removed",
        "stored", "n", "w0", "w", "s1", "s0", "l", "instance",
        "repetition", "seed", "guess", "g", "input_size", "output_size",
        "candidate_set0_size", "candidate_set1_size", "fixed_set_size",
        "target_representation_count", "target_generated", "target_stored",
    }
    with Path(path).open(newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for field in integer_fields:
            row[field] = int(row[field])
        row["expected_set_size"] = float(row["expected_set_size"])
    return rows


def summarize(raw_rows, output_directory):
    summary = []
    keys = sorted({(row["case"], row["input_size"]) for row in raw_rows})
    for case, input_size in keys:
        rows = [
            row for row in raw_rows
            if row["case"] == case and row["input_size"] == input_size
        ]
        successful = [row for row in rows if row["success"]]
        target_hits = sum(row["target_stored"] for row in successful)
        target_probability = target_hits / len(successful) if successful else 0.0
        uniform_prediction = sum(
            row["output_size"] / row["fixed_set_size"] for row in successful
        ) / len(successful) if successful else 0.0
        clusters = []
        for instance in sorted({row["instance"] for row in rows}):
            instance_rows = [
                row for row in rows
                if row["instance"] == instance and row["success"]
            ]
            clusters.append({
                "successes": len(instance_rows),
                "hits": sum(row["target_stored"] for row in instance_rows),
                "prediction_sum": sum(
                    row["output_size"] / row["fixed_set_size"]
                    for row in instance_rows
                ),
            })
        cluster_count = len(clusters)
        gap = target_probability - uniform_prediction
        if cluster_count > 1 and successful:
            cluster_factor = cluster_count / (cluster_count - 1)
            target_standard_error = math.sqrt(
                cluster_factor * sum(
                    (
                        cluster["hits"]
                        - target_probability * cluster["successes"]
                    ) ** 2
                    for cluster in clusters
                )
            ) / len(successful)
            gap_standard_error = math.sqrt(
                cluster_factor * sum(
                    (
                        cluster["hits"] - cluster["prediction_sum"]
                        - gap * cluster["successes"]
                    ) ** 2
                    for cluster in clusters
                )
            ) / len(successful)
            t_critical = 2.262 if cluster_count == 10 else 1.96
        elif successful:
            target_standard_error = math.sqrt(
                target_probability * (1 - target_probability)
                / len(successful)
            )
            gap_standard_error = target_standard_error
            t_critical = 1.96
        else:
            target_standard_error = 0.0
            gap_standard_error = 0.0
            t_critical = 0.0
        summary.append({
            "case": case,
            "g": rows[0]["g"],
            "input_size": input_size,
            "output_size": rows[0]["output_size"],
            "executions": len(rows),
            "successful_executions": len(successful),
            "execution_success_rate": len(successful) / len(rows),
            "target_representation_count_mean": float(np.mean([
                row["target_representation_count"] for row in rows
            ])),
            "target_generated_rate": float(np.mean([
                row["target_generated"] for row in rows
            ])),
            "target_inclusion_rate_given_success": target_probability,
            "target_inclusion_cluster_standard_error": target_standard_error,
            "uniform_subset_prediction": uniform_prediction,
            "ratio_to_uniform_subset_prediction": (
                target_probability / uniform_prediction
                if uniform_prediction else 0.0
            ),
            "target_minus_uniform_prediction": gap,
            "target_minus_uniform_ci_low": gap - t_critical * gap_standard_error,
            "target_minus_uniform_ci_high": gap + t_critical * gap_standard_error,
            "asymptotic_formula_value": min(
                1.0, rows[0]["output_size"] / rows[0]["expected_set_size"]
            ),
        })
    misc.write_csv(
        output_directory / "target_summary.csv", summary, list(summary[0])
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--output", type=Path, default=Path("results_extended"))
    parser.add_argument("--summarize-only", action="store_true")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    if arguments.summarize_only:
        raw_rows = read_raw_results(
            arguments.output / "target_raw_results.csv"
        )
    else:
        raw_rows = run_experiments(
            arguments.instances, arguments.repetitions, arguments.seed,
            arguments.output
        )
    summary = summarize(raw_rows, arguments.output)
    for row in summary:
        print(
            f"{row['case']} N={row['input_size']}: "
            f"target={row['target_inclusion_rate_given_success']:.4f}, "
            f"uniform={row['uniform_subset_prediction']:.4f}, "
            f"ratio={row['ratio_to_uniform_subset_prediction']:.3f}"
        )


if __name__ == "__main__":
    main()
