"""Theoretical predictions corresponding to the fixed-guess experiment."""
import math


def pair_probability(n, input_weight, output_weight):
    overlap = (2 * input_weight - output_weight) // 2
    return (
        math.comb(input_weight, overlap)
        * math.comb(n - input_weight, input_weight - overlap)
        / math.comb(n, input_weight)
    )


def representation_count(n, half_weight, output_weight):
    return (
        math.comb(output_weight, output_weight // 2)
        * math.comb(n - output_weight, half_weight - output_weight // 2)
    )


def guess_count(n, half_weight, output_weight, s0):
    representations = representation_count(n, half_weight, output_weight)
    return max(1, math.ceil((2 ** s0) / representations))


def expected_solution_set(n, output_weight, l, guess_count_value):
    return math.comb(n, output_weight) / (2 ** l * guess_count_value)


def expected_found(n, input_weight, output_weight, input_size, new_rows):
    return (
        input_size ** 2
        * pair_probability(n, input_weight, output_weight)
        / (2 ** new_rows)
    )


def expected_unique(sample_count, set_size):
    if sample_count <= 0 or set_size <= 0:
        return 0.0
    if set_size == 1:
        return 1.0
    return set_size * (1.0 - math.exp(sample_count * math.log1p(-1.0 / set_size)))
