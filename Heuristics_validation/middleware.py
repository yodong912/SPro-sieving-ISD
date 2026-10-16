"""Python wrapper for fixedguesslib.cpp."""
import ctypes
from math import ceil
from pathlib import Path

import numpy as np


def _char_ptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_char))


def _long_ptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_long))


def _ulong_ptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_ulong))


class FixedGuessSieve:
    def __init__(self, matrix, syndrome, seed):
        rows, n = matrix.shape
        nmax = 64 * int(ceil(n / 64.0))
        library = Path(__file__).resolve().parent / "bin" / f"fixedguesslib-{nmax}.so"
        self.n = n
        self.lib = ctypes.cdll.LoadLibrary(str(library))
        matrix = np.ascontiguousarray(matrix, dtype=np.int8)
        syndrome = np.ascontiguousarray(syndrome, dtype=np.int8)
        self.lib._setup(
            ctypes.c_ulong(n), ctypes.c_ulong(rows), _char_ptr(matrix),
            _char_ptr(syndrome), ctypes.c_ulong(seed)
        )

    def run(self, input0, input1, output_weight, output_size):
        input0 = np.ascontiguousarray(input0, dtype=np.int8)
        input1 = np.ascontiguousarray(input1, dtype=np.int8)
        input_size = len(input0)
        stats = np.zeros(7, dtype=np.int64)
        output_values = np.zeros(input_size * input_size, dtype=np.uint64)
        self.lib._run(
            _char_ptr(input0), _char_ptr(input1), ctypes.c_ulong(input_size),
            ctypes.c_ulong(output_weight), ctypes.c_ulong(output_size),
            _long_ptr(stats), _ulong_ptr(output_values)
        )
        fields = [
            "success", "tried", "found", "ufound", "collision", "removed",
            "stored",
        ]
        result = dict(zip(fields, map(int, stats)))
        result["output_values"] = [
            int(value) for value in output_values[:result["stored"]]
        ]
        return result
