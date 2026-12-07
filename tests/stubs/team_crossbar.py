"""Stand-in for the team's Neuromorphic_X1 CrossbarArray: the same public API (sizes from the constructor, integer
(input_size, output_size // 2) weights, uint8 input vector, output_size results of which the first half are signed),
a different geometry (16 x 6 signed) and chatty prints, like theirs. X2C_STUB_BUG=1 adds 1 to every result."""
import os

import numpy as np


class CrossbarArray:
    def __init__(self, input_size=16, output_size=12):
        self.input_size, self.output_size = input_size, output_size
        print("[CrossbarArray] created")

    def program_weights(self, weight_matrix):
        w = np.asarray(weight_matrix)
        assert w.shape == (self.input_size, self.output_size // 2) and np.issubdtype(w.dtype, np.integer)
        self.w = w.astype(np.int64)
        print("[PROGRAM] done")

    def compute(self, input_vector):
        x = np.asarray(input_vector, dtype=np.int64)
        assert x.shape == (self.input_size,) and x.min() >= 0 and x.max() <= 255
        out = np.zeros(self.output_size, dtype=np.int64)
        out[:self.output_size // 2] = x @ self.w + (1 if os.environ.get("X2C_STUB_BUG") else 0)
        return out
