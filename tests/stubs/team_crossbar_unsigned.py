"""Stand-in for the older unsigned crossbar in Neuromorphic_X1 Benchmarking/Neuromorphic_complier: (input_size,
output_size) weights >= 0, results x @ W, no signed columns."""
import numpy as np


class CrossbarArray:
    def __init__(self, input_size=8, output_size=8):
        self.input_size, self.output_size = input_size, output_size
        self.weights = np.zeros((input_size, output_size))

    def program_weights(self, weight_matrix):
        if weight_matrix.shape != (self.input_size, self.output_size):
            raise ValueError("Weight matrix size mismatch.")
        self.weights = weight_matrix

    def compute(self, input_vector):
        if len(input_vector) != self.input_size:
            raise ValueError("Input vector size mismatch.")
        return np.dot(input_vector, self.weights)
