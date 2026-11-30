"""Stand-in for BMsemi's vendored chip model (only for the A4 mutation tests in tests/test_bmsemi.py): the arithmetic of a crossbar with
two 4-bit cells per INT8 weight and bit-serial INT8 inputs."""


class ToyChip:
    def __init__(self, cell_bits=4, input_bits=8):
        self.cell_bits, self.input_bits = cell_bits, input_bits

    def cells(self, w):
        u = int(w) + 128
        return u >> self.cell_bits, u & ((1 << self.cell_bits) - 1)

    def run(self, weights, vec):
        cols = len(weights[0])
        out = []
        for c in range(cols):
            total = 0
            for b in range(self.input_bits):
                partial = 0
                for r, x in enumerate(vec):
                    if (int(x) & 0xFF) >> b & 1:
                        hi, lo = self.cells(weights[r][c])
                        partial += (hi << self.cell_bits) + lo - 128
                total += -(partial << b) if b == self.input_bits - 1 else partial << b
            out.append(float(total))
        return out
