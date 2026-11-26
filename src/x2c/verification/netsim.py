"""
Cycle-accurate simulation of a Yosys gate netlist in Python, so clocked designs (registers, memories) can be checked with
nothing but Yosys (yowasp-yosys from pip) and NumPy.

How: Yosys lowers the design to single-bit gates and plain rising-edge flip-flops (`proc; flatten; memory; async2sync;
techmap; dffunmap`), writes it as JSON, and this module evaluates those gates for many test sequences at once
(one NumPy bool per sequence per wire bit). Each cycle: apply the inputs, the clock rises (every flop takes its D),
then the outputs are read with that cycle's inputs still applied.

ML analogy: the netlist is a static computation graph; each cycle is one forward pass, and the flip-flops are the
recurrent state carried to the next step (like an RNN's hidden state).
Evidence level: Yosys gate-level netlist simulated in Python (NOT nextpnr, NOT the configured fabric, NOT silicon).
"""
import json

import numpy as np

LOWER = "proc; flatten; memory; opt -fast; async2sync; techmap; opt -fast; dffunmap; opt_clean"

_UNARY = {"$_NOT_": lambda a: ~a, "$_BUF_": lambda a: a}
_BINARY = {"$_AND_": lambda a, b: a & b, "$_OR_": lambda a, b: a | b, "$_XOR_": lambda a, b: a ^ b,
           "$_NAND_": lambda a, b: ~(a & b), "$_NOR_": lambda a, b: ~(a | b), "$_XNOR_": lambda a, b: ~(a ^ b),
           "$_ANDNOT_": lambda a, b: a & ~b, "$_ORNOT_": lambda a, b: a | ~b}
FLOPS = ("$_DFF_P_", "$_DFF_N_")
LATCHES = ("$_DLATCH", "$_SR_", "$_DFFSR", "$_DLATCHSR", "$_ALDFF", "$_DFFE", "$_SDFF", "$_DFF_")


class NetlistError(ValueError):
    """The netlist uses something this simulator does not model (a latch, a second clock, an unknown cell)."""


class Netlist:
    def __init__(self, netlist_json, top, clock="clk"):
        mod = json.loads(netlist_json)["modules"][top] if isinstance(netlist_json, str) else netlist_json["modules"][top]
        self.ports = {n: (p["direction"], p["bits"]) for n, p in mod["ports"].items()}
        self.clock_bit = self.ports[clock][1][0] if clock in self.ports else None
        self.gates, self.flops = [], []
        for name, c in mod["cells"].items():
            t, con = c["type"], c["connections"]
            if t == "$_DFF_P_":
                if self.clock_bit is None or con["C"][0] != self.clock_bit:
                    raise NetlistError(f"flip-flop {name} is not clocked by the '{clock}' input")
                self.flops.append((con["D"][0], con["Q"][0]))
            elif t == "$_DFF_N_":
                raise NetlistError(f"flip-flop {name} is clocked on the falling edge; use posedge {clock} only")
            elif t in _UNARY:
                self.gates.append((t, (con["A"][0],), con["Y"][0]))
            elif t in _BINARY:
                self.gates.append((t, (con["A"][0], con["B"][0]), con["Y"][0]))
            elif t == "$_MUX_":
                self.gates.append((t, (con["A"][0], con["B"][0], con["S"][0]), con["Y"][0]))
            elif t == "$_FF_":
                raise NetlistError(f"{name} stores a value without the '{clock}' edge (a latch, e.g. an always @(*) that "
                                   "does not assign in every branch); every register must be clocked by posedge clk")
            elif t == "$scopeinfo":
                continue                                         # hierarchy metadata kept by `flatten`: no logic
            elif t.startswith(LATCHES):
                raise NetlistError(f"{name} is a {t}: latches and asynchronous set/reset flops are not allowed")
            else:
                raise NetlistError(f"cell {name} has type {t}, which the simulator does not model")
        self.gates = self._topo(self.gates, {q for _, q in self.flops})

    @staticmethod
    def _topo(gates, state_bits):
        """Order the gates so every gate comes after the gates driving its inputs (a combinational loop is an error)."""
        driver = {y: i for i, (_, _, y) in enumerate(gates)}
        order, mark = [], [0] * len(gates)
        for start in range(len(gates)):
            stack = [(start, False)]
            while stack:
                i, done = stack.pop()
                if done:
                    if mark[i] != 2:
                        mark[i] = 2
                        order.append(gates[i])
                    continue
                if mark[i] == 2:
                    continue
                if mark[i] == 1:
                    raise NetlistError("combinational loop in the design")
                mark[i] = 1
                stack.append((i, True))
                for b in gates[i][1]:
                    j = driver.get(b) if isinstance(b, int) and b not in state_bits else None
                    if j is not None and mark[j] != 2:
                        if mark[j] == 1:
                            raise NetlistError("combinational loop in the design")
                        stack.append((j, False))
        return order

    def _eval(self, val):
        for t, ins, y in self.gates:
            a = [val[b] if isinstance(b, int) else self._const(b, val) for b in ins]
            if t == "$_MUX_":
                val[y] = np.where(a[2], a[1], a[0])
            elif t in _BINARY:
                val[y] = _BINARY[t](a[0], a[1])
            else:
                val[y] = _UNARY[t](a[0])

    @staticmethod
    def _const(b, val):
        n = len(next(iter(val.values()))) if val else 1
        if b == "1":
            return np.ones(n, dtype=bool)
        return np.zeros(n, dtype=bool)                       # "0", and undriven "x"/"z" read as 0

    def run(self, inputs, cycles, lanes, init_seed=0, clocked=True):
        """inputs: {port: int array [cycles, lanes]} (two's complement for signed). Flops start at random values (so a
        design that forgets its reset is caught). Returns {output port: int array [cycles, lanes]} (unsigned bit
        patterns), read after each rising edge with that cycle's inputs still applied (combinational designs: no edge)."""
        rng = np.random.default_rng(init_seed)
        val = {}
        state = {q: rng.integers(0, 2, lanes).astype(bool) for _, q in self.flops}
        outs = {n: np.zeros((cycles, lanes), dtype=np.int64) for n, (d, _) in self.ports.items() if d == "output"}
        for t in range(cycles):
            for n, (d, bits) in self.ports.items():
                if d != "input" or (self.clock_bit is not None and bits == [self.clock_bit]):
                    continue
                word = np.asarray(inputs[n][t], dtype=np.int64)
                for i, b in enumerate(bits):
                    if isinstance(b, int):
                        val[b] = ((word >> i) & 1).astype(bool)
            if clocked and self.flops:
                val.update(state)
                self._eval(val)                              # settle with the old state, then the clock rises
                state = {q: val[d].copy() if isinstance(d, int) else self._const(d, val) for d, q in self.flops}
            val.update(state)
            self._eval(val)
            for n in outs:
                word = np.zeros(lanes, dtype=np.int64)
                for i, b in enumerate(self.ports[n][1]):
                    bit = val[b] if isinstance(b, int) else self._const(b, val)
                    word |= bit.astype(np.int64) << i
                outs[n][t] = word
        return outs
