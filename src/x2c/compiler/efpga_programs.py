"""Operations that take the eFPGA many commands: softmax, top-k, and what a model computes from an index.

No circuit of their own: each is a program of commands that x2_engine3's operations unit has anyway (compiler/efpga.COMMANDS). Those
that add up (softmax, topk) need agent A2's circuit matmul8 in the unit's slot; until it is there they wait for it.
Around the unit is only the memory. It sends bytes and keeps the bytes that come back; it decides and computes nothing: the commands
are always the same ones, whatever the values are, and an answer is used as a byte to send or as a place in a list.

Unit runs a program exactly as the circuit does, command by command. The same program runs on the simulated chip
(verification/chip_run), and its text goes into efpga_numbers.json for the people who drive the pins. efpga.run computes the same for
whole tensors at once; tests/test_efpga.py compares the two, and the Verilog with Unit."""
import numpy as np

from x2c.compiler import efpga as F

ZERO, ONE = 128, 129                    # in a program a byte b sent to MAC stands for b - 128 (zero points za = zb = -128)
SAME = list(range(256))                 # the table that changes nothing
FITS = [ONE if at == 128 else ZERO for at in range(256)]       # FIN's result 0 (the byte -128) -> 1, everything above -> 0
EXP_BITS, S_BITS = 30, 52               # exp(0) = 2^30, S x M = 2^52 (both less for rows of more than 511 values: softmax_numbers)


def four(v):
    """A 32-bit number as the 4 bytes that go over the pins, low byte first."""
    return [int(v) >> 8 * i & 255 for i in range(4)]


class Unit:
    """The operations unit, one method per command. Bytes are 0..255, as on the pins. send(word, answer) hears every command: the word
    for the replay test bench, and what the bench must read (None: nothing is read)."""

    def __init__(self, send=None):
        self.send = send or (lambda word, answer: None)
        self.mem, self.c, self.m, self.e = [0] * 256, [[0] * 4 for _ in range(16)], [[0] * 4 for _ in range(16)], [0] * 32
        self.x, self.total, self.commands, self.clocks, self.late = 0, 0, 0, 0, False

    def _do(self, code, arg=0, data=None, answer=None, busy=0):
        read = F.NOTHING if answer is None else F.FOUR_BYTES if isinstance(answer, list) else F.ONE_BYTE
        self.send(F.word(code, arg, data, read=read), None if answer is None else int(F.wrap32(sum(b << 8 * i for i, b in enumerate(answer)))) if isinstance(answer, list) else _signed(answer))
        self.commands += 1
        self.clocks += 1 + (data is not None) + busy + (self.late and code == F.SUM)        # SUM waits for the last product
        self.late = code in (F.MAC, F.MAC1)
        return answer

    def _pass(self, s, k, c=None):
        number = lambda b: b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24                                    # noqa: E731
        return int(F.one_pass(s, int(F.wrap32(number(self.c[k]))) if c is None else c, number(self.m[k]), self.e[k], bool(self.e[F.ONCE])))

    def _out(self, t):
        self.x = min(max(_signed(self.e[F.ZO]) + t, -128), 127) & 255
        return self.mem[self.x]

    def table(self, t):
        """256 TAB commands."""
        for at, byte in enumerate(t):
            self.TAB(at, byte)

    def load(self, command, k, number):
        """A 32-bit number into c[k] or M[k]: 4 commands. number: its 4 bytes."""
        for i, byte in enumerate(number):
            command(k, i, byte)

    def TAB(self, at, byte):
        self.mem[at] = byte
        self._do(F.TAB, at, byte)

    def C(self, k, i, byte):
        self.c[k][i] = byte
        self._do(F.C, k << 2 | i, byte)

    def M(self, k, i, byte):
        self.m[k][i] = byte
        self._do(F.M, k << 2 | i, byte)

    def E(self, at, value):
        self.e[at] = value
        self._do(F.E, at, value)

    def FIN(self, k):
        """The finished value of c[k]. (The crossbars' sum that is added is 0: CLEAR came before.)"""
        return self._do(F.FIN, k, answer=self._out(self._pass(0, k)), busy=F.clocks(self.e[k]))

    def SUM(self, k):
        """The 4 bytes of (the sum of MAC + c[k])."""
        number = lambda b: b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24                                    # noqa: E731
        return self._do(F.SUM, k | 16, answer=four(F.wrap32(self.total + number(self.c[k]))), busy=5)

    def SUB(self, a, b):
        """a - b, with the numbers of setup(): the byte a - b - 128, then the table."""
        t0, t1 = self._pass(_signed(a) << 20, 0), self._pass(_signed(b) << 20, 1)
        self.c[2] = four(t0)                                                                             # the circuit keeps it there
        return self._do(F.SUB, b, a, self._out(self._pass(-t1, 2, t0)), busy=F.clocks(self.e[:3], 3))

    def LUT(self, x):
        self.x = x
        return self._do(F.LUT, x, answer=self.mem[x], busy=1)

    def MAX1(self, x):
        self.x = x
        return self._do(F.MAX1, x, answer=self.mem[x], busy=1)

    def MAX(self, x):
        self.x = max(self.x, x, key=_signed)
        return self._do(F.MAX, x, answer=self.mem[self.x], busy=1)

    def MAC1(self, a, b):
        self.total = 0
        self.MAC(a, b, F.MAC1)

    def MAC(self, a, b, code=None):
        self.total = int(F.wrap32(self.total + (_signed(a) - _signed(self.e[F.ZA])) * (_signed(b) - _signed(self.e[F.ZB]))))
        self._do(F.MAC if code is None else code, b, a)


def _signed(byte):
    return byte - 256 if byte > 127 else byte


# ---------------------------------------------------------------- the programs (their text goes to the hardware team)
def setup(u):
    """Once before a softmax or a top-k, after CLEAR: numbers that stay as they are."""
    for at, value in ((F.ZO, 128), (F.ZA, 128), (F.ZB, 128), (F.ONCE, 1), (0, 0), (1, 0), (2, 18)):      # the byte 128 is -128
        u.E(at, value)
    for k in (0, 1, 2):
        u.load(u.M, k, four(1 << 30))
    for k in (0, 1):
        u.load(u.C, k, four(0))
    for bit in range(8):
        u.load(u.C, 8 + bit, four(1 << bit))


def softmax(u, x, p):
    """One row of a softmax. x: its bytes. Returns the bytes of the answer."""
    u.table(SAME)                                           # 1. the largest value
    for i, v in enumerate(x):
        largest = u.MAX(v) if i else u.MAX1(v)
    d = [u.SUB(largest, v) for v in x]                      # 2. how far each value is below it (the byte is d - 128)
    carry, s = four(128), []                                # 3. S = the sum of exp(-d), one byte after the other
    for plane in p["planes"]:
        u.table(plane)
        for i, v in enumerate(d):
            if i:
                u.MAC(u.LUT(v), ONE)
            else:
                u.MAC1(u.LUT(v), ONE)
        u.load(u.C, 5, carry)
        a = u.SUM(5)
        s, carry = [*s, a[0]], [*a[1:], 0]
    u.table(FITS)                                           # 4. M = 1 / S, bit by bit: the largest M with S x M < 2^(31 + e), plus 1
    u.load(u.C, 3, [*s[1:], carry[0]])                      #    (without S's lowest byte: S / 256, because the answer counts in 1/256)
    u.load(u.M, 3, four(0))
    u.E(3, p["e"] + 1)
    m = four(0)
    for i in (3, 2, 1, 0):
        u.MAC1(ZERO, ZERO)
        for bit in range(6 if i == 3 else 7, -1, -1):
            u.M(3, i, u.SUM(8 + bit)[0])                    #    try this bit
            u.MAC(u.FIN(3), (1 << bit) + ZERO & 255)        #    and keep it if it fits
        m[i] = u.SUM(0)[0]
        u.M(3, i, m[i])
    u.load(u.C, 6, m)
    u.MAC1(ONE, ONE)
    u.load(u.M, 3, u.SUM(6))
    u.table(SAME)                                           # 5. the answer for every possible d: exp(-d) x M
    u.E(3, p["e"])
    answer = []
    for number in p["exp"]:
        u.load(u.C, 3, four(number))
        answer.append(u.FIN(3))
    u.table(answer)                                         # 6. the answer of every value
    return [u.LUT(v) for v in d]


def topk(u, x, levels=range(255, -1, -1)):
    """The places of x's bytes in a sorted list: the largest value first, equal values in the order they come. One round for every
    value that a byte can have, from 127 down to -128."""
    places, count = [None] * (len(x) + 1), 0
    u.table([ZERO] * 256)
    u.MAC1(ZERO, ZERO)
    for level in levels:
        u.TAB(level ^ 128, ONE)                             # the table says 1 for this value only
        for i, v in enumerate(x):
            places[count] = i                               # written every time; it stays when the count moves on
            u.MAC(u.LUT(v), ONE)
            count = int.from_bytes(bytes(u.SUM(0)), "little")
        u.TAB(level ^ 128, ZERO)
    return places[:-1]


def lookup(u, places, p):
    """A byte for every index: any function of it, as one table for each value of its high byte. places: the indexes, 2 bytes each."""
    answers = []
    for page in p["pages"]:
        u.table(page)
        answers.append([u.LUT(i & 255) for i in places])
    return [answers[i >> 8][n] for n, i in enumerate(places)]       # (the high byte says which of the answers is the right one)


# ---------------------------------------------------------------- their numbers, and the same results for whole tensors
# Every list is in the order of TAB's argument 0..255 (the byte itself), as in efpga_numbers.json. A byte of a plane is b ^ 128 for the
# number b, so that MAC takes it as b.
def softmax_numbers(scale, n):
    """scale: the input's scale x beta; n: values in a row. exp[at] = exp(-scale x d) as a whole number, at = the byte d - 128."""
    less = max(0, int(np.ceil(np.log2(n + 1))) - 9)                                                      # S / 256 must stay below 2^31
    exp = np.rint(np.exp(-float(scale) * (np.arange(256) ^ 128)) * 2.0 ** (EXP_BITS - less)).astype(np.int64)
    return {"exp": exp.tolist(), "planes": [((exp >> 8 * i & 255) ^ 128).tolist() for i in range(4)], "e": S_BITS - 31 - less}


def softmax_run(x, step):
    """softmax() for a whole tensor, over its last axis."""
    x, at = np.asarray(x, dtype=np.int64), np.arange(256) ^ 128                                          # at[d]: where d's entry is
    part, exp = sum((np.asarray(t, dtype=np.int64) ^ 128) << 8 * i for i, t in enumerate(step["planes"]))[at], np.asarray(step["exp"], dtype=np.int64)[at]
    d, one = x.max(-1, keepdims=True) - x, np.int64(1) << (31 + step["e"])
    s = (part[d].sum(-1, keepdims=True) + 128) >> 8
    m = -(-one // s)                                                                                     # 1 / S, rounded up
    return np.minimum(((exp[d] * m + (one >> 1)) >> (31 + step["e"])) - 128, 127).astype(np.int8)


def topk_run(x, k):
    """topk() for a whole tensor, over its last axis: (values, places) of the first k."""
    x = np.asarray(x)
    at = np.argsort(-x.astype(np.int64), axis=-1, kind="stable")[..., :k]
    return np.take_along_axis(x, at, -1), at


def lookup_numbers(answers):
    """answers: the byte for every index 0, 1, 2, ..."""
    b = np.asarray(answers).astype(np.int64) & 255
    return {"pages": np.r_[b, np.zeros(-len(b) % 256, dtype=np.int64)].reshape(-1, 256).tolist()}


def lookup_run(i, step):
    i = np.asarray(i, dtype=np.int64)
    return np.asarray(step["pages"], dtype=np.uint8)[i >> 8, i & 255].astype(np.int8)
