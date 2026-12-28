// x2c: the simulated chip, many copies at once, fast enough for a whole model (compiled and driven by src/x2c/verification/whole_chip.py).
//
// FABRIC is a file that whole_chip.py writes: the chip's own fabric Verilog with a bitstream's configuration bits in it, turned by Yosys into
// single gates, registers and memories, as C++. Every signal is a row of LANES bits: bit i belongs to chip i. So one pass over the gates
// computes one clock of LANES chips. All chips get the same commands at the same clocks; only their data differ (other places of the picture).
//
//   Crossbar   the chip team's crossbar (sky130_bmlabs_reram__cim32x32.sv) as the eFPGA sees it: its direct interface, COMPUTE, clock by clock
//   Chip       the fabric and two crossbars; clock() goes from one falling clock edge to the next
//   Host       what the board does at the pins: the same steps at the same clocks as x2_engine2_replay_tb.v
//   replay     a program of that test bench with a recording, to compare with the slow simulation of the same program, event by event
//   layer      a crossbar layer: every load of the weights file, every place of the picture
//   program    an operation without crossbars: a list of commands whose bytes are fixed, an input, or an earlier answer
#include FABRIC
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

struct Stop { char why[240]; };
template <class... A> [[noreturn]] static void stop(const char* f, A... a) { Stop s; snprintf(s.why, sizeof s.why, f, a...); throw s; }
static inline V all(bool b) { return b ? ONES : ZERO; }
static inline bool same(const V& v, const char* what) {              // a control signal: 0 or 1, and the same in every chip
  const uint64_t want = v[0] & 1 ? ~0ull : 0ull;
  uint64_t differ = 0;
  for (int i = 0; i < LANES / 64; i++) differ |= v[i] ^ want;
  if (differ) stop("the chips are out of step at %s", what);
  return want;
}
static inline int number(const V* v, int n, const char* what) { int r = 0; for (int i = 0; i < n; i++) r |= int(same(v[i], what)) << i; return r; }

// ---- LANES bytes <-> 8 rows of bits
static inline uint64_t turn(uint64_t a) {                            // 8 bytes of 8 bits: rows become columns
  uint64_t t = (a ^ (a >> 7)) & 0x00AA00AA00AA00AAull; a ^= t ^ (t << 7);
  t = (a ^ (a >> 14)) & 0x0000CCCC0000CCCCull; a ^= t ^ (t << 14);
  t = (a ^ (a >> 28)) & 0x00000000F0F0F0F0ull; return a ^ t ^ (t << 28);
}
static inline void to_bits(const uint8_t* x, V* v) {
  for (int w = 0; w < LANES / 64; w++) {
    uint64_t r[8] = {0};
    for (int k = 0; k < 8; k++) { uint64_t a; memcpy(&a, x + 64 * w + 8 * k, 8); a = turn(a); for (int b = 0; b < 8; b++) r[b] |= (a >> 8 * b & 255) << 8 * k; }
    for (int b = 0; b < 8; b++) v[b][w] = r[b];
  }
}
static inline void to_bytes(const V* v, uint8_t* x) {
  for (int w = 0; w < LANES / 64; w++) for (int k = 0; k < 8; k++) {
    uint64_t a = 0; for (int b = 0; b < 8; b++) a |= (uint64_t(v[b][w]) >> 8 * k & 255) << 8 * b;
    a = turn(a); memcpy(x + 64 * w + 8 * k, &a, 8);
  }
}
static void to_ints(const V* v, int32_t* x) {                        // 32 rows of bits -> LANES numbers
  uint8_t b[4][LANES];
  for (int i = 0; i < 4; i++) to_bytes(v + 8 * i, b[i]);
  for (int i = 0; i < LANES; i++) x[i] = int32_t(uint32_t(b[0][i]) | uint32_t(b[1][i]) << 8 | uint32_t(b[2][i]) << 16 | uint32_t(b[3][i]) << 24);
}

// ---------------------------------------------------------------- the crossbar, as its pins behave
enum Pin { CMD_VALID, MODE, ROW, COL, PWM, LAST, ALL, RESULT_READY, RESET, PINS };
struct Crossbar {
  enum { COMPUTE_DELAY = 450, IDLE = 0, TAKEN, WAIT, START, SHOWN, DEAD };
  uint32_t cell[32];                                                 // bit c of cell[r]: the cell in row r, column c
  V pwm[32][8]; uint32_t rows, cols; bool full;                      // the COMPUTE beats that came so far
  uint32_t run_rows, left;                                           // the computation that runs: its rows, the columns still to come
  bool launch, accepted, busy, valid, away; int st, n, dead, ceiling;
  V data[21];
  void reset() { rows = cols = 0; full = launch = accepted = busy = valid = away = false; st = IDLE; n = 0; }
  bool ready() const { return !busy && !valid && !launch && !away; }   // away: the Wishbone side has the crossbar
  void show(int c) {                                                 // column c: the sum of the inputs whose row holds a 1 in it
    V s[14]; for (auto& v : s) v = ZERO;
    for (int r = 0; r < 32; r++) if (run_rows >> r & cell[r] >> c & 1) {
      V k = ZERO;
      for (int i = 0; i < 8; i++) { const V a = s[i], b = pwm[r][i], x = a ^ b; s[i] = x ^ k; k = (a & b) | (x & k); }
      for (int i = 8; i < 14; i++) { const V a = s[i]; s[i] = a ^ k; k = a & k; }
    }
    if (ceiling < 32 * 255) {                                        // the counter stops at its limit
      V more = ZERO, equal = ONES;
      for (int i = 13; i >= 0; i--) { const V b = all(ceiling >> i & 1); more |= equal & s[i] & ~b; equal &= ~(s[i] ^ b); }
      for (int i = 0; i < 14; i++) s[i] ^= (s[i] ^ all(ceiling >> i & 1)) & more;
    }
    for (int i = 0; i < 14; i++) data[i] = s[i];
    for (int i = 0; i < 5; i++) data[14 + i] = all(c >> i & 1);
    data[19] = ZERO; data[20] = ONES;                                // mode 2 = COMPUTE
    valid = true; left &= ~(1u << c);
  }
  void next() { show(__builtin_ctz(left)); st = SHOWN; }
  void edge(const V* out, const int* at) {                           // one rising edge. out: the fabric's outputs just before it; at: this crossbar's pins in them
    if (same(out[at[RESET]], "RST")) { reset(); return; }
    const bool was_ready = ready(), core_ready = !busy && !valid, had = launch, took = accepted;
    const bool taken = valid && same(out[at[RESULT_READY]], "RESULT_READY");
    if (had && took) { launch = false; rows = cols = 0; full = false; }
    if (was_ready && same(out[at[CMD_VALID]], "CMD_VALID")) {
      const int mode = number(out + at[MODE], 2, "MODE"), r = number(out + at[ROW], 5, "ROW_INDEX"), c = number(out + at[COL], 5, "COL_INDEX");
      if (mode != 2) stop("mode %d: only COMPUTE comes from the eFPGA here", mode);
      for (int i = 0; i < 8; i++) pwm[r][i] = out[at[PWM] + i];
      rows |= 1u << r; cols |= 1u << c; full = full || same(out[at[ALL]], "COMPUTE_ALL_COLUMNS");
      if (same(out[at[LAST]], "COMPUTE_LAST")) { launch = true; run_rows = rows; left = full ? ~0u : cols; }
    }
    switch (st) {
      case IDLE:  if (had && core_ready) { busy = accepted = true; st = TAKEN; } break;
      case TAKEN: accepted = false; n = COMPUTE_DELAY; st = WAIT; break;
      case WAIT:  if (--n == 0) st = START; break;
      case START: next(); break;
      case SHOWN: if (taken) { valid = false; if (!left) { busy = false; st = IDLE; } else if (dead) { n = dead; st = DEAD; } else next(); } break;
      case DEAD:  if (--n == 0) next(); break;
    }
  }
};

// ---------------------------------------------------------------- the chip
#define CROSSBAR_PINS(x) {O_##x##_CMD_VALID, O_##x##_MODE, O_##x##_ROW_INDEX, O_##x##_COL_INDEX, O_##x##_PWM_DATA, O_##x##_COMPUTE_LAST, O_##x##_COMPUTE_ALL_COLUMNS, O_##x##_RESULT_READY, O_##x##_RST}
static const int PIN_OF[2][PINS] = {CROSSBAR_PINS(reram_0), CROSSBAR_PINS(reram_1)};
static const int READY[2] = {I_reram_0_CMD_READY, I_reram_1_CMD_READY}, VALID[2] = {I_reram_0_RESULT_VALID, I_reram_1_RESULT_VALID}, DATA[2] = {I_reram_0_rd_d, I_reram_1_rd_d};
struct Settings { int32_t dead, ceiling; };                          // what the bitstream tells the crossbars: clocks between two columns; the counter's limit
struct Chip {
  State s; V in[N_IN], out[N_OUT]; Crossbar x[2]; int64_t clocks, moving; bool settled, still; int low; FILE* log;
  void pin(int i, const V& v) { if (any(in[i] ^ v)) { in[i] = v; settled = still = false; } }
  void pin(int i, bool b) { pin(i, all(b)); }
  void settle() { if (!settled) { outputs(s, in, out); settled = true; } }
  bool see(int o, const char* what) { settle(); return same(out[o], what); }
  void crossbar_pins() {
    for (int b = 0; b < 2; b++) { pin(READY[b], x[b].ready()); pin(VALID[b], x[b].valid && !x[b].away); if (x[b].valid) for (int i = 0; i < 21; i++) pin(DATA[b] + i, x[b].data[i]); }
  }
  void clock() {                                                     // the rising edge between two falling ones
    settle();                                                        // the outputs before the edge: the crossbars take these
    if (log) record();
    if (!still) { if (edge(s, in)) { settled = false; moving++; } else still = true; }      // nothing moved: nothing will until a pin changes
    x[0].edge(out, PIN_OF[0]); x[1].edge(out, PIN_OF[1]);            // (out[] is still from before the edge)
    crossbar_pins(); clocks++;
  }
  void record() {                                                    // what the slow simulation's listener writes (verification/dataflow.py), for chip 0
    auto bit = [](const V& v) { return int(v[0] & 1); };
    auto num = [&](const V* v, int n) { int r = 0; for (int i = 0; i < n; i++) r |= bit(v[i]) << i; return r; };
    const long long t = clocks;
    for (int b = 0; b < 2; b++) {
      const int* p = PIN_OF[b];
      if (bit(out[p[CMD_VALID]]) && x[b].ready()) fprintf(log, "X %lld %d %d %d %d %d %d\n", t, b, num(out + p[MODE], 2), num(out + p[ROW], 5), num(out + p[COL], 5), num(out + p[PWM], 8), bit(out[p[LAST]]));
      if (x[b].valid && bit(out[p[RESULT_READY]])) fprintf(log, "Y %lld %d %d\n", t, b, num(x[b].data, 21));
    }
    const int d = num(in + I_cmd_data, 12);
    if (bit(in[I_cmd_strobe]) && !bit(in[I_cmd_hi])) low = d;
    if (bit(in[I_cmd_strobe]) && bit(in[I_cmd_hi])) {
      if (bit(in[I_op_sel])) fprintf(log, "U %lld %d %d %d %d\n", t, d >> 8, d & 255, low & 255, num(in + I_acc_sel, 4));
      else fprintf(log, "H %lld %d %d\n", t, d >> 11, (d & 1023) << 12 | low);
    }
    if (bit(in[I_acc_clear])) fprintf(log, "C %lld %d\n", t, bit(in[I_acc_sel + 3]));
  }
  void power_on(uint64_t seed, Settings q) {                         // registers and memories hold anything at first, something else in every chip; then the reset
    memset((void*)this, 0, sizeof *this);
    uint64_t r = seed * 0x9E3779B97F4A7C15ull | 1;
    auto anything = [&](V& v) { for (int i = 0; i < LANES / 64; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; v[i] = r; } };
    for (auto& v : s.ff) anything(v);
    for (auto& m : s.mem) for (auto& j : m) for (auto& v : j) anything(v);
    for (auto& c : x) { c.reset(); c.dead = q.dead; c.ceiling = q.ceiling; }
    crossbar_pins(); pin(I_rst, true);
    for (int i = 0; i < 4; i++) clock();
    pin(I_rst, false);
    for (int i = 0; i < 4; i++) clock();
  }
};

// ---------------------------------------------------------------- the board's side of the pins
enum { TAB, C_, M_, E_, FIN, SUM, ADD, SUB, LUT, MAX1, MAX, MAC1, MAC };      // the operations unit's commands (hardware/rtl/x2_engine3.v)
struct Host {
  Chip& c; explicit Host(Chip& chip) : c(chip) {}
  void data(const V* low8, int high4) { for (int i = 0; i < 8; i++) c.pin(I_cmd_data + i, low8[i]); for (int i = 0; i < 4; i++) c.pin(I_cmd_data + 8 + i, bool(high4 >> i & 1)); }
  void data(int d) { V v[8]; for (int i = 0; i < 8; i++) v[i] = all(d >> i & 1); data(v, d >> 8); }
  void select(int a) { for (int i = 0; i < 4; i++) c.pin(I_acc_sel + i, bool(a >> i & 1)); }
  void quiet(int b) { for (int q = 0; q < 8;) { c.clock(); q = c.see(O_idle + b, "idle") ? q + 1 : 0; } }
  void beat(int b, int row, const V* pwm, bool last) {               // a COMPUTE beat for one row. pwm: the input, 8 rows of bits
    for (int k = 0; !c.see(O_cmd_ready + b, "cmd_ready"); k++) { if (k > 100000) stop("crossbar %d takes no more commands", b); c.clock(); }
    const int word = 2 | row << 2 | int(last) << 20 | 1 << 21;       // the input goes into bits 19..12
    data(word & 0xFFF); c.pin(I_cmd_hi, false); c.pin(I_cmd_strobe, true); c.clock();
    data(pwm, b << 3 | word >> 20); c.pin(I_cmd_hi, true); c.clock(); c.pin(I_cmd_strobe, false);
  }
  void clear(int b) { quiet(b); select(b << 3); c.pin(I_acc_clear, true); c.clock(); c.pin(I_acc_clear, false); }
  void bytes(V* v, int n) {                                          // the answer on acc_byte, byte after byte
    for (int k = 0; k < n; k++) { c.pin(I_byte_sel, bool(k & 1)); c.pin(I_byte_sel + 1, bool(k >> 1)); c.settle(); for (int i = 0; i < 8; i++) v[8 * k + i] = c.out[O_acc_byte + i]; }
  }
  void read(int a, V* v) { quiet(a >> 3); select(a); c.clock(); bytes(v, 4); }
  // a command of the operations unit. arg, d: 8 rows of bits (d = nullptr: no data byte). settle: wait until the sums are final. n: bytes that come back
  void unit(int op, const V* arg, const V* d, int a, bool settle, int n, V* v) {
    if (settle) quiet(a >> 3);
    c.pin(I_op_sel, true); select(a); c.pin(I_cmd_strobe, true);
    if (d) { c.pin(I_cmd_hi, false); data(d, 0); c.clock(); }
    c.pin(I_cmd_hi, true); data(arg, op); c.clock(); c.pin(I_cmd_strobe, false);
    for (int k = 0; !c.see(O_cmd_ready, "cmd_ready of the operations unit"); k++) { if (k > 1000) stop("the operations unit does not answer command %d", op); c.clock(); }
    if (n) bytes(v, n);
    c.pin(I_op_sel, false);
  }
  void unit(int op, int arg, int d, int a = 0, bool settle = false, int n = 0, V* v = nullptr) {        // the same bytes for every chip; d < 0: no data byte
    V A[8], D[8]; for (int i = 0; i < 8; i++) { A[i] = all(arg >> i & 1); D[i] = all(d >> i & 1); }
    unit(op, A, d < 0 ? nullptr : D, a, settle, n, v);
  }
};

struct Room {                                                        // memory for vectors, given back at the end
  std::vector<void*> all;
  void* get(size_t n) { void* p = aligned_alloc(64, (n + 63) / 64 * 64); if (!p) throw std::bad_alloc(); all.push_back(p); return p; }
  ~Room() { for (void* p : all) free(p); }
};
template <class F> static int guarded(char* why, F f) {
  try { f(); return 0; } catch (const Stop& s) { snprintf(why, 240, "%s", s.why); } catch (const std::exception& e) { snprintf(why, 240, "%s", e.what()); }
  return -1;
}

extern "C" {
int lanes() { return LANES; }

// the test bench's program, the same in every chip. answers: one number per read. recording: a file, or nullptr
int replay(const uint32_t* ops, int64_t n, Settings q, int64_t* answers, int64_t* count, int64_t* clocks, const char* recording, char* why) {
  return guarded(why, [&] {
    Room room; Chip& c = *(Chip*)room.get(sizeof(Chip)); c.power_on(1, q); Host h(c); *count = 0;
    struct File { FILE* f; ~File() { if (f) fclose(f); } } file{recording ? fopen(recording, "w") : nullptr};
    if (recording && !file.f) stop("cannot write the recording");
    c.log = file.f;
    V v[32];
    auto answer = [&](int bytes, bool unit, int a) {
      for (int i = 8 * bytes; i < 32; i++) v[i] = v[8 * bytes - 1];
      int32_t x[LANES]; to_ints(v, x);
      for (int i = 1; i < LANES; i++) if (x[i] != x[0]) stop("answer %lld is not the same in every chip", (long long)*count);
      if (c.log) { if (unit) fprintf(c.log, "V %lld %d\n", (long long)c.clocks, x[0]); else fprintf(c.log, "R %lld %d %d\n", (long long)c.clocks, a, x[0]); }
      answers[(*count)++] = x[0];
    };
    for (int64_t i = 0; i < n; i++) {
      const uint32_t w = ops[i]; const int b = w >> 27 & 1;
      switch (w >> 28) {
        case 1: { if ((w & 3) != 2) stop("step %lld is not a COMPUTE", (long long)i); V p[8]; for (int k = 0; k < 8; k++) p[k] = all(w >> (12 + k) & 1); h.beat(b, w >> 2 & 31, p, w >> 20 & 1); break; }
        case 2: h.clear(b); break;
        case 3: { const int a = b << 3 | (w >> 24 & 7); h.read(a, v); answer(4, false, a); break; }
        case 5: { const int r = w >> 26 & 3, a = w >> 20 & 15, bytes = r == 2 ? 4 : r; h.unit(w >> 8 & 15, w & 255, w >> 24 & 1 ? int(w >> 12 & 255) : -1, a, w >> 25 & 1, bytes, v); if (r) answer(bytes, true, a); break; }
        case 6: {                                                    // weights: through the Wishbone port in the slow simulation, put into the cells here
          h.quiet(b); c.x[b].away = true; c.crossbar_pins(); for (int k = 0; k < 4; k++) c.clock();
          const int64_t m = w & 0x7FFFFFF; if (i + m >= n) stop("the program ends in the middle of a load");
          for (int64_t k = 1; k <= m; k++) {
            const uint32_t q = ops[i + k], bit = 1u << (q >> 20 & 31); uint32_t& row = c.x[b].cell[q >> 25 & 31];
            if ((q & 0xFFFFF) == 0xFF && (q >> 30 == 3 || q >> 30 == 0)) row = q >> 30 ? row | bit : row & ~bit;          // else: a settings word
          }
          i += m; c.x[b].away = false; c.crossbar_pins(); for (int k = 0; k < 2; k++) c.clock();
          if (c.log) fprintf(c.log, "W %lld %d\n", (long long)c.clocks, b);
          break; }
        case 15: i = n; break;
        default: stop("step %lld: %08x is not known", (long long)i, w);
      }
    }
    *clocks = c.clocks;
  });
}

// ---- a crossbar layer. filter: the output that each of the crossbar's two sums belongs to (-1: none); first, last: is it the first, the last part of a split sum
struct Load { int32_t block, n_rows; uint32_t cells[32]; int32_t row[32], input[32], filter[2], first[2], last[2]; };
struct Layer { int32_t inputs, filters, finish, zo, once; const int32_t *c, *M, *e; const int8_t* table; };            // finish = 0: the eFPGA gives the sums only. table[x]: x is the byte itself
// spent[0]: clocks that ONE chip needs for all these places, one after the other; [1]: clocks computed here; [2]: of these, clocks in which something moved

// loads[0..n) at places [from, to), LANES places at a time. u: inputs x places. y: filters x places, the finished values; or sums, added up
int layer(const Layer* L, const Load* loads, int n, const uint8_t* u, int64_t places, int64_t from, int64_t to, Settings settings, uint64_t seed, int8_t* y, int32_t* sums, int64_t* spent, char* why) {
  return guarded(why, [&] {
    Room room; Chip& c = *(Chip*)room.get(sizeof(Chip)); c.power_on(seed, settings); Host h(c);
    if (L->finish) { for (int x = 0; x < 256; x++) h.unit(TAB, x, uint8_t(L->table[x])); h.unit(E_, 16, L->zo & 255); h.unit(E_, 19, L->once); }
    const int64_t batches = (to - from + LANES - 1) / LANES;
    auto used = [&](int64_t q) { const int64_t left = to - from - q * LANES; return left < LANES ? left : int64_t(LANES); };       // places in batch q
    std::vector<char> need(L->inputs, 0);
    for (int i = 0; i < n; i++) for (int r = 0; r < loads[i].n_rows; r++) need[loads[i].input[r]] = 1;
    V* in = (V*)room.get(sizeof(V) * 8 * size_t(L->inputs) * batches);
    for (int t = 0; t < L->inputs; t++) if (need[t]) for (int64_t q = 0; q < batches; q++) {
      uint8_t x[LANES]; const int64_t m = used(q);
      memcpy(x, u + t * places + from + q * LANES, m); memset(x + m, x[0], LANES - m);                                  // chips without a place of their own do the first one again
      to_bits(x, in + 8 * (t * batches + q));
    }
    std::vector<V*> part(L->filters, nullptr);                       // the sums so far of split filters: [filter][batch][32 rows of bits]
    auto number4 = [&](int op, int k, uint32_t v) { for (int i = 0; i < 4; i++) h.unit(op, k << 2 | i, v >> 8 * i & 255); };
    auto start = [&](const Load& l, int64_t q) { h.clear(l.block); for (int r = 0; r < l.n_rows; r++) h.beat(l.block, l.row[r], in + 8 * (l.input[r] * batches + q), r == l.n_rows - 1); };
    auto finish = [&](const Load& l, int64_t q) {
      const int64_t at = from + q * LANES, m = used(q); bool waited = false; V v[32];
      for (int a = 0; a < 2; a++) {
        const int k = l.filter[a], acc = l.block << 3 | a, channel = 2 * l.block + a;
        if (k < 0) continue;
        if (!L->finish) {
          h.read(acc, v); int32_t x[LANES]; to_ints(v, x);
          for (int64_t i = 0; i < m; i++) __atomic_fetch_add(&sums[k * places + at + i], x[i], __ATOMIC_RELAXED);
          continue;
        }
        if (!l.first[a]) for (int i = 0; i < 4; i++) { V arg[8]; for (int j = 0; j < 8; j++) arg[j] = all((channel << 2 | i) >> j & 1); h.unit(C_, arg, part[k] + 32 * q + 8 * i, 0, false, 0, nullptr); }      // the sum so far goes back in
        if (l.last[a]) { h.unit(FIN, channel, -1, acc, !waited, 1, v); uint8_t x[LANES]; to_bytes(v, x); memcpy(y + k * places + at, x, m); }
        else { if (!part[k]) part[k] = (V*)room.get(sizeof(V) * 32 * batches); h.unit(SUM, channel, -1, acc, !waited, 4, part[k] + 32 * q); }
        waited = true;
      }
    };
    for (int i = 0; i < n;) {                                        // two loads at a time, one on each crossbar: while one computes, the other gets its inputs
      const int took = i + 1 < n && loads[i + 1].block != loads[i].block ? 2 : 1; const Load* l = loads + i;
      for (int t = 0; t < took; t++) {
        h.quiet(l[t].block); memcpy(c.x[l[t].block].cell, l[t].cells, sizeof l[t].cells);                               // what the weights file has put into this crossbar by now
        if (L->finish) for (int a = 0; a < 2; a++) if (const int k = l[t].filter[a]; k >= 0) {
          const int channel = 2 * l[t].block + a;
          if (l[t].first[a]) number4(C_, channel, uint32_t(L->c[k]));
          if (l[t].last[a]) { number4(M_, channel, uint32_t(L->M[k])); h.unit(E_, channel, L->e[k]); }
        }
      }
      int64_t before = c.clocks, first = 0, rounds = 0;               // a round: one place's inputs go in while the place before it is finished
      for (int64_t q = 0; q <= batches; q++) {
        for (int t = 0; t < took; t++) { if (q) finish(l[t], q - 1); if (q < batches) start(l[t], q); }
        const int64_t now = c.clocks - before; before = c.clocks;
        if (!q) first = now; else if (q < batches) rounds += now;
        else spent[0] += first + now + (to - from - 1) * (batches > 1 ? rounds / (batches - 1) : first + now);
      }
      i += took;
    }
    spent[1] += c.clocks; spent[2] += c.moving;
  });
}

// ---- an operation without crossbars
struct Command { uint8_t op, bytes, arg, data, has_data, pad[3]; int32_t arg_from, data_from; };       // from: 0 = the byte here; i > 0: input i - 1; -1 - j: byte j of the answers (4 for each)

// setup once, then body for every batch. x: [batch][inputs][LANES]; want: which answers; z: [batch][wanted][LANES] (an answer of 1 byte: signed)
int program(const Command* setup, int n_setup, const Command* body, int n_body, int64_t batches, const uint8_t* x, int inputs, const int32_t* want, int wanted, int answers,
            Settings settings, uint64_t seed, int32_t* z, int64_t* spent, char* why) {
  return guarded(why, [&] {
    Room room; Chip& c = *(Chip*)room.get(sizeof(Chip)); c.power_on(seed, settings); Host h(c);
    V* A = (V*)room.get(sizeof(V) * 32 * (size_t(answers) + 1)); V* X = (V*)room.get(sizeof(V) * 8 * (size_t(inputs) + 1));
    memset((void*)A, 0, sizeof(V) * 32 * (size_t(answers) + 1));
    auto run = [&](const Command* p, int n) {
      int64_t k = 0;
      for (int i = 0; i < n; i++) {
        V a[8], d[8];
        auto byte = [&](int from, int value, V* v) -> const V* { if (from) return from > 0 ? X + 8 * int64_t(from - 1) : A + 8 * int64_t(-1 - from); for (int j = 0; j < 8; j++) v[j] = all(value >> j & 1); return v; };
        V* v = A + 32 * k;
        h.unit(p[i].op, byte(p[i].arg_from, p[i].arg, a), p[i].has_data ? byte(p[i].data_from, p[i].data, d) : nullptr, 0, false, p[i].bytes, v);
        if (p[i].bytes) { for (int j = 8 * p[i].bytes; j < 32; j++) v[j] = v[8 * p[i].bytes - 1]; k++; }
      }
    };
    h.clear(0);                                                      // FIN adds a crossbar's sum: 0 from here on
    run(setup, n_setup);
    for (int64_t q = 0; q < batches; q++) {
      for (int i = 0; i < inputs; i++) to_bits(x + (q * inputs + i) * LANES, X + 8 * i);
      const int64_t before = c.clocks;
      run(body, n_body);
      spent[0] += (c.clocks - before) * LANES;
      for (int i = 0; i < wanted; i++) to_ints(A + 32 * int64_t(want[i]), z + (q * wanted + i) * LANES);
    }
    spent[1] += c.clocks; spent[2] += c.moving;
  });
}
}
