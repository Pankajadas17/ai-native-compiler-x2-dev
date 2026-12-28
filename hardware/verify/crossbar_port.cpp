// x2c: a whole weights file through the Wishbone port of the chip team's own crossbar (crossbar_port.sv, compiled by Verilator; run by
// src/x2c/verification/whole_chip.written).    crossbar_port <weights file> <crossbar 0 or 1> <output file> <level between a 0 and a 1>
//
// Every load of this crossbar, word for word as in the file: up to 16 cells are written, then their 16 answers are read (the crossbar reads each
// cell back by itself). Then the crossbar computes once, with a random input on every row. Output, for each load: the 32 rows of cells as they are
// inside the crossbar (32 bit each), the 32 inputs (a byte each), the 32 sums (16 bit each). Last line of the text: what was counted.
#include "Vcrossbar_port.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static VerilatedContext* time_;
static Vcrossbar_port* t;
static long long clocks = 0;
static void until(uint64_t when) { while (t->eventsPending() && t->nextTimeSlot() < when) { time_->time(t->nextTimeSlot()); t->eval(); } time_->time(when); }      // ps
static void tick() {                                                 // from one falling clock edge to the next: 100 ns
  const uint64_t now = clocks * 100000ull;
  until(now + 50000); t->clk = 1; t->eval(); until(now + 100000); t->clk = 0; t->eval(); clocks++;
}
[[noreturn]] static void stop(const char* why) { printf("STOPPED %s after %lld clocks\n", why, clocks); fflush(stdout); std::_Exit(3); }
static uint32_t transfer(bool write, uint32_t word) {
  t->dat = word; t->we = write; t->stb = 1; t->eval();
  int k = 0; do { tick(); if (++k > 20000) stop("the Wishbone port does not answer"); } while (!t->ack);
  const uint32_t q = t->q; t->stb = 0; t->we = 0; t->eval(); tick();
  return q;
}

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  FILE *f = fopen(argv[1], "rb"), *out = fopen(argv[3], "wb"); const uint32_t mine = atoi(argv[2]), middle = atoi(argv[4]);
  if (!f || !out) return 2;
  std::vector<uint32_t> w; { fseek(f, 0, SEEK_END); w.resize(ftell(f) / 4); fseek(f, 0, SEEK_SET); if (fread(w.data(), 4, w.size(), f) != w.size()) return 2; fclose(f); }
  time_ = new VerilatedContext; t = new Vcrossbar_port{time_};
  t->clk = 0; t->rst = 1; t->sel = t->stb = t->we = t->valid = t->last = 0; t->eval();
  for (int i = 0; i < 4; i++) tick();
  t->rst = 0; t->eval(); for (int i = 0; i < 4; i++) tick();
  long long loads = 0, cells = 0, right = 0, settings = 0; uint32_t r = 2463534242u + mine;
  for (size_t i = 0; i < w.size() && w[i] != 0xFFFFFFFFu; i += 1 + (w[i] & 0xFFFFFF)) {
    if (w[i] >> 24 != mine) continue;
    const uint32_t n = w[i] & 0xFFFFFF; const uint32_t* word = &w[i + 1]; if (i + 1 + n >= w.size()) stop("the file is cut");
    t->sel = 1; t->eval(); tick(); tick();
    uint32_t k = 0; for (; settings < 3 && k < n; settings++) transfer(true, word[k++]);          // the first 3 words after a reset: settings, no answer
    for (uint32_t m; k < n; k += m) {
      m = n - k < 16 ? n - k : 16;
      for (uint32_t j = 0; j < m; j++) transfer(true, word[k + j]);
      for (uint32_t j = 0; j < m; j++) {
        uint32_t q; int tries = 0; while ((q = transfer(false, 0)) == 0xA0000000u) if (++tries > 10000) stop("no answer to a cell");
        const uint32_t v = word[k + j]; right += (q >> 19 & 3) == v >> 30 && (q >> 14 & 31) == (v >> 20 & 31) && ((q & 0x3FFF) > middle) == (v >> 30 == 3);
      }
      cells += m;
    }
    for (int j = 0; j < 8; j++) tick();
    t->sel = 0; t->eval(); tick(); tick();
    uint32_t state[32]; for (int j = 0; j < 32; j++) { t->look = j; t->eval(); state[j] = t->cells; }
    uint8_t in[32]; uint16_t sum[32] = {0};
    for (int j = 0; j < 32; j++) {
      r ^= r << 13; r ^= r >> 17; r ^= r << 5; in[j] = r >> 11;
      for (int q = 0; !t->ready; q++) { if (q > 5000) stop("the crossbar takes no COMPUTE"); tick(); }
      t->valid = 1; t->row = j; t->pwm = in[j]; t->last = j == 31; t->eval(); tick(); t->valid = 0; t->last = 0; t->eval();
    }
    for (int got = 0, q = 0; got < 32; q++) { if (q > 5000) stop("the crossbar does not finish"); if (t->result) { sum[t->value >> 14 & 31] = t->value & 0x3FFF; got++; } tick(); }
    fwrite(state, 4, 32, out); fwrite(in, 1, 32, out); fwrite(sum, 2, 32, out); loads++;
  }
  fclose(out);
  printf("loads %lld settings %lld cells %lld right %lld clocks %lld\n", loads, settings, cells, right, clocks);
  t->final(); delete t; delete time_;
  return 0;
}
