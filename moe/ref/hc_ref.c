// Double-precision CPU reference for hyper-connection mix + combine (qwen4exp), checked against llama.cpp dumps.
// usage: hc_ref WDIR DUMPDIR LAYER PRE(attn|ffn) NTOK
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define E 2048
#define HC 4
#define LR 256
static float h2f(uint16_t h) { // IEEE half -> float
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023; float v;
  if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) v = m ? NAN : INFINITY; else v = ldexpf((float)(m + 1024), (int)e - 25);
  return s ? -v : v;
}
static void *rd(const char *dir, const char *name, size_t *n) {
  char p[512]; snprintf(p, sizeof p, "%s/%s", dir, name); FILE *f = fopen(p, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(2); }
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  void *b = malloc(sz); if (fread(b, 1, sz, f) != (size_t)sz) exit(3); fclose(f); if (n) *n = sz; return b;
}
// dequantize Q8_0 matrix [rows][cols] (cols contiguous) to double
static double *deq8(const uint8_t *b, int rows, int cols) {
  double *o = malloc(sizeof(double) * rows * cols);
  for (long i = 0; i < (long)rows * cols / 32; i++) {
    const uint8_t *p = b + i * 34; uint16_t h; memcpy(&h, p, 2); double d = h2f(h);
    for (int j = 0; j < 32; j++) o[i * 32 + j] = d * (int8_t)p[2 + j];
  }
  return o;
}
static float f2h2f(float v) { // round float to half precision and back
  union { float f; uint32_t u; } c = { v }; uint32_t s = c.u >> 31; int e = (int)((c.u >> 23) & 255) - 127; uint32_t m = c.u & 0x7fffff;
  if (e > 15) return s ? -INFINITY : INFINITY; if (e < -24) return 0;
  double a = fabs((double)v), q = e < -14 ? ldexp(1, -24) : ldexp(1, e - 10); a = nearbyint(a / q) * q; return s ? -a : a; }
static void qact(double *v, int n) { // quantize-dequantize in place as Q8_0 blocks
  for (int b = 0; b < n; b += 32) { double am = 0; for (int j = 0; j < 32; j++) if (fabs(v[b + j]) > am) am = fabs(v[b + j]);
    float d = am / 127.0f; float dh = f2h2f(d); float id = d ? 1.0f / d : 0; for (int j = 0; j < 32; j++) v[b + j] = nearbyintf((float)v[b + j] * id) * dh; } }
static double mx = 0;
static void cmp(const char *nm, const double *a, const float *ref, long n) {
  double md = 0, mr = 0; for (long i = 0; i < n; i++) { double d = fabs(a[i] - ref[i]); if (d > md) md = d; if (fabs(ref[i]) > mr) mr = fabs(ref[i]); }
  printf("%-11s n=%-8ld max|d|=%.3e max|ref|=%.3e rel=%.2e\n", nm, n, md, mr, md / mr);
}
int main(int argc, char **argv) {
  if (argc < 6) return 1;
  const char *wd = argv[1], *dd = argv[2]; int L = atoi(argv[3]); const char *pre = argv[4]; int nt = atoi(argv[5]);
  const double eps = 9.999999974752427e-07; char nm[256];
  snprintf(nm, sizeof nm, "blk.%d.hc_%s_norm.weight.bin", L, pre); float *g = rd(wd, nm, 0);
  snprintf(nm, sizeof nm, "blk.%d.hc_%s_down_inject.weight.bin", L, pre); double *wdi = deq8(rd(wd, nm, 0), LR + HC, HC * E);
  snprintf(nm, sizeof nm, "blk.%d.hc_%s_up.weight.bin", L, pre); double *wup = deq8(rd(wd, nm, 0), HC * E, LR);
  int occ = strcmp(pre, "attn") ? 1 : 0;
  float *emb = rd(dd, "model.input_embed.0.f32", 0);
  double *xn = malloc(8 * HC * E), *x = malloc(8 * HC * E), *mixed = malloc(8 * E * nt), *gate = malloc(8 * HC * E * nt),
         *xna = malloc(8 * HC * E * nt), *inj = malloc(8 * HC * nt), *res = malloc(8 * HC * E * nt);
  float *bo = (L == 0 && !occ) ? rd(dd, "linear_attn_out-0.0.f32", 0) : 0;
  for (int t = 0; t < nt; t++) {
    for (int s = 0; s < HC; s++) for (int i = 0; i < E; i++) x[s * E + i] = emb[t * E + i];   // layer-0 hc_init
    for (int s = 0; s < HC; s++) {
      double ss = 0; for (int i = 0; i < E; i++) ss += x[s * E + i] * x[s * E + i];
      double r = 1.0 / sqrt(ss / E + eps);
      for (int i = 0; i < E; i++) xn[s * E + i] = x[s * E + i] * r * g[s * E + i];
    }
    memcpy(xna + (long)t * HC * E, xn, 8 * HC * E);
    double lo[LR]; double xq[HC * E]; memcpy(xq, xn, sizeof xq); if (getenv("QACT")) qact(xq, HC * E);
    for (int r = 0; r < LR + HC; r++) {
      double a = 0; for (int k = 0; k < HC * E; k++) a += wdi[(long)r * HC * E + k] * xq[k];
      a /= HC; if (r < LR) lo[r] = a / (1 + exp(-a)); else inj[t * HC + r - LR] = a;
    }
    if (getenv("QACT")) qact(lo, LR);
    for (int r = 0; r < HC * E; r++) { double a = 0; for (int k = 0; k < LR; k++) a += wup[(long)r * LR + k] * lo[k]; gate[(long)t * HC * E + r] = a; }
    for (int i = 0; i < E; i++) { double a = 0; for (int s = 0; s < HC; s++) a += xn[s * E + i] / (1 + exp(-gate[(long)t * HC * E + s * E + i])); mixed[(long)t * E + i] = a / HC; }
    if (bo) for (int s = 0; s < HC; s++) { double w = 2 / (1 + exp(-inj[t * HC + s])); for (int i = 0; i < E; i++) res[((long)t * HC + s) * E + i] = x[s * E + i] + bo[t * E + i] * w; }
  }
  char fn[128];
  snprintf(fn, sizeof fn, "hc_norm-%d.%d.f32", L, occ); cmp("hc_norm", xna, rd(dd, fn, 0), (long)nt * HC * E);
  snprintf(fn, sizeof fn, "hc_gate-%d.%d.f32", L, occ); cmp("hc_gate", gate, rd(dd, fn, 0), (long)nt * HC * E);
  snprintf(fn, sizeof fn, "hc_mixed-%d.%d.f32", L, occ); cmp("hc_mixed", mixed, rd(dd, fn, 0), (long)nt * E);
  snprintf(fn, sizeof fn, "hc_inject-%d.%d.f32", L, occ); cmp("hc_inject", inj, rd(dd, fn, 0), (long)nt * HC);
  if (bo) { snprintf(fn, sizeof fn, "hc_combine-%d.0.f32", L); cmp("hc_combine", res, rd(dd, fn, 0), (long)nt * HC * E); }
  return 0;
}
