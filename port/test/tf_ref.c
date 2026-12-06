/* tf_ref: double-precision reference logits (llm_ref_forward, dequantized weights, fp64 math) at selected generated positions.
 * usage: tf_ref model cubin ref.ids out.bin k1,k2,...   -> float32 logits (n_vocab) per requested k */
#include "llm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int readline_ids(FILE *f, const char *tag, int *ids, int cap) {
  static char line[1 << 16]; int n = 0; rewind(f);
  while (fgets(line, sizeof line, f)) if (!strncmp(line, tag, strlen(tag))) {
    char *q = line + strlen(tag);
    while (*q && n < cap) { while (*q == ' ') q++; if (*q == '\n' || !*q) break; ids[n++] = (int)strtol(q, &q, 10); }
    break; }
  return n;
}
int main(int argc, char **argv) {
  if (argc < 6) return 2;
  FILE *f = fopen(argv[3], "r"); static int pr[4096], out[4096], all[8192];
  int np = readline_ids(f, "prompt:", pr, 4096), no = readline_ids(f, "out:", out, 4096);
  memcpy(all, pr, np * 4); memcpy(all + np, out, no * 4);
  llm_engine *e = llm_load(argv[1], argv[2], 2048); if (!e) return 4;
  int nv = 151936; double *d = malloc((size_t)nv * 8); float *fl = malloc((size_t)nv * 4);
  FILE *fo = fopen(argv[4], "wb");
  for (char *s = strtok(argv[5], ","); s; s = strtok(NULL, ",")) {
    int k = atoi(s), T = np + k;           /* logits after consuming prompt + out[0..k-1] predict out[k] */
    llm_ref_forward(e, all, T, d);
    for (int i = 0; i < nv; i++) fl[i] = (float)d[i];
    fwrite(fl, 4, nv, fo); fprintf(stderr, "k=%d T=%d done\n", k, T);
  }
  fclose(fo); llm_free(e); return 0;
}
