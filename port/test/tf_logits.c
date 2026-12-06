/* tf_logits: teacher-forced logits through the KUDA engine.
 * usage: tf_logits model cubin ref.ids out_prefix
 * Feeds prompt then the reference's generated ids one token at a time (llm_step), writes
 * <out>.top (k, argmax, top1 logit) for every generated position k and <out>.lg (float32, first 16 positions x n_vocab). */
#include "llm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int readline_ids(FILE *f, const char *tag, int *ids, int cap) {
  static char line[1 << 16]; int n = 0;
  rewind(f);
  while (fgets(line, sizeof line, f)) if (!strncmp(line, tag, strlen(tag))) {
    char *q = line + strlen(tag);
    while (*q && n < cap) { while (*q == ' ') q++; if (*q == '\n' || !*q) break; ids[n++] = (int)strtol(q, &q, 10); }
    break;
  }
  return n;
}
int main(int argc, char **argv) {
  if (argc < 5) return 2;
  FILE *f = fopen(argv[3], "r"); if (!f) return 3;
  static int pr[4096], out[4096];
  int np = readline_ids(f, "prompt:", pr, 4096), no = readline_ids(f, "out:", out, 4096);
  llm_engine *e = llm_load(argv[1], argv[2], 2048); if (!e) { fprintf(stderr, "load failed\n"); return 4; }
  int nv = 151936; float *lg = malloc((size_t)nv * 4);
  char p1[512], p2[512]; snprintf(p1, sizeof p1, "%s.top", argv[4]); snprintf(p2, sizeof p2, "%s.lg", argv[4]);
  FILE *ft = fopen(p1, "w"), *fl = fopen(p2, "wb");
  for (int i = 0; i < np + no - 1; i++) {
    int tok = i < np ? pr[i] : out[i - np];
    if (llm_step(e, tok, i, lg)) { fprintf(stderr, "step failed at %d\n", i); return 5; }
    if (i >= np - 1) {
      int k = i - (np - 1), a = 0; for (int j = 1; j < nv; j++) if (lg[j] > lg[a]) a = j;
      fprintf(ft, "%d %d %.4f\n", k, a, lg[a]);
      if (k < 16) fwrite(lg, 4, nv, fl);
    }
  }
  fclose(ft); fclose(fl); llm_free(e);
  fprintf(stderr, "tf_logits: np=%d no=%d done\n", np, no);
  return 0;
}
