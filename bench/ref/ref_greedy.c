/* ref_greedy: llama.cpp CPU reference. usage: ref_greedy model prompt.txt N out_prefix
 * writes <out>.ids (prompt ids, then generated ids, one line each section), <out>.gap (top1-top2 logit gap per generated pos). */
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  if (argc < 5) return 2;
  llama_backend_init();
  struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
  struct llama_model *m = llama_model_load_from_file(argv[1], mp); if (!m) return 3;
  const struct llama_vocab *v = llama_model_get_vocab(m);
  FILE *f = fopen(argv[2], "rb"); static char txt[1<<16]; size_t n = fread(txt, 1, sizeof txt - 1, f); fclose(f); txt[n] = 0;
  int N = atoi(argv[3]);
  int *ids = malloc(sizeof(int) * (4096)); int np = llama_tokenize(v, txt, (int)n, ids, 4096, 0 /*add_special: model has no BOS*/, 0);
  if (np < 0) return 4;
  struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = 2048; cp.n_batch = 2048; cp.n_threads = 4; cp.n_threads_batch = 4;
  struct llama_context *c = llama_init_from_model(m, cp); if (!c) return 5;
  char p1[512]; snprintf(p1, sizeof p1, "%s.ids", argv[4]); FILE *fi = fopen(p1, "w");
  char p2[512]; snprintf(p2, sizeof p2, "%s.gap", argv[4]); FILE *fg = fopen(p2, "w");
  char p3[512]; snprintf(p3, sizeof p3, "%s.lg", argv[4]); FILE *fl = fopen(p3, "wb");
  fprintf(fi, "prompt:"); for (int i = 0; i < np; i++) fprintf(fi, " %d", ids[i]); fprintf(fi, "\nout:");
  struct llama_batch b = llama_batch_get_one(ids, np);
  int nv = llama_vocab_n_tokens(v);
  for (int k = 0; k < N; k++) {
    if (llama_decode(c, b)) return 6;
    const float *lg = llama_get_logits_ith(c, -1);
    int a = 0; for (int i = 1; i < nv; i++) if (lg[i] > lg[a]) a = i;
    float second = -1e30f; for (int i = 0; i < nv; i++) if (i != a && lg[i] > second) second = lg[i];
    if (k < 16) fwrite(lg, 4, nv, fl);
    fprintf(fi, " %d", a); fprintf(fg, "%d %.4f %.4f\n", k, lg[a], lg[a] - second);
    ids[0] = a; b = llama_batch_get_one(ids, 1);
  }
  fprintf(fi, "\n"); fclose(fi); fclose(fg); fclose(fl);
  return 0;
}
