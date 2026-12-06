// Run one decode of a prompt through llama.cpp (CPU) and save every graph tensor whose name matches
// a regex as raw little-endian files: <outdir>/<name>[.<layer>].f32 (converted to f32) + index.txt.
// usage: dump_tensors MODEL OUTDIR REGEX "prompt text"   (only the FIRST graph evaluation is dumped)
#include "llama.h"
#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <vector>
#include <filesystem>
#include <map>

struct Ctx { std::regex re; std::string dir; FILE * idx; std::vector<uint8_t> buf; std::map<std::string,int> seen; };

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    Ctx * c = (Ctx *) ud;
    if (!std::regex_search(t->name, c->re)) return false;       // ask==true: only request wanted tensors
    if (ask) return true;
    int & n = c->seen[t->name];
    int occ = n++;
    if (occ > 1) return true;                                   // names repeat (attn mix = occ 0, ffn mix = occ 1)
    std::string nm = std::string(t->name) + "." + std::to_string(occ);
    size_t nb = ggml_nbytes(t);
    c->buf.resize(nb);
    ggml_backend_tensor_get(t, c->buf.data(), 0, nb);
    int64_t ne = ggml_nelements(t);
    std::vector<float> f(ne);
    // iterate in logical order (i3,i2,i1,i0) honoring strides
    const uint8_t * d = c->buf.data();
    int64_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1]; i1++) for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
        const uint8_t * p = d + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
        float v;
        switch (t->type) {
            case GGML_TYPE_F32: v = *(const float *) p; break;
            case GGML_TYPE_F16: v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p); break;
            case GGML_TYPE_BF16: v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) p); break;
            case GGML_TYPE_I32: v = (float) *(const int32_t *) p; break;
            default: return true;                               // quantized: skip
        }
        f[k++] = v;
    }
    std::string fn = c->dir + "/" + nm + ".f32";
    FILE * o = fopen(fn.c_str(), "wb"); fwrite(f.data(), 4, f.size(), o); fclose(o);
    fprintf(c->idx, "%s %s %lld %lld %lld %lld %s\n", nm.c_str(), ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], ggml_op_desc(t));
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s MODEL OUTDIR REGEX PROMPT\n", argv[0]); return 1; }
    std::filesystem::create_directories(argv[2]);
    Ctx c; c.re = std::regex(argv[3]); c.dir = argv[2]; c.idx = fopen((c.dir + "/index.txt").c_str(), "w");
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256; cp.cb_eval = cb; cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) return 3;
    const llama_vocab * v = llama_model_get_vocab(m);
    std::vector<llama_token> tok(256);
    int n = llama_tokenize(v, argv[4], strlen(argv[4]), tok.data(), tok.size(), llama_vocab_get_add_bos(v), true);
    if (n <= 0) return 4;
    tok.resize(n);
    FILE * tf = fopen((c.dir + "/tokens.txt").c_str(), "w");
    for (auto t : tok) fprintf(tf, "%d\n", t);
    fclose(tf);
    common_batch b = common_batch_get_one(ctx, tok.data(), n);
    int r = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    fprintf(stderr, "decode rc=%d, %d tokens, %zu distinct tensors dumped\n", r, n, c.seen.size());
    fclose(c.idx);
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return r;
}
