// SPDX-License-Identifier: Apache-2.0
// Runs the band op of our llama.cpp patch on the GPU and compares it with the reference decoder (band_moe/format.py), whose
// results are stored in selftest.gguf by make_selftest.py. Two real experts; 1, 8 and 72 tokens, so both code paths are used.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "ggml.h"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    ggml_log_set([](ggml_log_level level, const char* text, void*) { if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }, nullptr);
    ggml_context* data = nullptr;
    gguf_init_params params = {false, &data};
    if (argc < 2 || !gguf_init_from_file(argv[1], params)) {
        fprintf(stderr, "usage: selftest selftest.gguf\n");
        return 1;
    }
    ggml_backend_t gpu = ggml_backend_metal_init();
    if (!gpu) {
        fprintf(stderr, "no Metal device\n");
        return 1;
    }
    auto get = [&](const char* name) { return ggml_get_tensor(data, name); };
    const int K = 8;
    bool ok = true;
    for (int tokens : {1, 8, 72}) {
        ggml_init_params ip = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, tokens);
        ggml_tensor* sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, tokens);
        ggml_tensor* weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, tokens);
        ggml_tensor* trellis = ggml_dup_tensor(ctx, get("trellis"));
        ggml_tensor* side = ggml_dup_tensor(ctx, get("side"));
        ggml_tensor* sign = ggml_dup_tensor(ctx, get("sign"));
        ggml_tensor* out = ggml_band_moe(ctx, x, sel, weight, trellis, side, sign);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_backend_tensor_set(x, get("x")->data, 0, ggml_nbytes(x));
        ggml_backend_tensor_set(sel, get("sel")->data, 0, ggml_nbytes(sel));
        ggml_backend_tensor_set(weight, get("weight")->data, 0, ggml_nbytes(weight));
        for (ggml_tensor* t : {trellis, side, sign}) {
            const char* name = t == trellis ? "trellis" : t == side ? "side" : "sign";
            ggml_backend_tensor_set(t, get(name)->data, 0, ggml_nbytes(t));
        }
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        bool ran = ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS;
        std::vector<float> got(ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        const float* want = (const float*)get("out")->data;
        double err = 0, ref = 0;
        for (size_t i = 0; i < got.size(); i++) {
            err += (double)(got[i] - want[i]) * (got[i] - want[i]);
            ref += (double)want[i] * want[i];
        }
        double rel = std::sqrt(err / ref);
        bool pass = ran && rel < 2e-3; // false for NaN too
        ok = ok && pass;
        printf("%s  %2d tokens: relative difference %.1e (limit 2e-3)\n", pass ? "PASS" : "FAIL", tokens, rel);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    puts(ok ? "MAC SELFTEST OK" : "MAC SELFTEST FAILED");
    ggml_backend_free(gpu);
    return !ok;
}
