"""Makes llama.cpp's llama-imatrix record the input and the chosen experts of every mixture-of-experts layer.

    python imatrix_dump_patch.py LLAMA_CPP/tools/imatrix/imatrix.cpp        then build llama-imatrix as usual

With BAND_DUMP_DIR set it appends to L{n}.x (fp16, 2,048 per token) and L{n}.ids (int32, 8 per token)."""
import sys
p = sys.argv[1]
s = open(p).read()
hook = r'''
        // ---- band-moe activation dump ----
        {
            static const char * dump_dir = getenv("BAND_DUMP_DIR");
            if (dump_dir) {
                int il = -1; sscanf(wname.c_str(), "blk.%d.", &il);
                const bool is_up = wname.find("ffn_up_exps") != std::string::npos || wname.find("ffn_gate_up_exps") != std::string::npos;
                static std::map<std::string, FILE *> dump_files;
                auto dump_open = [&](const std::string & name) -> FILE * {
                    auto it = dump_files.find(name);
                    if (it != dump_files.end()) return it->second;
                    FILE * f = fopen((std::string(dump_dir) + "/" + name).c_str(), "ab");
                    GGML_ASSERT(f);
                    dump_files[name] = f; return f;
                };
                const int64_t ntok = src1->ne[2];
                const int64_t ncol = src1->ne[0];
                std::vector<ggml_fp16_t> h(ncol);
                std::vector<int32_t> idrow(n_ids);
                if (il >= 0 && is_up) {
                    FILE * fx = dump_open("L" + std::to_string(il) + ".x");
                    FILE * fi = dump_open("L" + std::to_string(il) + ".ids");
                    for (int64_t row = 0; row < ntok; ++row) {
                        const float * x = (const float *) (data + row * src1->nb[2]);
                        ggml_fp32_to_fp16_row(x, h.data(), ncol);
                        fwrite(h.data(), sizeof(ggml_fp16_t), ncol, fx);
                        for (int64_t k = 0; k < n_ids; ++k) idrow[k] = *(const int32_t *) (m_ids.data() + row * ids->nb[1] + k * ids->nb[0]);
                        fwrite(idrow.data(), sizeof(int32_t), n_ids, fi);
                    }
                }
                static int dump_calls = 0;
                if (++dump_calls % 256 == 0) for (auto & kv : dump_files) fflush(kv.second);
            }
        }
        // ---- end activation dump ----
'''
anchor = "        ggml_backend_tensor_get(ids, m_ids.data(), 0, ggml_nbytes(ids));\n"
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + hook)
s = s.replace("#include <mutex>\n", "#include <mutex>\n#include <map>\n#include <cstdlib>\n", 1)
open(p, "w").write(s)
print("patched")
