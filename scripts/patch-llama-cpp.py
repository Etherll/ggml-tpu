#!/usr/bin/env python3
"""Patch a llama.cpp source tree for the ggml-tpu backend (idempotent).

1. KV window padding (src/llama-kv-cache.cpp): a backend that compiles one program per graph shape wants few
   distinct n_kv values. LLAMA_KV_PAD=pow2 (the default in a patched build) rounds n_kv up to a power of two
   >= 256; =full (or LLAMA_KV_FULL=1) keeps it at the whole cache; =256 restores llama.cpp's 256-cell padding.
2. ubatch sizes (src/llama-batch.cpp): LLAMA_UBATCH_BUCKETS (default "512,64,8,1") makes split_simple cut
   ubatches only at those sizes, so prompts of any length run a handful of programs. "0" disables.
3. Backend loading (ggml/src/ggml-backend-reg.cpp): libggml-tpu.so next to the binaries is loaded like the
   in-tree backends, so llama-server needs no GGML_BACKEND_PATH and no -dev flag.

usage: python3 patch-llama-cpp.py <llama.cpp source dir>
"""
import re, sys, pathlib
root = pathlib.Path(sys.argv[1])
# 1) KV window padding modes for shape-compiled backends
p = root / "src/llama-kv-cache.cpp"
s = p.read_text()
start = s.index("    // ggml-tpu: LLAMA_KV_FULL=1") if "// ggml-tpu: LLAMA_KV_FULL=1" in s else None
new_block = '''    // ggml-tpu: backends that compile one program per graph shape want few distinct n_kv values.
    // LLAMA_KV_PAD=pow2 (default) rounds n_kv up to a power of two (>= 256: log2(n_ctx/256)+1 shapes, attention
    // cost follows the context), =full keeps it at the whole cache (one shape; LLAMA_KV_FULL=1 is the same),
    // anything else keeps llama.cpp's 256-cell padding.
    static const int kv_mode = [] {
        const char * f = getenv("LLAMA_KV_FULL");
        if (f && f[0] == '1') return 1;
        const char * v = getenv("LLAMA_KV_PAD");
        if (!v || strcmp(v, "pow2") == 0) return 2;
        if (strcmp(v, "full") == 0) return 1;
        return 0;
    }();
    if (kv_mode == 1) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            result = std::max(v_cells[sinfo.strm[s]].size(), result);
        }
        return result;
    }
    if (kv_mode == 2) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const auto & cells = v_cells[sinfo.strm[s]];
            uint32_t n = n_pad;
            while (n < cells.used_max_p1()) n *= 2;
            result = std::max(std::min(cells.size(), n), result);
        }
        return result;
    }
'''
if start is not None:
    end = s.index("    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {\n        const auto & cells = v_cells[sinfo.strm[s]];\n\n        result = std::max(std::min(", start)
    s = s[:start] + new_block + "\n" + s[end:]
elif "LLAMA_KV_PAD" not in s:
    anchor = "    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {\n        const auto & cells = v_cells[sinfo.strm[s]];\n\n        result = std::max(std::min("
    i = s.index(anchor)
    s = s[:i] + new_block + "\n" + s[i:]
if "#include <cstdlib>" not in s:
    s = s.replace("#include <cstring>", "#include <cstdlib>\n#include <cstring>", 1)
p.write_text(s)

# 2) ubatch sizes from a fixed set, so prompt processing compiles a few programs instead of one per length
p = root / "src/llama-batch.cpp"
s = p.read_text()
if "LLAMA_UBATCH_BUCKETS" not in s:
    helper = '''
// ggml-tpu: LLAMA_UBATCH_BUCKETS (default "512,64,8,1", "0" = off) makes split_simple cut ubatches only at these
// sizes (the largest that fits the remaining tokens), so a backend that compiles per graph shape sees a handful
// of batch sizes.
static uint32_t ubatch_bucket(uint32_t n) {
    static const std::vector<uint32_t> buckets = [] {
        std::vector<uint32_t> b;
        const char * e = getenv("LLAMA_UBATCH_BUCKETS");
        if (!e) e = "512,64,8,1";
        if (!*e || strcmp(e, "0") == 0) return b;
        std::string s(e);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t c = s.find(',', pos);
            if (c == std::string::npos) c = s.size();
            const long v = atol(s.substr(pos, c - pos).c_str());
            if (v > 0) b.push_back((uint32_t) v);
            pos = c + 1;
        }
        std::sort(b.rbegin(), b.rend());
        return b;
    }();
    if (buckets.empty()) return n;
    for (uint32_t b : buckets) if (b <= n) return b;
    return 1;
}

llama_ubatch llama_batch_allocr::split_simple(uint32_t n_ubatch) {'''
    s = s.replace("\nllama_ubatch llama_batch_allocr::split_simple(uint32_t n_ubatch) {", helper, 1)
    s = s.replace('''    std::vector<int32_t> idxs;

    while (true) {
        idxs.push_back(cur_idx);''', '''    std::vector<int32_t> idxs;

    {
        uint32_t remaining = 0;
        for (uint32_t i = cur_idx; i < used.size(); ++i) remaining += used[i] ? 0 : 1;
        n_ubatch = ubatch_bucket(std::min(n_ubatch, remaining));
    }

    while (true) {
        idxs.push_back(cur_idx);''', 1)
    for inc in ["#include <cstdlib>", "#include <cstring>", "#include <algorithm>", "#include <string>", "#include <vector>"]:
        if inc not in s:
            s = inc + "\n" + s
p.write_text(s)

# 3) load the out-of-tree TPU backend (libggml-tpu.so next to the binaries) with the others
p = root / "ggml/src/ggml-backend-reg.cpp"
s = p.read_text()
if '"tpu"' not in s:
    s = s.replace('    ggml_backend_load_best("cpu",      silent, dir_path);', '    ggml_backend_load_best("tpu",      silent, dir_path);  // out-of-tree ggml-tpu\n    ggml_backend_load_best("cpu",      silent, dir_path);', 1)
p.write_text(s)
print("patched")
