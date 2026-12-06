#include "lower.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <thread>

using hlo::Shape;
using hlo::V;

namespace tpu {

// ---------------------------------------------------------------------------------------------
// types and shapes

static bool is_plain(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_I32 ||
           t == GGML_TYPE_I64 || t == GGML_TYPE_I16 || t == GGML_TYPE_I8;
}
static bool is_float(ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }
// any block-quantized type ggml can dequantize (Q4_0..Q8_K, the K and IQ quants, MXFP4, ...)
static bool is_deq_quant(ggml_type t) {
    if (is_plain(t)) return false;
    const auto * tr = ggml_get_type_traits(t);
    return tr && tr->to_float != nullptr && tr->blck_size > 1 && !ggml_needs_scale(t);
}
// the two types whose block layout the exact device formats (int8, packed) understand
static bool exact_quant(ggml_type t) { return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0; }

// How block-quantized weights live on the device, GGML_TPU_QUANT:
//   int8c (default): int8 codes [.., M, K] plus one f32 scale per output row, requantized from ggml's
//                    dequantized values on upload. Half the memory and memory traffic of bf16; the row scale
//                    is applied to the matmul result, so the matrix unit reads the int8 codes directly.
//   bf16:            dequantized to bf16 once, on upload (rounds most weights)
//   int8:            Q4_0/Q8_0 only: int8 codes and an f32 scale per 32-weight block; exact
//   packed:          Q4_0/Q8_0 only: ggml's block bytes; dequantized exactly inside every program
// Types the int8/packed formats do not cover fall back to bf16.
enum class QuantMode { BF16, INT8, PACKED, INT8C };
static QuantMode quant_mode() {
    static const QuantMode m = [] {
        const char * e = getenv("GGML_TPU_QUANT");
        if (e && strcmp(e, "packed") == 0) return QuantMode::PACKED;
        if (e && strcmp(e, "int8") == 0) return QuantMode::INT8;
        if (e && strcmp(e, "bf16") == 0) return QuantMode::BF16;
        return QuantMode::INT8C;
    }();
    return m;
}

static bool as_packed(const ggml_tensor * t) { return exact_quant(t->type) && quant_mode() == QuantMode::PACKED; }
bool converted_on_upload(const ggml_tensor * t) { return is_deq_quant(t->type) && !as_packed(t); }
static bool as_int8(const ggml_tensor * t) { return exact_quant(t->type) && quant_mode() == QuantMode::INT8; }
static bool as_int8c(const ggml_tensor * t) { return is_deq_quant(t->type) && quant_mode() == QuantMode::INT8C; }

int root_array_parts(const ggml_tensor * t) { return as_int8(t) || as_int8c(t) ? 2 : 1; }

// split [0, rows) over the host's cores when the tensor is big enough to be worth it
static void parallel_rows(int64_t rows, int64_t row_len, const std::function<void(int64_t, int64_t)> & fn) {
    const int64_t total = rows * row_len;
    int nt = (int) std::min<int64_t>(std::max(1u, std::thread::hardware_concurrency()), rows);
    if (total < (1 << 20)) nt = 1;
    if (nt <= 1) { fn(0, rows); return; }
    std::vector<std::thread> th;
    const int64_t per = (rows + nt - 1) / nt;
    for (int i = 0; i < nt; i++) {
        const int64_t r0 = i * per, r1 = std::min(rows, r0 + per);
        if (r0 >= r1) break;
        th.emplace_back(fn, r0, r1);
    }
    for (auto & x : th) x.join();
}

void to_device_parts(const ggml_tensor * t, const void * src, std::vector<std::vector<uint8_t>> & out) {
    const int64_t n = ggml_nelements(t);
    if (as_int8c(t)) {
        // per row: dequantize with ggml, then symmetric int8 with scale = max|w| / 127
        const int64_t K = t->ne[0], rows = n / K;
        const size_t rb = ggml_row_size(t->type, K);
        out.assign(2, {});
        out[0].resize(n);
        out[1].resize(rows * sizeof(float));
        int8_t * codes = (int8_t *) out[0].data();
        float * scales = (float *) out[1].data();
        const auto * tr = ggml_get_type_traits(t->type);
        auto work = [&](int64_t r0, int64_t r1) {
            std::vector<float> f(K);
            for (int64_t r = r0; r < r1; r++) {
                tr->to_float((const uint8_t *) src + r * rb, f.data(), K);
                float amax = 0.0f;
                for (int64_t k = 0; k < K; k++) amax = std::max(amax, std::fabs(f[k]));
                const float s = amax / 127.0f;
                const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                scales[r] = s;
                int8_t * c = codes + r * K;
                for (int64_t k = 0; k < K; k++) c[k] = (int8_t) std::lrintf(std::min(127.0f, std::max(-127.0f, f[k] * inv)));
            }
        };
        parallel_rows(rows, K, work);
        return;
    }
    if (!as_int8(t)) {
        const int64_t K = t->ne[0], rows = n / K;
        const size_t rb = ggml_row_size(t->type, K);
        out.assign(1, std::vector<uint8_t>(n * sizeof(ggml_bf16_t)));
        ggml_bf16_t * dst = (ggml_bf16_t *) out[0].data();
        const auto * tr = ggml_get_type_traits(t->type);
        parallel_rows(rows, K, [&](int64_t r0, int64_t r1) {
            std::vector<float> f(K);
            for (int64_t r = r0; r < r1; r++) {
                tr->to_float((const uint8_t *) src + r * rb, f.data(), K);
                ggml_fp32_to_bf16_row(f.data(), dst + r * K, K);
            }
        });
        return;
    }
    // block layouts (ggml-common.h): Q4_0 = {f16 d; u8 qs[16]}, low nibbles are weights 0..15;
    // Q8_0 = {f16 d; i8 qs[32]}
    // written column-major per matrix: codes[i3][i2][k][m], scales[i3][i2][k/32][m]
    const int64_t K = t->ne[0], M = t->ne[1], nmat = t->ne[2] * t->ne[3], nbk = K / 32;
    const size_t bs = ggml_type_size(t->type);
    out.assign(2, {});
    out[0].resize(n);
    out[1].resize(n / 32 * sizeof(float));
    int8_t * codes = (int8_t *) out[0].data();
    float * scales = (float *) out[1].data();
    const uint8_t * p = (const uint8_t *) src;
    int8_t c[32];
    for (int64_t mat = 0; mat < nmat; mat++) {
        int8_t * cm = codes + mat * K * M;
        float * sm = scales + mat * nbk * M;
        for (int64_t m = 0; m < M; m++) {
            for (int64_t kb = 0; kb < nbk; kb++, p += bs) {
                ggml_fp16_t d;
                memcpy(&d, p, sizeof(d));
                sm[kb * M + m] = ggml_fp16_to_fp32(d);
                const uint8_t * qs = p + 2;
                if (t->type == GGML_TYPE_Q4_0) {
                    for (int j = 0; j < 16; j++) {
                        c[j] = (int8_t) ((qs[j] & 0x0F) - 8);
                        c[j + 16] = (int8_t) ((qs[j] >> 4) - 8);
                    }
                } else {
                    memcpy(c, qs, 32);
                }
                for (int j = 0; j < 32; j++) cm[(kb * 32 + j) * M + m] = c[j];
            }
        }
    }
}

static std::string et_of(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return "f32";
        case GGML_TYPE_F16:  return "f16";
        case GGML_TYPE_BF16: return "bf16";
        case GGML_TYPE_I32:  return "i32";
        case GGML_TYPE_I64:  return "i64";
        case GGML_TYPE_I16:  return "i16";
        case GGML_TYPE_I8:   return "i8";
        default:             return "ui8";
    }
}

static Shape shape4(const ggml_tensor * t) { return {t->ne[3], t->ne[2], t->ne[1], t->ne[0]}; }

void root_array_desc(const ggml_tensor * t, int part, Shape & sh, std::string & et) {
    if (as_int8c(t)) {
        if (part == 0) {
            sh = shape4(t);
            et = "i8";
        } else {
            sh = {t->ne[3], t->ne[2], t->ne[1], 1};
            et = "f32";
        }
        return;
    }
    if (as_int8(t)) {
        // column-major (K before M): the layout the TPU's int8 matrix multiply wants, so XLA does not
        // transpose every weight in every program
        if (part == 0) {
            sh = {t->ne[3], t->ne[2], t->ne[0], t->ne[1]};
            et = "i8";
        } else {
            sh = {t->ne[3], t->ne[2], t->ne[0] / 32, t->ne[1]};
            et = "f32";
        }
        return;
    }
    if (converted_on_upload(t)) {
        sh = shape4(t);
        et = "bf16";
        return;
    }
    if (is_plain(t->type)) {
        // a root that is not dense (ggml_backend_sched copies a permuted view with the view's strides) lives on
        // the device as its raw memory span; reads and writes index it by byte strides, as views do
        sh = ggml_is_contiguous(t) ? shape4(t) : Shape{1, 1, 1, (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type))};
        et = et_of(t->type);
    } else {
        sh = {t->ne[3], t->ne[2], t->ne[1], (int64_t) ggml_row_size(t->type, t->ne[0])};
        et = "ui8";
    }
}

static const ggml_tensor * root_of(const ggml_tensor * t) { return t->view_src ? t->view_src : t; }

static bool is_view_op(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE;
}

// a tensor can be read if its root has a device representation and the view is expressible on it
static bool readable(const ggml_tensor * t) {
    if (!t) return true;
    const ggml_tensor * r = root_of(t);
    if (is_plain(r->type)) {
        if (t->type != r->type) return false;
        const size_t esz = ggml_type_size(t->type);
        if (t->view_offs % esz) return false;
        for (int k = 0; k < 4; k++) if (t->nb[k] % esz) return false;
        return true;
    }
    if (!is_deq_quant(r->type)) return false;
    if (t->type != r->type) return false;
    if (t == r) return true;
    const size_t rb = r->nb[1];
    if (t->ne[0] != r->ne[0] || t->nb[0] != ggml_type_size(t->type)) return false;
    if (t->view_offs % rb) return false;
    for (int k = 1; k < 4; k++) if (t->nb[k] % rb) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------
// supports_op

bool supports_op(const ggml_tensor * op) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && !readable(op->src[i])) return false;
    }
    auto f = [](const ggml_tensor * t) { return t && is_float(t->type); };
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return readable(op);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return f(s0) && f(s1) && is_float(op->type) && ggml_can_repeat(s1, s0);
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_SUM:
            return f(s0) && is_float(op->type);
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
            return f(s0) && op->type == GGML_TYPE_F32;
        case GGML_OP_UNARY:
            if (!f(s0) || !is_float(op->type)) return false;
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_SOFTPLUS:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            if (!f(s0) || (s1 && !f(s1)) || !is_float(op->type)) return false;
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_OAI:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_SOFT_MAX:
            // optional mask (src1, broadcast over rows/heads), ALiBi (max_bias), attention sinks (src2)
            return f(s0) && (!s1 || f(s1)) && (!op->src[2] || op->src[2]->type == GGML_TYPE_F32) && op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT: {
            // src: 0 q, 1 k, 2 v, 3 mask, 4 sinks, 5 kv_rows (per-stream K/V row lists), 6 bias + 7 bias_idxs
            // (indexed additive bias); op_params[4] (n_kv_max) is only a hint
            const ggml_tensor * k = op->src[1], * v = op->src[2], * m = op->src[3], * snk = op->src[4];
            const ggml_tensor * rows = op->src[5], * bias = op->src[6], * bidx = op->src[7];
            for (int i = 8; i < GGML_MAX_SRC; i++) if (op->src[i]) return false;
            if ((bias == nullptr) != (bidx == nullptr)) return false;
            if (rows && (rows->type != GGML_TYPE_I32 || rows->ne[1] != s0->ne[3] || k->ne[3] != 1)) return false;
            if (bias && (bias->type != GGML_TYPE_F32 || bidx->type != GGML_TYPE_I32 || !m)) return false;
            return s0->type == GGML_TYPE_F32 && f(k) && f(v) && (!m || f(m)) && (!snk || snk->type == GGML_TYPE_F32) &&
                   op->type == GGML_TYPE_F32 && s0->ne[2] % k->ne[2] == 0 && k->ne[2] == v->ne[2] &&
                   (!m || (s0->ne[2] % m->ne[2] == 0 && s0->ne[3] % m->ne[3] == 0));
        }
        case GGML_OP_ROPE: {
            const int mode = ((const int32_t *) op->op_params)[2];
            if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) return false;
            return (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_F16) && s1->type == GGML_TYPE_I32 &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        }
        case GGML_OP_MUL_MAT:
            // no scale tensors (mul_mat_ext: src2/src3)
            for (int i = 2; i < GGML_MAX_SRC; i++) if (op->src[i]) return false;
            return (is_float(s0->type) || is_deq_quant(s0->type)) && f(s1) && op->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            return (is_float(s0->type) || s0->type == GGML_TYPE_I32 || is_deq_quant(s0->type)) &&
                   s1->type == GGML_TYPE_I32;
        case GGML_OP_SET_ROWS:
            return f(s0) && (s1->type == GGML_TYPE_I32 || s1->type == GGML_TYPE_I64) && is_float(op->type);
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            return ((f(s0) && is_float(op->type)) || (s0->type == op->type && is_plain(op->type)));
        case GGML_OP_CONCAT:
            return s0->type == op->type && s1->type == op->type && is_plain(op->type);
        case GGML_OP_PAD:
            return f(s0) && is_float(op->type) && ggml_get_op_params_i32(op, 8) == 0;
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return f(s0) && op->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            return ((f(s0) && is_float(op->type)) || (s0->type == op->type && is_plain(op->type))) && ggml_can_repeat(s0, op);
        case GGML_OP_FILL:
            return is_float(op->type);
        case GGML_OP_ADD_ID:
            return f(s0) && f(s1) && op->src[2]->type == GGML_TYPE_I32 && is_float(op->type);
        case GGML_OP_MUL_MAT_ID: {
            // as [K, M, E] (whole expert tensor), b [K, Ub, T], ids [U, T]; no per-expert scale tensors
            const ggml_tensor * ids = op->src[2];
            if (op->src[3] || op->src[4] || ids->type != GGML_TYPE_I32 || !f(s1) || op->type != GGML_TYPE_F32) return false;
            if (s0 != root_of(s0) || s0->ne[3] != 1) return false;
            if (as_int8(s0) || as_packed(s0)) return false;
            return is_float(s0->type) || is_deq_quant(s0->type);
        }
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------------------------
// lowering

namespace {

struct Dim {
    int     k;    // ggml dimension index
    int64_t ne;
    int64_t s;    // stride in units
};

class Lowerer {
public:
    Lowerer(bool mat_all, const std::unordered_set<const ggml_tensor *> & keep) : mat_all_(mat_all), keep_(keep) {
        // DEFAULT: bf16 operands with f32 accumulation on the matrix unit (what JAX does); HIGHEST: f32 throughout
        const char * p = getenv("GGML_TPU_PRECISION");
        prec_ = p ? p : "DEFAULT";
    }

    Lowered run(const ggml_cgraph * g);

private:
    hlo::Builder b_;
    bool         mat_all_;
    const std::unordered_set<const ggml_tensor *> & keep_;
    std::string  prec_;

    std::unordered_map<const ggml_tensor *, V> nodeval_;
    std::unordered_map<const ggml_tensor *, V> rootval_;
    // a node's value is current while its root has not been written since (in-place ops write roots)
    std::unordered_map<const ggml_tensor *, int> nodever_;
    std::unordered_map<const ggml_tensor *, int> rootver_;
    std::vector<const ggml_tensor *>           params_;
    std::vector<const ggml_tensor *>           written_;
    std::vector<const ggml_tensor *>           computed_;
    std::unordered_set<const ggml_tensor *>    written_set_;
    std::unordered_set<const ggml_tensor *>    computed_set_;

    std::unordered_map<const ggml_tensor *, V> scaleval_;  // second array of int8-mode roots

    V rootvalue(const ggml_tensor * r) {
        auto it = rootval_.find(r);
        if (it != rootval_.end()) return it->second;
        Shape sh;
        std::string et;
        root_array_desc(r, 0, sh, et);
        param_idx_[r] = b_.n_params();
        V p = b_.param(sh, et);
        params_.push_back(r);
        if (as_int8c(r)) {
            // int8c: codes [.., M, K] i8 and row scales [.., M, 1] f32
            root_array_desc(r, 1, sh, et);
            scaleval_[r] = b_.param(sh, et);
        } else if (root_array_parts(r) == 2) {
            // int8 mode: keep the column-major arrays for matmuls, expose row-major views otherwise
            root_array_desc(r, 1, sh, et);
            V sp = b_.param(sh, et);
            colmajor_[r] = {p, sp};
            scaleval_[r] = b_.transpose(sp, {0, 1, 3, 2});
            p = b_.transpose(p, {0, 1, 3, 2});
        }
        rootval_[r] = p;
        return p;
    }

    std::unordered_map<const ggml_tensor *, std::pair<V, V>> colmajor_;  // int8 roots: codes, scales [.., K|nb, M]
    std::unordered_map<const ggml_tensor *, size_t>          param_idx_; // root -> index of its first parameter

    // whole int8-mode weight dequantized exactly, column-major [a3, a2, K, M] f32
    V int8_weight_kxm(const ggml_tensor * R) {
        rootvalue(R);
        const V & q = colmajor_.at(R).first;
        const V & sc = colmajor_.at(R).second;
        const int64_t K = R->ne[0], M = R->ne[1], nb = K / 32;
        Shape b5 = {R->ne[3], R->ne[2], nb, 32, M};
        V c = b_.reshape(f32(q), b5);
        V s5 = b_.bcast_to(b_.reshape(sc, {R->ne[3], R->ne[2], nb, 1, M}), b5);
        return b_.reshape(b_.mul(c, s5), {R->ne[3], R->ne[2], K, M});
    }

    // per-block scales of an int8-mode tensor (or a row view of one), [ne3, ne2, ne1, ne0/32];
    // int8c: per-row scales [ne3, ne2, ne1, 1]
    V scales_of(const ggml_tensor * t) {
        const ggml_tensor * R = root_of(t);
        rootvalue(R);
        V S = scaleval_.at(R);
        if (t == R) return S;
        return row_view(S, R, t, as_int8c(R) ? 1 : R->ne[0] / 32);
    }

    // view of whole rows of a block-quantized root whose device array has row width w
    V row_view(const V & rv, const ggml_tensor * R, const ggml_tensor * X, int64_t w) {
        const int64_t rb = (int64_t) R->nb[1];
        V flat = b_.reshape(rv, {ggml_nrows(R), w});
        std::vector<Dim> dims;
        for (int k = 1; k < 4; k++) dims.push_back({k, X->ne[k], (int64_t) X->nb[k] / rb});
        V r = read_strided(flat, (int64_t) X->view_offs / rb, dims);
        return b_.reshape(r, {X->ne[3], X->ne[2], X->ne[1], w});
    }

    // codes [.., K] (any int/float type) times per-block scales [.., K/32] -> f32 [.., K]
    V apply_scales(const V & codes, const V & scales) {
        Shape lead(codes.sh.begin(), codes.sh.end() - 1);
        const int64_t K = codes.sh.back(), nb = K / 32;
        Shape b3 = lead; b3.push_back(nb); b3.push_back(32);
        Shape s3 = lead; s3.push_back(nb); s3.push_back(1);
        V c = b_.reshape(f32(codes), b3);
        V sc = b_.bcast_to(b_.reshape(scales, s3), b3);
        return b_.reshape(b_.mul(c, sc), codes.sh);
    }

    V value(const ggml_tensor * t) {
        auto it = nodeval_.find(t);
        if (it != nodeval_.end() && nodever_[t] == rootver_[root_of(t)]) return it->second;
        if (t->view_src) return read_layout(rootvalue(t->view_src), t->view_src, t);
        if (is_plain(t->type) && !ggml_is_contiguous(t)) return read_layout(rootvalue(t), t, t);
        return rootvalue(t);
    }

    V f32(const V & v) { return b_.convert(v, "f32"); }

    // ---- strided memory views ------------------------------------------------------------

    // flat: [N, tail...]; dims in ggml order (fastest first). Returns [ne_hi..ne_lo, tail...].
    V read_strided(const V & flat, int64_t off, const std::vector<Dim> & dims) {
        Shape tail(flat.sh.begin() + 1, flat.sh.end());
        const int64_t N = flat.sh[0];
        Shape out;
        for (int i = (int) dims.size() - 1; i >= 0; i--) out.push_back(dims[i].ne);
        Shape out_full = out;
        out_full.insert(out_full.end(), tail.begin(), tail.end());

        int64_t n = 1;
        bool contig = true;
        for (auto & d : dims) {
            if (d.ne > 1 && d.s != n) contig = false;
            n *= d.ne;
        }
        if (contig && off + n <= N) {
            if (off == 0 && n == N) return b_.reshape(flat, out_full);
            Shape st(flat.sh.size(), 0), lim = flat.sh;
            st[0] = off;
            lim[0] = off + n;
            return b_.reshape(b_.slice(flat, st, lim), out_full);
        }

        std::vector<Dim> act;
        for (auto & d : dims) if (d.ne > 1) act.push_back(d);
        if (act.empty()) {
            Shape st(flat.sh.size(), 0), lim = flat.sh;
            st[0] = off;
            lim[0] = off + 1;
            return b_.reshape(b_.slice(flat, st, lim), out_full);
        }
        std::stable_sort(act.begin(), act.end(), [](const Dim & a, const Dim & c) { return a.s > c.s; });
        if (box_ok(act)) {
            Shape box, sub;
            int64_t L = 0;
            box_shape(act, box, sub, L);
            V fp = pad0(flat, off + L);
            Shape st(fp.sh.size(), 0), lim = fp.sh;
            st[0] = off;
            lim[0] = off + L;
            V seg = b_.slice(fp, st, lim);
            Shape boxf = box;
            boxf.insert(boxf.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, boxf);
            Shape z(boxf.size(), 0), subf = sub;
            subf.insert(subf.end(), tail.begin(), tail.end());
            seg = b_.slice(seg, z, subf);
            Shape actsh;
            for (auto & d : act) actsh.push_back(d.ne);
            actsh.insert(actsh.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, actsh);
            // order act by k descending (target order)
            std::vector<int64_t> perm;
            for (int k = 3; k >= 0; k--) {
                for (size_t j = 0; j < act.size(); j++) if (act[j].k == k) perm.push_back((int64_t) j);
            }
            for (size_t j = 0; j < tail.size(); j++) perm.push_back((int64_t) (act.size() + j));
            seg = b_.transpose(seg, perm);
            return b_.reshape(seg, out_full);
        }
        // gather fallback
        V idx = flat_indices(off, dims, N);
        std::vector<int64_t> offd;
        for (size_t j = 0; j < tail.size(); j++) offd.push_back((int64_t) (dims.size() + j));
        Shape ss = {1};
        ss.insert(ss.end(), tail.begin(), tail.end());
        return b_.gather(flat, idx, out_full, offd, {0}, {0}, (int64_t) dims.size(), ss);
    }

    V write_strided(const V & flat, int64_t off, const std::vector<Dim> & dims, const V & v_in) {
        Shape tail(flat.sh.begin() + 1, flat.sh.end());
        const int64_t N = flat.sh[0];
        int64_t n = 1;
        bool contig = true;
        for (auto & d : dims) {
            if (d.ne > 1 && d.s != n) contig = false;
            n *= d.ne;
        }
        if (contig && off + n <= N) {
            Shape us = {n};
            us.insert(us.end(), tail.begin(), tail.end());
            V u = b_.reshape(v_in, us);
            if (off == 0 && n == N) return u;
            std::vector<int64_t> st(flat.sh.size(), 0);
            st[0] = off;
            return b_.dynamic_update_slice(flat, u, st);
        }
        std::vector<Dim> act;
        for (auto & d : dims) if (d.ne > 1) act.push_back(d);
        std::stable_sort(act.begin(), act.end(), [](const Dim & a, const Dim & c) { return a.s > c.s; });
        if (!act.empty() && box_ok(act)) {
            Shape box, sub;
            int64_t L = 0;
            box_shape(act, box, sub, L);
            V fp = pad0(flat, off + L);
            Shape st(fp.sh.size(), 0), lim = fp.sh;
            st[0] = off;
            lim[0] = off + L;
            V seg = b_.slice(fp, st, lim);
            Shape boxf = box;
            boxf.insert(boxf.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, boxf);
            // update in act order
            Shape ksh;  // dims in k-descending order
            std::vector<int> korder;
            for (int k = 3; k >= 0; k--) {
                for (size_t j = 0; j < act.size(); j++) if (act[j].k == k) { ksh.push_back(act[j].ne); korder.push_back((int) j); }
            }
            ksh.insert(ksh.end(), tail.begin(), tail.end());
            V u = b_.reshape(v_in, ksh);
            // u dims are in korder; want act order: perm[j_act] = position of j in korder
            std::vector<int64_t> perm(act.size());
            for (size_t j = 0; j < act.size(); j++) {
                for (size_t p = 0; p < korder.size(); p++) if (korder[p] == (int) j) perm[j] = (int64_t) p;
            }
            for (size_t j = 0; j < tail.size(); j++) perm.push_back((int64_t) (act.size() + j));
            u = b_.transpose(u, perm);
            Shape subf = sub;
            subf.insert(subf.end(), tail.begin(), tail.end());
            u = b_.reshape(u, subf);
            seg = b_.dynamic_update_slice(seg, u, std::vector<int64_t>(boxf.size(), 0));
            Shape segf = {L};
            segf.insert(segf.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, segf);
            std::vector<int64_t> st2(fp.sh.size(), 0);
            st2[0] = off;
            fp = b_.dynamic_update_slice(fp, seg, st2);
            Shape z(fp.sh.size(), 0), lim2 = fp.sh;
            lim2[0] = N;
            return b_.slice(fp, z, lim2);
        }
        // scatter fallback
        V idx = flat_indices(off, dims, N);
        Shape us;
        for (int i = (int) dims.size() - 1; i >= 0; i--) us.push_back(dims[i].ne);
        us.insert(us.end(), tail.begin(), tail.end());
        V u = b_.reshape(v_in, us);
        std::vector<int64_t> uwd;
        for (size_t j = 0; j < tail.size(); j++) uwd.push_back((int64_t) (dims.size() + j));
        return b_.scatter(flat, idx, u, uwd, {0}, {0}, (int64_t) dims.size());
    }

    static bool box_ok(const std::vector<Dim> & act) {
        for (size_t j = 0; j < act.size(); j++) {
            if (act[j].s <= 0) return false;
            if (j + 1 < act.size()) {
                if (act[j].s % act[j + 1].s) return false;
                if (act[j].s / act[j + 1].s < act[j + 1].ne) return false;
            }
        }
        return true;
    }

    static void box_shape(const std::vector<Dim> & act, Shape & box, Shape & sub, int64_t & L) {
        box.clear();
        sub.clear();
        box.push_back(act[0].ne);
        sub.push_back(act[0].ne);
        for (size_t j = 1; j < act.size(); j++) {
            box.push_back(act[j - 1].s / act[j].s);
            sub.push_back(act[j].ne);
        }
        if (act.back().s > 1) {
            box.push_back(act.back().s);
            sub.push_back(1);
        }
        L = act[0].ne * act[0].s;
    }

    V pad0(const V & flat, int64_t need) {
        if (need <= flat.sh[0]) return flat;
        Shape lo(flat.sh.size(), 0), hi(flat.sh.size(), 0);
        hi[0] = need - flat.sh[0];
        return b_.pad(flat, b_.scalar(0, flat.et), lo, hi);
    }

    // [ne_hi..ne_lo, 1] index tensor: off + sum_k i_k * s_k
    V flat_indices(int64_t off, const std::vector<Dim> & dims, int64_t N) {
        const std::string it = N < (1ll << 31) ? "i32" : "i64";
        Shape sh;
        for (int i = (int) dims.size() - 1; i >= 0; i--) sh.push_back(dims[i].ne);
        V acc = b_.splat((double) off, sh, it);
        for (size_t i = 0; i < dims.size(); i++) {
            if (dims[i].ne == 1) continue;
            int hd = (int) dims.size() - 1 - (int) i;
            V io = b_.iota(sh, hd, it);
            acc = b_.add(acc, b_.mul(io, b_.splat((double) dims[i].s, sh, it)));
        }
        Shape sh1 = sh;
        sh1.push_back(1);
        return b_.reshape(acc, sh1);
    }

    V read_layout(const V & rv, const ggml_tensor * R, const ggml_tensor * X) {
        if (is_plain(R->type)) {
            if (X->type != R->type) throw std::runtime_error("ggml-tpu: view type differs from root type");
            const int64_t esz = (int64_t) ggml_type_size(R->type);
            const int64_t N = rv.nelem();
            if (X->view_offs == 0 && ggml_are_same_shape(X, R) && ggml_is_contiguous(X) && ggml_is_contiguous(R)) return rv;
            V flat = b_.reshape(rv, {N});
            std::vector<Dim> dims;
            for (int k = 0; k < 4; k++) dims.push_back({k, X->ne[k], (int64_t) X->nb[k] / esz});
            return read_strided(flat, (int64_t) X->view_offs / esz, dims);
        }
        if (X == R) return rv;
        return row_view(rv, R, X, converted_on_upload(R) ? R->ne[0] : (int64_t) R->nb[1]);
    }

    V write_layout(const V & rv, const ggml_tensor * R, const ggml_tensor * X, const V & v) {
        if (!is_plain(R->type) || X->type != R->type) {
            throw std::runtime_error("ggml-tpu: unsupported in-place write into " + std::string(ggml_type_name(R->type)));
        }
        const int64_t esz = (int64_t) ggml_type_size(R->type);
        const int64_t N = rv.nelem();
        if (X->view_offs == 0 && ggml_nelements(X) == N && ggml_is_contiguous(X)) return b_.reshape(v, rv.sh);
        V flat = b_.reshape(rv, {N});
        std::vector<Dim> dims;
        for (int k = 0; k < 4; k++) dims.push_back({k, X->ne[k], (int64_t) X->nb[k] / esz});
        V nf = write_strided(flat, (int64_t) X->view_offs / esz, dims, v);
        return b_.reshape(nf, rv.sh);
    }

    // ---- helpers ------------------------------------------------------------------------

    // tile b (ggml repeat semantics) to shape sh
    V tile(const V & bv, const Shape & sh) {
        if (bv.sh == sh) return bv;
        Shape inter;
        std::vector<int64_t> dims;
        for (size_t i = 0; i < sh.size(); i++) {
            inter.push_back(sh[i] / bv.sh[i]);
            inter.push_back(bv.sh[i]);
            dims.push_back((int64_t) (2 * i + 1));
        }
        return b_.reshape(b_.broadcast_in_dim(bv, inter, dims), sh);
    }

    // reduce along last dim, keep it as size 1
    V reduce_last(const V & x, const char * kind) {
        V r = b_.reduce(x, {x.rank() - 1}, kind);
        Shape sh = x.sh;
        sh.back() = 1;
        return b_.reshape(r, sh);
    }

    V erf(const V & x) {
        // Abramowitz & Stegun 7.1.26, |error| <= 1.5e-7
        V ax = b_.unary("abs", x);
        V t = b_.div(b_.splat(1.0, x.sh, x.et), b_.add_s(b_.mul_s(ax, 0.3275911), 1.0));
        const double a[5] = {0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429};
        V p = b_.splat(a[4], x.sh, x.et);
        for (int i = 3; i >= 0; i--) p = b_.add_s(b_.mul(p, t), a[i]);
        p = b_.mul(p, t);
        V e = b_.unary("exponential", b_.unary("negate", b_.mul(ax, ax)));
        V y = b_.sub(b_.splat(1.0, x.sh, x.et), b_.mul(p, e));
        return b_.mul(b_.unary("sign", x), y);
    }

    V act_gelu(const V & x) {
        const double c = 0.79788456080286535587989211986876, a = 0.044715;
        V inner = b_.mul_s(b_.mul(x, b_.add_s(b_.mul_s(b_.mul(x, x), a), 1.0)), c);
        return b_.mul(b_.mul_s(x, 0.5), b_.add_s(b_.unary("tanh", inner), 1.0));
    }
    V act_gelu_erf(const V & x) {
        return b_.mul(b_.mul_s(x, 0.5), b_.add_s(erf(b_.mul_s(x, 0.70710678118654752440084436210484)), 1.0));
    }
    V act_gelu_quick(const V & x) { return b_.mul(x, b_.unary("logistic", b_.mul_s(x, 1.702))); }
    V act_silu(const V & x) { return b_.mul(x, b_.unary("logistic", x)); }
    V act_relu(const V & x) { return b_.max(x, b_.splat(0, x.sh, x.et)); }

    // dequantize [.., row_bytes] ui8 -> [.., ne0] f32
    V dequant(const V & q, ggml_type type, int64_t ne0) {
        Shape lead(q.sh.begin(), q.sh.end() - 1);
        const int64_t nb = ne0 / ggml_blck_size(type);
        const int64_t bs = (int64_t) ggml_type_size(type);
        Shape bsh = lead;
        bsh.push_back(nb);
        Shape blk = bsh;
        blk.push_back(bs);
        V x = b_.reshape(q, blk);
        Shape st(blk.size(), 0), lim = blk;
        lim.back() = 2;
        V dbytes = b_.slice(x, st, lim);
        V d = b_.convert(b_.bitcast_convert(dbytes, bsh, "f16"), "f32");
        Shape bsh1 = bsh;
        bsh1.push_back(1);
        d = b_.reshape(d, bsh1);
        st.back() = 2;
        lim.back() = bs;
        V qs = b_.slice(x, st, lim);
        V vals;
        Shape vsh = bsh;
        if (type == GGML_TYPE_Q4_0) {
            V lo = b_.binary("and", qs, b_.splat(15, qs.sh, "ui8"));
            V hi = b_.binary("shift_right_logical", qs, b_.splat(4, qs.sh, "ui8"));
            V both = b_.concat({lo, hi}, (int) qs.rank() - 1);
            vals = b_.add_s(b_.convert(both, "f32"), -8.0);
            vsh.push_back(32);
        } else {  // Q8_0
            V s8 = b_.bitcast_convert(qs, qs.sh, "i8");
            vals = b_.convert(s8, "f32");
            vsh.push_back(32);
        }
        V y = b_.mul(vals, b_.bcast_to(d, vals.sh));
        Shape out = lead;
        out.push_back(ne0);
        return b_.reshape(y, out);
    }

    // value of a float-or-quant tensor as f32 in shape4
    V f32_value(const ggml_tensor * t) {
        V v = value(t);
        if (as_int8c(root_of(t))) return b_.mul(f32(v), b_.bcast_to(scales_of(t), v.sh));
        if (as_int8(t)) return apply_scales(v, scales_of(t));
        if (as_packed(root_of(t))) return dequant(v, t->type, t->ne[0]);
        return f32(v);
    }

    V compute(const ggml_tensor * X);
    V op_mul_mat(const ggml_tensor * X);
    V op_rope(const ggml_tensor * X);
    V op_get_rows(const ggml_tensor * X);
    V op_set_rows(const ggml_tensor * X);
    V op_mul_mat_id(const ggml_tensor * X);
    V op_soft_max(const ggml_tensor * X);
    V op_flash_attn(const ggml_tensor * X);
    V softmax_last(const V & x, const V * sink, int head_dim);
    V op_glu(const ggml_tensor * X);
    V op_unary(const ggml_tensor * X);
};

V Lowerer::op_mul_mat(const ggml_tensor * X) {
    const ggml_tensor * a = X->src[0];
    const ggml_tensor * bt = X->src[1];
    static const bool blockwise = [] {
        const char * e = getenv("GGML_TPU_INT8_MATMUL");
        return e && strcmp(e, "blockwise") == 0;
    }();
    if (as_int8(a) && a == root_of(a) && blockwise) {
        // y[n,m] = sum_b s[b,m] * sum_{j<32} q[32b+j, m] x[n, 32b+j]: convert the codes only, scale the partial sums
        rootvalue(a);
        const V & q = colmajor_.at(a).first;    // [a3, a2, K, M] i8
        const V & sc = colmajor_.at(a).second;  // [a3, a2, nb, M] f32
        const int64_t K = a->ne[0], M = a->ne[1], nb = K / 32;
        const int64_t b3 = bt->ne[3], b2 = bt->ne[2], N = bt->ne[1];
        const int64_t r2 = b2 / a->ne[2], r3 = b3 / a->ne[3];
        const std::string cet = prec_ != "HIGHEST" ? "bf16" : "f32";
        auto bb = [&](const V & v, int64_t d2) {
            if (r2 == 1 && r3 == 1) return v;
            V t = b_.broadcast_in_dim(v, {a->ne[3], r3, a->ne[2], r2, d2, M}, {0, 2, 4, 5});
            return b_.reshape(t, {b3, b2, d2, M});
        };
        V Q = b_.convert(b_.reshape(bb(q, K), {b3, b2, nb, 32, M}), cet);
        V S = bb(sc, nb);
        V B = b_.convert(b_.reshape(f32(value(bt)), {b3, b2, N, nb, 32}), cet);
        // batch (b3, b2, nb), contract the block's 32 weights -> [b3, b2, nb, N, M]
        V part = b_.dot_general(B, Q, {0, 1, 3}, {0, 1, 2}, {4}, {3}, "f32", prec_.c_str());
        V Sb = b_.broadcast_in_dim(S, {b3, b2, nb, N, M}, {0, 1, 2, 4});
        return b_.reduce(b_.mul(part, Sb), {2}, "add");
    }
    if (as_int8c(root_of(a))) {
        // y[n, m] = s[m] * sum_k x[n, k] q[m, k]: the matrix unit reads the int8 codes, the row scale is applied
        // to the (much smaller) result
        const bool lowp = prec_ != "HIGHEST";
        V Q = b_.convert(value(a), lowp ? "bf16" : "f32");  // [a3, a2, M, K]
        V S = scales_of(a);                                   // [a3, a2, M, 1]
        V B = f32(value(bt));                                 // [b3, b2, N, K]
        if (lowp) B = b_.convert(B, "bf16");
        const int64_t M = a->ne[1], N = bt->ne[1];
        const int64_t r2 = bt->ne[2] / a->ne[2], r3 = bt->ne[3] / a->ne[3];
        if (r2 > 1 || r3 > 1) {
            Q = b_.reshape(b_.broadcast_in_dim(Q, {a->ne[3], r3, a->ne[2], r2, M, a->ne[0]}, {0, 2, 4, 5}),
                           {bt->ne[3], bt->ne[2], M, a->ne[0]});
            S = b_.reshape(b_.broadcast_in_dim(S, {a->ne[3], r3, a->ne[2], r2, M, 1}, {0, 2, 4, 5}),
                           {bt->ne[3], bt->ne[2], M, 1});
        }
        V Y = b_.dot_general(B, Q, {0, 1}, {0, 1}, {3}, {3}, "f32", prec_.c_str());  // [b3, b2, N, M]
        V Sr = b_.reshape(S, {S.sh[0], S.sh[1], 1, M});
        return b_.mul(Y, b_.broadcast_in_dim(Sr, {Y.sh[0], Y.sh[1], N, M}, {0, 1, 2, 3}));
    }
    if (as_int8(a) && a == root_of(a)) {
        // whole int8-mode weight: use the column-major device arrays directly
        V W = int8_weight_kxm(a);                                   // [a3, a2, K, M] f32
        V B = f32(value(bt));                                       // [b3, b2, N, K]
        const int64_t r2 = bt->ne[2] / a->ne[2], r3 = bt->ne[3] / a->ne[3];
        if (r2 > 1 || r3 > 1) {
            W = b_.broadcast_in_dim(W, {a->ne[3], r3, a->ne[2], r2, a->ne[0], a->ne[1]}, {0, 2, 4, 5});
            W = b_.reshape(W, {bt->ne[3], bt->ne[2], a->ne[0], a->ne[1]});
        }
        if (prec_ != "HIGHEST") {
            W = b_.convert(W, "bf16");
            B = b_.convert(B, "bf16");
        }
        return b_.dot_general(B, W, {0, 1}, {0, 1}, {3}, {2}, "f32", prec_.c_str());
    }
    // HIGHEST keeps everything in f32; otherwise feed the matrix unit bf16 operands with f32 accumulation
    const bool lowp = prec_ != "HIGHEST";
    V A = f32_value(a);   // [a3, a2, M, K]
    V B = f32(value(bt));  // [b3, b2, N, K]
    if (lowp) {
        A = b_.convert(A, "bf16");
        B = b_.convert(B, "bf16");
    }
    const int64_t r2 = bt->ne[2] / a->ne[2], r3 = bt->ne[3] / a->ne[3];
    if (r2 > 1 || r3 > 1) {
        Shape inter = {a->ne[3], r3, a->ne[2], r2, a->ne[1], a->ne[0]};
        A = b_.broadcast_in_dim(A, inter, {0, 2, 4, 5});
        A = b_.reshape(A, {bt->ne[3], bt->ne[2], a->ne[1], a->ne[0]});
    }
    return b_.dot_general(B, A, {0, 1}, {0, 1}, {3}, {3}, "f32", prec_.c_str());
}

// mul_mat_id: as [K, M, E], b [K, Ub, T], ids [U, T] -> [M, U, T]: token t, slot u uses expert ids[u, t] and
// input row b[:, u % Ub, t]. Few rows (decode): gather the selected experts' weights. Many rows (prompt): run
// every expert on every row and pick the results, which reads each expert once (in row chunks that bound the
// intermediate).
V Lowerer::op_mul_mat_id(const ggml_tensor * X) {
    const ggml_tensor * as = X->src[0], * bt = X->src[1], * ids = X->src[2];
    const int64_t K = as->ne[0], M = as->ne[1], E = as->ne[2];
    const int64_t Ub = bt->ne[1], T = bt->ne[2], U = ids->ne[0];
    const bool lowp = prec_ != "HIGHEST";
    const std::string cet = lowp ? "bf16" : "f32";
    const bool i8c = as_int8c(as);

    V W = b_.reshape(value(as), {E, M, K});  // codes (int8c), bf16 (dequantized) or float
    V Sc;
    if (i8c) Sc = b_.reshape(scales_of(as), {E, M});
    W = b_.convert(W, cet);
    V Bv = b_.convert(b_.reshape(f32(value(bt)), {T, Ub, K}), cet);
    V Iraw = b_.reshape(value(ids), {T, U});  // -1 = skipped slot: its output row is 0
    V I = b_.clamp(b_.scalar(0, "i32"), Iraw, b_.scalar((double) (E - 1), "i32"));

    const bool gather_w = T * U <= 2 * E;
    const int64_t budget = (int64_t) 1 << 27;  // elements per chunk intermediate
    int64_t tc = gather_w ? std::max<int64_t>(1, budget / std::max<int64_t>(1, U * M * K)) : std::max<int64_t>(1, budget / std::max<int64_t>(1, Ub * E * M));
    tc = std::min(tc, T);
    std::vector<V> parts;
    for (int64_t t0 = 0; t0 < T; t0 += tc) {
        const int64_t n = std::min(tc, T - t0);
        V Ic = b_.slice(I, {t0, 0}, {t0 + n, U});
        V Bc = b_.slice(Bv, {t0, 0, 0}, {t0 + n, Ub, K});
        if (Ub != U) Bc = tile(Bc, {n, U, K});  // ggml: row u reads b[:, u % Ub]
        V Y;
        if (gather_w) {
            V I3 = b_.reshape(Ic, {n, U, 1});
            V Wg = b_.gather(W, I3, {n, U, M, K}, {2, 3}, {0}, {0}, 2, {1, M, K});
            Y = b_.dot_general(Bc, Wg, {0, 1}, {0, 1}, {2}, {3}, "f32", prec_.c_str());  // [n, U, M]
            if (i8c) Y = b_.mul(Y, b_.gather(Sc, I3, {n, U, M}, {2}, {0}, {0}, 2, {1, M}));
        } else {
            V Bu = b_.slice(Bv, {t0, 0, 0}, {t0 + n, Ub, K});                               // [n, Ub, K]
            V Ya = b_.dot_general(Bu, W, {}, {}, {2}, {2}, "f32", prec_.c_str());         // [n, Ub, E, M]
            if (i8c) Ya = b_.mul(Ya, b_.broadcast_in_dim(Sc, Ya.sh, {2, 3}));
            // pick [t, u % Ub, ids[t, u], :]
            V tt = b_.iota({n, U, 1}, 0, "i32");
            V uu = b_.iota({n, U, 1}, 1, "i32");
            if (Ub == 1) uu = b_.splat(0, {n, U, 1}, "i32");
            else if (Ub != U) uu = b_.binary("remainder", uu, b_.splat((double) Ub, {n, U, 1}, "i32"));
            V idx = b_.concat({tt, uu, b_.reshape(Ic, {n, U, 1})}, 2);
            Y = b_.gather(Ya, idx, {n, U, M}, {2}, {0, 1, 2}, {0, 1, 2}, 2, {1, 1, 1, M});
        }
        parts.push_back(Y);
    }
    V out = parts.size() == 1 ? parts[0] : b_.concat(parts, 0);
    V valid = b_.broadcast_in_dim(b_.compare("GE", Iraw, b_.splat(0, {T, U}, "i32")), {T, U, M}, {0, 1});
    out = b_.select(valid, out, b_.splat(0, {T, U, M}, "f32"));
    return b_.reshape(out, {1, T, U, M});
}

V Lowerer::op_rope(const ggml_tensor * X) {
    const ggml_tensor * s0 = X->src[0];
    const int32_t * ip = (const int32_t *) X->op_params;
    const int n_dims = ip[1], mode = ip[2], n_ctx_orig = ip[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base, ip + 5, 4);
    memcpy(&freq_scale, ip + 6, 4);
    memcpy(&ext_factor, ip + 7, 4);
    memcpy(&attn_factor, ip + 8, 4);
    memcpy(&beta_fast, ip + 9, 4);
    memcpy(&beta_slow, ip + 10, 4);
    const int n_offs = ip[15];

    const int64_t ne0 = s0->ne[0], ne1 = s0->ne[1], ne2 = s0->ne[2], ne3 = s0->ne[3];
    const int64_t K = n_dims / 2;

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(X), corr_dims);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    float mscale = attn_factor;
    if (ext_factor != 0.0f) mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);

    std::vector<float> w(K);
    float th = 1.0f;
    for (int64_t k = 0; k < K; k++) {
        float c = freq_scale;
        if (ext_factor != 0.0f) {
            const int64_t i0 = 2 * k;
            const float y = (i0 / 2 - corr_dims[0]) / std::max(0.001f, corr_dims[1] - corr_dims[0]);
            const float ramp = 1 - std::min(1.0f, std::max(0.0f, y));
            const float rm = ramp * ext_factor;
            c = freq_scale * (1 - rm) + rm;
        }
        w[k] = th * c;
        th *= theta_scale;
    }
    V W = b_.dense_f32(w, {K});
    if (X->src[2]) {
        V ff = f32(value(X->src[2]));
        ff = b_.reshape(ff, {X->src[2]->ne[0]});
        ff = b_.slice(ff, {0}, {K});
        W = b_.div(W, ff);
    }
    V pos = b_.convert(b_.reshape(value(X->src[1]), {X->src[1]->ne[0]}), "f32");
    pos = b_.slice(pos, {0}, {ne2});
    V theta = b_.mul(b_.broadcast_in_dim(pos, {ne2, K}, {0}), b_.broadcast_in_dim(W, {ne2, K}, {1}));
    V cs = b_.mul_s(b_.unary("cosine", theta), mscale);
    V sn = b_.mul_s(b_.unary("sine", theta), mscale);
    Shape csh = {ne3, ne2, ne1, K};
    cs = b_.broadcast_in_dim(cs, csh, {1, 3});
    sn = b_.broadcast_in_dim(sn, csh, {1, 3});

    V x = f32(value(s0));
    V xr = b_.slice(x, {0, 0, 0, n_offs}, {ne3, ne2, ne1, n_offs + n_dims});
    V x0, x1;
    if (mode == GGML_ROPE_TYPE_NORMAL) {
        V xp = b_.reshape(xr, {ne3, ne2, ne1, K, 2});
        x0 = b_.reshape(b_.slice(xp, {0, 0, 0, 0, 0}, {ne3, ne2, ne1, K, 1}), csh);
        x1 = b_.reshape(b_.slice(xp, {0, 0, 0, 0, 1}, {ne3, ne2, ne1, K, 2}), csh);
    } else {
        x0 = b_.slice(xr, {0, 0, 0, 0}, {ne3, ne2, ne1, K});
        x1 = b_.slice(xr, {0, 0, 0, K}, {ne3, ne2, ne1, 2 * K});
    }
    V y0 = b_.sub(b_.mul(x0, cs), b_.mul(x1, sn));
    V y1 = b_.add(b_.mul(x0, sn), b_.mul(x1, cs));
    V y;
    if (mode == GGML_ROPE_TYPE_NORMAL) {
        Shape s5 = {ne3, ne2, ne1, K, 1};
        y = b_.reshape(b_.concat({b_.reshape(y0, s5), b_.reshape(y1, s5)}, 4), {ne3, ne2, ne1, (int64_t) n_dims});
    } else {
        y = b_.concat({y0, y1}, 3);
    }
    std::vector<V> parts;
    if (n_offs > 0) parts.push_back(b_.slice(x, {0, 0, 0, 0}, {ne3, ne2, ne1, n_offs}));
    parts.push_back(y);
    if (n_offs + n_dims < ne0) parts.push_back(b_.slice(x, {0, 0, 0, n_offs + n_dims}, {ne3, ne2, ne1, ne0}));
    return b_.concat(parts, 3);
}

V Lowerer::op_get_rows(const ggml_tensor * X) {
    const ggml_tensor * a = X->src[0];
    const ggml_tensor * ix = X->src[1];
    V A = value(a);  // [a3, a2, a1, a0 or rowbytes]
    V I = b_.reshape(value(ix), {ix->ne[2], ix->ne[1], ix->ne[0]});  // [i3=a3, i2=a2, n]
    Shape ish = {ix->ne[2], ix->ne[1], ix->ne[0], 1};
    V c3 = b_.iota(ish, 0, "i32");
    V c2 = b_.iota(ish, 1, "i32");
    V c1 = b_.reshape(I, ish);
    V idx = b_.concat({c3, c2, c1}, 3);
    const int64_t w = A.sh[3];
    Shape out = {ix->ne[2], ix->ne[1], ix->ne[0], w};
    V g = b_.gather(A, idx, out, {3}, {0, 1, 2}, {0, 1, 2}, 3, {1, 1, 1, w});
    if (as_int8c(root_of(a))) {
        V S = scales_of(a);
        V gs = b_.gather(S, idx, {ix->ne[2], ix->ne[1], ix->ne[0], 1}, {3}, {0, 1, 2}, {0, 1, 2}, 3, {1, 1, 1, 1});
        return b_.mul(f32(g), b_.bcast_to(gs, out));
    }
    if (as_int8(a)) {
        V S = scales_of(a);
        const int64_t nb = S.sh[3];
        V gs = b_.gather(S, idx, {ix->ne[2], ix->ne[1], ix->ne[0], nb}, {3}, {0, 1, 2}, {0, 1, 2}, 3, {1, 1, 1, nb});
        return apply_scales(g, gs);
    }
    if (as_packed(root_of(a))) return dequant(g, a->type, a->ne[0]);
    return g;
}

V Lowerer::op_set_rows(const ggml_tensor * X) {
    const ggml_tensor * src = X->src[0];   // [nc, nr, ne02, ne03]
    const ggml_tensor * ix  = X->src[1];   // [nr, ne11, ne12]
    const ggml_tensor * dst = X->src[2];   // [nc, ne1, ne02, ne03]
    V D = value(dst);
    V S = b_.convert(value(src), et_of(X->type));
    const int64_t nr = src->ne[1], ne02 = src->ne[2], ne03 = src->ne[3];
    V I = b_.convert(value(ix), "i32");           // [1, ne12, ne11, nr]
    I = tile(I, {1, ne03, ne02, nr});
    Shape ish = {ne03, ne02, nr, 1};
    I = b_.reshape(I, ish);
    V c3 = b_.iota(ish, 0, "i32");
    V c2 = b_.iota(ish, 1, "i32");
    V idx = b_.concat({c3, c2, I}, 3);
    return b_.scatter(D, idx, S, {3}, {0, 1, 2}, {0, 1, 2}, 3);
}

// ALiBi slope per head (ggml_compute_forward_soft_max_f32): [n_head]
static std::vector<float> alibi_slopes(int64_t n_head, float max_bias) {
    std::vector<float> s(n_head, 1.0f);
    if (max_bias <= 0.0f) return s;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2((double) n_head));
    const float m0 = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    for (int64_t h = 0; h < n_head; h++) {
        s[h] = h < (int64_t) n_head_log2 ? powf(m0, (float) (h + 1)) : powf(m1, (float) (2 * (h - n_head_log2) + 1));
    }
    return s;
}

// softmax over the last dim of x [.., H, N, L]; sink: optional per-head logit [H] that joins the
// normalization but contributes no value (attention sinks)
V Lowerer::softmax_last(const V & x, const V * sink, int head_dim) {
    // a row with every logit at -inf (fully masked) gives 0, as on the CPU, not NaN
    Shape s1 = x.sh;
    s1.back() = 1;
    V mx = b_.max(reduce_last(x, "maximum"), b_.splat(-3.0e38, s1, "f32"));  // [.., 1]
    V sk;
    if (sink) {
        std::vector<int64_t> d = {(int64_t) head_dim};
        sk = b_.broadcast_in_dim(*sink, mx.sh, d);
        mx = b_.max(mx, sk);
    }
    V e = b_.unary("exponential", b_.sub(x, b_.bcast_to(mx, x.sh)));
    V s = reduce_last(e, "add");
    if (sink) s = b_.add(s, b_.unary("exponential", b_.sub(sk, mx)));
    s = b_.select(b_.compare("EQ", s, b_.splat(0, s.sh, s.et)), b_.splat(1, s.sh, s.et), s);
    return b_.div(e, b_.bcast_to(s, x.sh));
}

V Lowerer::op_soft_max(const ggml_tensor * X) {
    float scale, max_bias;
    memcpy(&scale, (const float *) X->op_params + 0, 4);
    memcpy(&max_bias, (const float *) X->op_params + 1, 4);
    V x = f32(value(X->src[0]));  // [ne3, ne2 (heads), ne1 (rows), ne0]
    if (scale != 1.0f) x = b_.mul_s(x, scale);
    if (X->src[1]) {
        const ggml_tensor * m = X->src[1];
        V mv = f32(value(m));
        mv = b_.slice(mv, {0, 0, 0, 0}, {m->ne[3], m->ne[2], X->ne[1], m->ne[0]});
        mv = tile(mv, x.sh);
        if (max_bias > 0.0f) {
            V sl = b_.dense_f32(alibi_slopes(X->ne[2], max_bias), {X->ne[2]});
            mv = b_.mul(mv, b_.broadcast_in_dim(sl, x.sh, {1}));
        }
        x = b_.add(x, mv);
    }
    if (X->src[2]) {
        V sk = b_.reshape(f32(value(X->src[2])), {X->src[2]->ne[0]});
        return softmax_last(x, &sk, 1);
    }
    return softmax_last(x, nullptr, 0);
}

// ggml_flash_attn_ext: q [D, N, H, B], k [D, L, Hkv, B], v [Dv, L, Hkv, B], mask [L, Npad, Hm, Bm], sinks [H]
// -> [Dv, H, N, B] (note: heads and tokens swapped)
V Lowerer::op_flash_attn(const ggml_tensor * X) {
    const ggml_tensor * q = X->src[0], * k = X->src[1], * v = X->src[2], * m = X->src[3], * snk = X->src[4];
    float scale, max_bias, softcap;
    memcpy(&scale, (const float *) X->op_params + 0, 4);
    memcpy(&max_bias, (const float *) X->op_params + 1, 4);
    memcpy(&softcap, (const float *) X->op_params + 2, 4);
    const int64_t D = q->ne[0], N = q->ne[1], H = q->ne[2], B = q->ne[3];
    const int64_t L = k->ne[1], Hkv = k->ne[2], Dv = v->ne[0], G = H / Hkv;
    const bool lowp = prec_ != "HIGHEST";
    const std::string cet = lowp ? "bf16" : "f32";

    V Q = b_.convert(value(q), cet);  // [B, H, N, D]
    V K = b_.convert(value(k), cet);  // [Bk, Hkv, L, D]
    V Vv = b_.convert(value(v), cet); // [Bk, Hkv, L, Dv]
    int64_t Lr = L;
    if (const ggml_tensor * rows = X->src[5]) {
        // stream b attends to cache rows rows[b, 0..Lr) (-1 = padding, masked): gather them from the shared cache
        Lr = rows->ne[0];
        V R = b_.reshape(value(rows), {B, Lr});
        R = b_.clamp(b_.scalar(0, "i32"), R, b_.scalar((double) (L - 1), "i32"));
        V I = b_.reshape(R, {B, Lr, 1});
        auto take = [&](const V & C, int64_t d) {
            V C3 = b_.reshape(C, {Hkv, L, d});
            V g = b_.gather(C3, I, {B, Lr, Hkv, d}, {2, 3}, {1}, {1}, 2, {Hkv, 1, d});
            return b_.transpose(g, {0, 2, 1, 3});  // [B, Hkv, Lr, d]
        };
        K = take(K, D);
        Vv = take(Vv, Dv);
    } else if (k->ne[3] != B) {
        K = tile(K, {B, Hkv, L, D});
        Vv = tile(Vv, {B, Hkv, L, Dv});
    }
    // fold the scale into Q (cheaper than scaling the [.., N, L] scores)
    Q = b_.reshape(Q, {B, Hkv, G, N, D});
    V S = b_.dot_general(Q, K, {0, 1}, {0, 1}, {4}, {3}, "f32", prec_.c_str());  // [B, Hkv, G, N, L]
    S = b_.mul_s(S, scale);
    if (softcap != 0.0f) S = b_.mul_s(b_.unary("tanh", b_.mul_s(S, 1.0 / softcap)), softcap);
    S = b_.reshape(S, {B, H, N, Lr});
    if (m) {
        V mv = f32(value(m));  // [Bm, Hm, Npad, Lr]
        mv = b_.slice(mv, {0, 0, 0, 0}, {m->ne[3], m->ne[2], N, Lr});
        mv = tile(mv, {B, H, N, Lr});
        if (max_bias > 0.0f) {
            V sl = b_.dense_f32(alibi_slopes(H, max_bias), {H});
            mv = b_.mul(mv, b_.broadcast_in_dim(sl, {B, H, N, Lr}, {1}));
        }
        S = b_.add(S, mv);
    }
    if (const ggml_tensor * bias = X->src[6]) {
        // mask[key, query] += bias[bias_idxs[key, query], head, query]; bias [nbins, H, N*B], idxs [Lr, N*B]
        const ggml_tensor * bidx = X->src[7];
        const int64_t nbins = bias->ne[0], NQ = N * B;
        V Bv = b_.reshape(f32(value(bias)), {NQ, H, nbins});
        V Ix = b_.reshape(value(bidx), {NQ, Lr});
        Ix = b_.clamp(b_.scalar(0, "i32"), Ix, b_.scalar((double) (nbins - 1), "i32"));
        V qi = b_.iota({NQ, Lr, 1}, 0, "i32");
        V idx = b_.concat({qi, b_.reshape(Ix, {NQ, Lr, 1})}, 2);  // (query, bin)
        V g = b_.gather(Bv, idx, {NQ, Lr, H}, {2}, {0, 2}, {0, 2}, 2, {1, H, 1});  // [NQ, Lr, H]
        g = b_.reshape(b_.transpose(g, {0, 2, 1}), {B, N, H, Lr});
        S = b_.add(S, b_.transpose(g, {0, 2, 1, 3}));
    }
    V P;
    if (snk) {
        V sk = b_.reshape(f32(value(snk)), {H});
        P = softmax_last(S, &sk, 1);
    } else {
        P = softmax_last(S, nullptr, 0);
    }
    P = b_.reshape(b_.convert(P, cet), {B, Hkv, G, N, Lr});
    V O = b_.dot_general(P, Vv, {0, 1}, {0, 1}, {4}, {2}, "f32", prec_.c_str());  // [B, Hkv, G, N, Dv]
    O = b_.reshape(O, {B, H, N, Dv});
    return b_.transpose(O, {0, 2, 1, 3});  // [B, N, H, Dv] = shape4 of [Dv, H, N, B]
}

V Lowerer::op_glu(const ggml_tensor * X) {
    const int32_t swapped = ggml_get_op_params_i32(X, 1);
    V a, g;
    if (X->src[1]) {
        a = f32(value(X->src[0]));
        g = f32(value(X->src[1]));
    } else {
        V x = f32(value(X->src[0]));
        const int64_t nc = X->ne[0];
        a = b_.slice(x, {0, 0, 0, 0}, {x.sh[0], x.sh[1], x.sh[2], nc});
        g = b_.slice(x, {0, 0, 0, nc}, {x.sh[0], x.sh[1], x.sh[2], 2 * nc});
    }
    if (swapped) std::swap(a, g);
    V act;
    switch (ggml_get_glu_op(X)) {
        case GGML_GLU_OP_REGLU:       act = act_relu(a); break;
        case GGML_GLU_OP_GEGLU:       act = act_gelu(a); break;
        case GGML_GLU_OP_SWIGLU:      act = act_silu(a); break;
        case GGML_GLU_OP_GEGLU_ERF:   act = act_gelu_erf(a); break;
        case GGML_GLU_OP_GEGLU_QUICK: act = act_gelu_quick(a); break;
        case GGML_GLU_OP_SWIGLU_OAI: {
            // gpt-oss: x = min(x, limit), g = clamp(g, -limit, limit), x * sigmoid(alpha x) * (g + 1)
            const float alpha = ggml_get_op_params_f32(X, 2), limit = ggml_get_op_params_f32(X, 3);
            V xa = b_.min(a, b_.splat(limit, a.sh, a.et));
            V gc = b_.clamp(b_.scalar(-limit, "f32"), g, b_.scalar(limit, "f32"));
            return b_.mul(b_.mul(xa, b_.unary("logistic", b_.mul_s(xa, alpha))), b_.add_s(gc, 1.0));
        }
        default: throw std::runtime_error("ggml-tpu: unsupported glu op");
    }
    return b_.mul(act, g);
}

V Lowerer::op_unary(const ggml_tensor * X) {
    V x = f32(value(X->src[0]));
    switch (ggml_get_unary_op(X)) {
        case GGML_UNARY_OP_ABS:         return b_.unary("abs", x);
        case GGML_UNARY_OP_SGN:         return b_.unary("sign", x);
        case GGML_UNARY_OP_NEG:         return b_.unary("negate", x);
        case GGML_UNARY_OP_STEP: {
            V z = b_.splat(0, x.sh, x.et);
            return b_.select(b_.compare("GT", x, z), b_.splat(1, x.sh, x.et), z);
        }
        case GGML_UNARY_OP_TANH:        return b_.unary("tanh", x);
        case GGML_UNARY_OP_ELU: {
            V z = b_.splat(0, x.sh, x.et);
            return b_.select(b_.compare("GT", x, z), x, b_.unary("exponential_minus_one", x));
        }
        case GGML_UNARY_OP_RELU:        return act_relu(x);
        case GGML_UNARY_OP_SIGMOID:     return b_.unary("logistic", x);
        case GGML_UNARY_OP_GELU:        return act_gelu(x);
        case GGML_UNARY_OP_GELU_QUICK:  return act_gelu_quick(x);
        case GGML_UNARY_OP_SILU:        return act_silu(x);
        case GGML_UNARY_OP_HARDSWISH:
        case GGML_UNARY_OP_HARDSIGMOID: {
            V hs = b_.clamp(b_.scalar(0, "f32"), b_.mul_s(b_.add_s(x, 3.0), 1.0 / 6.0), b_.scalar(1, "f32"));
            return ggml_get_unary_op(X) == GGML_UNARY_OP_HARDSWISH ? b_.mul(x, hs) : hs;
        }
        case GGML_UNARY_OP_EXP:         return b_.unary("exponential", x);
        case GGML_UNARY_OP_GELU_ERF:    return act_gelu_erf(x);
        case GGML_UNARY_OP_SOFTPLUS: {
            // max(x, 0) + log1p(exp(-|x|)): no overflow for large |x|
            V z = b_.splat(0, x.sh, x.et);
            return b_.add(b_.max(x, z), b_.unary("log_plus_one", b_.unary("exponential", b_.unary("negate", b_.unary("abs", x)))));
        }
        default: throw std::runtime_error("ggml-tpu: unsupported unary op");
    }
}

V Lowerer::compute(const ggml_tensor * X) {
    const std::string oet = et_of(X->type);
    switch (X->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            V a = f32(value(X->src[0]));
            V c = tile(f32(value(X->src[1])), a.sh);
            const char * op = X->op == GGML_OP_ADD ? "add" : X->op == GGML_OP_SUB ? "subtract"
                            : X->op == GGML_OP_MUL ? "multiply" : "divide";
            return b_.binary(op, a, c);
        }
        case GGML_OP_SCALE: {
            const float s = ggml_get_op_params_f32(X, 0), bias = ggml_get_op_params_f32(X, 1);
            V x = f32(value(X->src[0]));
            x = b_.mul_s(x, s);
            if (bias != 0.0f) x = b_.add_s(x, bias);
            return x;
        }
        case GGML_OP_SQR:  { V x = f32(value(X->src[0])); return b_.mul(x, x); }
        case GGML_OP_SQRT: return b_.unary("sqrt", f32(value(X->src[0])));
        case GGML_OP_LOG:  return b_.unary("log", f32(value(X->src[0])));
        case GGML_OP_SIN:  return b_.unary("sine", f32(value(X->src[0])));
        case GGML_OP_COS:  return b_.unary("cosine", f32(value(X->src[0])));
        case GGML_OP_CLAMP: {
            const float lo = ggml_get_op_params_f32(X, 0), hi = ggml_get_op_params_f32(X, 1);
            return b_.clamp(b_.scalar(lo, "f32"), f32(value(X->src[0])), b_.scalar(hi, "f32"));
        }
        case GGML_OP_SUM_ROWS: return reduce_last(f32(value(X->src[0])), "add");
        case GGML_OP_MEAN: {
            V r = reduce_last(f32(value(X->src[0])), "add");
            return b_.mul_s(r, 1.0 / (double) X->src[0]->ne[0]);
        }
        case GGML_OP_SUM: {
            V x = f32(value(X->src[0]));
            return b_.reshape(b_.reduce(x, {0, 1, 2, 3}, "add"), {1, 1, 1, 1});
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            const float eps = ggml_get_op_params_f32(X, 0);
            V x = f32(value(X->src[0]));
            const double inv_n = 1.0 / (double) x.sh[3];
            if (X->op == GGML_OP_NORM) {
                V mean = b_.bcast_to(b_.mul_s(reduce_last(x, "add"), inv_n), x.sh);
                x = b_.sub(x, mean);
            }
            V ms = b_.mul_s(reduce_last(b_.mul(x, x), "add"), inv_n);
            V r = b_.unary("rsqrt", b_.add_s(ms, eps));
            return b_.mul(x, b_.bcast_to(r, x.sh));
        }
        case GGML_OP_UNARY:    return op_unary(X);
        case GGML_OP_GLU:      return op_glu(X);
        case GGML_OP_SOFT_MAX: return op_soft_max(X);
        case GGML_OP_FLASH_ATTN_EXT: return op_flash_attn(X);
        case GGML_OP_ROPE:     return op_rope(X);
        case GGML_OP_MUL_MAT:  return op_mul_mat(X);
        case GGML_OP_GET_ROWS: return op_get_rows(X);
        case GGML_OP_SET_ROWS: return op_set_rows(X);
        case GGML_OP_MUL_MAT_ID: return op_mul_mat_id(X);
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K: {
            V x = f32(value(X->src[0]));
            V io = b_.iota(x.sh, 3, "i32");
            const bool desc = X->op == GGML_OP_TOP_K || ggml_get_op_params_i32(X, 0) == GGML_SORT_ORDER_DESC;
            V idx = b_.sort_payload(x, io, 3, desc);
            if (X->op == GGML_OP_TOP_K) idx = b_.slice(idx, {0, 0, 0, 0}, {x.sh[0], x.sh[1], x.sh[2], X->ne[0]});
            return idx;
        }
        case GGML_OP_REPEAT: return tile(b_.convert(value(X->src[0]), oet), shape4(X));
        case GGML_OP_FILL:   return b_.splat(ggml_get_op_params_f32(X, 0), shape4(X), "f32");
        case GGML_OP_ADD_ID: {
            // dst[i0, i1, i2] = a[i0, i1, i2] + b[i0, ids[i1, i2]]
            const ggml_tensor * a = X->src[0], * bb = X->src[1], * ids = X->src[2];
            V A = f32(value(a));                                              // [a3, a2, a1, a0]
            V Bm = b_.reshape(f32(value(bb)), {bb->ne[1], bb->ne[0]});       // [n_as, a0]
            V Ir = b_.reshape(value(ids), {a->ne[2], a->ne[1], 1});  // -1: no bias for that row
            V I = b_.clamp(b_.scalar(0, "i32"), Ir, b_.scalar((double) (bb->ne[1] - 1), "i32"));
            const Shape gs = {a->ne[2], a->ne[1], a->ne[0]};
            V g = b_.gather(Bm, I, gs, {2}, {0}, {0}, 2, {1, a->ne[0]});
            V valid = b_.broadcast_in_dim(b_.reshape(b_.compare("GE", Ir, b_.splat(0, Ir.sh, "i32")), {a->ne[2], a->ne[1]}), gs, {0, 1});
            g = b_.select(valid, g, b_.splat(0, gs, "f32"));
            return b_.add(A, b_.reshape(g, A.sh));
        }
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT: {
            V x = b_.convert(value(X->src[0]), oet);
            return b_.reshape(b_.reshape(x, {x.nelem()}), shape4(X));
        }
        case GGML_OP_PAD: {
            const int32_t * p = (const int32_t *) X->op_params;
            V x = f32(value(X->src[0]));
            return b_.pad(x, b_.scalar(0, "f32"), {p[6], p[4], p[2], p[0]}, {p[7], p[5], p[3], p[1]});
        }
        case GGML_OP_CONCAT: {
            const int dim = ggml_get_op_params_i32(X, 0);
            return b_.concat({value(X->src[0]), value(X->src[1])}, 3 - dim);
        }
        default:
            throw std::runtime_error(std::string("ggml-tpu: op not implemented: ") + ggml_op_desc(X));
    }
}

Lowered Lowerer::run(const ggml_cgraph * g) {
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(g));
    std::unordered_set<const ggml_tensor *> used;
    std::vector<const ggml_tensor *> nodes;
    for (int i = 0; i < n; i++) {
        const ggml_tensor * X = ggml_graph_node(const_cast<ggml_cgraph *>(g), i);
        if ((X->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        nodes.push_back(X);
        for (int s = 0; s < GGML_MAX_SRC; s++) if (X->src[s]) used.insert(X->src[s]);
    }

    for (const ggml_tensor * X : nodes) {
        if (is_view_op(X->op)) continue;
        // an empty node (e.g. a 0-token graph llama.cpp builds while reserving) needs no lowering
        V v = ggml_nelements(X) == 0 ? b_.splat(0, shape4(X), et_of(X->type)) : b_.convert(compute(X), et_of(X->type));
        v = b_.reshape(v, shape4(X));
        nodeval_[X] = v;
        const ggml_tensor * R = root_of(X);
        if (X->view_src) {
            const bool whole = X->view_offs == 0 && ggml_nelements(X) == ggml_nelements(R) && ggml_is_contiguous(X) &&
                               ggml_is_contiguous(R) &&
                               X->type == R->type && is_plain(R->type);
            if (whole && !rootval_.count(R)) {
                // overwrites all of R: its old contents are not needed, so R is not a program input
                Shape sh;
                std::string et;
                root_array_desc(R, 0, sh, et);
                rootval_[R] = b_.reshape(v, sh);
            } else {
                rootval_[R] = write_layout(rootvalue(R), R, X, v);
            }
            if (written_set_.insert(R).second) written_.push_back(R);
        } else {
            if (!ggml_is_contiguous(X)) throw std::runtime_error(std::string("ggml-tpu: computed tensor is not dense: ") + X->name);
            rootval_[X] = v;
            if (computed_set_.insert(X).second) computed_.push_back(X);
        }
        nodever_[X] = ++rootver_[R];
    }

    Lowered out;
    std::unordered_set<const ggml_tensor *> out_set;
    auto add_out = [&](const ggml_tensor * R) {
        if (!computed_set_.count(R) && !written_set_.count(R)) return;
        if (out_set.insert(R).second) out.outputs.push_back(R);
    };
    for (auto * R : written_) add_out(R);
    for (const ggml_tensor * X : nodes) {
        if (!used.count(X) || (X->flags & GGML_TENSOR_FLAG_OUTPUT) || mat_all_ || keep_.count(X) || keep_.count(root_of(X))) {
            add_out(root_of(X));
        }
    }
    for (auto * R : computed_) if (!out_set.count(R)) out.dropped.push_back(R);

    std::vector<V> results;
    for (auto * R : out.outputs) results.push_back(rootval_.at(R));
    // donate the old contents of roots written in place (KV cache): XLA updates the buffer where it is
    static const bool donate = [] { const char * e = getenv("GGML_TPU_DONATE"); return !e || strcmp(e, "0") != 0; }();
    if (donate) {
        for (size_t j = 0; j < out.outputs.size(); j++) {
            const ggml_tensor * R = out.outputs[j];
            auto it = param_idx_.find(R);
            if (it != param_idx_.end() && written_set_.count(R) && root_array_parts(R) == 1) b_.alias(it->second, j);
        }
    }
    out.params = params_;
    out.mlir = b_.finish(results);
    return out;
}

} // namespace

Lowered lower_graph(const ggml_cgraph * g, bool materialize_all, const std::unordered_set<const ggml_tensor *> & keep) {
    Lowerer l(materialize_all, keep);
    return l.run(g);
}

} // namespace tpu
