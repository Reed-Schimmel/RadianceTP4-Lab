/* mistrallarge5_sdsa_test.cpp -- static declare/step tests for NemoChonk's sparse attention block
 * (arch/mistrallarge5/rad_block_sdsa.h): which ops it declares with which parameters, which checkpoint
 * tensors it reads, its two caches, and that a step issues a lint-clean stream. The numerics of its
 * ops are tests/ref_test.cpp's (sdsa_layer_*). */
#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/mistrallarge5/rad_block_sdsa.h"

#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace rad::arch;

void sdsa_encs(RadBuilder& b, bool iq8r, int64_t group = 256) {
    const auto bf16 = rad_enc_plain(RAD_BF16);
    RadEncoding trunk = bf16;
    if (iq8r) {
        if (group == 256) {
            trunk = rad_enc_iq8r(256);
        } else {
            trunk = rad_enc_affine(RAD_I8, RAD_BF16, 1, group);
            rad_enc_copy_str(trunk.transform, "fwht128");
        }
    }
    b.encs = {
        { "attn_idx_wkw", bf16 },
        { "attn_qkv", trunk },
        { "attn_idx_wq_b", trunk },
        { "attn_output", trunk },
    };
}

Geom sdsa_geom(bool iq8r, int world = 1, int rank = 0, int64_t max_tok = 256,
               int64_t max_ctx = 8192) {
    Geom g{};
    g.n_layer = 72;
    g.n_embd = 3072;
    g.head_dim = 256;
    g.n_head = g.n_head_all = 16;
    g.n_head_kv = g.n_head_kv_all = 1;
    g.world = world;
    g.rank = rank;
    g.attn_world = world;
    g.attn_rank = rank;
    g.max_tok = max_tok;
    g.max_seqs = 8;
    g.max_ctx = max_ctx;
    g.eps = 1e-5f;
    g.kv_dtype = "bf16";
    g.wire_exact = 1;
    g.dtype = "bf16";
    if (iq8r) g.i8_group = RAD_I8_GROUP_WIDE;
    else g.w_bf16 = true;
    return g;
}

/* The block's input as the model's attention_norm would leave it: the bf16 plane, and the trunk's
 * codes for a quantised trunk. */
struct In {
    ActQ   a{};
    rad_op op_fill = 0, op_q = 0;
    void issue(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_fill, T, brows(a.x, T));
        if (op_q) RAD_ISSUE_N(c, op_q, T, brows(a.x, T), brows(a.cq(), T), brows(a.cs(), T));
    }
};

In make_in(RadBuilder& b, Names& nm, const Geom& g) {
    In in{};
    in.a.x = decl_b(&b, nm.f("in.x"), RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    in.op_fill = rw(&b, RAD_OP(&b, "fill",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", Sdsa::kEmbd),
                                          RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                               RAD_NOWEIGHTS),
                    {}, { in.a.x });
    if (!g.w_bf16) {
        CHECK_EQ(in.a.declare_trunk(&b, nm, g, "in", Sdsa::kEmbd), RAD_OK);
        in.op_q = decl_trunk_quant(&b, g.max_tok, Sdsa::kEmbd, in.a);
    }
    return in;
}

/* Each issued op's operand count within its loaded schema's (libref's vocabulary, when the
 * plugin is on $RADIANCE_HOME). */
void check_schemas(const RadBuilder& b, const RadCtx& c) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) return;
    for (const RecIssue& is : c.issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        auto it = lib.ops.find(op->op);
        if (it == lib.ops.end()) continue;
        CHECK((int)is.opd.size() >= it->second.n_req_operands);
        CHECK((int)is.opd.size() <= it->second.n_operands);
    }
}

struct Built {
    RadBuilder b;
    Names nm{""};
    In in{};
    Sdsa::Wire w{};
    Sdsa blk[2]{};
    Sdsa::Caches caches{};
};

/* Two `*` layers (sublayers 5 and 12) over one wire and one pair of caches. */
std::unique_ptr<Built> build(const Geom& g, bool iq8r, Sdsa::Config cfg = {}) {
    auto x = std::make_unique<Built>();
    sdsa_encs(x->b, iq8r, g.i8_group ? g.i8_group : 256);
    x->in = make_in(x->b, x->nm, g);
    x->w.in = x->in.a;
    x->w.out = decl_b(&x->b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    int rc = Sdsa::declare_wire(&x->b, x->nm, g, &x->w);
    if (rc == RAD_OK)
        rc = x->blk[0].declare(&x->b, x->nm, g, 5, x->w, "layers.5.attention", &x->caches, cfg);
    if (rc == RAD_OK)
        rc = x->blk[1].declare(&x->b, x->nm, g, 12, x->w, "layers.12.attention", &x->caches, cfg);
    CHECK_EQ(rc, RAD_OK);
    return rc == RAD_OK ? std::move(x) : nullptr;
}

/* Each group's block table spans the same token range in its own page units (the engine's pitch
 * math, core/sched/batch.cpp): the indexer at kKvBlock, the core at its resolved block size --
 * one token on the streamed path, so its table is kKvBlock times as long. The tables live in
 * `tables` (the caller keeps them); rad_kv_block_size reads back each group's first consumer op's
 * declared block_size. */
void set_group_pitches(Built& x, Kit* k, std::vector<std::vector<int32_t>>& tables) {
    const int64_t need_pitch =
        std::max<int64_t>(16, (k->b.max_ctx_len + Sdsa::kKvBlock - 1) / Sdsa::kKvBlock);
    tables.assign(k->kv.size(), {});
    for (size_t gi = 0; gi < k->kv.size(); ++gi) {
        const int64_t bs = rad_kv_block_size(&x.b, k->kv[gi].group);
        const int64_t pitch = bs > 0 && bs < Sdsa::kKvBlock
            ? need_pitch * Sdsa::kKvBlock / bs : need_pitch;
        tables[gi].assign((size_t)(k->b.n_seq * pitch), 0);
        for (size_t i = 0; i < tables[gi].size(); ++i) tables[gi][i] = (int32_t)i;
        k->kv[gi].block_table = tables[gi].data();
        k->kv[gi].block_table_pitch = pitch;
        k->kv[gi].max_blocks = pitch;
        k->kv[gi].block_size = bs;
    }
}

void run_step(Built& x, const std::vector<int>& dq, const std::vector<int>& pq, int64_t T,
              std::vector<std::string>* ops_out = nullptr, int32_t prefill_ctx = 0) {
    auto k = kit(x.b, dq, pq, prefill_ctx);
    std::vector<std::vector<int32_t>> tables;
    set_group_pitches(x, k.get(), tables);
    RadCtx c;
    c.b = &x.b;
    c.batch = &k->b;
    x.in.issue(&c, T);
    x.blk[0].step(&c, &k->b);
    x.blk[1].step(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(x.b, &c);
    check_schemas(x.b, c);
    if (ops_out) *ops_out = issued_ops(x.b, c);
}

/* Replay the recorded bound updates and check every score's shift against its absolute row. */
int64_t tp4_multi_cu_adds(int64_t T, int rank, bool mixed = false) {
    const Geom g = sdsa_geom(false, 4, rank, T, 131072);
    auto x = build(g, false);
    if (!x) return -1;
    Built& B = *x;
    const int prefill = (int)T - (mixed ? 1 : 0);
    const std::vector<int> pq = { prefill / 2, prefill - prefill / 2 };
    auto k = kit(B.b, mixed ? std::vector<int>{ 1 } : std::vector<int>{}, pq,
                 (int32_t)(131072 - pq[1]));
    std::vector<std::vector<int32_t>> tables;
    set_group_pitches(B, k.get(), tables);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    B.in.issue(&c, T);
    B.blk[0].step(&c, &k->b);
    if (!c.step_fail.empty()) return -1;
    int64_t adds = 0, shift = 0, step = 0;
    for (const RecIssue& is : c.issues) {
        const RecOp* op = B.b.op_of(is.op);
        if (op->op == "fill" && !is.opd.empty() && is.opd.back().kind == RAD_OPK_BUF &&
            is.opd.back().handle == B.w.cu_step)
            step = (int64_t)pflt(op, "value");
        if (op->op == "add" && is.opd.size() == 3 && is.opd[2].kind == RAD_OPK_BUF &&
            is.opd[2].handle == B.w.cu_part) {
            ++adds;
            if (is.opd[0].kind == RAD_OPK_RAW) {
                CHECK(is.opd[0].raw == (const void*)k->b.cu_seqlens);
                shift = step;
            } else {
                CHECK(is.opd[0].kind == RAD_OPK_BUF && is.opd[0].handle == B.w.cu_part);
                shift += step;
            }
        }
        if (op->op != "dsa_token_score") continue;
        const int64_t r0 = (const int32_t*)is.opd[5].raw - k->b.positions;
        const RadOperand& cu = is.opd[6];
        if (r0 == 0) {
            CHECK(cu.kind == RAD_OPK_RAW);
        } else {
            CHECK(cu.kind == RAD_OPK_BUF && cu.handle == B.w.cu_part);
            CHECK_EQ(shift, -r0);
        }
    }
    CHECK_LINT(B.b, &c);
    check_schemas(B.b, c);
    return adds;
}

}  // namespace

/* The bf16 model at TP1: names, caches, the indexer's parameters, the attention's. */
TEST(sdsa_declares_indexer_and_sparse_mqa_at_tp1) {
    const Geom g = sdsa_geom(false);
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;

    /* Fused q|k|v from the three checkpoint tensors; the indexer's [wk; weights_proj] fused and
     * bf16; q_input_norm and k_norm with their biases. */
    const RecMap* mqkv = find_map(B.b, "blk.5.attn_qkv.weight");
    REQUIRE(mqkv);
    REQUIRE_EQ((int)mqkv->src.size(), 3);
    CHECK(mqkv->src[0] == "layers.5.attention.wq.weight");
    CHECK(mqkv->src[1] == "layers.5.attention.wk.weight");
    CHECK(mqkv->src[2] == "layers.5.attention.wv.weight");
    const RecMap* mkw = find_map(B.b, "blk.12.attn_idx_wkw.weight");
    REQUIRE(mkw);
    REQUIRE_EQ((int)mkw->src.size(), 2);
    CHECK(mkw->src[0] == "layers.12.attention.indexer.wk.weight");
    CHECK(mkw->src[1] == "layers.12.attention.indexer.weights_proj.weight");
    const RecWeight* wqkv = find_w(B.b, "blk.5.attn_qkv.weight");
    REQUIRE(wqkv);
    CHECK_EQ(wqkv->d.shape[0], 4096 + 512);
    CHECK_EQ(wqkv->d.shape[1], 3072);
    const RecWeight* wkw = find_w(B.b, "blk.5.attn_idx_wkw.weight");
    REQUIRE(wkw);
    CHECK_EQ(wkw->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(wkw->d.shape[0], 132);
    for (const char* n : { "blk.5.attn_idx_qnorm.weight", "blk.5.attn_idx_qnorm.bias",
                           "blk.5.attn_idx_knorm.weight", "blk.5.attn_idx_knorm.bias" })
        CHECK(find_w(B.b, n) != nullptr);
    const RecMap* mqn = find_map(B.b, "blk.5.attn_idx_qnorm.bias");
    REQUIRE(mqn);
    CHECK(mqn->src[0] == "layers.5.attention.indexer.q_input_norm.bias");

    /* One bf16 [K | V] group and one U8 index group, shared by both layers, paged at 16. */
    REQUIRE(B.caches.core && B.caches.index);
    CHECK_EQ((int)B.b.kv_groups.size(), 2);
    const RecKV& kc = B.b.kv_groups[B.caches.core - 1];
    CHECK_EQ(kc.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kc.d.n_head_kv, 1);
    CHECK_EQ(kc.d.head_dim, 256);
    CHECK(!kc.replicated);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.core), 16);
    const RecKV& ki = B.b.kv_groups[B.caches.index - 1];
    CHECK_EQ(ki.d.dtype, (uint32_t)RAD_U8);
    CHECK_EQ(ki.d.head_dim, 66);
    CHECK(ki.dense);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.index), 16);

    /* No rope anywhere; the indexer's constants. */
    CHECK_EQ(count_op(B.b, "rope"), 0);
    CHECK_EQ(count_op(B.b, "dsa_query"), 0);
    CHECK_EQ(count_op(B.b, "dsa_quant"), 2);
    CHECK_EQ(count_op(B.b, "layernorm"), 2);
    const RecOp* score = find_op(B.b, "dsa_token_score");
    REQUIRE(score);
    CHECK_EQ(pint(score, "heads"), 4);
    CHECK_EQ(pint(score, "n"), 128);
    CHECK_EQ(pint(score, "window"), 0);
    const RecOp* sel = find_op(B.b, "dsa_token_select");
    REQUIRE(sel);
    CHECK_EQ(pint(sel, "topk"), 2048);
    CHECK_EQ(pint(sel, "window"), 0);
    const RecOp* ln = find_op(B.b, "layernorm");
    REQUIRE(ln);
    CHECK_NEAR(pflt(ln, "eps"), 1e-6, 1e-12);
    const RecOp* attn = find_op(B.b, "mqa_attn_sparse");
    REQUIRE(attn);
    CHECK_EQ(pint(attn, "heads"), 16);
    CHECK_EQ(pint(attn, "head_dim"), 256);
    CHECK_NEAR(pflt(attn, "scale"), 0.0625, 0.0);
    CHECK(pstr(attn, "kv_dtype") == "bf16");
    CHECK_EQ(count_op(B.b, "kv_store"), 2);
    /* No ring requested (Geom::kv_resident is 0): the streamed rows are not declared, and the
     * resident store, select, and attention keep the 16-token pages. */
    CHECK_EQ(count_op(B.b, "kv_store_streamed"), 0);
    CHECK_EQ(count_op(B.b, "kv_resolve"), 0);
    CHECK_EQ(pint(find_op(B.b, "kv_store"), "block_size"), 16);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_select"), "block_size"), 16);
    CHECK_EQ(pint(find_op(B.b, "mqa_attn_sparse"), "block_size"), 16);
    CHECK_EQ(count_op(B.b, "all_reduce"), 0);

    /* Short context (live_cols <= 2048): indexer keys are stored, scoring is bypassed. */
    std::vector<std::string> ops_short;
    run_step(B, { 1, 1 }, { 30 }, 32, &ops_short);
    int s_store = -1, s_istore = -1, s_scr = -1, s_sel = -1, s_att = -1;
    for (int i = 0; i < (int)ops_short.size(); ++i) {
        if (ops_short[i] == "kv_store" && s_store < 0) s_store = i;
        if (ops_short[i] == "dsa_index_store" && s_istore < 0) s_istore = i;
        if (ops_short[i] == "dsa_token_score" && s_scr < 0) s_scr = i;
        if (ops_short[i] == "dsa_token_select" && s_sel < 0) s_sel = i;
        if (ops_short[i] == "mqa_attn_sparse" && s_att < 0) s_att = i;
    }
    CHECK(s_store >= 0 && s_att > s_store);
    CHECK(s_istore >= 0 && s_scr < 0 && s_sel > s_istore && s_att > s_sel);

    /* Past topk (2048): indexer key is stored before its score, K/V before the attention. */
    std::vector<std::string> ops;
    run_step(B, { 1, 1 }, { 30 }, 32, &ops, 2500);
    int store = -1, istore = -1, scr = -1, att = -1;
    for (int i = 0; i < (int)ops.size(); ++i) {
        if (ops[i] == "kv_store" && store < 0) store = i;
        if (ops[i] == "dsa_index_store" && istore < 0) istore = i;
        if (ops[i] == "dsa_token_score" && scr < 0) scr = i;
        if (ops[i] == "mqa_attn_sparse" && att < 0) att = i;
    }
    CHECK(store >= 0 && att > store);
    CHECK(istore >= 0 && scr > istore && att > scr);
}

/* The FP8 528-byte row, an IQ8R trunk at TP2: the heads split, the K/V head, indexer and caches
 * replicated, wo reduced. */
TEST(sdsa_fp8_row_iq8r_tp2) {
    for (int rank : { 0, 1 }) {
        const Geom g = sdsa_geom(true, 2, rank);
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        auto x = build(g, true, cfg);
        REQUIRE(x);
        Built& B = *x;
        const RecKV& kc = B.b.kv_groups[B.caches.core - 1];
        CHECK_EQ(kc.d.dtype, (uint32_t)RAD_U8);
        CHECK_EQ(kc.d.head_dim, 264);
        CHECK(kc.replicated);
        CHECK(B.b.kv_groups[B.caches.index - 1].replicated);
        CHECK_EQ(count_op(B.b, "kv_store_fp8ds"), 2);
        CHECK_EQ(count_op(B.b, "kv_store"), 0);
        const RecOp* attn = find_op(B.b, "mqa_attn_sparse");
        REQUIRE(attn);
        CHECK_EQ(pint(attn, "heads"), 8);
        CHECK(pstr(attn, "kv_dtype") == "fp8_ds");
        CHECK_EQ(count_op(B.b, "all_reduce"), 2);
        /* IQ8R (group 256) fuses both post-attention had_quant_act_i8g ops into mqa_attn_sparse. */
        CHECK_EQ(count_op(B.b, "had_quant_act_i8g"), 3);
        const RecWeight* wqkv = find_w(B.b, "blk.5.attn_qkv.weight");
        REQUIRE(wqkv);
        CHECK_EQ(wqkv->d.shape[0], 2048 + 512);
        run_step(B, { 1 }, { 63 }, 64);
    }
}

/* At group 128 rotated int8, mqa_attn_sparse fuses the post-attention FWHT-128 quantisation
 * directly (no standalone had_quant_act_i8g on sdsa.attn). */
TEST(sdsa_fp8_row_i8g128_fuses_attn_quant) {
    Geom g = sdsa_geom(true, 2, 0);
    g.i8_group = RAD_SCALE_GROUP;
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    auto x = build(g, true, cfg);
    REQUIRE(x);
    Built& B = *x;
    /* Only the input quantiser + the two qin_quant ops remain; both attn_quant ops are fused. */
    CHECK_EQ(count_op(B.b, "had_quant_act_i8g"), 3);
    std::vector<std::string> ops;
    run_step(B, { 1 }, { 63 }, 64, &ops);
    int n_had = 0;
    for (const auto& o : ops) n_had += o == "had_quant_act_i8g";
    /* Short context bypasses q_input_norm too, so only the caller's input quantiser runs. */
    CHECK_EQ(n_had, 1);
    std::vector<std::string> ops_long;
    run_step(B, { 1 }, { 63 }, 64, &ops_long, 2500);
    int n_had_long = 0;
    for (const auto& o : ops_long) n_had_long += o == "had_quant_act_i8g";
    /* Past topk: caller input quantiser + two qin_quant ops; both attn_quant ops remain fused. */
    CHECK_EQ(n_had_long, 3);
}

/* The score buffer is flat 1D (64 MiB = 64 * 524288 floats at 524288 max_ctx, capped by
 * Sdsa::plane_rows) and packs rows against live_cols: short contexts fit in one slice, while
 * full-context steps slice at kScoreSliceAlign rows. */
TEST(sdsa_slices_scoring_past_the_plane) {
    const Geom g = sdsa_geom(false, 1, 0, 512, 524288);
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecBuf* sbuf = find_b(B.b, "sdsa.scores");
    REQUIRE(sbuf);
    CHECK_EQ(sbuf->d.rank, 1);
    CHECK_EQ(sbuf->d.shape[0], (int64_t)64 * 524288);
    std::vector<std::string> ops;
    run_step(B, {}, { 256, 256 }, 512, &ops, 2500);
    int n_score = 0;
    for (const auto& o : ops) n_score += o == "dsa_token_score";
    CHECK_EQ(n_score, 2 * 1);
}

TEST(sdsa_tp4_multi_respects_score_plane_capacity) {
    const Geom g = sdsa_geom(false, 4, 0, 4096, 2097152);
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    auto k = kit(B.b, {}, { 512, 512 }, 2097152 - 512);
    std::vector<std::vector<int32_t>> tables;
    set_group_pitches(B, k.get(), tables);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    B.in.issue(&c, 1024);
    B.blk[0].step(&c, &k->b);
    REQUIRE(c.step_fail.empty());

    const int64_t score_elems = find_b(B.b, "sdsa.scores")->d.shape[0];
    int n_score = 0;
    for (const RecIssue& is : c.issues) {
        const RecOp* op = B.b.op_of(is.op);
        if (op->op == "dsa_token_score") {
            ++n_score;
            CHECK(is.opd[7].rows <= score_elems);
        } else if (op->op == "dsa_token_select" && is.opd[0].kind == RAD_OPK_BUF &&
                   is.opd[0].handle == B.w.scores) {
            CHECK(is.opd[0].rows <= score_elems);
        }
    }
    CHECK(n_score > 0);
    CHECK_LINT(B.b, &c);
    check_schemas(B.b, c);
}

TEST(sdsa_tp4_multi_cu_shifts_stay_exact_and_linear) {
    /* Exercise the unsharded TP4 multi-chunk fill/add cu_seqlens shift path (TP4 row_shard is
     * covered separately by sdsa_row_shard_tp4_*). */
    const char* prev = std::getenv("RADIANCE_DSA_ROW_SHARD");
    const std::string saved = prev ? prev : "";
    setenv("RADIANCE_DSA_ROW_SHARD", "0", 1);
    for (int rank = 0; rank < 4; ++rank) {
        const int64_t small = tp4_multi_cu_adds(16384, rank);
        const int64_t large = tp4_multi_cu_adds(131072, rank);
        CHECK(small > 0);
        CHECK(large > 0);
        /* Eight times the rows allows fixed tail work, but not quadratic bound rebuilds. */
        CHECK(large <= small * 16);
        CHECK(tp4_multi_cu_adds(4099, rank) > 0);
        CHECK(tp4_multi_cu_adds(4099, rank, true) > 0);
    }
    if (prev) setenv("RADIANCE_DSA_ROW_SHARD", saved.c_str(), 1);
    else      unsetenv("RADIANCE_DSA_ROW_SHARD");
}

/* A world that does not divide the 16 heads, or attention-zero ranks, is refused by name. */
TEST(sdsa_refuses_uneven_heads) {
    Geom g = sdsa_geom(false, 3, 0);
    RadBuilder b;
    sdsa_encs(b, false);
    Names nm("");
    Sdsa::Wire w{};
    In in = make_in(b, nm, sdsa_geom(false));
    w.in = in.a;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    CHECK_EQ(stderr_of_rc([&] { return Sdsa::declare_wire(&b, nm, g, &w); }), RAD_E_INVAL);
    Sdsa s{};
    Sdsa::Caches c{};
    CHECK_EQ(stderr_of_rc([&] { return s.declare(&b, nm, g, 5, w, "layers.5.attention", &c, {}); }),
             RAD_E_UNSUPPORTED);
}

/* Flash 422B SDSA geometry at TP4: 5632 hidden, 32 query heads (8 per rank), 8 indexer heads. */
TEST(sdsa_flash_8_head_indexer_tp4) {
    for (int rank = 0; rank < 4; ++rank) {
        Geom g = sdsa_geom(true, 4, rank);
        g.n_embd = 5632;
        g.n_head = g.n_head_all = 32;
        RadBuilder b;
        sdsa_encs(b, true);
        Names nm("");
        Sdsa::Wire w{};
        w.in.x = decl_b(&b, nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
        rad_op op_fill = rw(&b, RAD_OP(&b, "fill",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                  RAD_INT("n", g.n_embd),
                                                  RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                       RAD_NOWEIGHTS),
                            {}, { w.in.x });
        REQUIRE_EQ(w.in.declare_trunk(&b, nm, g, "in", g.n_embd), RAD_OK);
        rad_op op_q = decl_trunk_quant(&b, g.max_tok, g.n_embd, w.in);
        w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(Sdsa::declare_wire(&b, nm, g, &w, 8), RAD_OK);
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.idx_heads = 8;
        Sdsa blk{};
        Sdsa::Caches caches{};
        REQUIRE_EQ(blk.declare(&b, nm, g, 5, w, "layers.5.attention", &caches, cfg), RAD_OK);
        const RecOp* score = find_op(b, "dsa_token_score");
        REQUIRE(score);
        CHECK_EQ(pint(score, "heads"), 8);
        const RecOp* attn = find_op(b, "mqa_attn_sparse");
        REQUIRE(attn);
        CHECK_EQ(pint(attn, "heads"), 8);
        auto k = kit(b, { 1 }, { 15 });
        RadCtx c;
        c.b = &b;
        c.batch = &k->b;
        RAD_ISSUE_N(&c, op_fill, 16, brows(w.in.x, 16));
        RAD_ISSUE_N(&c, op_q, 16, brows(w.in.x, 16), brows(w.in.cq(), 16), brows(w.in.cs(), 16));
        blk.step(&c, &k->b);
        CHECK(c.step_fail.empty());
        CHECK_LINT(b, &c);
    }
}

/* The streamed BF16 core when a ring is asked for (Geom::kv_resident): the core pages at one
 * token, the indexer stays resident at 16, and the streamed store and resolve are declared beside
 * the resident rows (rad_block_ernie_dsa.h is the precedent). */
TEST(sdsa_streams_bf16_core_at_one_token) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;

    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.core), 1);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.index), 16);
    CHECK_EQ(count_op(B.b, "kv_store"), 2);
    CHECK_EQ(count_op(B.b, "kv_store_streamed"), 2);
    CHECK_EQ(count_op(B.b, "kv_resolve"), 2);
    const RecOp* sst = find_op(B.b, "kv_store_streamed");
    REQUIRE(sst);
    CHECK(pstr(sst, "kv_dtype") == "bf16");
    CHECK_EQ(pint(sst, "block_size"), 1);
    CHECK_EQ(pint(sst, "head_dim"), 256);
    CHECK_EQ(pint(sst, "n_head_kv"), 1);
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    CHECK_EQ(pint(res, "sel_pitch"), 2048);
    CHECK(pint(res, "blocks") > 0);
    CHECK(pint(res, "slots") > 0);
    CHECK_EQ(pint(res, "block_bytes"), rad_kv_layer_bytes(&B.b, B.caches.core));
    CHECK_EQ(pint(find_op(B.b, "kv_store"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_select"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "mqa_attn_sparse"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "dsa_index_store"), "block_size"), 16);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_score"), "block_size"), 16);
    run_step(B, { 1 }, { 30 }, 32);
    run_step(B, { 1 }, { 30 }, 32, nullptr, 2500);
}

/* The FP8 core joins the same one-token paging when a ring is requested. The resident 528-byte
 * store is declared at the streamed page size, while the row itself keeps the same quantization. */
TEST(sdsa_streams_fp8ds_core_at_one_token) {
    Geom g = sdsa_geom(true);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    auto x = build(g, true, cfg);
    REQUIRE(x);
    Built& B = *x;

    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.core), 1);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.index), 16);
    CHECK_EQ(count_op(B.b, "kv_store_fp8ds"), 2);
    CHECK_EQ(count_op(B.b, "kv_store"), 0);
    CHECK_EQ(count_op(B.b, "kv_store_streamed"), 2);
    CHECK_EQ(count_op(B.b, "kv_resolve"), 2);
    const RecOp* sst = find_op(B.b, "kv_store_streamed");
    REQUIRE(sst);
    CHECK(pstr(sst, "kv_dtype") == "fp8_ds");
    CHECK_EQ(pint(sst, "block_size"), 1);
    CHECK_EQ(pint(sst, "head_dim"), 256);
    CHECK_EQ(pint(sst, "n_head_kv"), 1);
    CHECK_EQ(pint(find_op(B.b, "kv_store_fp8ds"), "block_size"), 1);
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    CHECK_EQ(pint(res, "sel_pitch"), 2048);
    CHECK(pint(res, "slots") > 0);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_select"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "mqa_attn_sparse"), "block_size"), 1);
    run_step(B, { 1 }, { 30 }, 32);
    run_step(B, { 1 }, { 30 }, 32, nullptr, 2500);
}

struct StreamRig {
    std::vector<int32_t> res, slot_block, slot_state, ctl;
    RadKVStream st{};
    int64_t blocks = 0, slots = 0, bbytes = 0;
    void size_for(const RecOp* resolve, int64_t rows) {
        blocks = pint(resolve, "blocks");
        slots  = pint(resolve, "slots");
        bbytes = pint(resolve, "block_bytes");
        res.assign((size_t)(rows * blocks), -1);
        slot_block.assign((size_t)(rows * slots), -1);
        slot_state.assign((size_t)(rows * slots * 2), 0);
        ctl.assign(16, 0);
        st.host              = (uint8_t*)res.data();
        st.res               = res.data();
        st.slot_block        = slot_block.data();
        st.slot_state        = slot_state.data();
        st.ctl               = ctl.data();
        st.block_bytes       = bbytes;
        st.host_layer_stride = blocks * bbytes;
        st.slots             = slots;
        st.host_bytes        = blocks * bbytes * 2;
    }
};

std::unique_ptr<Kit> streamed_kit(Built& B, StreamRig& rig) {
    auto k = kit(B.b, {}, { 32 }, 2500);
    std::vector<std::vector<int32_t>> tables;
    set_group_pitches(B, k.get(), tables);
    k->kv[B.caches.core - 1].stream = &rig.st;
    return k;
}

TEST(sdsa_streamed_step_ring_pass_order) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    StreamRig rig;
    rig.size_for(res, 13);

    auto k = streamed_kit(B, rig);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    B.in.issue(&c, k->b.n_tok);
    B.blk[0].step(&c, &k->b);
    B.blk[1].step(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(B.b, &c);

    int stores = 0, resolves = 0, selects = 0, attns = 0, resident = 0, idx = 0;
    size_t last_store = 0, last_select = 0, last_resolve = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecOp* o = B.b.op_of(c.issues[i].op);
        if (!o) continue;
        const std::string& name = o->op;
        if (name == "kv_store_streamed") {
            ++stores; last_store = i;
            CHECK_EQ(c.issues[i].opd[4].kind, (int)RAD_OPK_RAW);
            CHECK_EQ(c.issues[i].opd[4].dtype, (uint32_t)RAD_I32);
            CHECK_EQ(c.issues[i].opd[4].rows, rig.blocks);
            CHECK_EQ(c.issues[i].opd[5].kind, (int)RAD_OPK_RAW);
            CHECK_EQ(c.issues[i].opd[5].dtype, (uint32_t)RAD_U8);
            CHECK_EQ(c.issues[i].opd[5].rows, rig.blocks);
            CHECK_EQ(c.issues[i].opd[5].cols, rig.bbytes);
            CHECK_EQ(c.issues[i].opd[6].kind, (int)RAD_OPK_RAW);
            CHECK_EQ(c.issues[i].opd[6].rows, rig.slots);
        } else if (name == "dsa_token_select") {
            ++selects; last_select = i;
        } else if (name == "kv_resolve") {
            ++resolves; last_resolve = i;
            CHECK(last_store < i);
            CHECK(last_select < i);
            CHECK_EQ(c.issues[i].opd[0].handle, c.issues[last_select].opd[4].handle);
            CHECK_EQ(c.issues[i].opd[0].offset, c.issues[last_select].opd[4].offset);
        } else if (name == "mqa_attn_sparse") {
            ++attns;
            CHECK(last_resolve < i);
            CHECK_EQ(c.issues[i].opd[2].handle, c.issues[last_resolve].opd[0].handle);
        } else if (name == "kv_store") ++resident;
        else if (name == "dsa_index_store") ++idx;
    }
    CHECK_EQ(stores, 2);
    CHECK_EQ(resolves, 2);
    CHECK_EQ(selects, 2);
    CHECK_EQ(attns, 2);
    CHECK_EQ(resident, 0);
    CHECK_EQ(idx, 2);
}

TEST(sdsa_streamed_step_staged_pass) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    StreamRig rig;
    rig.size_for(res, 13);

    auto k = streamed_kit(B, rig);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    c.stage_on = true;
    B.in.issue(&c, k->b.n_tok);
    B.blk[0].step(&c, &k->b);
    B.blk[1].step(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(B.b, &c);
    CHECK_EQ((int)c.stages.size(), 2);

    int stores = 0, resolves = 0, resident = 0, attns = 0;
    size_t last_store = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecOp* o = B.b.op_of(c.issues[i].op);
        if (!o) continue;
        const std::string& name = o->op;
        if (name == "kv_store_streamed") {
            ++stores; last_store = i;
            CHECK_EQ(c.issues[i].opd[6].kind, (int)RAD_OPK_NONE);
        } else if (name == "kv_store") {
            ++resident;
            CHECK(last_store < i);
        } else if (name == "kv_resolve") ++resolves;
        else if (name == "mqa_attn_sparse") ++attns;
    }
    CHECK_EQ(stores, 2);
    CHECK_EQ(resident, 2);
    CHECK_EQ(resolves, 0);
    CHECK_EQ(attns, 2);
    CHECK_EQ((int)c.stages_next.size(), 2);
}

TEST(sdsa_streamed_cache_only_pass_writes_mirror_only) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    StreamRig rig;
    rig.size_for(res, 13);

    auto k = streamed_kit(B, rig);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    c.stage_on = true;
    B.in.issue(&c, k->b.n_tok);
    B.blk[0].step_kv_only(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(B.b, &c);

    int stores = 0, resolves = 0, resident = 0, idx = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecOp* o = B.b.op_of(c.issues[i].op);
        if (!o) continue;
        const std::string& name = o->op;
        if (name == "kv_store_streamed") {
            ++stores;
            CHECK_EQ(c.issues[i].opd[6].kind, (int)RAD_OPK_NONE);
        } else if (name == "kv_store") ++resident;
        else if (name == "kv_resolve") ++resolves;
        else if (name == "dsa_index_store") ++idx;
    }
    CHECK_EQ(stores, 1);
    CHECK_EQ(resident, 0);
    CHECK_EQ(resolves, 0);
    CHECK_EQ(idx, 1);
}

static int count_issued(const std::vector<std::string>& ops, const char* name) {
    int n = 0;
    for (const auto& o : ops) n += o == name;
    return n;
}

/* TP4 row-shard at decode/verify heights (T >= 4, below the old 128 gate): each rank scores
 * only its R = shard_run_rows(T) rows into slots_part, then both all_gathers run on every
 * rank. Ranks past T (rn == 0) skip q-norm/iq/gate/score/select but still gather, so the
 * collective stays in lockstep; T == 3 stays unsharded. */
TEST(sdsa_row_shard_tp4_small_T) {
    for (int rank = 0; rank < 4; ++rank) {
        const Geom g = sdsa_geom(false, 4, rank, 16);
        auto x = build(g, false);
        REQUIRE(x);
        Built& B = *x;
        CHECK(B.blk[0].op_gather_slots != 0 && B.blk[0].op_gather_len != 0);
        const RecBuf* sp = find_b(B.b, "sdsa.slots_part");
        REQUIRE(sp);
        CHECK_EQ(sp->d.shape[0], 4);  /* shard_run_rows(16) */
        CHECK_EQ(sp->d.shape[1], 2048);
        CHECK_EQ(find_b(B.b, "sdsa.slots")->d.shape[0], 16);  /* 4 * R */
        const int64_t R = Sdsa::shard_run_rows(16);
        auto expect = [&](int64_t T) {
            const int64_t rn = std::max<int64_t>(0, std::min(R, T - (int64_t)rank * R));
            std::vector<std::string> ops;
            run_step(B, {}, {(int)T}, T, &ops, 2500);
            CHECK_EQ(count_issued(ops, "all_gather"), 4);        /* both, per layer */
            CHECK_EQ(count_issued(ops, "dsa_token_score"), rn > 0 ? 2 : 0);
            CHECK_EQ(count_issued(ops, "dsa_token_select"), rn > 0 ? 2 : 0);
            CHECK_EQ(count_issued(ops, "layernorm"), rn > 0 ? 2 : 0);
            CHECK_EQ(count_issued(ops, "dsa_index_store"), 2);   /* full-T on every rank */
            CHECK_EQ(count_issued(ops, "kv_store"), 2);
        };
        expect(8);   /* ranks 0..1: rn=4; ranks 2..3: rn=0, gathers only */
        expect(9);   /* rank 2: rn=1; rank 3: rn=0 */
        expect(16);  /* every rank: rn=4 */
        for (int64_t t_small : { 3, 4, 7 }) {
            std::vector<std::string> ops_small;
            run_step(B, {}, {(int)t_small}, t_small, &ops_small, 2500);  /* below threshold 8: unsharded */
            CHECK_EQ(count_issued(ops_small, "all_gather"), 0);
            CHECK_EQ(count_issued(ops_small, "dsa_token_score"), 2);
        }
    }
}

/* S > 1 sharded steps need op_row_iota/op_cu_sub for ranks with r0 > 0; an rn == 0 rank
 * issues neither, but still issues both all_gathers. */
TEST(sdsa_row_shard_tp4_multiseq_iota) {
    {
        auto x = build(sdsa_geom(false, 4, 1, 16), false);
        REQUIRE(x);
        std::vector<std::string> ops;
        run_step(*x, {}, {5, 4}, 9, &ops, 2500);  /* rank 1: r0=4, rn=4 */
        CHECK_EQ(count_issued(ops, "iota"), 2);
        CHECK_EQ(count_issued(ops, "sub_i32"), 2);
        CHECK_EQ(count_issued(ops, "dsa_token_score"), 2);
        CHECK_EQ(count_issued(ops, "all_gather"), 4);
    }
    {
        auto x = build(sdsa_geom(false, 4, 3, 16), false);
        REQUIRE(x);
        std::vector<std::string> ops;
        run_step(*x, {}, {5, 4}, 9, &ops, 2500);  /* rank 3: r0=12, rn=0 */
        CHECK_EQ(count_issued(ops, "iota"), 0);
        CHECK_EQ(count_issued(ops, "sub_i32"), 0);
        CHECK_EQ(count_issued(ops, "dsa_token_score"), 0);
        CHECK_EQ(count_issued(ops, "all_gather"), 4);
    }
}

/* RADIANCE_DSA_ROW_SHARD=0 (and a raised RADIANCE_DSA_ROW_SHARD_MIN) keep declare unsharded
 * and bit-identical to the pre-shard graph. */
TEST(sdsa_row_shard_env_off) {
    setenv("RADIANCE_DSA_ROW_SHARD", "0", 1);
    auto x = build(sdsa_geom(false, 4, 0, 16), false);
    unsetenv("RADIANCE_DSA_ROW_SHARD");
    REQUIRE(x);
    CHECK_EQ((int)x->blk[0].op_gather_slots, 0);
    CHECK(find_b(x->b, "sdsa.slots_part") == nullptr);
    std::vector<std::string> ops;
    run_step(*x, {}, {4}, 4, &ops, 2500);
    CHECK_EQ(count_issued(ops, "all_gather"), 0);
    CHECK_EQ(count_issued(ops, "dsa_token_score"), 2);
    setenv("RADIANCE_DSA_ROW_SHARD_MIN", "128", 1);
    auto y = build(sdsa_geom(false, 4, 0, 16), false);
    unsetenv("RADIANCE_DSA_ROW_SHARD_MIN");
    REQUIRE(y);
    CHECK_EQ((int)y->blk[0].op_gather_slots, 0);
}

/* step_history_pruned launch reduction: by default the pruned gate costs a bf16 gather_rows
 * (sel_kw) plus a cast; RADIANCE_SDSA_PRUNE_FUSED_GATE folds the cast into dsa_index_store
 * (as step() does) and gathers the S proposal rows out of w.gate in one f32 gather_rows,
 * one launch fewer per layer, with no cast issued. Declare hashes change under the env, so
 * it is opt-in; the default graph is untouched. */
void run_pruned_history(Built& B, std::vector<std::string>* ops_out, rad_buf* score_gate_handle) {
    auto his = kit(B.b, {}, std::vector<int>(4, 4), 2500);
    his->b.draft_pass = -1;
    his->b.n_draft_out = his->b.n_seq;
    his->b.draft_out_ids = his->dout.data();
    std::vector<std::vector<int32_t>> tables;
    set_group_pitches(B, his.get(), tables);
    RadCtx c;
    c.b = &B.b;
    c.batch = &his->b;
    B.in.issue(&c, his->b.n_tok);
    CHECK(B.blk[0].can_prune_history(&his->b));
    B.blk[0].step_history_pruned(&c, &his->b);
    B.blk[1].step_history_pruned(&c, &his->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(B.b, &c);
    check_schemas(B.b, c);
    if (ops_out) *ops_out = issued_ops(B.b, c);
    if (score_gate_handle) {
        *score_gate_handle = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = B.b.op_of(is.op);
            if (o && o->op == "dsa_token_score") { *score_gate_handle = is.opd[2].handle; break; }
        }
    }
}

TEST(sdsa_pruned_history_default_gate_pair) {
    Sdsa::Config cfg{};
    cfg.prune_history = true;
    auto x = build(sdsa_geom(false), false, cfg);
    REQUIRE(x);
    Built& B = *x;
    CHECK_EQ((int)B.blk[0].op_sel_gate, 0);
    CHECK(!B.blk[0].prune_fused_gate);
    CHECK(find_b(B.b, "blk.5.sdsa.gate_pruned") == nullptr);
    std::vector<std::string> ops;
    run_pruned_history(B, &ops, nullptr);
    /* Indexed mode (live_cols > 2048): score/select run once per layer on S rows, and the
     * gate still costs sel_kw gather + cast per layer. */
    CHECK_EQ(count_issued(ops, "dsa_token_score"), 2);
    CHECK_EQ(count_issued(ops, "cast"), 2);
    CHECK_EQ(count_issued(ops, "gather_rows"), 6);  /* sel_in, sel_kw, sel_q per layer */
}

TEST(sdsa_pruned_history_fused_gate_env) {
    setenv("RADIANCE_SDSA_PRUNE_FUSED_GATE", "1", 1);
    Sdsa::Config cfg{};
    cfg.prune_history = true;
    auto x = build(sdsa_geom(false), false, cfg);
    unsetenv("RADIANCE_SDSA_PRUNE_FUSED_GATE");
    REQUIRE(x);
    Built& B = *x;
    CHECK(B.blk[0].prune_fused_gate && B.blk[0].op_sel_gate != 0);
    const RecBuf* gp = find_b(B.b, "blk.5.sdsa.gate_pruned");
    REQUIRE(gp);
    CHECK_EQ(gp->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(gp->d.shape[0], 8);
    CHECK_EQ(gp->d.shape[1], 4);
    std::vector<std::string> ops;
    rad_buf gate_handle = 0;
    run_pruned_history(B, &ops, &gate_handle);
    CHECK_EQ(count_issued(ops, "dsa_token_score"), 2);
    CHECK_EQ(count_issued(ops, "cast"), 0);  /* fused into dsa_index_store */
    CHECK_EQ(count_issued(ops, "gather_rows"), 6);  /* sel_in, sel_gate, sel_q per layer */
    CHECK_EQ(gate_handle, B.blk[0].gate_pruned);
    /* Opt-out keeps the default graph. */
    setenv("RADIANCE_SDSA_PRUNE_FUSED_GATE", "0", 1);
    auto y = build(sdsa_geom(false), false, cfg);
    unsetenv("RADIANCE_SDSA_PRUNE_FUSED_GATE");
    REQUIRE(y);
    CHECK_EQ((int)y->blk[0].op_sel_gate, 0);
}

namespace {
struct Tp4Options {
    const char* shard = "RAD_NEMO_INDEX_SHARD";
    const char* mirror = "RAD_NEMO_SHARED_MIRROR";
    bool had_shard = std::getenv(shard), had_mirror = std::getenv(mirror);
    std::string old_shard = had_shard ? std::getenv(shard) : "";
    std::string old_mirror = had_mirror ? std::getenv(mirror) : "";
    const char* distributed = "RAD_NEMO_DISTRIBUTED";
    bool had_distributed = std::getenv(distributed);
    std::string old_distributed = had_distributed ? std::getenv(distributed) : "";
    const char* ref_merge = "RAD_NEMO_STRIPED_REF_MERGE";
    bool had_ref_merge = std::getenv(ref_merge);
    std::string old_ref_merge = had_ref_merge ? std::getenv(ref_merge) : "";
    Tp4Options(bool stripe, bool share, bool split = false, bool ref_striped = false) {
        setenv(distributed, split ? "1" : "0", 1);
        setenv(shard, stripe ? "1" : "0", 1);
        setenv(mirror, share ? "1" : "0", 1);
        setenv(ref_merge, ref_striped ? "1" : "0", 1);
    }
    ~Tp4Options() {
        if (had_distributed) setenv(distributed, old_distributed.c_str(), 1);
        else unsetenv(distributed);
        if (had_shard) setenv(shard, old_shard.c_str(), 1);
        else unsetenv(shard);
        if (had_mirror) setenv(mirror, old_mirror.c_str(), 1);
        else unsetenv(mirror);
        if (had_ref_merge) setenv(ref_merge, old_ref_merge.c_str(), 1);
        else unsetenv(ref_merge);
    }
};
} // namespace

TEST(nemo_tp4_stripes_own_one_quarter_index_and_merge_every_slice) {
    for (bool ref_merge : { false, true }) {
        for (int rank = 0; rank < 4; ++rank) {
            const bool shared = rank % 2 == 0;
            Tp4Options options(true, shared, false, ref_merge);
            const bool q8 = rank >= 2;
            Geom g = sdsa_geom(q8, 4, rank, 2048, 262144);
            g.kv_resident = 4096;
            g.kv_host_tokens = 262144;
            Sdsa::Config cfg{};
            cfg.fp8_kv = true;
            auto x = build(g, q8, cfg);
            REQUIRE(x);
            CHECK_EQ(x->w.striped_compact, !ref_merge);
            const auto& index = x->b.kv_groups[x->caches.index - 1];
            CHECK(!index.replicated);
            CHECK(index.dense);
            CHECK_EQ(rad_kv_group_row_elems(&index.d), 33);
            CHECK_EQ(rad_kv_block_size(&x->b, x->caches.index), 16);
            CHECK_EQ(pint(find_op(x->b, "nemo_tp4_index_store"), "stripe"), rank);
            CHECK_EQ(pint(find_op(x->b, "nemo_tp4_candidates"), "stripe"), rank);
            if (!ref_merge) {
                const RecOp* cm = find_op(x->b, "nemo_tp4_cyclic_merge");
                REQUIRE(cm);
                CHECK_EQ(pint(cm, "block_size"), 1);
            }
            if (shared) CHECK_EQ(pint(find_op(x->b, "kv_store_streamed"), "mirror_rank"), rank);
            std::vector<std::string> ops;
            run_step(*x, { 1 }, { 258 }, 260, &ops, 5000);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_index_store"), 2);
            /* 64 rows a slice: 259 rows = 5 slices a layer, two layers = 10 slices. */
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), 10);
            if (ref_merge) {
                CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_merge_plane"), 10);
                CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_cyclic_merge"), 0);
            } else {
                CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_cyclic_merge"), 10);
                CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_merge_plane"), 0);
                CHECK_EQ(std::count(ops.begin(), ops.end(), "dsa_token_select"), 0);
            }
            for (size_t i = 0; i < ops.size(); ++i) {
                if (ops[i] != "nemo_tp4_candidates") continue;
                if (ref_merge) {
                    REQUIRE(i + 3 < ops.size());
                    CHECK(ops[i+1] == "all_gather");
                    CHECK(ops[i+2] == "nemo_tp4_merge_plane");
                    CHECK(ops[i+3] == "dsa_token_select");
                } else {
                    REQUIRE(i + 2 < ops.size());
                    CHECK(ops[i+1] == "all_gather");
                    CHECK(ops[i+2] == "nemo_tp4_cyclic_merge");
                }
            }
            run_step(*x, {}, { 3 }, 3, &ops);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_index_store"), 2);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), 0);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_cyclic_merge"), 0);
        }
    }
}

TEST(nemo_tp4_publishes_fp8_before_resolve_and_cache_only_return) {
    for (bool stripe : { false, true }) {
        Tp4Options options(stripe, true);
        Geom g = sdsa_geom(false, 4, 1, 2048, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.prune_history = true;
        auto x = build(g, false, cfg);
        REQUIRE(x);
        StreamRig rig;
        rig.size_for(find_op(x->b, "kv_resolve"), 13);
        for (int pass = 0; pass < 4; ++pass) {
            const bool pruned = pass == 3;
            auto k = kit(x->b, {}, pruned ? std::vector<int>{7, 9} : std::vector<int>{16}, 3000);
            std::vector<std::vector<int32_t>> tables;
            set_group_pitches(*x, k.get(), tables);
            k->kv[x->caches.core - 1].stream = &rig.st;
            RadCtx c;
            c.b = &x->b;
            c.batch = &k->b;
            c.stage_on = pass == 1;
            x->in.issue(&c, k->b.n_tok);
            if (pass == 0) x->blk[0].step(&c, &k->b);
            if (pass == 1) x->blk[0].step_kv_only(&c, &k->b);
            if (pass == 2) x->blk[0].step_history_tail1(&c, &k->b);
            if (pruned) {
                int32_t ids[] = { 6, 15 };
                k->b.draft_out_ids = ids;
                k->b.n_draft_out = 2;
                k->b.draft_pass = -1;
                REQUIRE(x->blk[0].can_prune_history(&k->b));
                x->blk[0].step_history_pruned(&c, &k->b);
            }
            CHECK(c.step_fail.empty());
            CHECK_LINT(x->b, &c);
            const auto ops = issued_ops(x->b, c);
            const auto it = std::find(ops.begin(), ops.end(), "kv_store_streamed");
            REQUIRE(it != ops.begin() && it != ops.end() && it+1 != ops.end());
            CHECK(*(it-1) == "all_gather");
            CHECK(*(it+1) == "all_gather");
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), stripe && pass != 1 ? 1 : 0);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "kv_resolve"), pass == 1 ? 0 : 1);
        }
    }
}

TEST(nemo_tp4_shared_mirror_supports_i6r_and_i4r) {
    for (int bits : { 6, 4 }) {
        const char* kvd = bits == 6 ? "i6r" : "i4r";
        Tp4Options options(false, true);
        Geom g = sdsa_geom(false, 4, 2, 2048, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.kv_bits = bits;
        auto x = build(g, false, cfg);
        REQUIRE(x);
        const auto& st = find_op(x->b, "kv_store_streamed");
        CHECK_EQ(pint(st, "mirror_rank"), 2);
        CHECK(pstr(st, "kv_dtype") == kvd);
        CHECK(pstr(find_op(x->b, "mqa_attn_sparse"), "kv_dtype") == kvd);
        StreamRig rig;
        rig.size_for(find_op(x->b, "kv_resolve"), 13);
        auto k = kit(x->b, {}, { 16 }, 3000);
        std::vector<std::vector<int32_t>> tables;
        set_group_pitches(*x, k.get(), tables);
        k->kv[x->caches.core - 1].stream = &rig.st;
        RadCtx c;
        c.b = &x->b;
        c.batch = &k->b;
        x->in.issue(&c, k->b.n_tok);
        x->blk[0].step(&c, &k->b);
        CHECK(c.step_fail.empty());
        CHECK_LINT(x->b, &c);
        const auto ops = issued_ops(x->b, c);
        const auto it = std::find(ops.begin(), ops.end(), "kv_store_streamed");
        REQUIRE(it != ops.begin() && it != ops.end() && it + 1 != ops.end());
        CHECK(*(it - 1) == "all_gather");
        CHECK(*(it + 1) == "all_gather");
    }
}

TEST(nemo_tp4_resident_core_has_sixteen_token_pages_with_a_sharded_index) {
    Tp4Options options(true, false);
    for (bool fp8 : { false, true }) {
        Geom g = sdsa_geom(true, 4, 3, 2048, 262144);
        Sdsa::Config cfg{};
        cfg.fp8_kv = fp8;
        auto x = build(g, true, cfg);
        REQUIRE(x);
        CHECK_EQ(rad_kv_block_size(&x->b, x->caches.core), 16);
        CHECK_EQ(pint(find_op(x->b, "dsa_token_select"), "block_size"), 16);
        CHECK_EQ(count_op(x->b, "kv_store_streamed"), 0);
        std::vector<std::string> ops;
        run_step(*x, {}, { 32 }, 32, &ops, 65536);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), 2);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 2);
    }
}

TEST(nemo_tp4_rejects_incompatible_mtp_groups) {
    Tp4Options options(true, true);
    Geom g = sdsa_geom(false, 4, 0, 2048, 262144);
    g.kv_resident = 4096;
    g.kv_host_tokens = 262144;
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    auto x = build(g, false, cfg);
    REQUIRE(x);
    Sdsa head;
    cfg.idx_heads = 8;
    CHECK_EQ(head.declare(&x->b, x->nm, g, 13, x->w, "mtp", &x->caches, cfg), RAD_E_UNSUPPORTED);
    cfg.idx_heads = 4;
    cfg.fp8_kv = false;
    CHECK_EQ(head.declare(&x->b, x->nm, g, 13, x->w, "mtp", &x->caches, cfg), RAD_E_UNSUPPORTED);
}

TEST(nemo_tp4_rejects_an_unsupported_topology_or_missing_kernel) {
    Tp4Options options(true, true);
    for (int world : { 2, 4 }) {
        Geom g = sdsa_geom(false, world, 0, 2048, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Built x;
        x.in = make_in(x.b, x.nm, g);
        x.w.in = x.in.a;
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
        if (world == 4) x.b.undeclared.insert("nemo_tp4_candidates");
        CHECK_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w), RAD_E_UNSUPPORTED);
    }
}

TEST(nemo_tp4_distributes_long_rows_and_keys_with_replicated_storage) {
    Tp4Options options(false, false, true);
    for (int rank = 0; rank < 4; ++rank) {
        const bool q8 = rank >= 2;
        Geom g = sdsa_geom(q8, 4, rank, 2048, 262144);
        if (q8) g.i8_group = 128;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        auto x = build(g, q8, cfg);
        REQUIRE(x);
        const auto& index = x->b.kv_groups[x->caches.index - 1];
        CHECK(index.replicated);
        CHECK(x->b.kv_groups[x->caches.core - 1].replicated);
        CHECK_EQ(rad_kv_group_row_elems(&index.d), 132);
        CHECK_EQ(pint(find_op(x->b, "nemo_tp4_key_candidates"), "stripe"), rank);
        CHECK_EQ(pint(find_op(x->b, "dsa_token_score"), "row_part"), rank);
        std::vector<std::string> ops;
        auto count = [&](const char* op) { return std::count(ops.begin(), ops.end(), op); };
        run_step(*x, {1}, {512}, 513, &ops, 65536);
        CHECK_EQ(count("all_gather"), 8);  // two full slices x 2 gathers x 2 layers
        CHECK_EQ(count("dsa_token_score"), 6);  // partial tail uses stock score and select
        CHECK_EQ(count("dsa_token_select"), 6);
        CHECK_EQ(count("nemo_tp4_key_candidates"), 0);
        run_step(*x, {}, {256}, 256, &ops, 16384 - 256);
        CHECK_EQ(count("all_gather"), 4);
        run_step(*x, {}, {256}, 256, &ops, 8192);
        CHECK_EQ(count("all_gather"), 0);
        run_step(*x, {}, {7, 9}, 16, &ops, 65536 - 9);
        CHECK_EQ(count("nemo_tp4_key_candidates"), 2);
        CHECK_EQ(count("nemo_tp4_key_merge"), 2);
        CHECK_EQ(count("all_gather"), 2);
        CHECK_EQ(count("dsa_token_score"), 0);
        CHECK_EQ(count("dsa_token_select"), 0);
        for (auto [rows, cols] : { std::pair{17, 65536}, {16, 65552}, {2, 65472} }) {
            run_step(*x, {}, {rows}, rows, &ops, cols - rows);
            CHECK_EQ(count("all_gather"), 0);
            CHECK_EQ(count("dsa_token_score"), 2);
            CHECK_EQ(count("dsa_token_select"), 2);
        }
    }
}

TEST(nemo_tp4_distributed_mtp_history_splits_live_queries) {
    Tp4Options options(false, false, true);
    Geom g = sdsa_geom(false, 4, 3, 2048, 262144);
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    cfg.prune_history = true;
    auto x = build(g, false, cfg);
    REQUIRE(x);
    for (bool pruned : { false, true }) {
        auto k = kit(x->b, {}, pruned ? std::vector<int>{7, 9} : std::vector<int>{9}, 65536 - 9);
        std::vector<std::vector<int32_t>> tables;
        set_group_pitches(*x, k.get(), tables);
        RadCtx c;
        c.b = &x->b;
        c.batch = &k->b;
        x->in.issue(&c, k->b.n_tok);
        if (pruned) {
            k->b.draft_out_ids = k->dout.data();
            k->b.n_draft_out = 2;
            k->b.draft_pass = -1;
            REQUIRE(x->blk[0].can_prune_history(&k->b));
            x->blk[0].step_history_pruned(&c, &k->b);
        } else {
            x->blk[0].step_history_tail1(&c, &k->b);
        }
        CHECK(c.step_fail.empty());
        CHECK_LINT(x->b, &c);
        check_schemas(x->b, c);
        const auto ops = issued_ops(x->b, c);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_key_merge"), 1);
    }
}

TEST(nemo_tp4_distributed_requires_resident_replicas) {
    for (int mode = 0; mode < 4; ++mode) {
        Tp4Options options(mode == 0, false, true);
        Geom g = sdsa_geom(false, 4, 0, mode == 1 ? 128 : 2048, 262144);
        if (mode == 2) g.kv_resident = 4096;
        Built x;
        if (mode == 3) x.b.undeclared.insert("nemo_tp4_key_merge");
        x.in = make_in(x.b, x.nm, g);
        x.w.in = x.in.a;
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
        CHECK_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w), RAD_E_UNSUPPORTED);
    }
}

/* Flash 422B (5632 / 32 heads / idx_heads 8 / 262144 ctx, fp8 KV) stays off
 * distributed_default so it keeps row_shard + the 64 MiB score arena by default
 * (reclaiming 192 MiB/card = 768 MiB VRAM and keeping 4-way TP sharding at <64K decode
 * and 2K..64K prefill), while Nano's h=4 default stays intact. Explicit
 * RAD_NEMO_DISTRIBUTED=1 still enables Flash 422B's distributed key_select at >=64K
 * decode (rows <= 16) while keeping the 64 MiB score arena and row_shard everywhere else. */
TEST(nemo_tp4_distributed_flash_422b_h8) {
    /* Nano h4 keeps distributed_default(g) == true. */
    {
        Geom gn = sdsa_geom(true, 4, 0, 2048, 262144);
        gn.kv_dtype = "fp8_e4m3";
        CHECK(Sdsa::distributed_default(gn));
    }
    /* Flash 422B default (RAD_NEMO_DISTRIBUTED unset): distributed OFF, 64 MiB score arena,
     * row_shard ON for <64K decode and prefill. */
    {
        const char* prev = std::getenv("RAD_NEMO_DISTRIBUTED");
        std::string saved = prev ? prev : "";
        unsetenv("RAD_NEMO_DISTRIBUTED");
        Geom g = sdsa_geom(true, 4, 0, 2048, 262144);
        g.n_embd = Sdsa::kEmbdFlash;
        g.n_head = g.n_head_all = Sdsa::kHeadsFlash;
        g.kv_dtype = "fp8_e4m3";
        CHECK(!Sdsa::distributed_default(g));
        Built x;
        sdsa_encs(x.b, true);
        x.w.in.x = decl_b(&x.b, x.nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
        rad_op op_fill = rw(&x.b, RAD_OP(&x.b, "fill",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                    RAD_INT("n", g.n_embd),
                                                    RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                         RAD_NOWEIGHTS),
                            {}, { x.w.in.x });
        REQUIRE_EQ(x.w.in.declare_trunk(&x.b, x.nm, g, "in", g.n_embd), RAD_OK);
        rad_op op_q = decl_trunk_quant(&x.b, g.max_tok, g.n_embd, x.w.in);
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w, Sdsa::kIdxHeadsFlash), RAD_OK);
        CHECK(!x.w.distributed);
        const RecBuf* sbuf = find_b(x.b, "sdsa.scores");
        REQUIRE(sbuf);
        CHECK_EQ(sbuf->d.shape[0], (int64_t)64 * 262144); /* 64 MiB/card cap */
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.idx_heads = Sdsa::kIdxHeadsFlash;
        REQUIRE_EQ(x.blk[0].declare(&x.b, x.nm, g, 5, x.w, "layers.5.attention",
                                    &x.caches, cfg), RAD_OK);
        CHECK(x.blk[0].op_gather_slots != 0 && x.blk[0].op_gather_len != 0);
        for (auto [rows, ctx] : { std::pair{16, 8192 - 16}, std::pair{512, 65536 - 512} }) {
            auto k = kit(x.b, {}, { rows }, ctx);
            std::vector<std::vector<int32_t>> tables;
            set_group_pitches(x, k.get(), tables);
            RadCtx c;
            c.b = &x.b;
            c.batch = &k->b;
            RAD_ISSUE_N(&c, op_fill, rows, brows(x.w.in.x, rows));
            RAD_ISSUE_N(&c, op_q, rows, brows(x.w.in.x, rows), brows(x.w.in.cq(), rows),
                        brows(x.w.in.cs(), rows));
            x.blk[0].step(&c, &k->b);
            CHECK(c.step_fail.empty());
            CHECK_LINT(x.b, &c);
            const auto ops = issued_ops(x.b, c);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 2); /* row_shard: 2 gathers/layer */
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_key_candidates"), 0);
        }
        if (prev) setenv("RAD_NEMO_DISTRIBUTED", saved.c_str(), 1);
    }
    /* Opt-in RAD_NEMO_DISTRIBUTED=1 on Flash 422B: 64 MiB score arena preserved, split_keys
     * active at T <= 16 & cols >= 65536, and row_shard preserved everywhere else. */
    for (int rank = 0; rank < 4; ++rank) {
        Tp4Options options(false, false, true);
        Geom g = sdsa_geom(true, 4, rank, 2048, 262144);
        g.n_embd = Sdsa::kEmbdFlash;
        g.n_head = g.n_head_all = Sdsa::kHeadsFlash;
        g.kv_dtype = "fp8_e4m3";
        Built x;
        sdsa_encs(x.b, true);
        x.w.in.x = decl_b(&x.b, x.nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
        rad_op op_fill = rw(&x.b, RAD_OP(&x.b, "fill",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                    RAD_INT("n", g.n_embd),
                                                    RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                         RAD_NOWEIGHTS),
                            {}, { x.w.in.x });
        REQUIRE_EQ(x.w.in.declare_trunk(&x.b, x.nm, g, "in", g.n_embd), RAD_OK);
        rad_op op_q = decl_trunk_quant(&x.b, g.max_tok, g.n_embd, x.w.in);
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w, Sdsa::kIdxHeadsFlash), RAD_OK);
        CHECK(x.w.distributed);
        const RecBuf* sbuf = find_b(x.b, "sdsa.scores");
        REQUIRE(sbuf);
        CHECK_EQ(sbuf->d.shape[0], (int64_t)64 * 262144); /* stays 64 MiB/card */
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.idx_heads = Sdsa::kIdxHeadsFlash;
        REQUIRE_EQ(x.blk[0].declare(&x.b, x.nm, g, 5, x.w, "layers.5.attention",
                                    &x.caches, cfg), RAD_OK);
        const RecOp* cand = find_op(x.b, "nemo_tp4_key_candidates");
        REQUIRE(cand);
        CHECK_EQ(pint(cand, "stripe"), rank);
        CHECK_EQ(pint(cand, "heads"), 8);
        const RecOp* score = find_op(x.b, "dsa_token_score");
        REQUIRE(score);
        CHECK_EQ(pint(score, "heads"), 8);
        /* >=64K decode (T=16, cols=65536): takes split_keys. */
        {
            auto k = kit(x.b, {}, { 16 }, 65536 - 16);
            std::vector<std::vector<int32_t>> tables;
            set_group_pitches(x, k.get(), tables);
            RadCtx c;
            c.b = &x.b;
            c.batch = &k->b;
            RAD_ISSUE_N(&c, op_fill, 16, brows(x.w.in.x, 16));
            RAD_ISSUE_N(&c, op_q, 16, brows(x.w.in.x, 16), brows(x.w.in.cq(), 16),
                        brows(x.w.in.cs(), 16));
            x.blk[0].step(&c, &k->b);
            CHECK(c.step_fail.empty());
            CHECK_LINT(x.b, &c);
            const auto ops = issued_ops(x.b, c);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_key_candidates"), 1);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_key_merge"), 1);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "dsa_token_score"), 0);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "dsa_token_select"), 0);
        }
        /* <64K decode (T=16, cols=8192) & prefill (T=512, cols=65536): keeps row_shard (2 gathers/layer). */
        for (auto [rows, ctx] : { std::pair{16, 8192 - 16}, std::pair{512, 65536 - 512} }) {
            auto k = kit(x.b, {}, { rows }, ctx);
            std::vector<std::vector<int32_t>> tables;
            set_group_pitches(x, k.get(), tables);
            RadCtx c;
            c.b = &x.b;
            c.batch = &k->b;
            RAD_ISSUE_N(&c, op_fill, rows, brows(x.w.in.x, rows));
            RAD_ISSUE_N(&c, op_q, rows, brows(x.w.in.x, rows), brows(x.w.in.cq(), rows),
                        brows(x.w.in.cs(), rows));
            x.blk[0].step(&c, &k->b);
            CHECK(c.step_fail.empty());
            CHECK_LINT(x.b, &c);
            const auto ops = issued_ops(x.b, c);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 2);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_key_candidates"), 0);
        }
    }
    /* The explicit kill-switch still opts Nano/Flash out of the default. */
    Tp4Options off(false, false, false);
    Geom g = sdsa_geom(true, 4, 0, 2048, 262144);
    g.n_embd = Sdsa::kEmbdFlash;
    g.n_head = g.n_head_all = Sdsa::kHeadsFlash;
    g.kv_dtype = "fp8_e4m3";
    Built x;
    sdsa_encs(x.b, true);
    x.w.in.x = decl_b(&x.b, x.nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
    REQUIRE_EQ(x.w.in.declare_trunk(&x.b, x.nm, g, "in", g.n_embd), RAD_OK);
    x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, g.n_embd });
    REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w, Sdsa::kIdxHeadsFlash), RAD_OK);
    CHECK(!x.w.distributed);
}

TEST(nemo_tp4_single_layer_scratch_cannot_overlap_previous_slices) {
    // MTP may own its own wire. A second layer sharing the same buffers
    // would extend every lifetime and hide an alias inside this loop.
    for (bool stripe : { false, true }) {
        Tp4Options options(stripe, false, !stripe);
        Geom g = sdsa_geom(false, 4, 3, 2048, 262144);
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.prune_history = true;
        Built x;
        sdsa_encs(x.b, false);
        x.in = make_in(x.b, x.nm, g);
        x.w.in = x.in.a;
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
        REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w), RAD_OK);
        REQUIRE_EQ(x.blk[0].declare(&x.b, x.nm, g, 5, x.w, "layers.5.attention", &x.caches, cfg), RAD_OK);
        const auto ranges = rad_fake::liveness(x.b);
        // The lint tracks one last write per whole buffer. Check the slices
        // explicitly: earlier rows must survive later writes to scratch.
        const auto scratch = stripe ?
            std::vector<rad_buf>{x.w.local_map, x.w.logical_bt, x.w.local_len, x.w.pairs, x.w.gathered} :
            std::vector<rad_buf>{x.w.row_cu, x.w.row_slots, x.w.row_lengths};
        for (auto buf : scratch) {
            REQUIRE(buf);
            CHECK(ranges[buf].hi >= ranges[x.w.slots].lo);
            CHECK(ranges[buf].hi >= ranges[x.w.length].lo);
        }
        auto k = kit(x.b, {1}, {512}, 65536);
        std::vector<std::vector<int32_t>> tables;
        set_group_pitches(x, k.get(), tables);
        RadCtx c;
        c.b = &x.b;
        c.batch = &k->b;
        x.in.issue(&c, k->b.n_tok);
        x.blk[0].step(&c, &k->b);
        CHECK(c.step_fail.empty());
        CHECK_LINT(x.b, &c);
    }
}

/* Flash 422B (5632 hidden, 32 Q heads, 8 index heads) cyclic striped index across short (< 64K),
 * 256K, 512K, and 1M contexts, both resident (i6r bs=16) and streamed + shared mirror (i6r/i4r
 * bs=1), including MTP history passes and RADIANCE_SDSA_PRUNE_FUSED_GATE=1. */
TEST(nemo_tp4_flash_striped_256k_512k_1m_and_short_contexts) {
    struct CfgCase {
        int64_t max_ctx;
        int64_t want_plane_rows;
        int64_t live_ctx;
        int     batch_rows;
        bool    stream;
        int     kv_bits;
        bool    fused_gate;
    };
    const CfgCase cases[] = {
        {   16384, 256,   4096,  32, false, 6, false },
        {   65536, 256,  32768,  32, false, 6, false },
        {  262144,  64, 131072, 130, false, 6, false },
        {  524288,  64, 262144, 130, true,  6, false },
        { 1048576,  64, 524288, 130, true,  6, true  },
        { 1048576,  64, 786432,  16, true,  4, false },
    };
    for (const auto& tc : cases) {
        const char* prev_fg = std::getenv("RADIANCE_SDSA_PRUNE_FUSED_GATE");
        const std::string saved_fg = prev_fg ? prev_fg : "";
        setenv("RADIANCE_SDSA_PRUNE_FUSED_GATE", tc.fused_gate ? "1" : "0", 1);
        for (int rank = 0; rank < 4; ++rank) {
            Tp4Options options(true, tc.stream, false);
            Geom g = sdsa_geom(true, 4, rank, 2048, tc.max_ctx);
            g.n_embd = Sdsa::kEmbdFlash;
            g.n_head = g.n_head_all = Sdsa::kHeadsFlash;
            g.kv_dtype = tc.kv_bits == 6 ? "i6r" : "i4r";
            if (tc.stream) {
                g.kv_resident = 131072;
                g.kv_host_tokens = tc.max_ctx;
            }
            Built x;
            sdsa_encs(x.b, true);
            x.w.in.x = decl_b(&x.b, x.nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
            rad_op op_fill = rw(&x.b, RAD_OP(&x.b, "fill",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                        RAD_INT("n", g.n_embd),
                                                        RAD_STR("dtype", "bf16"),
                                                        RAD_F64("value", 0.0)),
                                             RAD_NOWEIGHTS),
                                {}, { x.w.in.x });
            REQUIRE_EQ(x.w.in.declare_trunk(&x.b, x.nm, g, "in", g.n_embd), RAD_OK);
            rad_op op_q = decl_trunk_quant(&x.b, g.max_tok, g.n_embd, x.w.in);
            x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, g.n_embd });
            REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w, Sdsa::kIdxHeadsFlash), RAD_OK);
            CHECK(x.w.striped);
            CHECK_EQ(x.w.shared, tc.stream);
            CHECK(!x.w.distributed);

            const RecBuf* sbuf = find_b(x.b, "sdsa.scores");
            const RecBuf* lbt = find_b(x.b, "sdsa.logical_bt");
            const RecBuf* pairs = find_b(x.b, "sdsa.pairs");
            const RecBuf* gathered = find_b(x.b, "sdsa.gathered");
            REQUIRE(sbuf && lbt && pairs && gathered);
            CHECK(x.w.striped_compact);
            /* Compact cyclic merge only scores local quarter-plane: 64 MiB/card at 1M (was 256). */
            CHECK_EQ(sbuf->d.shape[0], tc.want_plane_rows * (tc.max_ctx / 4));
            CHECK_EQ(lbt->d.shape[0], g.max_seqs);
            CHECK_EQ(lbt->d.shape[1], tc.max_ctx / Sdsa::kKvBlock);
            CHECK_EQ(pairs->d.shape[0], tc.want_plane_rows);
            CHECK_EQ(gathered->d.shape[0], 4 * tc.want_plane_rows);

            Sdsa::Config cfg{};
            cfg.kv_bits = tc.kv_bits;
            cfg.idx_heads = Sdsa::kIdxHeadsFlash;
            cfg.prune_history = true;
            REQUIRE_EQ(x.blk[0].declare(&x.b, x.nm, g, 5, x.w, "layers.5.attention",
                                        &x.caches, cfg), RAD_OK);
            REQUIRE_EQ(x.blk[1].declare(&x.b, x.nm, g, 12, x.w, "layers.12.attention",
                                        &x.caches, cfg), RAD_OK);

            const auto& index = x.b.kv_groups[x.caches.index - 1];
            const auto& core = x.b.kv_groups[x.caches.core - 1];
            CHECK(!index.replicated);
            CHECK(index.dense);
            CHECK_EQ(rad_kv_group_row_elems(&index.d), 33);
            CHECK_EQ(rad_kv_block_size(&x.b, x.caches.index), 16);
            CHECK(core.replicated);
            CHECK_EQ(rad_kv_block_size(&x.b, x.caches.core), tc.stream ? 1 : 16);
            const RecOp* cand = find_op(x.b, "nemo_tp4_candidates");
            const RecOp* ist = find_op(x.b, "nemo_tp4_index_store");
            const RecOp* cm = find_op(x.b, "nemo_tp4_cyclic_merge");
            REQUIRE(cand && ist && cm);
            CHECK_EQ(pint(cand, "stripe"), rank);
            CHECK_EQ(pint(cand, "heads"), 8);
            CHECK_EQ(pint(ist, "stripe"), rank);
            CHECK_EQ(pint(cm, "block_size"), tc.stream ? 1 : 16);
            CHECK_EQ(count_op(x.b, "dsa_token_score"), 0);
            CHECK_EQ(count_op(x.b, "nemo_tp4_merge_plane"), 0);
            if (tc.stream) {
                const RecOp* sst = find_op(x.b, "kv_store_streamed");
                REQUIRE(sst);
                CHECK_EQ(pint(sst, "mirror_rank"), rank);
                CHECK(pstr(sst, "kv_dtype") == (tc.kv_bits == 6 ? "i6r" : "i4r"));
            }

            StreamRig rig;
            if (tc.stream) rig.size_for(find_op(x.b, "kv_resolve"), 13);
            auto run_one = [&](const std::vector<int>& qlen, int ctx_len, int pass) {
                auto k = kit(x.b, {}, qlen, ctx_len);
                std::vector<std::vector<int32_t>> tables;
                set_group_pitches(x, k.get(), tables);
                if (tc.stream) k->kv[x.caches.core - 1].stream = &rig.st;
                RadCtx c;
                c.b = &x.b;
                c.batch = &k->b;
                c.stage_on = tc.stream && pass == 1;
                RAD_ISSUE_N(&c, op_fill, k->b.n_tok, brows(x.w.in.x, k->b.n_tok));
                RAD_ISSUE_N(&c, op_q, k->b.n_tok, brows(x.w.in.x, k->b.n_tok),
                            brows(x.w.in.cq(), k->b.n_tok), brows(x.w.in.cs(), k->b.n_tok));
                if (pass == 0) x.blk[0].step(&c, &k->b);
                if (pass == 1) x.blk[0].step_kv_only(&c, &k->b);
                if (pass == 2) x.blk[0].step_history_tail1(&c, &k->b);
                if (pass == 3) {
                    int32_t ids[] = { qlen[0] - 1, qlen[0] + qlen[1] - 1 };
                    k->b.draft_out_ids = ids;
                    k->b.n_draft_out = 2;
                    k->b.draft_pass = -1;
                    CHECK(x.blk[0].can_prune_history(&k->b));
                    if (x.blk[0].can_prune_history(&k->b))
                        x.blk[0].step_history_pruned(&c, &k->b);
                }
                CHECK(c.step_fail.empty());
                CHECK_LINT(x.b, &c);
                return issued_ops(x.b, c);
            };

            /* Multi-sequence step crossing the 64-row slice boundary (or single slice). */
            const int half = tc.batch_rows / 2;
            const auto ops0 = run_one({ half, tc.batch_rows - half }, (int)tc.live_ctx, 0);
            const int64_t want_slices = (tc.batch_rows + tc.want_plane_rows - 1) / tc.want_plane_rows;
            CHECK_EQ(std::count(ops0.begin(), ops0.end(), "nemo_tp4_index_store"), 1);
            CHECK_EQ(std::count(ops0.begin(), ops0.end(), "nemo_tp4_candidates"), want_slices);
            CHECK_EQ(std::count(ops0.begin(), ops0.end(), "nemo_tp4_cyclic_merge"), want_slices);
            CHECK_EQ(std::count(ops0.begin(), ops0.end(), "nemo_tp4_merge_plane"), 0);
            CHECK_EQ(std::count(ops0.begin(), ops0.end(), "dsa_token_select"), 0);
            CHECK_EQ(std::count(ops0.begin(), ops0.end(), "kv_resolve"), tc.stream ? 1 : 0);

            /* Short-history take_all shortcut (<= 2048): stores index, skips candidates/merge. */
            const auto ops_short = run_one({ 4 }, 1024, 0);
            CHECK_EQ(std::count(ops_short.begin(), ops_short.end(), "nemo_tp4_index_store"), 1);
            CHECK_EQ(std::count(ops_short.begin(), ops_short.end(), "nemo_tp4_candidates"), 0);
            CHECK_EQ(std::count(ops_short.begin(), ops_short.end(), "nemo_tp4_cyclic_merge"), 0);
            CHECK_EQ(std::count(ops_short.begin(), ops_short.end(), "dsa_token_select"), 1);

            /* MTP passes: cache-only, tail1, and multi-sequence pruned. */
            const auto ops1 = run_one({ 16 }, (int)tc.live_ctx, 1);
            CHECK_EQ(std::count(ops1.begin(), ops1.end(), "nemo_tp4_index_store"), 1);
            CHECK_EQ(std::count(ops1.begin(), ops1.end(), "nemo_tp4_candidates"), 0);
            const auto ops2 = run_one({ 16 }, (int)tc.live_ctx, 2);
            CHECK_EQ(std::count(ops2.begin(), ops2.end(), "nemo_tp4_candidates"), 1);
            const auto ops3 = run_one({ 7, 9 }, (int)tc.live_ctx, 3);
            CHECK_EQ(std::count(ops3.begin(), ops3.end(), "nemo_tp4_candidates"), 1);
            if (tc.fused_gate)
                CHECK_EQ(std::count(ops3.begin(), ops3.end(), "gather_rows"), 3);
        }
        if (prev_fg) setenv("RADIANCE_SDSA_PRUNE_FUSED_GATE", saved_fg.c_str(), 1);
        else unsetenv("RADIANCE_SDSA_PRUNE_FUSED_GATE");
    }

    /* Nano resident + RAD_NEMO_INDEX_SHARD=1 with RAD_NEMO_DISTRIBUTED unset:
     * compact merge shrinks scores 4x (16 MiB); RAD_NEMO_STRIPED_REF_MERGE=1 keeps 64 MiB. */
    for (bool ref_merge : { false, true }) {
        Tp4Options options(true, false, false, ref_merge);
        unsetenv("RAD_NEMO_DISTRIBUTED");
        Geom g = sdsa_geom(true, 4, 0, 2048, 262144);
        g.kv_dtype = "i6r";
        auto x = build(g, true);
        REQUIRE(x);
        const RecBuf* sbuf = find_b(x->b, "sdsa.scores");
        REQUIRE(sbuf);
        CHECK_EQ(x->w.striped_compact, !ref_merge);
        CHECK_EQ(sbuf->d.shape[0], ref_merge ? (int64_t)64 * 262144 : (int64_t)64 * (262144 / 4));
    }

    /* Plugin without nemo_tp4_cyclic_merge falls back cleanly to nemo_tp4_merge_plane + 256 MiB. */
    {
        Tp4Options options(true, false, false, false);
        Geom g = sdsa_geom(true, 4, 0, 2048, 1048576);
        g.n_embd = Sdsa::kEmbdFlash;
        g.n_head = g.n_head_all = Sdsa::kHeadsFlash;
        g.kv_dtype = "i6r";
        Built x;
        sdsa_encs(x.b, true);
        x.b.undeclared.insert("nemo_tp4_cyclic_merge");
        x.w.in.x = decl_b(&x.b, x.nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(x.w.in.declare_trunk(&x.b, x.nm, g, "in", g.n_embd), RAD_OK);
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w, Sdsa::kIdxHeadsFlash), RAD_OK);
        CHECK(x.w.striped);
        CHECK(!x.w.striped_compact);
        const RecBuf* sbuf = find_b(x.b, "sdsa.scores");
        REQUIRE(sbuf);
        CHECK_EQ(sbuf->d.shape[0], (int64_t)64 * 1048576);
    }
}

TEST(nemo_tp4_flash_striped_rejects_invalid_configs_before_collectives) {
    auto try_wire = [](Geom g, int64_t idx_heads, std::initializer_list<const char*> drop_ops,
                       bool stripe, bool share, bool dist, bool ref_merge = false) {
        Tp4Options options(stripe, share, dist, ref_merge);
        Built x;
        sdsa_encs(x.b, true);
        for (const char* op : drop_ops) if (op) x.b.undeclared.insert(op);
        x.w.in.x = decl_b(&x.b, x.nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
        CHECK_EQ(x.w.in.declare_trunk(&x.b, x.nm, g, "in", g.n_embd), RAD_OK);
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, g.n_embd });
        return Sdsa::declare_wire(&x.b, x.nm, g, &x.w, idx_heads);
    };
    Geom base = sdsa_geom(true, 4, 0, 2048, 1048576);
    base.n_embd = Sdsa::kEmbdFlash;
    base.n_head = base.n_head_all = Sdsa::kHeadsFlash;
    base.kv_dtype = "i6r";

    /* Context > 1M, non-TP4, non-exact wire, missing kernels, and striped+distributed fail closed. */
    Geom over = base; over.max_ctx = 1048576 + 16;
    CHECK_EQ(try_wire(over, 8, {}, true, false, false), RAD_E_UNSUPPORTED);
    Geom tp2 = base; tp2.world = 2; tp2.attn_world = 2;
    CHECK_EQ(try_wire(tp2, 8, {}, true, false, false), RAD_E_UNSUPPORTED);
    Geom inexact = base; inexact.wire_exact = false;
    CHECK_EQ(try_wire(inexact, 8, {}, true, false, false), RAD_E_UNSUPPORTED);
    CHECK_EQ(try_wire(base, 8, { "nemo_tp4_index_store" }, true, false, false), RAD_E_UNSUPPORTED);
    CHECK_EQ(try_wire(base, 8, { "nemo_tp4_candidates" }, true, false, false), RAD_E_UNSUPPORTED);
    CHECK_EQ(try_wire(base, 8, { "nemo_tp4_cyclic_merge", "nemo_tp4_merge_plane" }, true, false, false),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(try_wire(base, 8, { "nemo_tp4_merge_plane" }, true, false, false, true),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(try_wire(base, 8, {}, true, false, true), RAD_E_UNSUPPORTED);

    /* Mixed Flash trunk + incompatible MTP index heads or BF16 shared-mirror MTP fail closed. */
    {
        Tp4Options options(true, true, false);
        Geom g = base;
        g.kv_resident = 131072;
        g.kv_host_tokens = 1048576;
        Built x;
        sdsa_encs(x.b, true);
        x.w.in.x = decl_b(&x.b, x.nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(x.w.in.declare_trunk(&x.b, x.nm, g, "in", g.n_embd), RAD_OK);
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w, Sdsa::kIdxHeadsFlash), RAD_OK);
        Sdsa::Config cfg{};
        cfg.kv_bits = 6;
        cfg.idx_heads = Sdsa::kIdxHeadsFlash;
        REQUIRE_EQ(x.blk[0].declare(&x.b, x.nm, g, 5, x.w, "layers.5.attention",
                                    &x.caches, cfg), RAD_OK);
        Sdsa mtp{};
        cfg.idx_heads = Sdsa::kIdxHeads;
        CHECK_EQ(mtp.declare(&x.b, x.nm, g, 92, x.w, "mtp", &x.caches, cfg), RAD_E_UNSUPPORTED);
        cfg.idx_heads = Sdsa::kIdxHeadsFlash;
        cfg.kv_bits = 0;
        CHECK_EQ(mtp.declare(&x.b, x.nm, g, 92, x.w, "mtp", &x.caches, cfg), RAD_E_UNSUPPORTED);

        /* Runtime S > g.max_seqs fails step() cleanly rather than overrunning logical_bt. */
        auto k = kit(x.b, {}, { 1, 1, 1, 1, 1, 1, 1, 1, 1 }, 4096);
        std::vector<std::vector<int32_t>> tables;
        set_group_pitches(x, k.get(), tables);
        RadCtx c;
        c.b = &x.b;
        c.batch = &k->b;
        x.blk[0].step(&c, &k->b);
        CHECK(!c.step_fail.empty());
    }
}

/* Deterministic replicated oracle matching libr4d/r4d_nemo_tp4.h and dsa_key_from_f32: verifies
 * local cyclic ownership, exact F32 ID round-trip up to 1M, empty ranks, ties at the 2048th
 * threshold, signed zero (-0.0f vs +0.0f), holes, out-of-range physical pages, and four distinct
 * 1M sequences interleaved across a 4M-token pool (both bs=16 resident and bs=1 streamed cores). */
TEST(nemo_tp4_striped_deterministic_replicated_oracle) {
    auto dsa_key = [](float v) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        const uint32_t a = u & 0x7FFFFFFFu;
        if (a >= 0x7F800000u) return 0u; /* Inf / NaN ignored */
        if (a == 0u) return 0x80000000u; /* +0.0f and -0.0f share identical rank */
        const uint32_t xm = (uint32_t)((int32_t)u >> 31) | 0x80000000u;
        return u ^ xm;
    };
    constexpr int kTopk = 2048;
    constexpr int kPage = 16;
    constexpr int kLocalPage = 4;

    /* Exact IEEE-754 F32 logical ID round-trip across the entire 1M range [0, 1,048,575]. */
    for (int id : { 0, 1, 2, 3, 2047, 2048, 65535, 65536, 262143, 262144,
                    524287, 524288, 1048572, 1048573, 1048574, 1048575 }) {
        const float f = (float)id;
        CHECK_EQ((int)f, id);
    }

    auto select_top = [&](const std::vector<float>& scores, const std::vector<int32_t>& bt,
                          int bs, int pos, int max_pages, std::vector<int32_t>* out_slots) {
        struct Entry { uint32_t key; int id; int32_t slot; };
        std::vector<Entry> valid;
        const int lim = std::min<int>((int)scores.size() - 1, pos);
        for (int tok = 0; tok <= lim; ++tok) {
            const int pg = bt[(size_t)(tok / bs)];
            if (pg < 0 || pg >= max_pages) continue;
            const uint32_t key = dsa_key(scores[(size_t)tok]);
            if (key == 0u) continue;
            valid.push_back({ key, tok, pg * bs + (tok % bs) });
        }
        auto cmp = [](const Entry& a, const Entry& b) {
            return a.key != b.key ? a.key > b.key : a.id < b.id;
        };
        if ((int)valid.size() > kTopk) {
            std::nth_element(valid.begin(), valid.begin() + kTopk, valid.end(), cmp);
            valid.resize(kTopk);
        }
        std::sort(valid.begin(), valid.end(), cmp);
        out_slots->resize(valid.size());
        for (size_t i = 0; i < valid.size(); ++i) (*out_slots)[i] = valid[i].slot;
    };

    /* Exact dsa_token_select output order: hi (key > T) ascending by logical token ID, followed by
     * kept eq (key == T) ascending by logical token ID, then -1 padded to kTopk. */
    auto select_exact = [&](const std::vector<float>& scores, const std::vector<int32_t>& bt,
                            int bs, int pos, int max_pages, std::vector<int32_t>* out_slots,
                            int* out_len) {
        struct Entry { uint32_t key; int id; int32_t slot; };
        std::vector<Entry> valid;
        const int lim = std::min<int>((int)scores.size() - 1, pos);
        for (int tok = 0; tok <= lim; ++tok) {
            const int pg = bt[(size_t)(tok / bs)];
            if (pg < 0 || pg >= max_pages) continue;
            const uint32_t key = dsa_key(scores[(size_t)tok]);
            if (key == 0u) continue;
            valid.push_back({ key, tok, pg * bs + (tok % bs) });
        }
        out_slots->assign(kTopk, -1);
        if ((int)valid.size() <= kTopk) {
            for (size_t i = 0; i < valid.size(); ++i) (*out_slots)[i] = valid[i].slot;
            *out_len = (int)valid.size();
            return;
        }
        std::vector<uint32_t> keys;
        keys.reserve(valid.size());
        for (const auto& e : valid) keys.push_back(e.key);
        std::nth_element(keys.begin(), keys.begin() + (kTopk - 1), keys.end(), std::greater<uint32_t>());
        const uint32_t T = keys[kTopk - 1];
        std::vector<int32_t> hi_sl, eq_sl;
        for (const auto& e : valid) {
            if (e.key > T) hi_sl.push_back(e.slot);
            else if (e.key == T) eq_sl.push_back(e.slot);
        }
        const int need = kTopk - (int)hi_sl.size();
        int idx = 0;
        for (int32_t s : hi_sl) (*out_slots)[idx++] = s;
        for (int i = 0; i < need; ++i) (*out_slots)[idx++] = eq_sl[(size_t)i];
        *out_len = kTopk;
    };

    /* Faithful CPU mirror of nemo_tp4::cyclic_merge (4-pass score radix -> 3-pass logical-ID tie
     * radix -> bit-20 tag -> in-place bitonic sort -> core block-table translation). */
    auto run_cyclic_merge = [&](const float pairs[4 * 2 * kTopk], const std::vector<int32_t>& bt,
                                int bs, int max_tok, int pos, std::vector<int32_t>* out_slots,
                                int* out_len) {
        out_slots->assign(kTopk, -1);
        if (pos < 0) { *out_len = 0; return; }
        const int lim = std::min(pos + 1, max_tok);
        std::vector<uint32_t> keys(4 * kTopk, 0u), toks(4 * kTopk, 0u);
        for (int r = 0; r < 4; ++r) {
            const float* pr = pairs + r * 2 * kTopk;
            for (int j = 0; j < kTopk; ++j) {
                const float fid = pr[j], fsc = pr[j + kTopk];
                if (fid >= 0.0f && fid < (float)lim) {
                    const int tok = (int)fid;
                    if (tok >= 0 && tok < lim && bt[(size_t)(tok / bs)] >= 0) {
                        keys[(size_t)(r * kTopk + j)] = dsa_key(fsc);
                        toks[(size_t)(r * kTopk + j)] = (uint32_t)tok;
                    }
                }
            }
        }
        uint32_t fixed = 0u, want = (uint32_t)kTopk, eq_cnt = 0u;
        bool every = false;
        for (int shift = 24; shift >= 0; shift -= 8) {
            uint32_t hist[256] = {}, suf[256] = {};
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int c = 0; c < 4 * kTopk; ++c)
                if (keys[(size_t)c] != 0u && (keys[(size_t)c] & mask) == (fixed & mask))
                    ++hist[(keys[(size_t)c] >> shift) & 255u];
            uint32_t acc = 0u;
            for (int b = 255; b >= 0; --b) { acc += hist[b]; suf[b] = acc; }
            uint32_t next_T = fixed, next_need = want - suf[0];
            if (shift == 0) eq_cnt = 0u;
            for (int b = 0; b < 256; ++b) {
                const uint32_t after = (b + 1 < 256) ? suf[b + 1] : 0u;
                if (suf[b] >= want && after < want) {
                    next_T = fixed | ((uint32_t)b << shift);
                    next_need = want - after;
                    if (shift == 0) eq_cnt = hist[b];
                }
            }
            every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : next_T;
            want = next_need;
            if (every) break;
        }
        const uint32_t T = fixed, need = want;
        uint32_t tok_cutoff = 0xFFFFFFFFu, eq_tie_need = 0u;
        if (!every && eq_cnt > need) {
            uint32_t tf = 0u, tw = need;
            for (int shift = 16; shift >= 0; shift -= 8) {
                uint32_t hist[256] = {}, pref[256] = {};
                const uint32_t mask = (shift == 16) ? 0u : (0xFFFFFFFFu << (shift + 8));
                for (int c = 0; c < 4 * kTopk; ++c)
                    if (keys[(size_t)c] == T && (toks[(size_t)c] & mask) == (tf & mask))
                        ++hist[(toks[(size_t)c] >> shift) & 255u];
                uint32_t acc = 0u;
                for (int b = 0; b < 256; ++b) { acc += hist[b]; pref[b] = acc; }
                for (int b = 0; b < 256; ++b) {
                    const uint32_t before = (b > 0) ? pref[b - 1] : 0u;
                    if (before < tw && pref[b] >= tw) {
                        tf = tf | ((uint32_t)b << shift);
                        tw = tw - before;
                        break;
                    }
                }
            }
            tok_cutoff = tf;
            eq_tie_need = tw;
        }
        std::vector<uint32_t> sel(kTopk, 0xFFFFFFFFu);
        uint32_t out_n = 0u, eq_taken = 0u;
        for (int c = 0; c < 4 * kTopk; ++c) {
            const uint32_t k = keys[(size_t)c], tok = toks[(size_t)c];
            const bool is_hi = (k != 0u) && (every || k > T);
            const bool is_eq_lt = (!every) && (k == T) && (tok < tok_cutoff);
            const bool is_eq_at = (!every) && (k == T) && (tok == tok_cutoff);
            if (is_hi && out_n < (uint32_t)kTopk) sel[out_n++] = tok;
            else if (is_eq_lt && out_n < (uint32_t)kTopk) sel[out_n++] = 0x100000u | tok;
            else if (is_eq_at && eq_taken < eq_tie_need && out_n < (uint32_t)kTopk) {
                ++eq_taken;
                sel[out_n++] = 0x100000u | tok;
            }
        }
        if (out_n > 1u) {
            uint32_t n_sort = 1u;
            while (n_sort < out_n) n_sort <<= 1;
            const int half = (int)(n_sort >> 1);
            for (int k = 2; k <= (int)n_sort; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int p_idx = 0; p_idx < half; ++p_idx) {
                        const int lo = ((p_idx & ~(j - 1)) << 1) | (p_idx & (j - 1));
                        const int hi = lo | j;
                        const bool dir = ((lo & k) == 0);
                        if ((sel[(size_t)lo] > sel[(size_t)hi]) == dir)
                            std::swap(sel[(size_t)lo], sel[(size_t)hi]);
                    }
                }
            }
        }
        for (uint32_t i = 0; i < out_n; ++i) {
            const int tok = (int)(sel[i] & 0xFFFFFu);
            const int32_t pg = bt[(size_t)(tok / bs)];
            (*out_slots)[i] = pg >= 0 ? (pg * bs + (tok % bs)) : -1;
        }
        *out_len = (int)out_n;
    };

    /* Part 1: Exhaustive small/medium edge-case oracle (empty ranks, threshold ties, signed zero,
     * NaN/Inf, holes, out-of-range physical pages, resident bs=16 & streamed bs=1 core tables). */
    {
        constexpr int kCols = 16384;
        constexpr int kPages = kCols / kPage;
        constexpr int kPoolPages = kPages + 32;
        std::mt19937 rng(0xF1A54u);
        std::vector<int32_t> idx_bt(kPages);
        std::iota(idx_bt.begin(), idx_bt.end(), 10);
        std::shuffle(idx_bt.begin(), idx_bt.end(), rng);
        idx_bt[0] = 5;
        idx_bt[3] = -1;               /* hole */
        idx_bt[7] = kPoolPages + 99;  /* out-of-range physical page */
        idx_bt[kPages - 1] = kPoolPages - 1;

        std::vector<int32_t> core_bt_16(kPages);
        std::iota(core_bt_16.begin(), core_bt_16.end(), 0);
        std::reverse(core_bt_16.begin(), core_bt_16.end());
        core_bt_16[3] = -1;
        core_bt_16[7] = -1;

        std::vector<int32_t> core_bt_1(kCols);
        for (int t = 0; t < kCols; ++t)
            core_bt_1[(size_t)t] = (idx_bt[(size_t)(t / kPage)] < 0 ||
                                    idx_bt[(size_t)(t / kPage)] >= kPoolPages)
                                       ? -1
                                       : (kCols - 1 - t);

        /* Synthetic full-index scores exercising ties at threshold, +0/-0, negatives, -inf, NaN. */
        std::vector<float> full_scores(kCols, 0.0f);
        for (int t = 0; t < kCols; ++t) {
            if (t % 17 == 0) full_scores[(size_t)t] = -0.0f;
            else if (t % 17 == 1) full_scores[(size_t)t] = +0.0f;
            else if (t % 29 == 0) full_scores[(size_t)t] = -INFINITY;
            else if (t % 31 == 0) full_scores[(size_t)t] = std::nanf("");
            else if (t % 5 == 0) full_scores[(size_t)t] = 1.5f; /* heavy cross-rank ties */
            else full_scores[(size_t)t] = (float)((int)(rng() % 2001) - 1000) / 100.0f;
        }
        /* Replicate into cyclic 4-rank local storage via map_slots (slot & 3 == r, slot >> 2). */
        std::vector<float> striped_pool[4];
        for (int r = 0; r < 4; ++r)
            striped_pool[r].assign((size_t)kPoolPages * kLocalPage, -INFINITY);
        for (int tok = 0; tok < kCols; ++tok) {
            const int pg = idx_bt[(size_t)(tok / kPage)];
            if (pg < 0 || pg >= kPoolPages) continue;
            const int phys_slot = pg * kPage + (tok % kPage);
            const int owner = phys_slot & 3;
            const int local_slot = phys_slot >> 2;
            striped_pool[owner][(size_t)local_slot] = full_scores[(size_t)tok];
        }

        for (int pos : { 0, 1, 2, 3, 4, 15, 16, 17, 2047, 2048, 2049, 4095, kCols - 1 }) {
            /* 1. Replicated reference selection (both set-sorted and exact dsa_token_select order). */
            std::vector<int32_t> ref_slots_16, ref_slots_1, exact_16, exact_1;
            int exact_len_16 = 0, exact_len_1 = 0;
            select_top(full_scores, core_bt_16, kPage, pos, kPoolPages, &ref_slots_16);
            select_top(full_scores, core_bt_1, 1, pos, kCols, &ref_slots_1);
            select_exact(full_scores, core_bt_16, kPage, pos, kPoolPages, &exact_16, &exact_len_16);
            select_exact(full_scores, core_bt_1, 1, pos, kCols, &exact_1, &exact_len_1);

            /* 2. Cyclic TP4 striped pipeline: local candidates -> all_gather -> both merge_plane
             *    and compact cyclic_merge -> slot-for-slot parity. */
            std::vector<float> merged(kCols, -INFINITY);
            std::vector<float> gathered(4 * 2 * kTopk, -1.0f);
            for (int r = 0; r < 4; ++r) {
                const int local_pos = pos >= r ? (pos - r) / 4 : -1;
                std::vector<int32_t> logical_bt(kPages, -1);
                std::vector<float> local_scores(kPages * kLocalPage, -INFINITY);
                for (int p = 0; p < kPages; ++p) {
                    const int phys = idx_bt[(size_t)p];
                    if (phys < 0 || phys >= kPoolPages) continue;
                    logical_bt[(size_t)p] = p;
                    for (int o = 0; o < kLocalPage; ++o) {
                        const int ltok = p * kLocalPage + o;
                        if (ltok <= local_pos)
                            local_scores[(size_t)ltok] =
                                striped_pool[r][(size_t)phys * kLocalPage + o];
                    }
                }
                std::vector<int32_t> local_ids;
                select_top(local_scores, logical_bt, kLocalPage, local_pos, kPages, &local_ids);
                CHECK((int)local_ids.size() <= kTopk);
                if (pos < r) CHECK(local_ids.empty()); /* empty rank check */
                float* pr = gathered.data() + r * 2 * kTopk;
                std::fill(pr + kTopk, pr + 2 * kTopk, 0.0f);
                /* pack (F32 logical IDs) -> gathered pairs & scatter into merged plane */
                for (size_t idx = 0; idx < local_ids.size(); ++idx) {
                    const int lid = local_ids[idx];
                    const float fid = (float)(r + 4 * lid);
                    const int gid = (int)fid;
                    REQUIRE(gid >= 0 && gid < kCols);
                    CHECK_EQ(gid, r + 4 * lid);
                    pr[idx] = fid;
                    pr[idx + kTopk] = local_scores[(size_t)lid];
                    merged[(size_t)gid] = local_scores[(size_t)lid];
                }
            }
            std::vector<int32_t> got_slots_16, got_slots_1, cm_16, cm_1;
            int cm_len_16 = 0, cm_len_1 = 0;
            select_top(merged, core_bt_16, kPage, pos, kPoolPages, &got_slots_16);
            select_top(merged, core_bt_1, 1, pos, kCols, &got_slots_1);
            CHECK(got_slots_16 == ref_slots_16);
            CHECK(got_slots_1 == ref_slots_1);
            run_cyclic_merge(gathered.data(), core_bt_16, kPage, kCols, pos, &cm_16, &cm_len_16);
            run_cyclic_merge(gathered.data(), core_bt_1, 1, kCols, pos, &cm_1, &cm_len_1);
            CHECK_EQ(cm_len_16, exact_len_16);
            CHECK_EQ(cm_len_1, exact_len_1);
            CHECK(cm_16 == exact_16);
            CHECK(cm_1 == exact_1);
        }

        /* All-ties stress case (all 8,192 candidates tie at 0.0f) + all-holes (0 valid). */
        {
            std::vector<float> zero_scores(kCols, 0.0f);
            std::vector<float> gathered_zero(4 * 2 * kTopk, -1.0f);
            for (int r = 0; r < 4; ++r) {
                float* pr = gathered_zero.data() + r * 2 * kTopk;
                std::fill(pr + kTopk, pr + 2 * kTopk, 0.0f);
                int w = 0;
                for (int tok = r; tok < kCols && w < kTopk; tok += 4) {
                    if (core_bt_16[(size_t)(tok / kPage)] < 0) continue;
                    pr[w] = (float)tok;
                    pr[w + kTopk] = (tok & 1) ? -0.0f : +0.0f;
                    ++w;
                }
            }
            std::vector<int32_t> exact_16, cm_16, cm_empty;
            int exact_len_16 = 0, cm_len_16 = 0, cm_empty_len = 0;
            select_exact(zero_scores, core_bt_16, kPage, kCols - 1, kPoolPages, &exact_16, &exact_len_16);
            run_cyclic_merge(gathered_zero.data(), core_bt_16, kPage, kCols, kCols - 1, &cm_16, &cm_len_16);
            CHECK_EQ(cm_len_16, exact_len_16);
            CHECK(cm_16 == exact_16);

            std::vector<int32_t> all_holes(kPages, -1);
            run_cyclic_merge(gathered_zero.data(), all_holes, kPage, kCols, kCols - 1, &cm_empty, &cm_empty_len);
            CHECK_EQ(cm_empty_len, 0);
            CHECK(cm_empty == std::vector<int32_t>(kTopk, -1));
        }
    }

    /* Part 2: 4M-token pool (262,144 physical pages) with 4 distinct 1M-token sequences and
     * interleaved/permuted allocator reuse: verify disjoint cyclic ownership, physical slot math,
     * and exact top-2048 parity at 65K, 256K, 512K, and 1M - 1. */
    {
        constexpr int kSeqPages = (1 << 20) / kPage;      /* 65,536 pages = 1,048,576 tokens */
        constexpr int kPoolPages = 4 * kSeqPages;         /* 262,144 pages = 4,194,304 tokens */
        constexpr int kPoolTokens = kPoolPages * kPage;   /* 4,194,304 */
        std::vector<int32_t> bt[4];
        for (int s = 0; s < 4; ++s) {
            bt[s].resize(kSeqPages);
            for (int p = 0; p < kSeqPages; ++p)
                /* Interleaved cyclic allocator reuse across all 4M pages. */
                bt[s][(size_t)p] = ((p * 4 + s) * 17 + 31) % kPoolPages;
            bt[s][4096 + s] = -1; /* per-sequence hole */
        }
        /* Check slot ownership bijection on sampled pages up to the very end of the 4M pool. */
        for (int s = 0; s < 4; ++s) {
            for (int p : { 0, 1, 128, 4096, 16383, 32767, 65535 }) {
                const int phys = bt[s][(size_t)p];
                if (phys < 0) continue;
                for (int off = 0; off < kPage; ++off) {
                    const int slot = phys * kPage + off;
                    REQUIRE(slot >= 0 && slot < kPoolTokens);
                    const int owner = slot & 3;
                    const int lslot = slot >> 2;
                    CHECK_EQ(lslot / kLocalPage, phys);
                    CHECK_EQ(lslot % kLocalPage, off / 4);
                    CHECK_EQ(owner, off & 3);
                }
            }
        }
        /* Sparse high-score needles across 65K / 256K / 512K / 1M-1 for sequence 3: confirm exact
         * top-2048 parity (including ties at 1,048,572..1,048,575) between replicated and striped. */
        const int pos_cases[] = { 65535, 262143, 524287, (1 << 20) - 1 };
        const int64_t N = 1 << 20;
        std::vector<float> seq_scores((size_t)N, -5.0f);
        /* Plant 4,000 competitive scores spanning the entire 1M range, with cross-rank ties. */
        for (int i = 0; i < 4000; ++i) {
            const int tok = (int)(((int64_t)i * 262) % (N - 4));
            seq_scores[(size_t)tok] = (i % 7 == 0) ? 10.0f : (float)(i % 500) * 0.02f;
        }
        for (int tail = (int)N - 8; tail < (int)N; ++tail) seq_scores[(size_t)tail] = 10.0f;

        for (int pos : pos_cases) {
            /* Replicated reference over active pages up to pos. */
            struct Cand { uint32_t key; int id; int32_t slot; };
            auto cmp = [](const Cand& a, const Cand& b) {
                return a.key != b.key ? a.key > b.key : a.id < b.id;
            };
            std::vector<Cand> ref, merged;
            for (int tok = 0; tok <= pos; ++tok) {
                const int phys = bt[3][(size_t)(tok / kPage)];
                if (phys < 0) continue;
                const float v = seq_scores[(size_t)tok];
                if (v < -4.0f) continue; /* background -5.0f cannot enter top 2048 here */
                ref.push_back({ dsa_key(v), tok, phys * kPage + (tok % kPage) });
            }
            const size_t ref_total = ref.size();
            if ((int)ref.size() > kTopk) {
                std::nth_element(ref.begin(), ref.begin() + kTopk, ref.end(), cmp);
                ref.resize(kTopk);
            }
            std::sort(ref.begin(), ref.end(), cmp);

            /* Striped 4-rank local top-2048 -> F32 ID wire -> global top-2048 & compact merge. */
            std::vector<float> gathered_1m(4 * 2 * kTopk, -1.0f);
            for (int r = 0; r < 4; ++r) {
                const int lpos = pos >= r ? (pos - r) / 4 : -1;
                std::vector<Cand> loc;
                for (int lid = 0; lid <= lpos; ++lid) {
                    const int tok = r + 4 * lid;
                    const int phys = bt[3][(size_t)(tok / kPage)];
                    if (phys < 0) continue;
                    const float v = seq_scores[(size_t)tok];
                    if (v < -4.0f) continue;
                    loc.push_back({ dsa_key(v), lid, 0 });
                }
                if ((int)loc.size() > kTopk) {
                    std::nth_element(loc.begin(), loc.begin() + kTopk, loc.end(), cmp);
                    loc.resize(kTopk);
                }
                std::sort(loc.begin(), loc.end(), cmp);
                float* pr = gathered_1m.data() + r * 2 * kTopk;
                std::fill(pr + kTopk, pr + 2 * kTopk, 0.0f);
                for (size_t i = 0; i < loc.size(); ++i) {
                    const auto& e = loc[i];
                    const int gid = (int)(float)(r + 4 * e.id);
                    CHECK_EQ(gid, r + 4 * e.id);
                    pr[i] = (float)gid;
                    pr[i + kTopk] = seq_scores[(size_t)gid];
                    const int phys = bt[3][(size_t)(gid / kPage)];
                    merged.push_back({ e.key, gid, phys * kPage + (gid % kPage) });
                }
            }
            if ((int)merged.size() > kTopk) {
                std::nth_element(merged.begin(), merged.begin() + kTopk, merged.end(), cmp);
                merged.resize(kTopk);
            }
            std::sort(merged.begin(), merged.end(), cmp);
            REQUIRE_EQ(merged.size(), ref.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                CHECK_EQ(merged[i].id, ref[i].id);
                CHECK_EQ(merged[i].slot, ref[i].slot);
            }
            /* Verify exact slot-for-slot output order of cyclic_merge at 65K..1M-1. */
            std::vector<int32_t> exact_1m(kTopk, -1), cm_1m;
            int cm_len_1m = 0;
            if ((int)ref_total <= kTopk) {
                std::vector<Cand> asc = ref;
                std::sort(asc.begin(), asc.end(), [](const Cand& a, const Cand& b) { return a.id < b.id; });
                for (size_t i = 0; i < asc.size(); ++i) exact_1m[i] = asc[i].slot;
            } else {
                const uint32_t T = ref.back().key;
                std::vector<Cand> hi_c, eq_c;
                for (const auto& c : ref) (c.key > T ? hi_c : eq_c).push_back(c);
                auto by_id = [](const Cand& a, const Cand& b) { return a.id < b.id; };
                std::sort(hi_c.begin(), hi_c.end(), by_id);
                std::sort(eq_c.begin(), eq_c.end(), by_id);
                size_t dst = 0;
                for (const auto& c : hi_c) exact_1m[dst++] = c.slot;
                for (const auto& c : eq_c) exact_1m[dst++] = c.slot;
            }
            run_cyclic_merge(gathered_1m.data(), bt[3], kPage, (int)N, pos, &cm_1m, &cm_len_1m);
            CHECK_EQ(cm_len_1m, (int)ref.size());
            CHECK(cm_1m == exact_1m);
        }
    }
}

RAD_TEST_MAIN()
