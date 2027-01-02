/* Included by r4d_ernie_dsa.hip after its standard DSA entry points. The rank-local
 * score and top-k calls use those same implementations. The additional kernels
 * only remap cyclic or contiguous key coordinates and assemble the exact global candidates.
 * A local key j on rank r is token 4*j+r. The ordering is monotone, so discarding
 * any key behind 2048 better local keys, including lower-ID ties, is safe. */
#ifndef R4D_NEMO_TP4_H
#define R4D_NEMO_TP4_H

namespace nemo_tp4 {
constexpr int kRanks = 4;
constexpr int kK = 2048;
constexpr int kDistCtx = 262144;
constexpr int kMaxCtx = 1 << 20; /* 1,048,576 tokens (65,536 logical pages of 16) */
constexpr int kPage = 16;
constexpr int kLocalPage = kPage / kRanks;
constexpr int kBytes = 132;

// The ABI pages by logical tokens. The existing fused store and WMMA score
// kernels see the same page as four packed 132-byte rows, with no data copy.
static bool local_index(RadTensor& t) {
    if (!is_u8(&t) || t.rank != 4 || t.shape[0] < 1 || t.shape[1] != 1 ||
        t.shape[2] != kPage || t.shape[3] != kBytes / kRanks || t.stride[3] != 1 ||
        t.stride[2] != kBytes / kRanks || t.stride[0] < kLocalPage * kBytes ||
        (t.stride[0] & 3) || ((uintptr_t)t.data & 3)) return false;
    t.shape[2] = kLocalPage;
    t.shape[3] = kBytes;
    t.stride[2] = kBytes;
    return true;
}

static bool i32_vector(const RadTensor& t, long n) {
    return is_i32(&t) && t.rank == 1 && t.shape[0] == n && t.stride[0] == 1;
}

static bool packed_pairs(const RadTensor& t, long rows) {
    return is_f32(&t) && t.rank == 2 && t.shape[0] == rows && t.shape[1] == 2*kK &&
           t.stride[0] == 2*kK && t.stride[1] == 1;
}

__global__ void map_slots(const int32_t* slots, int32_t* local, int rows, int rank,
                          long max_slots) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows) return;
    const int slot = slots[i];
    local[i] = (slot >= 0 && (long)slot < max_slots && (slot & (kRanks - 1)) == rank)
                   ? (slot >> 2)
                   : -1;
}

// A compacted causal prefix can be empty, e.g. token zero on rank three.
// Keep the original table for the physical key reads. The selector receives
// an identity table with the same holes (and out-of-range guards) so it returns
// *logical* local IDs.
__global__ void map_queries(const int32_t* pos, int32_t* local, int rows, int rank,
                            const int32_t* bt, long pitch, int32_t* logical, long out_pitch,
                            int pages, int seqs, int page_size, long max_pages) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        const int p = pos[i];
        if (page_size == kLocalPage) {
            local[i] = p >= rank ? (p - rank) / kRanks : -1;
        } else {
            const int cols = pages * kPage;
            const int start = rank * cols;
            local[i] = p < start ? -1 : (p - start < cols ? p - start : cols - 1);
        }
    }
    const long n_bt = (long)pages * seqs;
    if (i < n_bt) {
        const long page = i % pages;
        const long seq = i / pages;
        const int32_t phys = bt[seq * pitch + page];
        logical[seq * out_pitch + page] = (phys >= 0 && (long)phys < max_pages) ? (int32_t)page : -1;
    }
}

__global__ void pack(const float* scores, const int32_t* lengths, float* pairs, int cols, int start, int step) {
    const int row = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    float* pair = pairs + (long)row * 2*kK;
    const int id = i < lengths[row] ? __float_as_int(pair[i]) : -1;
    // IEEE-754 F32 represents integers <= 2^24 exactly, covering all 1M logical IDs over an F32 wire.
    const bool valid = id >= 0 && id < cols;
    pair[i] = valid ? float(start + step * id) : -1.0f;
    pair[i + kK] = valid ? scores[(long)row * cols + id] : 0.0f;
}

__global__ void clear_plane(float* out, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float(0xff800000u); // nonfinite, ignored by dsa_key_from_f32
}

__global__ void scatter(const float* gathered, float* out, int rows, int cols) {
    const int row = (int)blockIdx.y, rank = (int)blockIdx.z;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const float* p = gathered + (long)(rank * rows + row) * 2*kK;
    const float fid = p[i];
    if (fid >= 0.0f && fid < (float)cols) {
        const int id = (int)fid;
        if (id >= 0 && id < cols) out[(long)row * cols + id] = p[i + kK];
    }
}

__device__ __forceinline__ void sel_bin_prefix(const uint32_t* hist, uint32_t* pref, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = r4d_wave_prefix_u32(hist[t], lane);
        if (lane == 31) wt[wave] = x;
    }
    lds_barrier();
    if (t < kSelBins) {
        uint32_t below = 0;
        for (int w = 0; w < wave; ++w) below += wt[w];
        pref[t] = x + below;
    }
    lds_barrier();
}

// Compact 8,192-pair cyclic merge: finds exact global top-2048 threshold over the four ranks'
// gathered (logical_id, score) pairs, breaks threshold ties by smallest global logical token ID,
// and emits hi tokens ascending followed by kept tie tokens ascending — bit-identical to
// nemo_tp4_merge_plane + dsa_token_select_nemo while using 10.25 KiB LDS and zero plane clear.
template <int FixedBs>
__global__ __launch_bounds__(kSelThreads) void cyclic_merge(
    const float* __restrict__ pairs, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int M, int max_tok, int bs, int nseq, long bt_rs) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_sel[kK];
    __shared__ uint32_t sh_T, sh_need, sh_eq_cnt, sh_out, sh_eq_taken;
    __shared__ int      sh_seq;

    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int t = (int)threadIdx.x;
    const int lane = t & 31;

    if (t == 0) sh_seq = -1;
    lds_barrier();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[i] && m < cu[i + 1]) sh_seq = i;
    lds_barrier();

    const int seq = sh_seq;
    const int p = (seq >= 0) ? pos[m] : -1;
    int32_t* ou = slots + (size_t)m * (size_t)kK;

    if (seq < 0 || p < 0) {
        for (int i = t; i < kK; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[m] = 0;
        return;
    }

    const int lim = (p + 1 < max_tok) ? (p + 1) : max_tok;
    const int32_t* tb = bt + (size_t)seq * (size_t)bt_rs;

    uint32_t my_key[32];
    uint32_t my_tok[32];
#pragma unroll
    for (int r = 0; r < kRanks; ++r) {
        const float* pr = pairs + ((size_t)r * (size_t)M + (size_t)m) * (size_t)(2 * kK);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int u = r * 8 + k;
            const int j = k * kSelThreads + t;
            const float fid = pr[j];
            const float fsc = pr[j + kK];
            uint32_t key = 0u;
            uint32_t tok_u = 0u;
            if (fid >= 0.0f && fid < (float)lim) {
                const int tok = (int)fid;
                if (tok >= 0 && tok < lim) {
                    int32_t pg = -1;
                    if constexpr (FixedBs == 1) pg = tb[tok];
                    else if constexpr (FixedBs == kPage) pg = tb[tok >> 4];
                    else pg = tb[tok / bs];
                    if (pg >= 0) {
                        key = dsa_key_from_f32(fsc);
                        tok_u = (uint32_t)tok;
                    }
                }
            }
            my_key[u] = key;
            my_tok[u] = tok_u;
        }
    }

    // Phase 1: 4-pass 8-bit radix search for exact threshold T and tie budget `need`.
    uint32_t fixed = 0u, want = (uint32_t)kK;
    bool every = false;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0u;
        lds_barrier();
        const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
#pragma unroll
        for (int u = 0; u < 32; ++u) {
            const uint32_t k = my_key[u];
            if (k != 0u && (k & mask) == (fixed & mask))
                atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        lds_barrier();
        sel_bin_suffix(hist, suf, wsum);
        if (t == 0) {
            sh_T = fixed;
            sh_need = want - suf[0];
            if (shift == 0) sh_eq_cnt = 0u;
        }
        lds_barrier();
        {
            const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
            if (suf[t] >= want && after < want) {
                sh_T = fixed | ((uint32_t)t << shift);
                sh_need = want - after;
                if (shift == 0) sh_eq_cnt = hist[t];
            }
        }
        lds_barrier();
        every = (shift == 24) && (suf[0] <= want);
        fixed = every ? 0u : sh_T;
        want = sh_need;
        if (every) break;
    }
    const uint32_t T = fixed;
    const uint32_t need = want;

    // Phase 1b: if more candidates tie at T than `need`, find the exact `need`-th smallest
    // 20-bit global logical token ID among `key == T` via 3-pass prefix radix search.
    uint32_t tok_cutoff = 0xFFFFFFFFu;
    uint32_t eq_tie_need = 0u;
    if (!every && sh_eq_cnt > need) {
        uint32_t tok_fixed = 0u, tok_want = need;
        for (int shift = 16; shift >= 0; shift -= 8) {
            hist[t] = 0u;
            lds_barrier();
            const uint32_t mask = (shift == 16) ? 0u : (0xFFFFFFFFu << (shift + 8));
#pragma unroll
            for (int u = 0; u < 32; ++u) {
                if (my_key[u] == T && (my_tok[u] & mask) == (tok_fixed & mask))
                    atomicAdd(&hist[(my_tok[u] >> shift) & 255u], 1u);
            }
            lds_barrier();
            sel_bin_prefix(hist, suf, wsum);
            {
                const uint32_t before = (t > 0) ? suf[t - 1] : 0u;
                if (before < tok_want && suf[t] >= tok_want) {
                    sh_T = tok_fixed | ((uint32_t)t << shift);
                    sh_need = tok_want - before;
                }
            }
            lds_barrier();
            tok_fixed = sh_T;
            tok_want = sh_need;
        }
        tok_cutoff = tok_fixed;
        eq_tie_need = tok_want;
    }

    // Phase 2: pack winning tokens into sh_sel[0..total-1] with bit 20 = 0 (hi) or 1 (eq).
    if (t == 0) {
        sh_out = 0u;
        sh_eq_taken = 0u;
    }
    lds_barrier();

#pragma unroll
    for (int u = 0; u < 32; ++u) {
        const uint32_t k = my_key[u];
        const uint32_t tok = my_tok[u];
        const bool is_hi = (k != 0u) && (every || k > T);
        const bool is_eq_lt = (!every) && (k == T) && (tok < tok_cutoff);
        const bool is_eq_at = (!every) && (k == T) && (tok == tok_cutoff);
        const bool take = is_hi || is_eq_lt;
        const unsigned long long mask = __ballot(take);
        if (mask != 0ull) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&sh_out, (uint32_t)__popcll(mask));
            base = (uint32_t)__builtin_amdgcn_readlane((int)base, 0);
            if (take) {
                const uint32_t dst = base + (uint32_t)__popcll(mask & ((1ull << lane) - 1ull));
                if (dst < (uint32_t)kK)
                    sh_sel[dst] = is_hi ? tok : (0x100000u | tok);
            }
        }
        if (is_eq_at) {
            if (atomicAdd(&sh_eq_taken, 1u) < eq_tie_need) {
                const uint32_t dst = atomicAdd(&sh_out, 1u);
                if (dst < (uint32_t)kK) sh_sel[dst] = 0x100000u | tok;
            }
        }
    }
    lds_barrier();

    // Phase 3: in-place bitonic sort in LDS puts hi ascending then eq ascending.
    const uint32_t total = (sh_out < (uint32_t)kK) ? sh_out : (uint32_t)kK;
    if (total > 1u) {
        uint32_t n_sort = 1u;
        while (n_sort < total) n_sort <<= 1;
        for (int i = (int)total + t; i < (int)n_sort; i += kSelThreads)
            sh_sel[i] = 0xFFFFFFFFu;
        lds_barrier();
        const int half = (int)(n_sort >> 1);
        for (int k = 2; k <= (int)n_sort; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p_idx = t; p_idx < half; p_idx += kSelThreads) {
                    const int lo = ((p_idx & ~(j - 1)) << 1) | (p_idx & (j - 1));
                    const int hi = lo | j;
                    const uint32_t a = sh_sel[lo];
                    const uint32_t b = sh_sel[hi];
                    const bool dir = ((lo & k) == 0);
                    if ((a > b) == dir) {
                        sh_sel[lo] = b;
                        sh_sel[hi] = a;
                    }
                }
                lds_barrier();
            }
        }
    }

    // Phase 4: translate sorted global logical token IDs to physical core KV slots.
    for (int i = t; i < kK; i += kSelThreads) {
        int32_t sl = -1;
        if (i < (int)total) {
            const int tok = (int)(sh_sel[i] & 0xFFFFFu);
            if constexpr (FixedBs == 1) {
                const int32_t pg = tb[tok];
                sl = (pg >= 0) ? pg : -1;
            } else if constexpr (FixedBs == kPage) {
                const int32_t pg = tb[tok >> 4];
                sl = (pg >= 0) ? (int32_t)((pg << 4) | (tok & 15)) : -1;
            } else {
                const int32_t pg = tb[tok / bs];
                sl = (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
            }
        }
        ou[i] = sl;
    }
    if (t == 0) length[m] = (int32_t)total;
}
} // namespace nemo_tp4

extern "C" int r4d_rad_nemo_tp4_index_store(const RadArgs* a, RadStream s) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 9) return R4D_NO(RAD_E_INVAL);
    const int rank = (int)r4d_geti_or(a, "stripe", -1);
    const RadTensor& sm = a->t[2];
    const RadTensor& local = a->t[8];
    const long rows = sm.shape[0];
    if (!sm.data || !local.data || rows < 1 || rows > INT_MAX - 3 ||
        !i32_vector(sm, rows) || !i32_vector(local, rows) || rank < 0 || rank >= kRanks ||
        a->world_size != kRanks || a->rank != rank || r4d_geti_or(a, "M", 0) < rows || r4d_geti_or(a, "block_size", 0) != kPage)
        return R4D_NO(RAD_E_SHAPE);
    RadTensor args[8];
    std::copy_n(a->t, 8, args);
    if (!local_index(args[3])) return R4D_NO(RAD_E_SHAPE);
    const long max_slots = (long)args[3].shape[0] * kPage;
    const int rc = R4D_EMIT(s, nemo_tp4::map_slots, dim3((unsigned)((rows + 255) / 256)), dim3(256), 0,
                            (const int32_t*)sm.data, (int32_t*)local.data, (int)rows, rank,
                            max_slots);
    if (rc != RAD_OK) return rc;
    // dsa_index_store_fused_body casts every gate before skipping negative slots.
    args[2] = local;
    const RadParam p[] = { RAD_INT("M", rows), RAD_INT("n", 128), RAD_INT("block_size", kLocalPage),
                           RAD_F64("eps", r4d_getf(a, "eps", 1e-6)) };
    RadArgs copy = *a;
    copy.t = args; copy.n_t = 8; copy.p = p; copy.n_p = 4;
    return r4d_rad_dsa_index_store(&copy, s);
}

// Cyclic mode reads a packed 4-token page. Contiguous mode narrows the
// existing replicated table to this rank's quarter, retaining the row pitch.
static int nemo_local_candidates(const RadArgs* a, RadStream s, bool contiguous) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 12) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 12; ++i) if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    const RadTensor* t = a->t;
    const auto &bt = t[4], &pos = t[5], &scores = t[7], &pairs = t[8],
               &local = t[9], &length = t[10], &logical = t[11];
    const int rank = (int)r4d_geti_or(a, "stripe", -1);
    const long rows = pos.shape[0], seqs = bt.shape[0], total = bt.shape[1];
    const long max_ctx = contiguous ? kDistCtx : kMaxCtx;
    if (total < 1 || total > max_ctx / kPage || (contiguous && (total % kRanks || rows > 16)) ||
        a->world_size != kRanks || a->rank != rank) return R4D_NO(RAD_E_SHAPE);
    const long pages = contiguous ? total / kRanks : total;
    const int bs = contiguous ? kPage : kLocalPage;
    const long cols = pages * bs;
    if (rank < 0 || rank >= kRanks || rows < 1 || rows > 256 || rows > r4d_geti_or(a, "M", 0) ||
        seqs < 1 || seqs > 65535 || cols < 1 || cols > INT_MAX ||
        !i32_vector(pos, rows) || !i32_vector(local, rows) || !i32_vector(length, rows) ||
        !packed_pairs(pairs, rows) || !is_f32(&scores) || scores.rank != 1 ||
        (long)scores.shape[0] != rows * cols || scores.stride[0] != 1)
        return R4D_NO(RAD_E_SHAPE);
    for (const RadTensor* table : { &bt, &logical })
        if (!is_i32(table) || table->rank != 2 || table->shape[0] != seqs ||
            table->shape[1] != (table == &bt ? total : pages) ||
            table->stride[1] != 1 || table->stride[0] < table->shape[1])
            return R4D_NO(RAD_E_SHAPE);
    RadTensor q[] = { t[0], t[1], t[2], t[3], bt, local, t[6], scores };
    if (contiguous) {
        q[4].data = (int32_t*)bt.data + rank * pages;
        q[4].shape[1] = pages;
    } else if (!local_index(q[3])) return R4D_NO(RAD_E_SHAPE);
    const long work = std::max(rows, pages * seqs);
    const long grid = (work + 255) / 256;
    if (grid < 1 || grid > INT_MAX) return R4D_NO(RAD_E_SHAPE);
    const long max_pages = (long)q[3].shape[0];
    int rc = R4D_EMIT(s, nemo_tp4::map_queries, dim3((unsigned)grid),
                      dim3(256), 0, (const int32_t*)pos.data, (int32_t*)local.data, (int)rows,
                      rank, (const int32_t*)q[4].data, (long)bt.stride[0], (int32_t*)logical.data,
                      (long)logical.stride[0], (int)pages, (int)seqs, bs, max_pages);
    if (rc != RAD_OK) return rc;
    /* Indexer heads: 4 (Nano) on the packed h4 kernel, 8 (Flash-422B) on the generic
     * score -- its unpacked score8 path at rows < 64 (decode/verify) and score8_reg /
     * tiled at rows >= 64, the same kernels the non-distributed Flash path uses, so the
     * scores (norm 1/sqrt(heads*128)) are exact. The selector below is head-agnostic. */
    int heads = (int)r4d_geti_or(a, "heads", 0);
    if (heads == 0 && t[2].rank == 2) heads = (int)t[2].shape[1];
    if (heads != 4 && heads != 8) return R4D_NO(RAD_E_SHAPE);
    const RadParam score_p[] = { RAD_INT("M", rows), RAD_INT("n", 128), RAD_INT("heads", heads),
        RAD_INT("window", 0), RAD_INT("block_size", bs), RAD_INT("seqs", seqs),
        RAD_STR("dtype", "fp8_e4m3") };
    RadArgs copy = *a;
    copy.t = q; copy.n_t = 8; copy.p = score_p; copy.n_p = 7;
    rc = heads == 4 ? r4d_rad_dsa_token_score_h4(&copy, s) : r4d_rad_dsa_token_score(&copy, s);
    if (rc != RAD_OK) return rc;

    // Use the first half of each pair row as the selector's temporary I32 slot list.
    RadTensor sel[] = { scores, logical, local, t[6], pairs, length };
    sel[4].dtype = RAD_I32;
    sel[4].shape[1] = kK;
    const RadParam sel_p[] = { RAD_INT("M", rows), RAD_INT("topk", kK), RAD_INT("window", 0),
        RAD_INT("block_size", bs), RAD_INT("seqs", seqs) };
    copy.t = sel; copy.n_t = 6; copy.p = sel_p; copy.n_p = 5;
    rc = r4d_rad_dsa_token_select_nemo(&copy, s);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(s, nemo_tp4::pack, dim3(kK / 256, (unsigned)rows), dim3(256), 0,
                    (const float*)scores.data, (const int32_t*)length.data, (float*)pairs.data,
                    (int)cols, contiguous ? (int)(rank * cols) : rank, contiguous ? 1 : kRanks);
}

extern "C" int r4d_rad_nemo_tp4_candidates(const RadArgs* a, RadStream s) {
    return nemo_local_candidates(a, s, false);
}

extern "C" int r4d_rad_nemo_tp4_key_candidates(const RadArgs* a, RadStream s) {
    return nemo_local_candidates(a, s, true);
}

extern "C" int r4d_rad_nemo_tp4_key_merge(const RadArgs* a, RadStream s) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 6) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 6; ++i) if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    const auto &pairs = a->t[0], &bt = a->t[1], &pos = a->t[2], &cu = a->t[3],
               &slots = a->t[4], &length = a->t[5];
    const long rows = pos.shape[0], seqs = bt.shape[0], pages = bt.shape[1];
    if (a->world_size != kRanks || a->rank < 0 || a->rank >= kRanks ||
        rows < 1 || rows > 16 || rows > r4d_geti_or(a, "M", 0) || !packed_pairs(pairs, rows*kRanks) ||
        seqs < 1 || seqs > 65535 || pages < 1 || pages > kDistCtx/kPage || pages % kRanks ||
        !is_i32(&bt) || bt.rank != 2 || bt.stride[1] != 1 || bt.stride[0] < pages ||
        !i32_vector(pos, rows) || !i32_vector(cu, seqs + 1) || !i32_vector(length, rows) ||
        !is_i32(&slots) || slots.rank != 2 || slots.shape[0] != rows || slots.shape[1] != kK ||
        slots.stride[0] != kK || slots.stride[1] != 1) return R4D_NO(RAD_E_SHAPE);
    constexpr int n = kRanks * kK;
    return R4D_EMIT(s, dsa_token_select_kernel<true>, dim3((unsigned)rows), dim3(kSelThreads),
                    n * sizeof(uint32_t), (const float*)pairs.data, (const int32_t*)bt.data,
                    (const int32_t*)pos.data, (const int32_t*)cu.data, (int32_t*)slots.data,
                    (int32_t*)length.data, (int)rows, (int)pages, kPage, kK, 0, (int)seqs, n,
                    (long)pairs.stride[0], (long)bt.stride[0], 1L, (long)slots.stride[0], 1L, 1L, 1L, n);
}

extern "C" int r4d_rad_nemo_tp4_cyclic_merge(const RadArgs* a, RadStream s) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 6) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 6; ++i) if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    const auto &pairs = a->t[0], &bt = a->t[1], &pos = a->t[2], &cu = a->t[3],
               &slots = a->t[4], &length = a->t[5];
    const long rows = pos.shape[0], seqs = bt.shape[0], pages = bt.shape[1];
    const int bs = (int)r4d_geti_or(a, "block_size", 0);
    if (a->world_size != kRanks || a->rank < 0 || a->rank >= kRanks ||
        rows < 1 || rows > 256 || rows > r4d_geti_or(a, "M", 0) || !packed_pairs(pairs, rows * kRanks) ||
        seqs < 1 || seqs > 65535 || bs < 1 || bs > kPage || (kPage % bs) != 0 ||
        pages < 1 || pages > kMaxCtx / bs || (pages * bs) % kPage != 0 ||
        !is_i32(&bt) || bt.rank != 2 || bt.stride[1] != 1 || bt.stride[0] < pages ||
        !i32_vector(pos, rows) || !i32_vector(cu, seqs + 1) || !i32_vector(length, rows) ||
        !is_i32(&slots) || slots.rank != 2 || slots.shape[0] != rows || slots.shape[1] != kK ||
        slots.stride[0] != kK || slots.stride[1] != 1) return R4D_NO(RAD_E_SHAPE);
    const int max_tok = (int)(pages * bs);
    if (bs == 1) {
        return R4D_EMIT(s, nemo_tp4::cyclic_merge<1>, dim3((unsigned)rows), dim3(kSelThreads), 0,
                        (const float*)pairs.data, (const int32_t*)bt.data,
                        (const int32_t*)pos.data, (const int32_t*)cu.data,
                        (int32_t*)slots.data, (int32_t*)length.data,
                        (int)rows, max_tok, 1, (int)seqs, (long)bt.stride[0]);
    }
    if (bs == kPage) {
        return R4D_EMIT(s, nemo_tp4::cyclic_merge<kPage>, dim3((unsigned)rows), dim3(kSelThreads), 0,
                        (const float*)pairs.data, (const int32_t*)bt.data,
                        (const int32_t*)pos.data, (const int32_t*)cu.data,
                        (int32_t*)slots.data, (int32_t*)length.data,
                        (int)rows, max_tok, kPage, (int)seqs, (long)bt.stride[0]);
    }
    return R4D_EMIT(s, nemo_tp4::cyclic_merge<0>, dim3((unsigned)rows), dim3(kSelThreads), 0,
                    (const float*)pairs.data, (const int32_t*)bt.data,
                    (const int32_t*)pos.data, (const int32_t*)cu.data,
                    (int32_t*)slots.data, (int32_t*)length.data,
                    (int)rows, max_tok, bs, (int)seqs, (long)bt.stride[0]);
}

extern "C" int r4d_rad_nemo_tp4_merge_plane(const RadArgs* a, RadStream s) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 2 || !a->t[0].data || !a->t[1].data) return R4D_NO(RAD_E_INVAL);
    const auto &pairs = a->t[0], &out = a->t[1];
    const long rows = pairs.shape[0] / kRanks;
    const long n = out.shape[0];
    if (a->world_size != kRanks || a->rank < 0 || a->rank >= kRanks ||
        rows < 1 || rows > 256 || rows > r4d_geti_or(a, "M", 0) || !packed_pairs(pairs, rows*kRanks) ||
        !is_f32(&out) || out.rank != 1 || out.stride[0] != 1 || n <= 0 || n > INT_MAX ||
        n % (rows * kPage) != 0) return R4D_NO(RAD_E_SHAPE);
    const long cols = n / rows;
    if (cols < kPage || cols > kMaxCtx) return R4D_NO(RAD_E_SHAPE);
    const long clear_grid = (n + 255) / 256;
    if (clear_grid < 1 || clear_grid > INT_MAX) return R4D_NO(RAD_E_SHAPE);
    const int rc = R4D_EMIT(s, nemo_tp4::clear_plane, dim3((unsigned)clear_grid), dim3(256), 0,
                            (float*)out.data, n);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(s, nemo_tp4::scatter, dim3(kK / 256, (unsigned)rows, kRanks), dim3(256), 0,
                    (const float*)pairs.data, (float*)out.data, (int)rows, (int)cols);
}
#endif
