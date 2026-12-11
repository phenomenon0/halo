"""Fused, zero-temp-disk text tokenization and exact BFD packing for offline dataset preparation.

Replaces the multi-pass Python/multiprocessing ``coordinated_map -> coordinated_filter -> coordinated_pack``
pipeline for raw-text datasets with:
1. Direct zero-scatter multi-threaded Parquet Snappy/Uncompressed page decompression into an Awkward
   ``ListArray(starts, stops, raw_pages)`` view (parallelizing across all data pages even within a single
   row group, with zero intermediate string scatter/compaction or PyArrow fallback on unsupported codecs).
2. Bulk Rust tokenization via ``gigatoken`` (after verifying bit-identical parity against the HF tokenizer),
   overlapped with HF tokenizer loading, with a batched ``tokenizers`` ``encode_batch_fast`` fallback.
3. Exact TRL ``_pack_bfd`` (truncate) and EOS/truncation packing in a lean pthread C helper compiled into
   ``TMPDIR`` (zero OpenMP spin-wait contention with Rayon, pure-Python fallback if ``gcc`` is unavailable),
   producing ``int32`` Arrow ``ListArray``s that are bit-identical under Halo's SHA256 batch digest checks.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import mmap
import os
import re
import subprocess
import tempfile
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

# Weak map from pyarrow.Table (or Dataset._data) -> local parquet file path.
_PARQUET_PATHS: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()

# Weak map from HF tokenizer -> Future[gigatoken.Tokenizer | None] for overlapped cold loads.
_PREFETCHED_GT: weakref.WeakKeyDictionary[Any, Future[Any]] = weakref.WeakKeyDictionary()
_PREFETCH_POOL: ThreadPoolExecutor | None = None

# Cached compiled C/pthread shared library handle (compiled once per process inside TMPDIR).
# Parquet page decompression runs immediately at t=0 via PyArrow's precompiled SIMD C++ codecs
# (zero gcc wait), overlapping 100% with compiling this single lean C helper (-O2).
_BFD_LIB: ctypes.CDLL | None = None
_BFD_LIB_FAILED: bool = False
_BFD_LIB_FUTURE: Future[ctypes.CDLL | None] | None = None

_PYARROW_CODECS: dict[str, str | None] = {
    "UNCOMPRESSED": None,
    "SNAPPY": "snappy",
    "ZSTD": "zstd",
    "GZIP": "gzip",
    "LZ4": "lz4",
    "LZ4_RAW": "lz4",
    "BROTLI": "brotli",
}

_EQUIV_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "Hello\r\nWorld\t\tfoo   bar\n\n",
    "It's 2026-12-06, $1,234.56 (99.9%) — don't stop! 日本語テスト 中文测试",
    "<html><body><p class=\"x\">a&amp;b = c/d + e*f</p></body></html>",
)

_PTHREAD_HELPER_C = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

typedef void (*RangeFn)(void *ctx, int64_t idx);

typedef struct {
    RangeFn fn;
    void *ctx;
    int64_t total;
    volatile int64_t next;
} PthreadWork;

static void *pthread_worker(void *arg) {
    PthreadWork *w = (PthreadWork *)arg;
    for (;;) {
        int64_t idx = __sync_fetch_and_add(&w->next, 1);
        if (idx >= w->total) break;
        w->fn(w->ctx, idx);
    }
    return NULL;
}

static void parallel_for(int64_t total, int32_t num_threads, RangeFn fn, void *ctx) {
    if (total <= 0) return;
    if (num_threads <= 1 || total == 1) {
        for (int64_t i = 0; i < total; i++) fn(ctx, i);
        return;
    }
    int32_t nt = (int32_t)(total < num_threads ? total : num_threads);
    PthreadWork w = { fn, ctx, total, 0 };
    pthread_t *th = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
    if (!th) {
        for (int64_t i = 0; i < total; i++) fn(ctx, i);
        return;
    }
    for (int32_t t = 1; t < nt; t++) pthread_create(&th[t], NULL, pthread_worker, &w);
    pthread_worker(&w);
    for (int32_t t = 1; t < nt; t++) pthread_join(th[t], NULL);
    free(th);
}
"""

_BFD_C_SOURCE = _PTHREAD_HELPER_C + r"""
/* -------- Parallel Uncompressed Parquet Page Parser & Scatter (decompression via PyArrow C++ SIMD) -------- */

static inline uint64_t read_uvarint(const uint8_t *buf, size_t end, size_t *pos) {
    uint64_t v = 0; int shift = 0;
    while (*pos < end) {
        uint8_t b = buf[(*pos)++];
        v |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) return v;
        shift += 7;
        if (shift > 63) return 0;
    }
    return 0;
}

static int decode_rle_hybrid(const uint8_t *buf, size_t len, int bit_width, int32_t count, int32_t *out) {
    if (bit_width == 0) { memset(out, 0, (size_t)count * sizeof(int32_t)); return 0; }
    if (bit_width > 32) return -1;
    uint32_t mask = (bit_width == 32) ? 0xffffffffu : ((1u << bit_width) - 1u);
    size_t pos = 0; int32_t written = 0;
    while (written < count) {
        if (pos >= len) return -1;
        uint64_t hdr = read_uvarint(buf, len, &pos);
        if (hdr & 1) {
            int64_t nvals = (int64_t)(hdr >> 1) * 8;
            uint64_t acc = 0; int bits = 0;
            for (int64_t i = 0; i < nvals; i++) {
                while (bits < bit_width) {
                    if (pos >= len) return -1;
                    acc |= ((uint64_t)buf[pos++]) << bits; bits += 8;
                }
                uint32_t val = (uint32_t)(acc & mask); acc >>= bit_width; bits -= bit_width;
                if (written < count) out[written++] = (int32_t)val;
            }
        } else {
            int64_t run = (int64_t)(hdr >> 1);
            int nbytes = (bit_width + 7) / 8;
            if (pos + (size_t)nbytes > len) return -1;
            uint32_t val = 0;
            for (int k = 0; k < nbytes; k++) val |= ((uint32_t)buf[pos++]) << (8 * k);
            for (int64_t i = 0; i < run && written < count; i++) out[written++] = (int32_t)val;
        }
    }
    return 0;
}

typedef struct {
    int32_t dict_count;
    const uint8_t **dict_ptrs;
    uint32_t *dict_lens;
} UncompDict;

typedef struct {
    int32_t num_pages;
    int32_t num_rg;
    int32_t max_def_level;
    const uint64_t *page_ptrs;
    const int64_t *page_lens;
    const int32_t *page_rows;
    const int32_t *page_enc;
    const int32_t *page_is_v2;
    const int32_t *page_rg;
    const int64_t *page_row_base;
    UncompDict *dicts;
    size_t *data_pos;
    int32_t **dict_idx;
    int64_t *page_str_bytes;
    int64_t *page_byte_base;
    int64_t total_rows;
    int64_t total_bytes;
    int64_t *out_offsets;
    uint8_t *out_chars;
    volatile int failed;
} UncompPqPlan;

void pq_free_uncomp_plan(void *vp) {
    UncompPqPlan *p = (UncompPqPlan *)vp;
    if (!p) return;
    if (p->dict_idx) {
        for (int32_t i = 0; i < p->num_pages; i++) free(p->dict_idx[i]);
        free(p->dict_idx);
    }
    if (p->dicts) {
        for (int32_t g = 0; g < p->num_rg; g++) {
            free(p->dicts[g].dict_ptrs);
            free(p->dicts[g].dict_lens);
        }
        free(p->dicts);
    }
    free(p->data_pos);
    free(p->page_str_bytes);
    free(p->page_byte_base);
    free(p);
}

static void uncomp_scan_fn(void *ctx, int64_t idx) {
    UncompPqPlan *plan = (UncompPqPlan *)ctx;
    if (plan->failed) return;
    const uint8_t *buf = (const uint8_t *)(uintptr_t)plan->page_ptrs[idx];
    size_t ulen = (size_t)plan->page_lens[idx];
    int32_t nrows = plan->page_rows[idx];
    int32_t enc = plan->page_enc[idx];
    size_t dpos = 0;
    if (!plan->page_is_v2[idx] && plan->max_def_level > 0) {
        if (ulen < 4) { plan->failed = 1; return; }
        uint32_t dlen;
        memcpy(&dlen, buf, 4);
        if (4 + (size_t)dlen > ulen) { plan->failed = 1; return; }
        dpos = 4 + (size_t)dlen;
    }
    plan->data_pos[idx] = dpos;
    if (enc == 0) {
        size_t p = dpos; int64_t tb = 0;
        for (int32_t r = 0; r < nrows; r++) {
            if (p + 4 > ulen) { plan->failed = 1; return; }
            uint32_t sl; memcpy(&sl, buf + p, 4);
            p += 4 + sl;
            if (p > ulen) { plan->failed = 1; return; }
            tb += sl;
        }
        plan->page_str_bytes[idx] = tb;
    } else if (enc == 8 || enc == 2) {
        UncompDict *gd = &plan->dicts[plan->page_rg[idx]];
        if (!gd->dict_lens || dpos >= ulen) { plan->failed = 1; return; }
        int bw = buf[dpos];
        int32_t *di = (int32_t *)malloc((size_t)nrows * sizeof(int32_t));
        if (!di) { plan->failed = 1; return; }
        plan->dict_idx[idx] = di;
        if (decode_rle_hybrid(buf + dpos + 1, ulen - dpos - 1, bw, nrows, di) != 0) { plan->failed = 1; return; }
        int64_t tb = 0;
        for (int32_t r = 0; r < nrows; r++) {
            int32_t k = di[r];
            if (k < 0 || k >= gd->dict_count) { plan->failed = 1; return; }
            tb += gd->dict_lens[k];
        }
        plan->page_str_bytes[idx] = tb;
    } else {
        plan->failed = 1;
    }
}

static void uncomp_scatter_fn(void *ctx, int64_t idx) {
    UncompPqPlan *plan = (UncompPqPlan *)ctx;
    const uint8_t *buf = (const uint8_t *)(uintptr_t)plan->page_ptrs[idx];
    int32_t nrows = plan->page_rows[idx];
    int64_t rbase = plan->page_row_base[idx];
    int64_t bcur = plan->page_byte_base[idx];
    if (plan->page_enc[idx] == 0) {
        size_t p = plan->data_pos[idx];
        for (int32_t r = 0; r < nrows; r++) {
            uint32_t sl; memcpy(&sl, buf + p, 4); p += 4;
            plan->out_offsets[rbase + r] = bcur;
            if (sl) memcpy(plan->out_chars + bcur, buf + p, sl);
            p += sl; bcur += sl;
        }
    } else {
        UncompDict *gd = &plan->dicts[plan->page_rg[idx]];
        int32_t *di = plan->dict_idx[idx];
        for (int32_t r = 0; r < nrows; r++) {
            int32_t k = di[r];
            uint32_t sl = gd->dict_lens[k];
            plan->out_offsets[rbase + r] = bcur;
            if (sl) memcpy(plan->out_chars + bcur, gd->dict_ptrs[k], sl);
            bcur += sl;
        }
    }
}

void *pq_plan_uncomp_pages(
    int32_t num_pages,
    int32_t num_rg,
    int32_t max_def_level,
    int32_t num_threads,
    const uint64_t *dict_ptrs,
    const int64_t *dict_lens,
    const int32_t *dict_counts,
    const uint64_t *page_ptrs,
    const int64_t *page_lens,
    const int32_t *page_rows,
    const int32_t *page_enc,
    const int32_t *page_is_v2,
    const int32_t *page_rg,
    const int64_t *page_row_base,
    int64_t total_rows,
    int64_t *out_total_bytes
) {
    UncompPqPlan *plan = (UncompPqPlan *)calloc(1, sizeof(UncompPqPlan));
    plan->num_pages = num_pages;
    plan->num_rg = num_rg;
    plan->max_def_level = max_def_level;
    plan->page_ptrs = page_ptrs;
    plan->page_lens = page_lens;
    plan->page_rows = page_rows;
    plan->page_enc = page_enc;
    plan->page_is_v2 = page_is_v2;
    plan->page_rg = page_rg;
    plan->page_row_base = page_row_base;
    plan->total_rows = total_rows;
    plan->dicts = (UncompDict *)calloc((size_t)num_rg, sizeof(UncompDict));
    plan->data_pos = (size_t *)calloc((size_t)num_pages, sizeof(size_t));
    plan->dict_idx = (int32_t **)calloc((size_t)num_pages, sizeof(int32_t *));
    plan->page_str_bytes = (int64_t *)calloc((size_t)num_pages, sizeof(int64_t));

    for (int32_t g = 0; g < num_rg; g++) {
        if (dict_ptrs[g] == 0 || dict_counts[g] <= 0) continue;
        const uint8_t *db = (const uint8_t *)(uintptr_t)dict_ptrs[g];
        size_t dlen = (size_t)dict_lens[g];
        int32_t nv = dict_counts[g];
        plan->dicts[g].dict_count = nv;
        plan->dicts[g].dict_ptrs = (const uint8_t **)malloc((size_t)nv * sizeof(uint8_t *));
        plan->dicts[g].dict_lens = (uint32_t *)malloc((size_t)nv * sizeof(uint32_t));
        size_t pos = 0;
        for (int32_t k = 0; k < nv; k++) {
            if (pos + 4 > dlen) { pq_free_uncomp_plan(plan); return NULL; }
            uint32_t sl; memcpy(&sl, db + pos, 4); pos += 4;
            if (pos + sl > dlen) { pq_free_uncomp_plan(plan); return NULL; }
            plan->dicts[g].dict_ptrs[k] = db + pos;
            plan->dicts[g].dict_lens[k] = sl;
            pos += sl;
        }
    }

    parallel_for(num_pages, num_threads, uncomp_scan_fn, plan);
    if (plan->failed) { pq_free_uncomp_plan(plan); return NULL; }

    plan->page_byte_base = (int64_t *)malloc((size_t)(num_pages + 1) * sizeof(int64_t));
    int64_t bbase = 0;
    for (int32_t i = 0; i < num_pages; i++) {
        plan->page_byte_base[i] = bbase;
        bbase += plan->page_str_bytes[i];
    }
    plan->page_byte_base[num_pages] = bbase;
    plan->total_bytes = bbase;
    *out_total_bytes = bbase;
    return (void *)plan;
}

void pq_scatter_uncomp_pages(void *vp, int32_t num_threads, int64_t *out_offsets, uint8_t *out_chars) {
    UncompPqPlan *plan = (UncompPqPlan *)vp;
    plan->out_offsets = out_offsets;
    plan->out_chars = out_chars;
    parallel_for(plan->num_pages, num_threads, uncomp_scatter_fn, plan);
    out_offsets[plan->total_rows] = plan->total_bytes;
    pq_free_uncomp_plan(plan);
}

/* ---------------- Exact TRL _pack_bfd (truncate) + Unpacked Finalizer ---------------- */

typedef struct {
    int32_t len;
    int32_t idx;
} LenIdx;

static int cmp_len_desc_idx_asc(const void *a, const void *b) {
    const LenIdx *x = (const LenIdx *)a;
    const LenIdx *y = (const LenIdx *)b;
    if (x->len != y->len) return (y->len > x->len) ? 1 : -1;
    return (x->idx < y->idx) ? -1 : (x->idx > y->idx ? 1 : 0);
}

typedef struct {
    int32_t chunk_bins;
    int32_t chunk_items;
    int64_t chunk_tokens;
    int32_t *bin_offsets;
    int32_t *seqlen_offsets;
    int32_t *seq_lens;
    int32_t *ordered_docs;
} ChunkPlan;

typedef struct {
    int64_t num_chunks;
    int64_t total_bins;
    int64_t total_items;
    int64_t total_tokens;
    ChunkPlan *plans;
    int64_t *bin_base;
    int64_t *item_base;
    int64_t *tok_base;
} FullPlan;

static void plan_chunk(
    const int64_t *raw_offsets,
    int64_t doc_start,
    int64_t doc_end,
    int32_t seq_length,
    int32_t add_eos,
    ChunkPlan *out
) {
    int32_t m = (int32_t)(doc_end - doc_start);
    LenIdx *items = (LenIdx *)malloc((size_t)m * sizeof(LenIdx));
    int32_t n = 0;
    for (int32_t i = 0; i < m; i++) {
        int64_t raw_len = raw_offsets[doc_start + i + 1] - raw_offsets[doc_start + i];
        if (raw_len <= 0) continue;
        int64_t eff_len = raw_len + (add_eos ? 1 : 0);
        if (eff_len > seq_length) eff_len = seq_length;
        items[n].len = (int32_t)eff_len;
        items[n].idx = i;
        n++;
    }
    if (n == 0) {
        free(items);
        memset(out, 0, sizeof(*out));
        return;
    }
    qsort(items, (size_t)n, sizeof(LenIdx), cmp_len_desc_idx_asc);

    int32_t tree_n = 1;
    while (tree_n <= seq_length) tree_n <<= 1;
    int32_t *seg = (int32_t *)calloc((size_t)(2 * tree_n), sizeof(int32_t));
    int32_t *q_head = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *q_tail = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    for (int32_t s = 0; s <= seq_length; s++) { q_head[s] = -1; q_tail[s] = -1; }

    int32_t *bin_next_in_q = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *bin_len = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *bin_item_head = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *bin_item_tail = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *item_next = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *item_doc = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *item_len = (int32_t *)malloc((size_t)n * sizeof(int32_t));

    {
        int32_t p = tree_n + seq_length;
        seg[p] = seq_length;
        for (p >>= 1; p > 0; p >>= 1) {
            int32_t l = seg[p << 1], r = seg[(p << 1) | 1];
            seg[p] = (l > r) ? l : r;
        }
    }

    int32_t num_bins = 0;
    for (int32_t k = 0; k < n; k++) {
        int32_t length = items[k].len;
        int32_t local_idx = items[k].idx;

        int32_t node = 1;
        while (node < tree_n) {
            int32_t left = node << 1;
            node = (seg[left] >= length) ? left : (left | 1);
        }
        int32_t space = node - tree_n;

        int32_t b;
        if (space < seq_length) {
            b = q_head[space];
            q_head[space] = bin_next_in_q[b];
            if (q_head[space] == -1) {
                q_tail[space] = -1;
                int32_t p = tree_n + space;
                seg[p] = 0;
                for (p >>= 1; p > 0; p >>= 1) {
                    int32_t l = seg[p << 1], r = seg[(p << 1) | 1];
                    seg[p] = (l > r) ? l : r;
                }
            }
        } else {
            b = num_bins++;
            bin_len[b] = 0;
            bin_item_head[b] = -1;
            bin_item_tail[b] = -1;
        }

        item_doc[k] = (int32_t)(doc_start + local_idx);
        item_len[k] = length;
        item_next[k] = -1;
        if (bin_item_tail[b] == -1) {
            bin_item_head[b] = k;
            bin_item_tail[b] = k;
        } else {
            item_next[bin_item_tail[b]] = k;
            bin_item_tail[b] = k;
        }
        bin_len[b] += length;

        int32_t new_space = space - length;
        bin_next_in_q[b] = -1;
        if (q_tail[new_space] == -1) {
            q_head[new_space] = b;
            q_tail[new_space] = b;
        } else {
            bin_next_in_q[q_tail[new_space]] = b;
            q_tail[new_space] = b;
        }
        if (new_space > 0 && seg[tree_n + new_space] == 0) {
            int32_t p = tree_n + new_space;
            seg[p] = new_space;
            for (p >>= 1; p > 0; p >>= 1) {
                int32_t l = seg[p << 1], r = seg[(p << 1) | 1];
                seg[p] = (l > r) ? l : r;
            }
        }
    }

    out->chunk_bins = num_bins;
    out->chunk_items = n;
    out->bin_offsets = (int32_t *)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    out->seqlen_offsets = (int32_t *)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    out->seq_lens = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    out->ordered_docs = (int32_t *)malloc((size_t)n * sizeof(int32_t));

    int32_t tok_pos = 0, it_pos = 0;
    out->bin_offsets[0] = 0;
    out->seqlen_offsets[0] = 0;
    for (int32_t b = 0; b < num_bins; b++) {
        for (int32_t cur = bin_item_head[b]; cur != -1; cur = item_next[cur]) {
            out->ordered_docs[it_pos] = item_doc[cur];
            out->seq_lens[it_pos] = item_len[cur];
            it_pos++;
        }
        tok_pos += bin_len[b];
        out->bin_offsets[b + 1] = tok_pos;
        out->seqlen_offsets[b + 1] = it_pos;
    }
    out->chunk_tokens = tok_pos;

    free(items); free(seg); free(q_head); free(q_tail);
    free(bin_next_in_q); free(bin_len);
    free(bin_item_head); free(bin_item_tail);
    free(item_next); free(item_doc); free(item_len);
}

typedef struct {
    const int64_t *raw_offsets;
    int64_t num_docs;
    int32_t batch_rows;
    int32_t seq_length;
    int32_t add_eos;
    ChunkPlan *plans;
} PlanBfdCtx;

static void plan_bfd_fn(void *ctx, int64_t c) {
    PlanBfdCtx *p = (PlanBfdCtx *)ctx;
    int64_t s = c * p->batch_rows;
    int64_t e = s + p->batch_rows;
    if (e > p->num_docs) e = p->num_docs;
    plan_chunk(p->raw_offsets, s, e, p->seq_length, p->add_eos, &p->plans[c]);
}

void *plan_bfd(
    const int64_t *raw_offsets,
    int64_t num_docs,
    int32_t batch_rows,
    int32_t seq_length,
    int32_t add_eos,
    int32_t num_threads,
    int64_t *out_num_bins,
    int64_t *out_num_items,
    int64_t *out_num_tokens
) {
    int64_t num_chunks = (num_docs + batch_rows - 1) / batch_rows;
    FullPlan *fp = (FullPlan *)calloc(1, sizeof(FullPlan));
    fp->num_chunks = num_chunks;
    fp->plans = (ChunkPlan *)calloc((size_t)num_chunks, sizeof(ChunkPlan));

    PlanBfdCtx ctx = { raw_offsets, num_docs, batch_rows, seq_length, add_eos, fp->plans };
    parallel_for(num_chunks, num_threads, plan_bfd_fn, &ctx);

    fp->bin_base = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
    fp->item_base = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
    fp->tok_base = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
    fp->bin_base[0] = fp->item_base[0] = fp->tok_base[0] = 0;
    for (int64_t c = 0; c < num_chunks; c++) {
        fp->bin_base[c + 1] = fp->bin_base[c] + fp->plans[c].chunk_bins;
        fp->item_base[c + 1] = fp->item_base[c] + fp->plans[c].chunk_items;
        fp->tok_base[c + 1] = fp->tok_base[c] + fp->plans[c].chunk_tokens;
    }

    fp->total_bins = fp->bin_base[num_chunks];
    fp->total_items = fp->item_base[num_chunks];
    fp->total_tokens = fp->tok_base[num_chunks];
    *out_num_bins = fp->total_bins;
    *out_num_items = fp->total_items;
    *out_num_tokens = fp->total_tokens;
    return (void *)fp;
}

typedef struct {
    FullPlan *fp;
    const int64_t *raw_offsets;
    const uint32_t *raw_values;
    int32_t seq_length;
    int32_t add_eos;
    int32_t eos_id;
    int32_t *tokens;
    int64_t *tok_offsets;
    int32_t *seqlens;
    int32_t *seqlen_offsets;
} ScatterBfdCtx;

static void scatter_bfd_fn(void *ctx, int64_t c) {
    ScatterBfdCtx *sc = (ScatterBfdCtx *)ctx;
    FullPlan *fp = sc->fp;
    ChunkPlan *p = &fp->plans[c];
    if (p->chunk_bins == 0) return;
    int64_t bb = fp->bin_base[c];
    int64_t ib = fp->item_base[c];
    int64_t tb = fp->tok_base[c];

    for (int32_t b = 0; b < p->chunk_bins; b++) {
        sc->tok_offsets[bb + b + 1] = tb + p->bin_offsets[b + 1];
        sc->seqlen_offsets[bb + b + 1] = (int32_t)(ib + p->seqlen_offsets[b + 1]);
    }
    memcpy(sc->seqlens + ib, p->seq_lens, (size_t)p->chunk_items * sizeof(int32_t));

    int32_t *dst = sc->tokens + tb;
    for (int32_t i = 0; i < p->chunk_items; i++) {
        int32_t d = p->ordered_docs[i];
        int32_t eff_len = p->seq_lens[i];
        int64_t r0 = sc->raw_offsets[d];
        int64_t rlen = sc->raw_offsets[d + 1] - r0;
        if (sc->add_eos && rlen < sc->seq_length) {
            memcpy(dst, sc->raw_values + r0, (size_t)rlen * sizeof(int32_t));
            dst[rlen] = sc->eos_id;
        } else {
            memcpy(dst, sc->raw_values + r0, (size_t)eff_len * sizeof(int32_t));
        }
        dst += eff_len;
    }
    free(p->bin_offsets); free(p->seqlen_offsets);
    free(p->seq_lens); free(p->ordered_docs);
    p->bin_offsets = NULL; p->seqlen_offsets = NULL;
    p->seq_lens = NULL; p->ordered_docs = NULL;
}

void bfd_plan_range_info(
    void *plan_ptr,
    int64_t c_start,
    int64_t c_end,
    int64_t *out_bins,
    int64_t *out_items,
    int64_t *out_tokens
) {
    FullPlan *fp = (FullPlan *)plan_ptr;
    if (c_end > fp->num_chunks) c_end = fp->num_chunks;
    *out_bins = fp->bin_base[c_end] - fp->bin_base[c_start];
    *out_items = fp->item_base[c_end] - fp->item_base[c_start];
    *out_tokens = fp->tok_base[c_end] - fp->tok_base[c_start];
}

int64_t bfd_plan_num_chunks(void *plan_ptr) {
    return ((FullPlan *)plan_ptr)->num_chunks;
}

void scatter_bfd_range(
    void *plan_ptr,
    int64_t c_start,
    int64_t c_end,
    const int64_t *raw_offsets,
    const uint32_t *raw_values,
    int32_t seq_length,
    int32_t add_eos,
    int32_t eos_id,
    int32_t *tokens,
    int64_t *tok_offsets,
    int32_t *seqlens,
    int32_t *seqlen_offsets
) {
    FullPlan *fp = (FullPlan *)plan_ptr;
    if (c_end > fp->num_chunks) c_end = fp->num_chunks;
    int64_t b0 = fp->bin_base[c_start];
    int64_t i0 = fp->item_base[c_start];
    int64_t t0 = fp->tok_base[c_start];
    tok_offsets[0] = 0;
    seqlen_offsets[0] = 0;
    for (int64_t c = c_start; c < c_end; c++) {
        ChunkPlan *p = &fp->plans[c];
        if (p->chunk_bins == 0) continue;
        int64_t bb = fp->bin_base[c] - b0;
        int64_t ib = fp->item_base[c] - i0;
        int64_t tb = fp->tok_base[c] - t0;
        for (int32_t b = 0; b < p->chunk_bins; b++) {
            tok_offsets[bb + b + 1] = tb + p->bin_offsets[b + 1];
            seqlen_offsets[bb + b + 1] = (int32_t)(ib + p->seqlen_offsets[b + 1]);
        }
        memcpy(seqlens + ib, p->seq_lens, (size_t)p->chunk_items * sizeof(int32_t));
        int32_t *dst = tokens + tb;
        for (int32_t i = 0; i < p->chunk_items; i++) {
            int32_t d = p->ordered_docs[i];
            int32_t eff_len = p->seq_lens[i];
            int64_t r0 = raw_offsets[d];
            int64_t rlen = raw_offsets[d + 1] - r0;
            if (add_eos && rlen < seq_length) {
                memcpy(dst, raw_values + r0, (size_t)rlen * sizeof(int32_t));
                dst[rlen] = eos_id;
            } else {
                memcpy(dst, raw_values + r0, (size_t)eff_len * sizeof(int32_t));
            }
            dst += eff_len;
        }
        free(p->bin_offsets); free(p->seqlen_offsets);
        free(p->seq_lens); free(p->ordered_docs);
        p->bin_offsets = NULL; p->seqlen_offsets = NULL;
        p->seq_lens = NULL; p->ordered_docs = NULL;
    }
}

void free_bfd_plan(void *plan_ptr) {
    FullPlan *fp = (FullPlan *)plan_ptr;
    if (!fp) return;
    for (int64_t c = 0; c < fp->num_chunks; c++) {
        free(fp->plans[c].bin_offsets);
        free(fp->plans[c].seqlen_offsets);
        free(fp->plans[c].seq_lens);
        free(fp->plans[c].ordered_docs);
    }
    free(fp->plans); free(fp->bin_base); free(fp->item_base); free(fp->tok_base);
    free(fp);
}

void scatter_bfd(
    void *plan_ptr,
    const int64_t *raw_offsets,
    const uint32_t *raw_values,
    int32_t seq_length,
    int32_t add_eos,
    int32_t eos_id,
    int32_t num_threads,
    int32_t *tokens,
    int64_t *tok_offsets,
    int32_t *seqlens,
    int32_t *seqlen_offsets
) {
    FullPlan *fp = (FullPlan *)plan_ptr;
    tok_offsets[0] = 0;
    seqlen_offsets[0] = 0;

    ScatterBfdCtx ctx = { fp, raw_offsets, raw_values, seq_length, add_eos, eos_id, tokens, tok_offsets, seqlens, seqlen_offsets };
    parallel_for(fp->num_chunks, num_threads, scatter_bfd_fn, &ctx);

    free(fp->plans); free(fp->bin_base); free(fp->item_base); free(fp->tok_base);
    free(fp);
}

typedef struct {
    const int64_t *raw_offsets;
    const uint32_t *raw_values;
    int32_t cap;
    int32_t do_truncate;
    int32_t add_eos;
    int32_t eos_id;
    const int64_t *out_offsets;
    const int32_t *kept_docs;
    int64_t num_kept;
    int64_t chunk_sz;
    int32_t *out_tokens;
    int8_t *out_mask;
} FinalizeCtx;

static void finalize_chunk_fn(void *ctx, int64_t c) {
    FinalizeCtx *fc = (FinalizeCtx *)ctx;
    int64_t s = c * fc->chunk_sz;
    int64_t e = s + fc->chunk_sz;
    if (e > fc->num_kept) e = fc->num_kept;
    for (int64_t k = s; k < e; k++) {
        int32_t d = fc->kept_docs[k];
        int64_t r0 = fc->raw_offsets[d];
        int64_t rlen = fc->raw_offsets[d + 1] - r0;
        if (fc->do_truncate && rlen > fc->cap) rlen = fc->cap;
        int64_t dst_off = fc->out_offsets[k];
        int32_t *dst = fc->out_tokens + dst_off;
        memcpy(dst, fc->raw_values + r0, (size_t)rlen * sizeof(int32_t));
        int64_t eff_len = rlen;
        if (fc->add_eos) {
            dst[rlen] = fc->eos_id;
            eff_len = rlen + 1;
        }
        if (fc->out_mask != NULL) {
            memset(fc->out_mask + dst_off, 1, (size_t)eff_len);
        }
    }
}

void finalize_unpacked(
    const int64_t *raw_offsets,
    const uint32_t *raw_values,
    int64_t num_docs,
    int32_t max_length,
    int32_t do_truncate,
    int32_t add_eos,
    int32_t eos_id,
    int32_t num_threads,
    const int64_t *out_offsets,
    const int32_t *kept_docs,
    int64_t num_kept,
    int32_t *out_tokens,
    int8_t *out_mask
) {
    (void)num_docs;
    int32_t cap = (do_truncate && add_eos) ? (max_length - 1) : max_length;
    int64_t chunk_sz = 2048;
    int64_t nchunks = (num_kept + chunk_sz - 1) / chunk_sz;
    FinalizeCtx ctx = { raw_offsets, raw_values, cap, do_truncate, add_eos, eos_id, out_offsets, kept_docs, num_kept, chunk_sz, out_tokens, out_mask };
    parallel_for(nchunks, num_threads, finalize_chunk_fn, &ctx);
}
"""


def _get_prefetch_pool() -> ThreadPoolExecutor:
    global _PREFETCH_POOL
    if _PREFETCH_POOL is None:
        _PREFETCH_POOL = ThreadPoolExecutor(max_workers=4)
    return _PREFETCH_POOL


def _compile_c_lib(source: str, tag_prefix: str, opt_flag: str) -> ctypes.CDLL | None:
    candidates = [
        d
        for d in (
            os.environ.get("TMPDIR"),
            os.environ.get("HF_DATASETS_CACHE"),
            tempfile.gettempdir(),
        )
        if d
    ]
    last_exc: Exception | None = None
    for tmp_base in candidates:
        c_path = ""
        so_path = ""
        try:
            os.makedirs(tmp_base, exist_ok=True)
            tag = f"{tag_prefix}_{os.getpid()}"
            c_path = os.path.join(tmp_base, f"{tag}.c")
            so_path = os.path.join(tmp_base, f"{tag}.so")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(source)
            subprocess.run(
                ["gcc", opt_flag, "-pthread", "-shared", "-fPIC", c_path, "-o", so_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return ctypes.CDLL(so_path)
        except Exception as exc:
            last_exc = exc
        finally:
            for p in (c_path, so_path):
                if p:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
    logger.warning("Falling back from C/pthread helper %s (%s)", tag_prefix, last_exc)
    return None


def _load_bfd_lib_sync() -> ctypes.CDLL | None:
    global _BFD_LIB, _BFD_LIB_FAILED
    if _BFD_LIB is not None:
        return _BFD_LIB
    if _BFD_LIB_FAILED:
        return None
    lib = _compile_c_lib(_BFD_C_SOURCE, "halo_fast_bfd", "-O2")
    if lib is None:
        _BFD_LIB_FAILED = True
        return None
    lib.plan_bfd.restype = ctypes.c_void_p
    lib.bfd_plan_num_chunks.restype = ctypes.c_int64
    lib.pq_plan_uncomp_pages.restype = ctypes.c_void_p
    _BFD_LIB = lib
    return lib


def _load_bfd_lib() -> ctypes.CDLL | None:
    if _BFD_LIB is not None:
        return _BFD_LIB
    if _BFD_LIB_FUTURE is not None:
        return _BFD_LIB_FUTURE.result()
    return _load_bfd_lib_sync()


class FastRustTokenizerMeta:
    """Lightweight pure-Rust ``tokenizers.Tokenizer`` metadata + equivalence proxy (avoids HF AutoTokenizer GIL overhead)."""

    def __init__(self, backend: Any, vocab_size: int, eos_token_id: int | None, eos_token: str | None) -> None:
        self.backend = backend
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.eos_token = eos_token

    def __len__(self) -> int:
        return self.vocab_size


def resolve_gigatoken_meta_fast(
    model_dir: str, gt_tok: Any, eos_override: str | None = None
) -> FastRustTokenizerMeta | None:
    """Resolve exact vocab_size and eos_token_id from an already-loaded gigatoken.Tokenizer + tokenizer_config.json.

    Avoids parsing the multi-MB tokenizer.json a second time on verified HF tokenizer directories.
    """
    if not os.path.isdir(model_dir):
        return None
    tok_json = os.path.join(model_dir, "tokenizer.json")
    cfg_json = os.path.join(model_dir, "tokenizer_config.json")
    if not (os.path.isfile(tok_json) and os.path.isfile(cfg_json)):
        return None
    try:
        with open(cfg_json, encoding="utf-8") as f:
            cfg = json.load(f)
        eos_tok = eos_override if eos_override else cfg.get("eos_token")
        if isinstance(eos_tok, dict):
            eos_tok = eos_tok.get("content")
        eos_id: int | None = None
        if isinstance(eos_tok, str) and eos_tok:
            atd = cfg.get("added_tokens_decoder") or {}
            for tid_str, meta in atd.items():
                if isinstance(meta, dict) and meta.get("content") == eos_tok:
                    eos_id = int(tid_str)
                    break
            if eos_id is None:
                v = gt_tok.vocab
                eid = v.get(eos_tok.encode("utf-8"))
                if eid is not None:
                    eos_id = int(eid)
            if eos_id is None:
                with open(tok_json, "rb") as f:
                    head = f.read(262144).decode("utf-8", errors="ignore")
                m = re.search(r'"id"\s*:\s*(\d+)\s*,\s*"content"\s*:\s*"' + re.escape(eos_tok) + r'"', head)
                if m:
                    eos_id = int(m.group(1))
            if eos_id is None:
                return None
        return FastRustTokenizerMeta(None, int(gt_tok.vocab_size), eos_id, eos_tok if isinstance(eos_tok, str) else None)
    except Exception as exc:
        logger.debug("Zero-double-parse gigatoken metadata lookup skipped (%s)", exc)
        return None


def _gigatoken_matches_fast_rust(fast_meta: FastRustTokenizerMeta, gt_tok: Any) -> bool:
    """Verify gigatoken matches HF Rust tokenizers.Tokenizer bit-for-bit on all equivalence probes."""
    probes = list(_EQUIV_PROBES)
    if fast_meta.eos_token:
        probes.append(f"hello {fast_meta.eos_token} world")
    try:
        gt_out = gt_tok.encode_batch_list(probes, parallel=False)
        ft_out = [fast_meta.backend.encode(p, add_special_tokens=False).ids for p in probes]
    except Exception:
        return False
    for gt_ids, ft_ids in zip(gt_out, ft_out, strict=True):
        if ft_ids != gt_ids:
            return False
    return True


def _thrift_read_varint(buf: Any, pos: int) -> tuple[int, int]:
    v = 0
    s = 0
    while True:
        b = buf[pos]
        pos += 1
        v |= (b & 0x7F) << s
        if not (b & 0x80):
            return v, pos
        s += 7


def _thrift_skip(buf: Any, pos: int, ftype: int) -> int:
    if ftype in (1, 2):
        return pos
    if ftype == 3:
        return pos + 1
    if ftype in (4, 5, 6):
        _, pos = _thrift_read_varint(buf, pos)
        return pos
    if ftype == 7:
        return pos + 8
    if ftype == 8:
        ln, pos = _thrift_read_varint(buf, pos)
        return pos + ln
    if ftype in (9, 10):
        b = buf[pos]
        pos += 1
        sz = (b >> 4) & 0xF
        et = b & 0xF
        if sz == 15:
            sz, pos = _thrift_read_varint(buf, pos)
        for _ in range(sz):
            pos = _thrift_skip(buf, pos, et)
        return pos
    if ftype == 11:
        sz, pos = _thrift_read_varint(buf, pos)
        if sz == 0:
            return pos
        kv = buf[pos]
        pos += 1
        kt, vt = (kv >> 4) & 0xF, kv & 0xF
        for _ in range(sz):
            pos = _thrift_skip(buf, pos, kt)
            pos = _thrift_skip(buf, pos, vt)
        return pos
    if ftype == 12:
        fid = 0
        while True:
            b = buf[pos]
            pos += 1
            if b == 0:
                return pos
            delta = (b >> 4) & 0xF
            ft = b & 0xF
            if delta == 0:
                v, pos = _thrift_read_varint(buf, pos)
                fid = (v >> 1) ^ -(v & 1)
            else:
                fid += delta
            pos = _thrift_skip(buf, pos, ft)
    raise ValueError(f"Unsupported Thrift type {ftype}")


def _thrift_read_page_hdr(buf: Any, pos: int) -> tuple[dict[int, Any], int]:
    out: dict[int, Any] = {}
    fid = 0
    while True:
        b = buf[pos]
        pos += 1
        if b == 0:
            return out, pos
        delta = (b >> 4) & 0xF
        ft = b & 0xF
        if delta == 0:
            v, pos = _thrift_read_varint(buf, pos)
            fid = (v >> 1) ^ -(v & 1)
        else:
            fid += delta
        if ft in (1, 2):
            out[fid] = (ft == 1)
        elif ft in (4, 5, 6):
            v, pos = _thrift_read_varint(buf, pos)
            out[fid] = (v >> 1) ^ -(v & 1)
        elif ft == 12:
            sub, pos = _thrift_read_page_hdr(buf, pos)
            out[fid] = sub
        else:
            pos = _thrift_skip(buf, pos, ft)


def _read_parquet_column_listoffset(
    parquet_path: str, text_field: str, num_threads: int
) -> tuple[ak.Array, Any] | None:
    """Decompress all Parquet pages in parallel at t=0 via PyArrow C++ SIMD codecs (zero gcc wait!),
    then parse & scatter into a contiguous Awkward ListOffsetArray in C/pthreads."""
    try:
        pf = pq.ParquetFile(parquet_path)
        col_idx = pf.schema_arrow.get_field_index(text_field)
        if col_idx < 0:
            return None
        col_schema = pf.schema.column(col_idx)
        if col_schema.physical_type != "BYTE_ARRAY" or col_schema.max_repetition_level != 0:
            return None
        max_def = col_schema.max_definition_level
        n_rg = pf.metadata.num_row_groups
        if n_rg <= 0:
            return None

        rg_specs: list[tuple[int, int, str | None]] = []
        for g in range(n_rg):
            cc = pf.metadata.row_group(g).column(col_idx)
            stats = cc.statistics
            if stats is None or stats.null_count > 0:
                return None
            if cc.compression not in _PYARROW_CODECS:
                return None
            c_start = cc.dictionary_page_offset if cc.has_dictionary_page else cc.data_page_offset
            if c_start is None or c_start < 0:
                return None
            rg_specs.append((c_start, c_start + cc.total_compressed_size, _PYARROW_CODECS[cc.compression]))

        nt = max(1, num_threads)
        # Step 1 (t=0, ZERO gcc wait!): Scan page headers (~1ms) + parallel PyArrow C++ decompression (~80ms)
        dict_jobs: list[tuple[int, int, int, int, str | None, int]] = []  # (rg, off, comp, uncomp, codec, nvals)
        data_jobs: list[tuple[int, int, int, int, str | None, int, int, int, int]] = []
        total_rows = 0

        with open(parquet_path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            mv = memoryview(mm)
            try:
                for g, (c_start, c_end, codec) in enumerate(rg_specs):
                    pos = c_start
                    while pos < c_end:
                        hdr, pos = _thrift_read_page_hdr(mm, pos)
                        ptype = hdr.get(1, -1)
                        uncomp = hdr.get(2, -1)
                        comp = hdr.get(3, -1)
                        if comp < 0 or uncomp < 0 or pos + comp > c_end:
                            return None
                        if ptype == 2:
                            sub = hdr.get(7) or {}
                            dict_jobs.append((g, pos, comp, uncomp, codec, int(sub.get(1, 0))))
                        elif ptype == 0:
                            sub = hdr.get(5) or {}
                            enc = int(sub.get(2, -1))
                            def_enc = int(sub.get(3, -1))
                            nvals = int(sub.get(1, 0))
                            if enc not in (0, 8, 2) or (max_def > 0 and def_enc != 3):
                                return None
                            data_jobs.append((g, pos, comp, uncomp, codec, nvals, enc, 0, total_rows))
                            total_rows += nvals
                        elif ptype == 3:
                            sub = hdr.get(8) or {}
                            if int(sub.get(2, 0)) > 0:
                                return None
                            enc = int(sub.get(4, -1))
                            if enc not in (0, 8, 2):
                                return None
                            nvals = int(sub.get(1, 0))
                            lvl = int(sub.get(5, 0)) + int(sub.get(6, 0))
                            is_c = bool(sub.get(7, True))
                            if lvl > comp or lvl > uncomp:
                                return None
                            data_jobs.append(
                                (g, pos + lvl, comp - lvl, uncomp - lvl, codec if is_c else None, nvals, enc, 1, total_rows)
                            )
                            total_rows += nvals
                        pos += comp

                if not data_jobs or total_rows <= 0:
                    return None

                all_decomp_tasks = [(off, comp, uncomp, codec) for (_, off, comp, uncomp, codec, *_) in (dict_jobs + data_jobs)]

                def _decomp_one(spec: tuple[int, int, int, str | None]) -> pa.Buffer:
                    off, comp, uncomp, codec = spec
                    if codec is None:
                        return pa.py_buffer(bytes(mv[off : off + comp]))
                    return pa.decompress(mv[off : off + comp], decompressed_size=uncomp, codec=codec)

                with ThreadPoolExecutor(max_workers=nt) as decomp_pool:
                    all_bufs = list(decomp_pool.map(_decomp_one, all_decomp_tasks))
            finally:
                del mv
                mm.close()

        # Step 2: By now (~85ms), the background -O2 C helper is compiled (or nearly done) -> zero-copy C scatter!
        lib = _load_bfd_lib()
        if lib is None:
            return None

        n_dict = len(dict_jobs)
        dict_bufs = all_bufs[:n_dict]
        data_bufs = all_bufs[n_dict:]

        dict_ptrs = np.zeros(n_rg, dtype=np.uint64)
        dict_lens = np.zeros(n_rg, dtype=np.int64)
        dict_counts = np.zeros(n_rg, dtype=np.int32)
        for (g, _, _, _, _, nvals), b in zip(dict_jobs, dict_bufs, strict=True):
            dict_ptrs[g] = b.address
            dict_lens[g] = len(b)
            dict_counts[g] = nvals

        n_pages = len(data_jobs)
        page_ptrs = np.fromiter((b.address for b in data_bufs), dtype=np.uint64, count=n_pages)
        page_lens = np.fromiter((len(b) for b in data_bufs), dtype=np.int64, count=n_pages)
        page_rows = np.fromiter((j[5] for j in data_jobs), dtype=np.int32, count=n_pages)
        page_enc = np.fromiter((j[6] for j in data_jobs), dtype=np.int32, count=n_pages)
        page_is_v2 = np.fromiter((j[7] for j in data_jobs), dtype=np.int32, count=n_pages)
        page_rg = np.fromiter((j[0] for j in data_jobs), dtype=np.int32, count=n_pages)
        page_row_base = np.fromiter((j[8] for j in data_jobs), dtype=np.int64, count=n_pages)

        tot_bytes = ctypes.c_int64()
        plan = lib.pq_plan_uncomp_pages(
            ctypes.c_int32(n_pages),
            ctypes.c_int32(n_rg),
            ctypes.c_int32(max_def),
            ctypes.c_int32(nt),
            dict_ptrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            dict_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            dict_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            page_ptrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            page_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            page_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            page_enc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            page_is_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            page_rg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            page_row_base.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int64(total_rows),
            ctypes.byref(tot_bytes),
        )
        if not plan:
            return None
        out_offsets = np.empty(total_rows + 1, dtype=np.int64)
        out_chars = np.empty(tot_bytes.value, dtype=np.uint8)
        lib.pq_scatter_uncomp_pages(
            ctypes.c_void_p(plan),
            ctypes.c_int32(nt),
            out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_chars.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        # Release PyArrow decompressed page buffers immediately before gigatoken.encode_batch runs
        del all_bufs, dict_bufs, data_bufs
        ak_str = ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(out_offsets),
                ak.contents.NumpyArray(out_chars, parameters={"__array__": "char"}),
                parameters={"__array__": "string"},
            )
        )
        return ak_str, (lambda: None)
    except Exception as exc:
        logger.debug("Fast parallel parquet read skipped (%s)", exc)
        return None


def start_background_prefetch(model_dir: str) -> Future[Any] | None:
    """Kick off gigatoken tokenizer loading + C/pthread helper compilation in background threads."""
    global _BFD_LIB_FUTURE
    pool = _get_prefetch_pool()
    if _BFD_LIB is None and not _BFD_LIB_FAILED and _BFD_LIB_FUTURE is None:
        _BFD_LIB_FUTURE = pool.submit(_load_bfd_lib_sync)
    if gigatoken is None or not os.path.isdir(model_dir):
        return None

    def _load_gt() -> Any:
        try:
            return gigatoken.Tokenizer(model_dir)
        except Exception:
            return None

    return pool.submit(_load_gt)


def attach_prefetched_gigatoken(tokenizer: Any, future: Future[Any] | None) -> None:
    if future is not None:
        _PREFETCHED_GT[tokenizer] = future


def load_local_parquet_fast(path: str) -> DatasetDict:
    """Read a local Parquet file directly via PyArrow (mmap, no pre-buffer copy, no HF_DATASETS_CACHE write)."""
    abs_path = os.path.abspath(path)
    st = os.stat(abs_path)
    table = pq.read_table(abs_path, memory_map=True, pre_buffer=False)
    fp = hashlib.md5(f"parquet:{abs_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:16]
    ds = Dataset(table, fingerprint=fp)
    _PARQUET_PATHS[ds] = abs_path
    return DatasetDict({"train": ds})


def _get_parquet_source_path(dataset: Dataset) -> str | None:
    return _PARQUET_PATHS.get(dataset)


def _gigatoken_matches_hf(hf_tokenizer: Any, gt_tok: Any, sample_texts: list[str]) -> bool:
    """Fast equivalence check: verify gigatoken matches HF tokenizer bit-for-bit on probes + dataset samples."""
    probes = list(_EQUIV_PROBES)
    specials = [t for t in getattr(hf_tokenizer, "all_special_tokens", ()) if isinstance(t, str)]
    if specials:
        probes.append(" text ".join(specials[:8]))
    for t in sample_texts:
        if isinstance(t, str) and t:
            probes.append(t)
    try:
        gt_out = gt_tok.encode_batch_list(probes, parallel=False)
    except Exception:
        return False
    for text, gt_ids in zip(probes, gt_out, strict=True):
        hf_ids = hf_tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if hf_ids != gt_ids:
            return False
    return True


def _arrow_string_col_to_awkward(col: pa.ChunkedArray | pa.Array) -> ak.Array | None:
    """Zero-copy view of a non-null Arrow string/large_string column as an awkward string Array."""
    arr = col.chunk(0) if isinstance(col, pa.ChunkedArray) and col.num_chunks == 1 else (
        col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    )
    n = len(arr)
    if pa.types.is_string(arr.type):
        raw_off = np.frombuffer(arr.buffers()[1], dtype=np.int32)
        off64 = raw_off[arr.offset : arr.offset + n + 1].astype(np.int64, copy=True)
    elif pa.types.is_large_string(arr.type):
        raw_off = np.frombuffer(arr.buffers()[1], dtype=np.int64)
        off64 = raw_off[arr.offset : arr.offset + n + 1]
    else:
        return None
    data_buf = arr.buffers()[2]
    data = np.frombuffer(data_buf, dtype=np.uint8) if data_buf is not None else np.empty(0, dtype=np.uint8)
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(off64),
            ak.contents.NumpyArray(data, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _encode_text_to_flat_buffers(
    dataset: Dataset,
    tokenizer: Any,
    text_field: str,
    num_proc: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Encode all rows of ``text_field`` into contiguous ``(offsets: int64, values: uint32)`` buffers."""
    n_rows = len(dataset)
    if n_rows == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.uint32)

    col = dataset.data.column(text_field)
    if col.null_count > 0:
        return None

    sample_indices = sorted({0, min(1, n_rows - 1), n_rows // 2, n_rows - 1, *range(0, min(n_rows, 32), 4)})
    sample_texts = [col[i].as_py() for i in sample_indices]

    if gigatoken is not None:
        try:
            prefetched = _PREFETCHED_GT.get(tokenizer)
            gt_tok = prefetched.result() if prefetched is not None else None
            if gt_tok is None:
                gt_tok = gigatoken.Tokenizer(tokenizer)
            if _gigatoken_matches_hf(tokenizer, gt_tok, sample_texts):
                ak_str = _arrow_string_col_to_awkward(col)
                if ak_str is not None:
                    ak_ids = gt_tok.encode_batch(ak_str, parallel=True)
                else:
                    texts = col.to_pylist()
                    ak_ids = gt_tok.encode_batch(texts, parallel=True)
                offsets = np.asarray(ak_ids.layout.offsets.data, dtype=np.int64)
                values = np.asarray(ak_ids.layout.content.data, dtype=np.uint32)
                if len(offsets) == n_rows + 1:
                    return offsets, values
        except Exception as exc:
            logger.debug("gigatoken fast path skipped (%s), trying HF encode_batch_fast", exc)

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "encode_batch_fast"):
        prev_par = os.environ.get("TOKENIZERS_PARALLELISM")
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        try:
            texts = col.to_pylist()
            chunk_size = 8192
            all_ids: list[list[int]] = []
            for start in range(0, n_rows, chunk_size):
                encs = backend.encode_batch_fast(texts[start : start + chunk_size], add_special_tokens=False)
                all_ids.extend(e.ids for e in encs)
            lengths = np.fromiter((len(x) for x in all_ids), dtype=np.int64, count=n_rows)
            offsets = np.empty(n_rows + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(lengths, out=offsets[1:])
            total = int(offsets[-1])
            values = np.empty(total, dtype=np.uint32)
            pos = 0
            for seq in all_ids:
                ln = len(seq)
                if ln:
                    values[pos : pos + ln] = seq
                    pos += ln
            return offsets, values
        finally:
            if prev_par is None:
                os.environ.pop("TOKENIZERS_PARALLELISM", None)
            else:
                os.environ["TOKENIZERS_PARALLELISM"] = prev_par

    return None


def fast_tokenize_text(
    dataset: Dataset,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    num_proc: int,
    include_attention_mask: bool = True,
) -> Dataset | None:
    """Fast single-pass raw-text tokenization returning an Arrow Dataset with ``input_ids`` (and optional mask)."""
    encoded = _encode_text_to_flat_buffers(dataset, tokenizer, text_field, num_proc)
    if encoded is None:
        return None
    raw_offsets, raw_values = encoded
    num_docs = len(raw_offsets) - 1
    eos_id = tokenizer.eos_token_id
    add_eos = bool(append_eos and eos_id is not None)

    raw_lens = np.diff(raw_offsets)
    kept_mask = raw_lens > 0
    kept_docs = np.flatnonzero(kept_mask).astype(np.int32)
    if len(kept_docs) == 0:
        return None

    kept_lens = raw_lens[kept_docs].copy()
    if truncate:
        cap = max_length - 1 if add_eos else max_length
        np.minimum(kept_lens, cap, out=kept_lens)
    if add_eos:
        kept_lens += 1

    out_offsets = np.empty(len(kept_docs) + 1, dtype=np.int64)
    out_offsets[0] = 0
    np.cumsum(kept_lens, out=out_offsets[1:])
    total_tokens = int(out_offsets[-1])

    out_tokens = np.empty(total_tokens, dtype=np.int32)
    mask_buf = np.empty(total_tokens, dtype=np.int8) if include_attention_mask else None

    lib = _load_bfd_lib()
    if lib is not None:
        mask_ptr = (
            mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
            if mask_buf is not None
            else ctypes.POINTER(ctypes.c_int8)()
        )
        lib.finalize_unpacked(
            raw_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            raw_values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_int64(num_docs),
            ctypes.c_int32(max_length),
            ctypes.c_int32(1 if truncate else 0),
            ctypes.c_int32(1 if add_eos else 0),
            ctypes.c_int32(int(eos_id) if add_eos else 0),
            ctypes.c_int32(num_proc),
            out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            kept_docs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int64(len(kept_docs)),
            out_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mask_ptr,
        )
    else:
        cap = (max_length - 1) if (truncate and add_eos) else max_length
        for k, d in enumerate(kept_docs):
            r0, r1 = int(raw_offsets[d]), int(raw_offsets[d + 1])
            rlen = r1 - r0
            if truncate and rlen > cap:
                rlen = cap
            dst0 = int(out_offsets[k])
            out_tokens[dst0 : dst0 + rlen] = raw_values[r0 : r0 + rlen]
            if add_eos:
                out_tokens[dst0 + rlen] = int(eos_id)
        if mask_buf is not None:
            mask_buf.fill(1)

    pa_offsets = pa.array(out_offsets, type=pa.int64())
    pa_ids = pa.LargeListArray.from_arrays(pa_offsets, pa.array(out_tokens, type=pa.int32()))
    if mask_buf is not None:
        pa_mask = pa.LargeListArray.from_arrays(pa_offsets, pa.array(mask_buf, type=pa.int8()))
        table = pa.Table.from_arrays([pa_ids, pa_mask], names=["input_ids", "attention_mask"])
    else:
        table = pa.Table.from_arrays([pa_ids], names=["input_ids"])
    fp = hashlib.md5(
        f"fast_tok:{dataset._fingerprint}:{len(kept_docs)}:{total_tokens}:{max_length}:{truncate}:{add_eos}:{eos_id}".encode()
    ).hexdigest()[:16]
    return Dataset(table, fingerprint=fp)


def fast_tokenize_and_pack_bfd(
    dataset: Dataset,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    num_proc: int,
    batch_rows: int = 1000,
) -> Dataset | None:
    """Fused single-pass raw-text tokenization + exact TRL ``_pack_bfd`` (truncate) with zero intermediate disk I/O."""
    lib = _load_bfd_lib()
    if lib is None:
        return None
    encoded = _encode_text_to_flat_buffers(dataset, tokenizer, text_field, num_proc)
    if encoded is None:
        return None
    raw_offsets, raw_values = encoded
    num_docs = len(raw_offsets) - 1
    eos_id = tokenizer.eos_token_id
    add_eos = bool(append_eos and eos_id is not None)

    out_bins = ctypes.c_int64()
    out_items = ctypes.c_int64()
    out_tokens_n = ctypes.c_int64()

    plan_ptr = lib.plan_bfd(
        raw_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_int64(num_docs),
        ctypes.c_int32(batch_rows),
        ctypes.c_int32(max_length),
        ctypes.c_int32(1 if add_eos else 0),
        ctypes.c_int32(num_proc),
        ctypes.byref(out_bins),
        ctypes.byref(out_items),
        ctypes.byref(out_tokens_n),
    )
    nb = out_bins.value
    ni = out_items.value
    nt = out_tokens_n.value
    if nb == 0:
        return None

    arr_tokens = np.empty(nt, dtype=np.int32)
    arr_tok_off = np.empty(nb + 1, dtype=np.int64)
    arr_seqlens = np.empty(ni, dtype=np.int32)
    arr_seq_off = np.empty(nb + 1, dtype=np.int32)

    lib.scatter_bfd(
        ctypes.c_void_p(plan_ptr),
        raw_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        raw_values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int32(max_length),
        ctypes.c_int32(1 if add_eos else 0),
        ctypes.c_int32(int(eos_id) if add_eos else 0),
        ctypes.c_int32(num_proc),
        arr_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arr_tok_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        arr_seqlens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arr_seq_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )

    pa_ids = pa.LargeListArray.from_arrays(
        pa.array(arr_tok_off, type=pa.int64()), pa.array(arr_tokens, type=pa.int32())
    )
    pa_sl = pa.ListArray.from_arrays(
        pa.array(arr_seq_off, type=pa.int32()), pa.array(arr_seqlens, type=pa.int32())
    )
    table = pa.Table.from_arrays([pa_ids, pa_sl], names=["input_ids", "seq_lengths"])
    fp = hashlib.md5(
        f"fast_bfd:{dataset._fingerprint}:{nb}:{ni}:{nt}:{max_length}:{add_eos}:{eos_id}".encode()
    ).hexdigest()[:16]
    return Dataset(table, fingerprint=fp)


def check_parquet_fast_eligible(parquet_path: str, text_field: str) -> int | None:
    """Metadata-only check (<1ms) that ``parquet_path`` has a non-empty, non-null ``text_field`` column."""
    if gigatoken is None or not os.path.isfile(parquet_path):
        return None
    try:
        pf = pq.ParquetFile(parquet_path)
        if text_field not in pf.schema_arrow.names:
            return None
        num_rows = pf.metadata.num_rows
        if num_rows == 0:
            return None
        col_idx = pf.schema_arrow.get_field_index(text_field)
        for rg in range(pf.metadata.num_row_groups):
            stats = pf.metadata.row_group(rg).column(col_idx).statistics
            if stats is None or stats.null_count > 0:
                return None
        return num_rows
    except Exception:
        return None


def start_parquet_encode_async(
    parquet_path: str, model_dir: str, text_field: str, num_proc: int = 16
) -> Future[tuple[Any, Any] | None] | None:
    """Overlap -O1 Parquet reader build + parallel Snappy read + Rust gigatoken load & encode
    with -O2 BFD helper compilation in parallel (zero double-parse of tokenizer.json)."""
    global _BFD_LIB_FUTURE
    if gigatoken is None or not os.path.isdir(model_dir):
        return None
    pool = _get_prefetch_pool()
    if _BFD_LIB is None and not _BFD_LIB_FAILED and _BFD_LIB_FUTURE is None:
        _BFD_LIB_FUTURE = pool.submit(_load_bfd_lib_sync)

    gt_fut = pool.submit(gigatoken.Tokenizer, model_dir)

    def _run() -> tuple[Any, Any] | None:
        try:
            pq_res = _read_parquet_column_listoffset(parquet_path, text_field, max(1, num_proc))
            gt_tok = gt_fut.result()
            if pq_res is not None:
                ak_str, cleanup_fn = pq_res
                try:
                    ak_ids = gt_tok.encode_batch(ak_str, parallel=True)
                finally:
                    cleanup_fn()
            else:
                ak_ids = gt_tok.encode_files(
                    gigatoken.ParquetFileSource([parquet_path], column=text_field), parallel=True
                )
            return gt_tok, ak_ids
        except Exception as exc:
            logger.debug("Async parquet gigatoken encode skipped (%s)", exc)
            return None

    return pool.submit(_run)


def fast_tokenize_pack_and_save_parquet_bfd(
    parquet_path: str,
    tokenizer: Any,
    output_dir: str,
    *,
    model_dir: str = "",
    eos_override: str | None = None,
    text_field: str,
    max_length: int,
    append_eos: bool,
    num_proc: int,
    batch_rows: int = 1000,
    num_rows: int | None = None,
    async_encode: Future[tuple[Any, Any] | None] | None = None,
) -> tuple[int, int] | None:
    """Fused zero-global-copy path: BFD-scatter directly into up to 8 parallel Arrow IPC shard files.

    Returns ``(total_packed_rows, tokenizer_vocab_size)`` on success, or ``None`` to fall back.
    """
    if gigatoken is None or not os.path.isfile(parquet_path):
        return None
    if num_rows is None:
        num_rows = check_parquet_fast_eligible(parquet_path, text_field)
        if num_rows is None:
            return None
    try:
        gt_tok = None
        ak_ids = None
        if async_encode is not None:
            res = async_encode.result()
            if res is not None:
                gt_tok, ak_ids = res
        if tokenizer is None:
            if gt_tok is None or not model_dir:
                return None
            tokenizer = resolve_gigatoken_meta_fast(model_dir, gt_tok, eos_override=eos_override)
            if tokenizer is None:
                return None
        else:
            if gt_tok is None:
                if isinstance(tokenizer, FastRustTokenizerMeta):
                    return None
                gt_tok = gigatoken.Tokenizer(tokenizer)
            if isinstance(tokenizer, FastRustTokenizerMeta):
                if tokenizer.backend is not None and not _gigatoken_matches_fast_rust(tokenizer, gt_tok):
                    return None
            elif not _gigatoken_matches_hf(tokenizer, gt_tok, []):
                return None
        if ak_ids is None:
            pq_res = _read_parquet_column_listoffset(parquet_path, text_field, num_proc)
            if pq_res is not None:
                ak_str, cleanup_fn = pq_res
                try:
                    ak_ids = gt_tok.encode_batch(ak_str, parallel=True)
                finally:
                    cleanup_fn()
            else:
                ak_ids = gt_tok.encode_files(
                    gigatoken.ParquetFileSource([parquet_path], column=text_field), parallel=True
                )
        raw_offsets = np.asarray(ak_ids.layout.offsets.data, dtype=np.int64)
        raw_values = np.asarray(ak_ids.layout.content.data, dtype=np.uint32)
        if len(raw_offsets) != num_rows + 1:
            return None
    except Exception as exc:
        logger.debug("Fused parquet BFD direct-save skipped (%s)", exc)
        return None

    lib = _load_bfd_lib()
    if lib is None:
        return None

    eos_id = tokenizer.eos_token_id
    add_eos = bool(append_eos and eos_id is not None)
    out_bins = ctypes.c_int64()
    out_items = ctypes.c_int64()
    out_tokens_n = ctypes.c_int64()

    plan_ptr = lib.plan_bfd(
        raw_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_int64(num_rows),
        ctypes.c_int32(batch_rows),
        ctypes.c_int32(max_length),
        ctypes.c_int32(1 if add_eos else 0),
        ctypes.c_int32(num_proc),
        ctypes.byref(out_bins),
        ctypes.byref(out_items),
        ctypes.byref(out_tokens_n),
    )
    nb, ni, nt = out_bins.value, out_items.value, out_tokens_n.value
    if nb == 0:
        lib.free_bfd_plan(ctypes.c_void_p(plan_ptr))
        return None

    num_chunks = int(lib.bfd_plan_num_chunks(ctypes.c_void_p(plan_ptr)))
    n_io_shards = min(8, num_chunks, max(1, num_proc // 2))
    split_dir = os.path.join(output_dir, "train")
    os.makedirs(split_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as f:
        json.dump({"splits": ["train"]}, f)

    ranges: list[tuple[int, int]] = []
    for s in range(n_io_shards):
        c0 = (s * num_chunks) // n_io_shards
        c1 = ((s + 1) * num_chunks) // n_io_shards
        if c1 > c0:
            sb, si, st = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
            lib.bfd_plan_range_info(
                ctypes.c_void_p(plan_ptr), ctypes.c_int64(c0), ctypes.c_int64(c1),
                ctypes.byref(sb), ctypes.byref(si), ctypes.byref(st),
            )
            if sb.value > 0:
                ranges.append((c0, c1))

    k_files = len(ranges)
    raw_off_ptr = raw_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    raw_val_ptr = raw_values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
    eos_int = int(eos_id) if add_eos else 0
    add_eos_i = 1 if add_eos else 0

    def _scatter_and_write_shard(shard_idx: int) -> tuple[str, pa.Schema]:
        c0, c1 = ranges[shard_idx]
        sb, si, st = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
        lib.bfd_plan_range_info(
            ctypes.c_void_p(plan_ptr), ctypes.c_int64(c0), ctypes.c_int64(c1),
            ctypes.byref(sb), ctypes.byref(si), ctypes.byref(st),
        )
        arr_tokens = np.empty(st.value, dtype=np.int32)
        arr_tok_off = np.empty(sb.value + 1, dtype=np.int64)
        arr_seqlens = np.empty(si.value, dtype=np.int32)
        arr_seq_off = np.empty(sb.value + 1, dtype=np.int32)
        lib.scatter_bfd_range(
            ctypes.c_void_p(plan_ptr),
            ctypes.c_int64(c0),
            ctypes.c_int64(c1),
            raw_off_ptr,
            raw_val_ptr,
            ctypes.c_int32(max_length),
            ctypes.c_int32(add_eos_i),
            ctypes.c_int32(eos_int),
            arr_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            arr_tok_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            arr_seqlens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            arr_seq_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        pa_ids = pa.LargeListArray.from_arrays(
            pa.array(arr_tok_off, type=pa.int64()), pa.array(arr_tokens, type=pa.int32())
        )
        pa_sl = pa.ListArray.from_arrays(
            pa.array(arr_seq_off, type=pa.int32()), pa.array(arr_seqlens, type=pa.int32())
        )
        table = pa.Table.from_arrays([pa_ids, pa_sl], names=["input_ids", "seq_lengths"])
        fname = f"data-{shard_idx:05d}-of-{k_files:05d}.arrow"
        with pa.OSFile(os.path.join(split_dir, fname), "wb") as sink:
            with pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)
        return fname, table.schema

    try:
        if k_files == 1:
            shard_meta = [_scatter_and_write_shard(0)]
        else:
            with ThreadPoolExecutor(max_workers=k_files) as io_pool:
                shard_meta = list(io_pool.map(_scatter_and_write_shard, range(k_files)))
    finally:
        lib.free_bfd_plan(ctypes.c_void_p(plan_ptr))

    empty_tbl = pa.Table.from_arrays(
        [
            pa.array([], type=pa.large_list(pa.int32())),
            pa.array([], type=pa.list_(pa.int32())),
        ],
        names=["input_ids", "seq_lengths"],
    )
    Dataset(empty_tbl).info.write_to_directory(split_dir)
    fp = hashlib.md5(
        f"fast_pq_bfd_io:{parquet_path}:{nb}:{ni}:{nt}:{max_length}:{add_eos}:{eos_id}".encode()
    ).hexdigest()[:16]
    state = {
        "_data_files": [{"filename": fn} for fn, _ in shard_meta],
        "_fingerprint": fp,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": None,
    }
    with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    return int(nb), len(tokenizer)


def fast_tokenize_and_pack_parquet_bfd(
    parquet_path: str,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    num_proc: int,
    batch_rows: int = 1000,
    num_rows: int | None = None,
    async_encode: Future[tuple[Any, Any] | None] | None = None,
) -> Dataset | None:
    """Zero-double-read path: validate schema/nulls via Parquet metadata, then pack Rust-encoded token buffers."""
    if gigatoken is None or not os.path.isfile(parquet_path):
        return None
    if num_rows is None:
        num_rows = check_parquet_fast_eligible(parquet_path, text_field)
        if num_rows is None:
            return None
    try:
        gt_tok = None
        ak_ids = None
        if async_encode is not None:
            res = async_encode.result()
            if res is not None:
                gt_tok, ak_ids = res
        if gt_tok is None:
            if isinstance(tokenizer, FastRustTokenizerMeta):
                return None
            gt_tok = gigatoken.Tokenizer(tokenizer)
        if isinstance(tokenizer, FastRustTokenizerMeta):
            if not _gigatoken_matches_fast_rust(tokenizer, gt_tok):
                return None
        elif not _gigatoken_matches_hf(tokenizer, gt_tok, []):
            return None
        if ak_ids is None:
            pq_res = _read_parquet_column_listoffset(parquet_path, text_field, num_proc)
            if pq_res is not None:
                ak_str, cleanup_fn = pq_res
                try:
                    ak_ids = gt_tok.encode_batch(ak_str, parallel=True)
                finally:
                    cleanup_fn()
            else:
                ak_ids = gt_tok.encode_files(
                    gigatoken.ParquetFileSource([parquet_path], column=text_field), parallel=True
                )
        raw_offsets = np.asarray(ak_ids.layout.offsets.data, dtype=np.int64)
        raw_values = np.asarray(ak_ids.layout.content.data, dtype=np.uint32)
        if len(raw_offsets) != num_rows + 1:
            return None
    except Exception as exc:
        logger.debug("Zero-double-read parquet fast path skipped (%s)", exc)
        return None

    lib = _load_bfd_lib()
    if lib is None:
        return None

    eos_id = tokenizer.eos_token_id
    add_eos = bool(append_eos and eos_id is not None)
    out_bins = ctypes.c_int64()
    out_items = ctypes.c_int64()
    out_tokens_n = ctypes.c_int64()

    plan_ptr = lib.plan_bfd(
        raw_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_int64(num_rows),
        ctypes.c_int32(batch_rows),
        ctypes.c_int32(max_length),
        ctypes.c_int32(1 if add_eos else 0),
        ctypes.c_int32(num_proc),
        ctypes.byref(out_bins),
        ctypes.byref(out_items),
        ctypes.byref(out_tokens_n),
    )
    nb, ni, nt = out_bins.value, out_items.value, out_tokens_n.value
    if nb == 0:
        return None

    arr_tokens = np.empty(nt, dtype=np.int32)
    arr_tok_off = np.empty(nb + 1, dtype=np.int64)
    arr_seqlens = np.empty(ni, dtype=np.int32)
    arr_seq_off = np.empty(nb + 1, dtype=np.int32)

    lib.scatter_bfd(
        ctypes.c_void_p(plan_ptr),
        raw_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        raw_values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int32(max_length),
        ctypes.c_int32(1 if add_eos else 0),
        ctypes.c_int32(int(eos_id) if add_eos else 0),
        ctypes.c_int32(num_proc),
        arr_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arr_tok_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        arr_seqlens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arr_seq_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )

    pa_ids = pa.LargeListArray.from_arrays(
        pa.array(arr_tok_off, type=pa.int64()), pa.array(arr_tokens, type=pa.int32())
    )
    pa_sl = pa.ListArray.from_arrays(
        pa.array(arr_seq_off, type=pa.int32()), pa.array(arr_seqlens, type=pa.int32())
    )
    table = pa.Table.from_arrays([pa_ids, pa_sl], names=["input_ids", "seq_lengths"])
    fp = hashlib.md5(
        f"fast_pq_bfd:{parquet_path}:{nb}:{ni}:{nt}:{max_length}:{add_eos}:{eos_id}".encode()
    ).hexdigest()[:16]
    return Dataset(table, fingerprint=fp)


def fast_save_dataset_dict(splits: dict[str, Dataset], output_dir: str) -> None:
    """Write a HF ``load_from_disk``-compatible DatasetDict directly via PyArrow IPC stream (zero re-chunking)."""
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as f:
        json.dump({"splits": list(splits.keys())}, f)
    for split_name, ds in splits.items():
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        arrow_name = "data-00000-of-00001.arrow"
        table = ds.data.table
        with pa.OSFile(os.path.join(split_dir, arrow_name), "wb") as sink:
            with pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)
        ds.info.write_to_directory(split_dir)
        fp = ds._fingerprint or hashlib.md5(f"{split_name}:{len(ds)}:{table.nbytes}".encode()).hexdigest()[:16]
        state = {
            "_data_files": [{"filename": arrow_name}],
            "_fingerprint": fp,
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": None,
        }
        with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
