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
_BFD_LIB: ctypes.CDLL | None = None
_BFD_LIB_FAILED: bool = False
_BFD_LIB_FUTURE: Future[ctypes.CDLL | None] | None = None

_EQUIV_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "Hello\r\nWorld\t\tfoo   bar\n\n",
    "It's 2026-12-06, $1,234.56 (99.9%) — don't stop! 日本語テスト 中文测试",
    "<html><body><p class=\"x\">a&amp;b = c/d + e*f</p></body></html>",
)

_C_SOURCE = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

/* ---------------- Tiny pthread work-stealing helper (zero OpenMP spin contention) ---------------- */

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

/* ---------------- Zero-Scatter Multi-RowGroup Parquet Snappy/Uncompressed Reader ---------------- */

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

static inline int64_t unzigzag(uint64_t n) { return (int64_t)((n >> 1) ^ (~(n & 1) + 1)); }

static int skip_thrift(const uint8_t *buf, size_t end, size_t *pos, uint8_t ftype) {
    if (ftype == 1 || ftype == 2) return 0;
    if (ftype == 3) { *pos += 1; return *pos <= end ? 0 : -1; }
    if (ftype == 4 || ftype == 5 || ftype == 6) { read_uvarint(buf, end, pos); return *pos <= end ? 0 : -1; }
    if (ftype == 7) { *pos += 8; return *pos <= end ? 0 : -1; }
    if (ftype == 8) { uint64_t ln = read_uvarint(buf, end, pos); *pos += (size_t)ln; return *pos <= end ? 0 : -1; }
    if (ftype == 9 || ftype == 10) {
        if (*pos >= end) return -1;
        uint8_t b = buf[(*pos)++]; uint64_t sz = (b >> 4) & 0xf; uint8_t et = b & 0xf;
        if (sz == 15) sz = read_uvarint(buf, end, pos);
        for (uint64_t i = 0; i < sz; i++) if (skip_thrift(buf, end, pos, et) != 0) return -1;
        return 0;
    }
    if (ftype == 11) {
        uint64_t sz = read_uvarint(buf, end, pos);
        if (sz == 0) return 0;
        if (*pos >= end) return -1;
        uint8_t kv = buf[(*pos)++]; uint8_t kt = (kv >> 4) & 0xf, vt = kv & 0xf;
        for (uint64_t i = 0; i < sz; i++) {
            if (skip_thrift(buf, end, pos, kt) != 0) return -1;
            if (skip_thrift(buf, end, pos, vt) != 0) return -1;
        }
        return 0;
    }
    if (ftype == 12) {
        int16_t fid = 0;
        while (*pos < end) {
            uint8_t b = buf[(*pos)++]; if (b == 0) return 0;
            uint8_t delta = (b >> 4) & 0xf, ft = b & 0xf;
            fid = (delta == 0) ? (int16_t)unzigzag(read_uvarint(buf, end, pos)) : (fid + delta);
            if (skip_thrift(buf, end, pos, ft) != 0) return -1;
        }
        return -1;
    }
    return -1;
}

typedef struct {
    int32_t rg_idx;
    int32_t is_snappy;
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_enc;
    int32_t v2_num_nulls;
    int32_t v2_def_len;
    int32_t v2_rep_len;
    int32_t v2_is_compressed;
    size_t data_offset;
    int64_t row_base;
    size_t buf_offset;
} PageDesc;

static int parse_sub_header(const uint8_t *buf, size_t end, size_t *pos, int which, PageDesc *pd) {
    int16_t fid = 0;
    while (*pos < end) {
        uint8_t b = buf[(*pos)++]; if (b == 0) return 0;
        uint8_t delta = (b >> 4) & 0xf, ft = b & 0xf;
        fid = (delta == 0) ? (int16_t)unzigzag(read_uvarint(buf, end, pos)) : (fid + delta);
        if (ft == 1 || ft == 2) {
            if (which == 8 && fid == 7) pd->v2_is_compressed = (ft == 1);
        } else if (ft == 4 || ft == 5 || ft == 6) {
            int32_t v = (int32_t)unzigzag(read_uvarint(buf, end, pos));
            if (which == 5) {
                if (fid == 1) pd->num_values = v;
                else if (fid == 2) pd->encoding = v;
                else if (fid == 3) pd->def_enc = v;
            } else if (which == 7) {
                if (fid == 1) pd->num_values = v;
                else if (fid == 2) pd->encoding = v;
            } else if (which == 8) {
                if (fid == 1) pd->num_values = v;
                else if (fid == 2) pd->v2_num_nulls = v;
                else if (fid == 4) pd->encoding = v;
                else if (fid == 5) pd->v2_def_len = v;
                else if (fid == 6) pd->v2_rep_len = v;
            }
        } else {
            if (skip_thrift(buf, end, pos, ft) != 0) return -1;
        }
    }
    return -1;
}

static int parse_page_header(const uint8_t *buf, size_t end, size_t *pos, PageDesc *pd) {
    memset(pd, 0, sizeof(*pd));
    pd->v2_is_compressed = 1;
    int16_t fid = 0;
    while (*pos < end) {
        uint8_t b = buf[(*pos)++];
        if (b == 0) { pd->data_offset = *pos; return 0; }
        uint8_t delta = (b >> 4) & 0xf, ft = b & 0xf;
        fid = (delta == 0) ? (int16_t)unzigzag(read_uvarint(buf, end, pos)) : (fid + delta);
        if (ft == 4 || ft == 5 || ft == 6) {
            int32_t v = (int32_t)unzigzag(read_uvarint(buf, end, pos));
            if (fid == 1) pd->page_type = v;
            else if (fid == 2) pd->uncomp_size = v;
            else if (fid == 3) pd->comp_size = v;
        } else if (ft == 12 && (fid == 5 || fid == 7 || fid == 8)) {
            if (parse_sub_header(buf, end, pos, fid, pd) != 0) return -1;
        } else {
            if (skip_thrift(buf, end, pos, ft) != 0) return -1;
        }
    }
    return -1;
}

static int snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    size_t sp = 0;
    uint64_t ulen = read_uvarint(src, src_len, &sp);
    if (ulen > dst_cap) return -1;
    uint8_t *op = dst, *op_end = dst + ulen;
    const uint8_t *ip = src + sp, *ip_end = src + src_len;
    while (ip < ip_end) {
        uint8_t tag = *ip++, type = tag & 3;
        if (type == 0) {
            size_t len = (size_t)(tag >> 2) + 1;
            if (len > 60) {
                size_t extra = len - 60;
                if (ip + extra > ip_end) return -1;
                len = 0;
                for (size_t k = 0; k < extra; k++) len |= ((size_t)ip[k]) << (8 * k);
                ip += extra; len += 1;
            }
            if (ip + len > ip_end || op + len > op_end) return -1;
            memcpy(op, ip, len); ip += len; op += len;
        } else {
            size_t len, off;
            if (type == 1) {
                if (ip >= ip_end) return -1;
                len = ((tag >> 2) & 7) + 4;
                off = ((size_t)(tag & 0xe0) << 3) | (size_t)(*ip++);
            } else if (type == 2) {
                if (ip + 2 > ip_end) return -1;
                len = (size_t)(tag >> 2) + 1;
                off = (size_t)ip[0] | ((size_t)ip[1] << 8); ip += 2;
            } else {
                if (ip + 4 > ip_end) return -1;
                len = (size_t)(tag >> 2) + 1;
                off = (size_t)ip[0] | ((size_t)ip[1] << 8) | ((size_t)ip[2] << 16) | ((size_t)ip[3] << 24); ip += 4;
            }
            if (off == 0 || off > (size_t)(op - dst) || op + len > op_end) return -1;
            const uint8_t *cp = op - off;
            if (off >= len) { memcpy(op, cp, len); op += len; }
            else if (off >= 8) {
                size_t rem = len;
                while (rem >= 8) { memcpy(op, cp, 8); op += 8; cp += 8; rem -= 8; }
                while (rem--) *op++ = *cp++;
            } else {
                for (size_t k = 0; k < len; k++) *op++ = *cp++;
            }
        }
    }
    if (op != op_end) return -1;
    *out_len = (size_t)ulen;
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
    uint8_t *uncomp;
    size_t data_pos;
    size_t data_len;
    int32_t *dict_idx;
    int64_t total_str_bytes;
} DecodedPage;

typedef struct {
    int32_t dict_page_idx;
    int32_t dict_count;
    uint8_t *dict_buf;
    const uint8_t **dict_ptrs;
    uint32_t *dict_lens;
} RgDict;

typedef struct {
    const uint8_t *file_buf;
    int32_t max_def_level;
    int32_t num_rg;
    int32_t num_pages;
    int32_t num_data_pages;
    int64_t total_rows;
    int64_t total_bytes;
    PageDesc *descs;
    int32_t *data_page_ids;
    RgDict *rg_dicts;
    DecodedPage *pages;
    int64_t *page_byte_base;
    int64_t *out_offsets;
    uint8_t *out_chars;
    volatile int failed;
} FastPqPlan;

void pq_free_plan(void *vp) {
    FastPqPlan *p = (FastPqPlan *)vp;
    if (!p) return;
    if (p->pages) {
        for (int32_t i = 0; i < p->num_data_pages; i++) {
            free(p->pages[i].uncomp);
            free(p->pages[i].dict_idx);
        }
        free(p->pages);
    }
    if (p->rg_dicts) {
        for (int32_t g = 0; g < p->num_rg; g++) {
            free(p->rg_dicts[g].dict_buf);
            free(p->rg_dicts[g].dict_ptrs);
            free(p->rg_dicts[g].dict_lens);
        }
        free(p->rg_dicts);
    }
    free(p->page_byte_base);
    free(p->descs);
    free(p->data_page_ids);
    free(p);
}

static void pq_decode_page_fn(void *ctx, int64_t idx) {
    FastPqPlan *plan = (FastPqPlan *)ctx;
    if (plan->failed) return;
    PageDesc *pd = &plan->descs[plan->data_page_ids[idx]];
    DecodedPage *out = &plan->pages[idx];
    size_t payload_off = pd->data_offset;
    size_t payload_comp = (size_t)pd->comp_size;
    size_t ulen = (size_t)pd->uncomp_size;
    size_t data_pos = 0;

    if (pd->page_type == 3) {
        size_t lvl = (size_t)pd->v2_rep_len + (size_t)pd->v2_def_len;
        if (lvl > payload_comp || lvl > ulen) { plan->failed = 1; return; }
        payload_off += lvl; payload_comp -= lvl; ulen -= lvl;
        out->uncomp = (uint8_t *)malloc(ulen > 0 ? ulen : 1);
        if (!out->uncomp) { plan->failed = 1; return; }
        if (pd->is_snappy && pd->v2_is_compressed) {
            size_t got = 0;
            if (snappy_decompress(plan->file_buf + payload_off, payload_comp, out->uncomp, ulen, &got) != 0) {
                plan->failed = 1; return;
            }
            ulen = got;
        } else {
            memcpy(out->uncomp, plan->file_buf + payload_off, payload_comp);
            ulen = payload_comp;
        }
    } else {
        out->uncomp = (uint8_t *)malloc(ulen > 0 ? ulen : 1);
        if (!out->uncomp) { plan->failed = 1; return; }
        if (pd->is_snappy) {
            size_t got = 0;
            if (snappy_decompress(plan->file_buf + payload_off, payload_comp, out->uncomp, ulen, &got) != 0) {
                plan->failed = 1; return;
            }
            ulen = got;
        } else {
            memcpy(out->uncomp, plan->file_buf + payload_off, payload_comp);
            ulen = payload_comp;
        }
        if (plan->max_def_level > 0) {
            if (pd->def_enc != 3 || ulen < 4) { plan->failed = 1; return; }
            uint32_t dlen;
            memcpy(&dlen, out->uncomp, 4);
            if (4 + (size_t)dlen > ulen) { plan->failed = 1; return; }
            data_pos = 4 + (size_t)dlen;
        }
    }
    out->data_pos = data_pos;
    out->data_len = ulen;

    if (pd->encoding == 0) {
        size_t p = data_pos;
        int64_t tb = 0;
        for (int32_t r = 0; r < pd->num_values; r++) {
            if (p + 4 > ulen) { plan->failed = 1; return; }
            uint32_t sl;
            memcpy(&sl, out->uncomp + p, 4);
            p += 4 + sl;
            if (p > ulen) { plan->failed = 1; return; }
            tb += sl;
        }
        out->total_str_bytes = tb;
    } else {
        RgDict *gd = &plan->rg_dicts[pd->rg_idx];
        if (!gd->dict_lens || data_pos >= ulen) { plan->failed = 1; return; }
        int bw = out->uncomp[data_pos];
        out->dict_idx = (int32_t *)malloc((size_t)pd->num_values * sizeof(int32_t));
        if (!out->dict_idx) { plan->failed = 1; return; }
        if (decode_rle_hybrid(out->uncomp + data_pos + 1, ulen - data_pos - 1, bw, pd->num_values, out->dict_idx) != 0) {
            plan->failed = 1; return;
        }
        int64_t tb = 0;
        for (int32_t r = 0; r < pd->num_values; r++) {
            int32_t k = out->dict_idx[r];
            if (k < 0 || k >= gd->dict_count) { plan->failed = 1; return; }
            tb += gd->dict_lens[k];
        }
        out->total_str_bytes = tb;
    }
}

static void pq_scatter_page_fn(void *ctx, int64_t idx) {
    FastPqPlan *plan = (FastPqPlan *)ctx;
    PageDesc *pd = &plan->descs[plan->data_page_ids[idx]];
    DecodedPage *dp = &plan->pages[idx];
    int64_t rbase = pd->row_base;
    int64_t bcur = plan->page_byte_base[idx];
    if (pd->encoding == 0) {
        size_t p = dp->data_pos;
        for (int32_t r = 0; r < pd->num_values; r++) {
            uint32_t sl;
            memcpy(&sl, dp->uncomp + p, 4);
            p += 4;
            plan->out_offsets[rbase + r] = bcur;
            if (sl) memcpy(plan->out_chars + bcur, dp->uncomp + p, sl);
            p += sl;
            bcur += sl;
        }
    } else {
        RgDict *gd = &plan->rg_dicts[pd->rg_idx];
        for (int32_t r = 0; r < pd->num_values; r++) {
            int32_t k = dp->dict_idx[r];
            uint32_t sl = gd->dict_lens[k];
            plan->out_offsets[rbase + r] = bcur;
            if (sl) memcpy(plan->out_chars + bcur, gd->dict_ptrs[k], sl);
            bcur += sl;
        }
    }
}

void *pq_plan_listoffset(
    const uint8_t *file_buf,
    int32_t num_rg,
    const int64_t *rg_starts,
    const int64_t *rg_ends,
    const int32_t *rg_snappy,
    int32_t max_def_level,
    int32_t num_threads,
    int64_t *out_total_rows,
    int64_t *out_total_str_bytes
) {
    int32_t cap = 128, npages = 0, ndata = 0;
    PageDesc *descs = (PageDesc *)malloc((size_t)cap * sizeof(PageDesc));
    if (!descs) return NULL;
    RgDict *rg_dicts = (RgDict *)calloc((size_t)num_rg, sizeof(RgDict));
    if (!rg_dicts) { free(descs); return NULL; }
    for (int32_t g = 0; g < num_rg; g++) rg_dicts[g].dict_page_idx = -1;

    int64_t total_rows = 0;
    for (int32_t g = 0; g < num_rg; g++) {
        size_t pos = (size_t)rg_starts[g];
        size_t end = (size_t)rg_ends[g];
        int32_t is_snappy = rg_snappy[g];
        if (is_snappy != 0 && is_snappy != 1) { free(descs); free(rg_dicts); return NULL; }
        while (pos < end) {
            if (npages == cap) {
                cap *= 2;
                PageDesc *nd = (PageDesc *)realloc(descs, (size_t)cap * sizeof(PageDesc));
                if (!nd) { free(descs); free(rg_dicts); return NULL; }
                descs = nd;
            }
            PageDesc *pd = &descs[npages];
            if (parse_page_header(file_buf, end, &pos, pd) != 0) { free(descs); free(rg_dicts); return NULL; }
            if (pd->comp_size < 0 || pd->uncomp_size < 0 || pd->data_offset + (size_t)pd->comp_size > end) {
                free(descs); free(rg_dicts); return NULL;
            }
            pd->rg_idx = g;
            pd->is_snappy = is_snappy;
            if (pd->page_type == 2) {
                if (rg_dicts[g].dict_page_idx >= 0) { free(descs); free(rg_dicts); return NULL; }
                rg_dicts[g].dict_page_idx = npages;
            } else if (pd->page_type == 0 || pd->page_type == 3) {
                if (pd->page_type == 3 && pd->v2_num_nulls > 0) { free(descs); free(rg_dicts); return NULL; }
                if (pd->encoding != 0 && pd->encoding != 8 && pd->encoding != 2) {
                    free(descs); free(rg_dicts); return NULL;
                }
                pd->row_base = total_rows;
                total_rows += pd->num_values;
                ndata++;
            }
            pos = pd->data_offset + (size_t)pd->comp_size;
            npages++;
        }
    }
    if (ndata == 0 || total_rows <= 0) { free(descs); free(rg_dicts); return NULL; }

    FastPqPlan *plan = (FastPqPlan *)calloc(1, sizeof(FastPqPlan));
    plan->file_buf = file_buf;
    plan->max_def_level = max_def_level;
    plan->num_rg = num_rg;
    plan->num_pages = npages;
    plan->num_data_pages = ndata;
    plan->total_rows = total_rows;
    plan->descs = descs;
    plan->rg_dicts = rg_dicts;
    plan->data_page_ids = (int32_t *)malloc((size_t)ndata * sizeof(int32_t));
    plan->pages = (DecodedPage *)calloc((size_t)ndata, sizeof(DecodedPage));
    int32_t di = 0;
    for (int32_t i = 0; i < npages; i++) {
        if (descs[i].page_type == 0 || descs[i].page_type == 3) plan->data_page_ids[di++] = i;
    }

    for (int32_t g = 0; g < num_rg; g++) {
        int32_t dpi = rg_dicts[g].dict_page_idx;
        if (dpi < 0) continue;
        PageDesc *dp = &descs[dpi];
        uint8_t *dbuf = (uint8_t *)malloc((size_t)dp->uncomp_size > 0 ? (size_t)dp->uncomp_size : 1);
        if (!dbuf) { pq_free_plan(plan); return NULL; }
        rg_dicts[g].dict_buf = dbuf;
        size_t ulen = (size_t)dp->uncomp_size;
        if (dp->is_snappy) {
            size_t got = 0;
            if (snappy_decompress(file_buf + dp->data_offset, (size_t)dp->comp_size, dbuf, ulen, &got) != 0) {
                pq_free_plan(plan); return NULL;
            }
            ulen = got;
        } else {
            memcpy(dbuf, file_buf + dp->data_offset, (size_t)dp->comp_size);
            ulen = (size_t)dp->comp_size;
        }
        int32_t nv = dp->num_values;
        rg_dicts[g].dict_count = nv;
        rg_dicts[g].dict_ptrs = (const uint8_t **)malloc((size_t)nv * sizeof(uint8_t *));
        rg_dicts[g].dict_lens = (uint32_t *)malloc((size_t)nv * sizeof(uint32_t));
        size_t p = 0;
        for (int32_t k = 0; k < nv; k++) {
            if (p + 4 > ulen) { pq_free_plan(plan); return NULL; }
            uint32_t sl;
            memcpy(&sl, dbuf + p, 4);
            p += 4;
            if (p + sl > ulen) { pq_free_plan(plan); return NULL; }
            rg_dicts[g].dict_ptrs[k] = dbuf + p;
            rg_dicts[g].dict_lens[k] = sl;
            p += sl;
        }
    }

    plan->failed = 0;
    parallel_for(ndata, num_threads, pq_decode_page_fn, plan);
    if (plan->failed) { pq_free_plan(plan); return NULL; }

    plan->page_byte_base = (int64_t *)malloc((size_t)(ndata + 1) * sizeof(int64_t));
    int64_t bbase = 0;
    for (int32_t i = 0; i < ndata; i++) {
        plan->page_byte_base[i] = bbase;
        bbase += plan->pages[i].total_str_bytes;
    }
    plan->page_byte_base[ndata] = bbase;
    plan->total_bytes = bbase;
    *out_total_rows = total_rows;
    *out_total_str_bytes = bbase;
    return (void *)plan;
}

void pq_scatter_listoffset(
    void *vp,
    int32_t num_threads,
    int64_t *out_offsets,
    uint8_t *out_chars
) {
    FastPqPlan *plan = (FastPqPlan *)vp;
    plan->out_offsets = out_offsets;
    plan->out_chars = out_chars;
    parallel_for(plan->num_data_pages, num_threads, pq_scatter_page_fn, plan);
    out_offsets[plan->total_rows] = plan->total_bytes;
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
        _PREFETCH_POOL = ThreadPoolExecutor(max_workers=3)
    return _PREFETCH_POOL


def _load_bfd_lib_sync() -> ctypes.CDLL | None:
    global _BFD_LIB, _BFD_LIB_FAILED
    if _BFD_LIB is not None:
        return _BFD_LIB
    if _BFD_LIB_FAILED:
        return None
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
            tag = f"halo_fast_bfd_{os.getpid()}"
            c_path = os.path.join(tmp_base, f"{tag}.c")
            so_path = os.path.join(tmp_base, f"{tag}.so")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(_C_SOURCE)
            subprocess.run(
                ["gcc", "-O1", "-pthread", "-shared", "-fPIC", c_path, "-o", so_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            lib = ctypes.CDLL(so_path)
            lib.plan_bfd.restype = ctypes.c_void_p
            lib.pq_plan_listoffset.restype = ctypes.c_void_p
            _BFD_LIB = lib
            return lib
        except Exception as exc:
            last_exc = exc
        finally:
            for p in (c_path, so_path):
                if p:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
    logger.warning("Falling back from C/pthread fast helper (%s)", last_exc)
    _BFD_LIB_FAILED = True
    return None


def _load_bfd_lib() -> ctypes.CDLL | None:
    if _BFD_LIB is not None:
        return _BFD_LIB
    if _BFD_LIB_FUTURE is not None:
        return _BFD_LIB_FUTURE.result()
    return _load_bfd_lib_sync()


def _read_parquet_column_listoffset(
    parquet_path: str, text_field: str, num_threads: int
) -> tuple[ak.Array, Any] | None:
    """Decompress a non-null Parquet BYTE_ARRAY column in parallel into a contiguous Awkward ListOffsetArray.

    Returns ``(ak_str, cleanup_fn)`` so the caller can defer freeing the page buffers until
    ``gigatoken.encode_batch`` has already started on Rayon threads.
    """
    lib = _load_bfd_lib()
    if lib is None:
        return None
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

        rg_starts = np.empty(n_rg, dtype=np.int64)
        rg_ends = np.empty(n_rg, dtype=np.int64)
        rg_snappy = np.empty(n_rg, dtype=np.int32)
        for g in range(n_rg):
            cc = pf.metadata.row_group(g).column(col_idx)
            stats = cc.statistics
            if stats is None or stats.null_count > 0:
                return None
            comp = cc.compression
            if comp == "SNAPPY":
                rg_snappy[g] = 1
            elif comp == "UNCOMPRESSED":
                rg_snappy[g] = 0
            else:
                return None
            c_start = cc.dictionary_page_offset if cc.has_dictionary_page else cc.data_page_offset
            if c_start is None or c_start < 0:
                return None
            rg_starts[g] = c_start
            rg_ends[g] = c_start + cc.total_compressed_size

        nt = max(1, num_threads)
        with open(parquet_path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            buf_arr = np.frombuffer(mm, dtype=np.uint8)
            try:
                tot_rows = ctypes.c_int64()
                tot_bytes = ctypes.c_int64()
                plan = lib.pq_plan_listoffset(
                    ctypes.c_void_p(buf_arr.ctypes.data),
                    ctypes.c_int32(n_rg),
                    rg_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    rg_ends.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    rg_snappy.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(max_def),
                    ctypes.c_int32(nt),
                    ctypes.byref(tot_rows),
                    ctypes.byref(tot_bytes),
                )
                if not plan:
                    return None
                nr = tot_rows.value
                nb = tot_bytes.value
                out_offsets = np.empty(nr + 1, dtype=np.int64)
                out_chars = np.empty(nb, dtype=np.uint8)
                lib.pq_scatter_listoffset(
                    ctypes.c_void_p(plan),
                    ctypes.c_int32(nt),
                    out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    out_chars.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                )
            finally:
                del buf_arr
                mm.close()

        ak_str = ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(out_offsets),
                ak.contents.NumpyArray(out_chars, parameters={"__array__": "char"}),
                parameters={"__array__": "string"},
            )
        )
        return ak_str, (lambda p=plan, l=lib: l.pq_free_plan(ctypes.c_void_p(p)))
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
    """Overlap C helper build + zero-scatter parallel Parquet Snappy read + Rust tokenizer load & encode
    against HF AutoTokenizer loading on the main thread."""
    global _BFD_LIB_FUTURE
    if gigatoken is None or not os.path.isdir(model_dir):
        return None
    pool = _get_prefetch_pool()
    if _BFD_LIB is None and not _BFD_LIB_FAILED and _BFD_LIB_FUTURE is None:
        _BFD_LIB_FUTURE = pool.submit(_load_bfd_lib_sync)

    # Start gigatoken.Tokenizer load in parallel with (gcc + parallel Snappy Parquet read)!
    gt_fut = pool.submit(gigatoken.Tokenizer, model_dir)

    def _run() -> tuple[Any, Any] | None:
        try:
            # Leave 1 core free for main-thread AutoTokenizer + gt_fut during Parquet decode
            pq_threads = max(1, num_proc - 1)
            pq_res = _read_parquet_column_listoffset(parquet_path, text_field, pq_threads)
            gt_tok = gt_fut.result()
            if pq_res is not None:
                ak_str, cleanup_fn = pq_res
                free_fut = pool.submit(cleanup_fn)
                try:
                    ak_ids = gt_tok.encode_batch(ak_str, parallel=True)
                finally:
                    free_fut.result()
            else:
                ak_ids = gt_tok.encode_files(
                    gigatoken.ParquetFileSource([parquet_path], column=text_field), parallel=True
                )
            return gt_tok, ak_ids
        except Exception as exc:
            logger.debug("Async parquet gigatoken encode skipped (%s)", exc)
            return None

    return pool.submit(_run)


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
            gt_tok = gigatoken.Tokenizer(tokenizer)
        if not _gigatoken_matches_hf(tokenizer, gt_tok, []):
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
