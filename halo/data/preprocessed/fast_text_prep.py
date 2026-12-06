"""Fused, zero-temp-disk text tokenization and exact BFD packing for offline dataset preparation.

Replaces the multi-pass Python/multiprocessing ``coordinated_map -> coordinated_filter -> coordinated_pack``
pipeline for raw-text datasets with:
1. Direct PyArrow parquet reading (no intermediate Arrow disk cache copy).
2. Bulk Rust tokenization via ``gigatoken`` (after verifying bit-identical parity against the HF tokenizer)
   with a batched ``tokenizers`` ``encode_batch_fast`` fallback.
3. Exact TRL ``_pack_bfd`` (truncate) and EOS/truncation packing in a tiny OpenMP C helper compiled into
   ``TMPDIR`` (with a pure-Python fallback if ``gcc`` is unavailable), producing ``int32`` Arrow ``ListArray``s
   that are bit-identical under Halo's SHA256 batch digest checks.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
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

# Weak map from pyarrow.Table (or Dataset._data) -> local parquet file path for direct Rust ParquetFileSource reads.
_PARQUET_PATHS: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()

# Weak map from HF tokenizer -> (model_dir, Future[gigatoken.Tokenizer | None]) for overlapped cold loads.
_PREFETCHED_GT: weakref.WeakKeyDictionary[Any, Future[Any]] = weakref.WeakKeyDictionary()
_PREFETCH_POOL: ThreadPoolExecutor | None = None

# Cached compiled C/OpenMP shared library handle (compiled once per process inside TMPDIR).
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
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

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
        out->chunk_bins = 0;
        out->chunk_items = 0;
        out->chunk_tokens = 0;
        out->bin_offsets = NULL;
        out->seqlen_offsets = NULL;
        out->seq_lens = NULL;
        out->ordered_docs = NULL;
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
            if (seg[left] >= length) node = left;
            else node = left | 1;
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

    int32_t tok_pos = 0;
    int32_t it_pos = 0;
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
    if (num_threads > 0) omp_set_num_threads(num_threads);
    int64_t num_chunks = (num_docs + batch_rows - 1) / batch_rows;
    FullPlan *fp = (FullPlan *)calloc(1, sizeof(FullPlan));
    fp->num_chunks = num_chunks;
    fp->plans = (ChunkPlan *)calloc((size_t)num_chunks, sizeof(ChunkPlan));

    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t c = 0; c < num_chunks; c++) {
        int64_t s = c * batch_rows;
        int64_t e = s + batch_rows;
        if (e > num_docs) e = num_docs;
        plan_chunk(raw_offsets, s, e, seq_length, add_eos, &fp->plans[c]);
    }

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
    if (num_threads > 0) omp_set_num_threads(num_threads);
    FullPlan *fp = (FullPlan *)plan_ptr;
    tok_offsets[0] = 0;
    seqlen_offsets[0] = 0;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t c = 0; c < fp->num_chunks; c++) {
        ChunkPlan *p = &fp->plans[c];
        if (p->chunk_bins == 0) continue;
        int64_t bb = fp->bin_base[c];
        int64_t ib = fp->item_base[c];
        int64_t tb = fp->tok_base[c];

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
    }

    free(fp->plans); free(fp->bin_base); free(fp->item_base); free(fp->tok_base);
    free(fp);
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
    if (num_threads > 0) omp_set_num_threads(num_threads);
    int32_t cap = (do_truncate && add_eos) ? (max_length - 1) : max_length;

    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < num_kept; k++) {
        int32_t d = kept_docs[k];
        int64_t r0 = raw_offsets[d];
        int64_t rlen = raw_offsets[d + 1] - r0;
        if (do_truncate && rlen > cap) rlen = cap;
        int64_t dst_off = out_offsets[k];
        int32_t *dst = out_tokens + dst_off;
        memcpy(dst, raw_values + r0, (size_t)rlen * sizeof(int32_t));
        int64_t eff_len = rlen;
        if (add_eos) {
            dst[rlen] = eos_id;
            eff_len = rlen + 1;
        }
        if (out_mask != NULL) {
            memset(out_mask + dst_off, 1, (size_t)eff_len);
        }
    }
}
"""


def _get_prefetch_pool() -> ThreadPoolExecutor:
    global _PREFETCH_POOL
    if _PREFETCH_POOL is None:
        _PREFETCH_POOL = ThreadPoolExecutor(max_workers=2)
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
                ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-o", so_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            lib = ctypes.CDLL(so_path)
            lib.plan_bfd.restype = ctypes.c_void_p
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
    logger.warning("Falling back from C/OpenMP BFD helper (%s)", last_exc)
    _BFD_LIB_FAILED = True
    return None


def _load_bfd_lib() -> ctypes.CDLL | None:
    if _BFD_LIB is not None:
        return _BFD_LIB
    if _BFD_LIB_FUTURE is not None:
        return _BFD_LIB_FUTURE.result()
    return _load_bfd_lib_sync()


def start_background_prefetch(model_dir: str) -> Future[Any] | None:
    """Kick off gigatoken tokenizer loading + C/OpenMP BFD helper compilation in background threads."""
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
    """Encode all rows of ``text_field`` into contiguous ``(offsets: int64, values: uint32)`` buffers.

    Returns ``None`` if neither gigatoken nor fast Rust backend is applicable.
    """
    n_rows = len(dataset)
    if n_rows == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.uint32)

    col = dataset.data.column(text_field)
    if col.null_count > 0:
        return None

    # Sample a few rows across the dataset for bit-exact equivalence verification.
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

    # Fallback: HF fast Rust tokenizer batched encode with Rayon threads.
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
        return None  # Let standard path raise the canonical empty-split diagnostic.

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
    parquet_path: str, model_dir: str, text_field: str
) -> Future[tuple[Any, Any] | None] | None:
    """Overlap Rust tokenizer load + ParquetFileSource encoding + C/OpenMP helper build with HF tokenizer load."""
    global _BFD_LIB_FUTURE
    if gigatoken is None or not os.path.isdir(model_dir):
        return None
    pool = _get_prefetch_pool()
    if _BFD_LIB is None and not _BFD_LIB_FAILED and _BFD_LIB_FUTURE is None:
        _BFD_LIB_FUTURE = pool.submit(_load_bfd_lib_sync)

    def _run() -> tuple[Any, Any] | None:
        try:
            gt_tok = gigatoken.Tokenizer(model_dir)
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

