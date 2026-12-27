#ifndef TENSORFOLD_HKV_ABI_H
#define TENSORFOLD_HKV_ABI_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum {
    HKV_OK = 0, HKV_INVALID = 1, HKV_EPOCH = 2, HKV_RANGE = 3, HKV_CAPACITY = 4,
    HKV_IO = 5, HKV_MEMORY = 6, HKV_LAUNCH = 7
};
enum {
    HKV_KV_BF16 = 8192, HKV_KV_INT8 = 4128, HKV_IDX_BF16 = 256, HKV_IDX_INT8 = 132,
    HKV_MODE_EXACT = 0, HKV_MODE_HKV = 1, HKV_TOP = 512, HKV_EXPANDED = 1024,
    HKV_EXACT_STRIDE = 2052, HKV_WIDE_STRIDE = 4132
};

// Synchronous host memory only. One file per request, layer and record type. Serialize use including close.
typedef struct hkv_store hkv_store_t;
typedef struct {
    uint64_t archived_blocks, epoch, file_bytes, fetch_calls, req_blocks_total;
    uint64_t unique_blocks_read, coalesced_reads, bytes_read, bytes_written;
} hkv_store_stats_t;

// Flags must be zero. Open creates an exclusive temporary file in an existing directory. Initial epoch is 1.
int hkv_open(const char* dir_utf8, const char* tag_utf8, uint32_t record_bytes, uint32_t flags,
             hkv_store_t** out_store);
int hkv_append(hkv_store_t* s, uint64_t epoch, uint64_t first_block, const void* records, uint32_t n_blocks);
// Unique blocks ascend. remap[i] is the unique slot of req_blocks[i]. Discard all outputs after any error.
int hkv_fetch(hkv_store_t* s, uint64_t epoch, const uint32_t* req_blocks, uint32_t n_req,
              void* out_unique_records, uint32_t max_unique, uint32_t* out_unique_blocks,
              uint32_t* out_n_unique, uint32_t* out_remap);
// Logical rollback. file_bytes is the physical high-water size. Overwrite on the next append.
int hkv_rewind(hkv_store_t* s, uint64_t keep_blocks, uint64_t* out_new_epoch);
int hkv_get_stats(const hkv_store_t* s, hkv_store_stats_t* out_stats);
void hkv_close(hkv_store_t* s);

// All descriptors live on host. Embedded pointers and buffers are on host for _cpu, device for _hip.
typedef struct {
    // cache.zig Layout has separate BF16 K and V [2,cap,256]. Offset both bases to the first row, preserve cap.
    const uint16_t *k, *v;
    uint32_t cap, blocks, record_bytes;
    // [K,V][head=2][token=4][dim=256], BF16 or signed bytes followed by FP16 [2,2,4].
    void* records;
} hkv_qwen_pack_t;
// Finite model inputs. All strides count elements or rows as named. BF16 uses uint16_t bits, FP16 scales LE.
int hkv_qwen_pack_cpu(const hkv_qwen_pack_t* p);
// All HIP calls enqueue only. Use disjoint buffers, keep them live and check completion separately.
int hkv_qwen_pack_hip(const hkv_qwen_pack_t* p, void* hip_stream);

// Use native pooled [B,128] BF16 for M-RoPE. If null, supply raw BF16 [4*B,stride] at first key column.
typedef struct {
    const uint16_t *pooled, *raw;
    // RMS weight [128]. Rotate the first 64 dims at position 4*(first_block+b).
    const float* weight;
    // Split wrapped rawCap(4)=20 first. Fused projection stride 640, key column 512.
    uint32_t stride, first_block, blocks, record_bytes;
    float theta, eps;
    // [B,256] bytes BF16 or [B,132] bytes (128 signed bytes, one FP16 scale, two zero bytes).
    void* records;
} hkv_qwen_index_t;
int hkv_qwen_index_cpu(const hkv_qwen_index_t* p);
int hkv_qwen_index_hip(const hkv_qwen_index_t* p, void* hip_stream);

// mixers.zig attend: iq FP32 [rows,4,128], index records [blocks,index_bytes], scores [rows,blocks].
typedef struct {
    const float* iq;
    // Index INT8 times scale remains FP32. Score calls write every column, including extra masked capacity.
    const void* index;
    // ends[s]=offset+s+1. Only b < ends[s]/4 is complete. Future scores are -infinity.
    uint32_t rows, offset, blocks, index_bytes;
} hkv_qwen_query_t;
int hkv_qwen_scores_cpu(const hkv_qwen_query_t* q, float* scores);
int hkv_qwen_scores_hip(const hkv_qwen_query_t* q, float* scores, void* hip_stream);

// Caller owns separate zero-initialized committed and pending states per epoch, request and layer.
typedef struct {
    uint64_t epoch;
    uint32_t end, refresh_end, count, warm;
    // The working set holds block numbers. Keep corresponding compact KV resident separately for zero-I/O reuse.
    uint32_t blocks[HKV_EXPANDED];
} hkv_qwen_state_t;
typedef struct {
    hkv_qwen_query_t q;
    uint64_t epoch;
    // refresh_interval 0 selects 32, otherwise 16 or 32. Wide stride 4132 fits 1024 blocks + tail + 32 tokens.
    uint32_t mode, refresh_interval, is_spec_verify, id_stride;
    const hkv_qwen_state_t* committed;
    // Select only writes pending and absolute token IDs. Discard pending on reject.
    hkv_qwen_state_t* pending;
    // ids [rows,id_stride], counts [rows]. Exact/spec/long stride 2052, dense >= end. No padding is read.
    int32_t *ids, *counts;
} hkv_qwen_policy_t;

// Scratch is disjoint, 8-byte aligned and stream-private.
uint64_t hkv_qwen_policy_scratch_bytes(const hkv_qwen_policy_t* p);
int hkv_qwen_policy_select_cpu(const hkv_qwen_policy_t* p, void* scratch, uint64_t bytes);
int hkv_qwen_policy_select_hip(const hkv_qwen_policy_t* p, void* scratch, uint64_t bytes, void* hip_stream);
// Commit accepted prefixes in stream order before selecting again. Drain and clear both states on rewind.
int hkv_qwen_policy_commit_cpu(hkv_qwen_state_t* dst, const hkv_qwen_state_t* pending,
                               uint64_t epoch, uint32_t offset, uint32_t rows, uint32_t accepted);
int hkv_qwen_policy_commit_hip(hkv_qwen_state_t* dst, const hkv_qwen_state_t* pending,
                               uint64_t epoch, uint32_t offset, uint32_t rows, uint32_t accepted,
                               int32_t* device_status, void* hip_stream);

// Materialize [unique cold blocks][chronological hot rows][private tail or uncommitted chunk].
typedef struct {
    const void* cold;
    // Expand fetch remap per cold token [rows,id_stride] or pass null to binary search sorted cold_blocks.
    const uint32_t *cold_blocks, *remap;
    uint32_t unique_blocks, record_bytes;
    // Hot K,V [2,hot_cap,256] use absolute position % hot_cap. Set hot_rows=0 to force encoded dense reads.
    const uint16_t *hot_k, *hot_v;
    uint32_t hot_first, hot_rows, hot_cap;
    // Tail K,V [2,tail_rows,256] start at tail_first. Tail wins over hot, hot over cold.
    const uint16_t *tail_k, *tail_v;
    uint32_t tail_first, tail_rows;
    const int32_t *abs_ids, *abs_counts;
    uint32_t rows, offset, id_stride, cap;
    // fn_sparse_attention consumes FP32 q [rows,heads,256] and BF16 K,V [2,cap,256], cap in tokens.
    uint16_t *k, *v;
    // local_ids [rows,id_stride], counts and sparse [rows]. sparse=1 even for fully visible rows.
    int32_t *local_ids, *counts, *sparse, *status;
} hkv_qwen_compact_t;
// Check scalar status after completion, before consuming outputs. A bad ID invalidates the batch.
int hkv_qwen_compact_cpu(const hkv_qwen_compact_t* p);
int hkv_qwen_compact_hip(const hkv_qwen_compact_t* p, void* hip_stream);

#ifdef __cplusplus
}
#endif
#endif
