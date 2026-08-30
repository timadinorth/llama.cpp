#pragma once

#include "common.h"
#include "json.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace server_moe_profile {

using json = common_json;

constexpr int SCHEMA_VERSION = 1;
constexpr const char * SCHEMA_NAME = "llama.cpp.moe-routing-profile";

enum class phase : uint8_t {
    prefill,
    target_decode,
    target_verify,
    draft_decode,
    other,
};

const char * phase_name(phase value);
phase phase_from_name(const std::string & value);

struct token_meta {
    uint64_t physical_token_id = 0;
    int32_t position = 0;
    phase execution_phase = phase::other;
    std::vector<int32_t> seq_ids;
    std::vector<uint64_t> request_instance_ids;
};

struct ubatch_record {
    uint64_t graph_execution_id = 0;
    uint64_t ubatch_id = 0;
    uint64_t model_context_id = 0;
    std::vector<token_meta> tokens;
};

struct routes_record {
    uint64_t graph_execution_id = 0;
    uint64_t ubatch_id = 0;
    uint64_t model_context_id = 0;
    int32_t layer_id = 0;
    int32_t n_tokens = 0;
    int32_t n_expert = 0;
    int32_t top_k = 0;
    bool distinct_top_k = true;
    std::vector<uint32_t> token_ordinals;
    std::vector<uint32_t> selected_expert_ids;
    std::vector<float> dispatch_weights;
};

struct workload_labels {
    std::string workload_id;
    std::string repository_id_hash;
    std::string language;
    std::string task_type;
    std::string security_phase;
    std::string dataset_split;
    int32_t conversation_turn_index = -1;
    std::string harness_version;
};

struct request_begin_record {
    uint64_t request_instance_id = 0;
    std::string request_id;
    int64_t task_id = -1;
    int32_t slot_id = -1;
    workload_labels labels;
};

struct request_end_record {
    uint64_t request_instance_id = 0;
    std::string status;
    uint64_t prompt_tokens_total = 0;
    uint64_t prompt_tokens_cached = 0;
    uint64_t prompt_tokens_evaluated = 0;
    uint64_t target_decode_tokens_executed = 0;
    uint64_t target_verify_tokens_executed = 0;
    uint64_t draft_tokens_executed = 0;
    uint64_t output_tokens_accepted = 0;
    uint64_t speculative_tokens_rejected = 0;
};

json to_json(const ubatch_record & record);
json to_json(const routes_record & record);
json to_json(const request_begin_record & record);
json to_json(const request_end_record & record);

void validate_routes_record(const routes_record & record);
void validate_routes_json(const json & record);

struct reduction_key {
    uint64_t model_context_id = 0;
    phase execution_phase = phase::other;
    int32_t layer_id = 0;

    bool operator<(const reduction_key & other) const;
};

struct dense_counts {
    std::vector<uint64_t> route_count;
    std::vector<double> dispatch_weight_sum;
    std::vector<uint64_t> access_group_presence_count;
    bool has_dispatch_weights = false;
};

class reducer {
public:
    void consume(const json & record);
    json physical_summary_json() const;
    json request_summary_json(uint64_t request_instance_id) const;
    uint64_t physical_assignment_count() const;
    uint64_t logical_attributed_assignment_count() const;

private:
    struct ubatch_key {
        uint64_t graph_execution_id;
        uint64_t ubatch_id;
        uint64_t model_context_id;

        bool operator<(const ubatch_key & other) const;
    };

    std::map<ubatch_key, std::vector<token_meta>> ubatches_;
    std::map<reduction_key, dense_counts> physical_;
    std::map<uint64_t, std::map<reduction_key, dense_counts>> logical_;
    std::map<std::pair<uint64_t, int32_t>, std::vector<uint64_t>> physical_access_groups_;
    std::map<std::pair<uint64_t, int32_t>, uint64_t> physical_access_group_count_;
    uint64_t physical_assignment_count_ = 0;
    uint64_t logical_attributed_assignment_count_ = 0;
};

struct read_result {
    std::vector<json> records;
    bool incomplete = false;
    uint64_t corrupt_record_count = 0;
};

read_result read_jsonl_recover(const std::string & path);
read_result read_cbor_sequence_recover(const std::string & path);

struct writer_stats {
    uint64_t written_record_count = 0;
    uint64_t dropped_record_count = 0;
    uint64_t summary_bytes = 0;
    uint64_t trace_bytes = 0;
    uint64_t queue_high_water_bytes = 0;
    uint64_t writer_time_us = 0;
    bool cache_replay_eligible = true;
    bool incomplete = true;
};

struct core_perf_snapshot {
    uint64_t graph_execution_count = 0;
    uint64_t synchronization_count = 0;
    uint64_t d2h_bytes = 0;
    uint64_t capture_time_us = 0;
    uint64_t staging_ordinary_ram_peak_bytes = 0;
};

struct request_registration {
    uint64_t request_instance_id = 0;
    common_moe_profile_mode effective_mode = COMMON_MOE_PROFILE_MODE_OFF;
    bool sampled_for_trace = false;
};

class writer {
public:
    writer(const common_params_moe_profile & params, const std::string & run_id);
    ~writer();

    writer(const writer &) = delete;
    writer & operator=(const writer &) = delete;

    void start(json run_begin);
    bool submit(json record);
    void invalidate_cache_replay();
    writer_stats close(json run_end);

    const std::string & summary_path() const;
    const std::string & trace_path() const;

private:
    class impl;
    std::unique_ptr<impl> impl_;
};

class runtime {
public:
    runtime(const common_params_moe_profile & params, json run_begin);
    ~runtime();

    runtime(const runtime &) = delete;
    runtime & operator=(const runtime &) = delete;

    bool configure_context(llama_context * ctx, uint64_t model_context_id);
    request_registration begin_request(request_begin_record record, common_moe_profile_mode requested_mode);
    void end_request(request_end_record record);
    bool set_batch_meta(llama_context * ctx, std::vector<token_meta> tokens);
    void record_context_perf(uint64_t model_context_id, const core_perf_snapshot & perf);
    void close(const std::string & status);

    uint64_t next_physical_token_id();
    bool enabled() const;
    const std::string & summary_path() const;
    const std::string & trace_path() const;

private:
    class impl;
    std::unique_ptr<impl> impl_;
};

} // namespace server_moe_profile
