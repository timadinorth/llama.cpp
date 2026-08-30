#pragma once

#include "llama-ext.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_ubatch;
class llm_graph_result;

class llama_moe_profile_state {
public:
    explicit llama_moe_profile_state(const llama_moe_profile_params & params);

    bool set_batch_meta(const llama_moe_profile_token_meta * tokens, uint32_t n_tokens);
    bool begin_batch(uint32_t n_tokens);
    void end_batch();

    bool capture(
            ggml_backend_sched_t sched,
            const llm_graph_result & result,
            const llama_ubatch & ubatch);

    bool capture_weights() const;
    const std::string & error() const;
    llama_moe_profile_perf_data perf() const;

private:
    struct owned_token_meta {
        uint64_t physical_token_id = 0;
        int32_t position = 0;
        llama_moe_profile_phase phase = LLAMA_MOE_PROFILE_PHASE_OTHER;
        std::vector<llama_seq_id> seq_ids;
        std::vector<uint64_t> request_instance_ids;
    };

    enum class staging_state {
        free,
        in_flight,
        ready,
    };

    struct staging_buffer {
        staging_state state = staging_state::free;
        std::vector<llama_moe_profile_token_meta> tokens;
        std::vector<std::vector<llama_seq_id>> token_seq_ids;
        std::vector<std::vector<uint64_t>> token_request_ids;
        std::vector<uint32_t> token_ordinals;
        std::vector<uint32_t> selected_expert_ids;
        std::vector<float> dispatch_weights;
        std::vector<llama_moe_profile_route_data> routes;
    };

    staging_buffer * acquire_staging();
    bool stage_tokens(staging_buffer & staging, const llama_ubatch & ubatch);
    void update_memory_peak();

    llama_moe_profile_params params_;
    std::vector<owned_token_meta> pending_tokens_;
    std::vector<staging_buffer> staging_;
    std::string error_;
    llama_moe_profile_perf_data perf_ = {};
    uint64_t next_graph_execution_id_ = 0;
    uint64_t next_ubatch_id_ = 0;
    uint64_t next_physical_token_id_ = 0;
    bool pending_set_ = false;
    bool batch_active_ = false;
};
