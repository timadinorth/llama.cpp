#include "llama-moe-profile.h"

#include "llama-batch.h"
#include "llama-graph.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

llama_moe_profile_state::llama_moe_profile_state(const llama_moe_profile_params & params) : params_(params) {
    if (params_.callback == nullptr) {
        throw std::invalid_argument("MoE profile callback is required");
    }
    if (params_.staging_buffer_count < 2) {
        throw std::invalid_argument("MoE profiler requires at least two staging buffers");
    }
    staging_.resize(params_.staging_buffer_count);
    next_graph_execution_id_ = params_.initial_graph_execution_id;
    next_ubatch_id_ = params_.initial_ubatch_id;
}

bool llama_moe_profile_state::set_batch_meta(
        const llama_moe_profile_token_meta * tokens,
        uint32_t n_tokens) {
    if (batch_active_ || pending_set_ || (n_tokens > 0 && tokens == nullptr)) {
        error_ = "MoE batch metadata was set out of sequence";
        return false;
    }
    pending_tokens_.clear();
    pending_tokens_.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_moe_profile_token_meta & source = tokens[i];
        if ((source.n_seq_ids > 0 && source.seq_ids == nullptr) ||
                (source.n_request_instance_ids > 0 && source.request_instance_ids == nullptr)) {
            error_ = "MoE batch metadata contains a null span";
            pending_tokens_.clear();
            return false;
        }
        owned_token_meta token;
        token.physical_token_id = source.physical_token_id;
        token.position = source.position;
        token.phase = source.phase;
        if (source.n_seq_ids > 0) {
            token.seq_ids.assign(source.seq_ids, source.seq_ids + source.n_seq_ids);
        }
        if (source.n_request_instance_ids > 0) {
            token.request_instance_ids.assign(
                    source.request_instance_ids,
                    source.request_instance_ids + source.n_request_instance_ids);
        }
        pending_tokens_.push_back(std::move(token));
    }
    update_memory_peak();
    pending_set_ = true;
    error_.clear();
    return true;
}

bool llama_moe_profile_state::begin_batch(uint32_t n_tokens) {
    if (batch_active_) {
        error_ = "MoE profiler batch lifecycle overlap";
        return false;
    }
    if (!pending_set_) {
        error_ = "MoE profiler metadata is required before every profiled batch";
        return false;
    }
    if (pending_tokens_.size() != n_tokens) {
        error_ = "MoE metadata count does not match the logical batch";
        pending_tokens_.clear();
        pending_set_ = false;
        return false;
    }
    batch_active_ = true;
    error_.clear();
    return true;
}

void llama_moe_profile_state::end_batch() {
    pending_tokens_.clear();
    pending_set_ = false;
    batch_active_ = false;
}

bool llama_moe_profile_state::capture_weights() const {
    return params_.capture_dispatch_weights;
}

const std::string & llama_moe_profile_state::error() const {
    return error_;
}

llama_moe_profile_perf_data llama_moe_profile_state::perf() const {
    return perf_;
}

llama_moe_profile_state::staging_buffer * llama_moe_profile_state::acquire_staging() {
    for (staging_buffer & staging : staging_) {
        if (staging.state == staging_state::free) {
            staging.state = staging_state::in_flight;
            return &staging;
        }
    }
    error_ = "MoE profiler staging pool is exhausted";
    return nullptr;
}

bool llama_moe_profile_state::stage_tokens(staging_buffer & staging, const llama_ubatch & ubatch) {
    staging.tokens.resize(ubatch.n_tokens);
    staging.token_seq_ids.resize(ubatch.n_tokens);
    staging.token_request_ids.resize(ubatch.n_tokens);

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const owned_token_meta * supplied = nullptr;
        if (pending_set_) {
            if (ubatch.source_idx == nullptr || ubatch.source_idx[i] < 0 ||
                    size_t(ubatch.source_idx[i]) >= pending_tokens_.size()) {
                error_ = "MoE ubatch has no valid logical-batch index mapping";
                return false;
            }
            supplied = &pending_tokens_[ubatch.source_idx[i]];
            if (supplied->position != ubatch.pos[i] ||
                    supplied->seq_ids.size() != size_t(ubatch.n_seq_id[i]) ||
                    !std::equal(supplied->seq_ids.begin(), supplied->seq_ids.end(), ubatch.seq_id[i])) {
                error_ = "MoE ubatch token metadata does not match the submitted batch";
                return false;
            }
        }

        std::vector<llama_seq_id> & seq_ids = staging.token_seq_ids[i];
        std::vector<uint64_t> & request_ids = staging.token_request_ids[i];
        if (supplied != nullptr) {
            seq_ids = supplied->seq_ids;
            request_ids = supplied->request_instance_ids;
        } else {
            seq_ids.assign(ubatch.seq_id[i], ubatch.seq_id[i] + ubatch.n_seq_id[i]);
            request_ids.clear();
        }

        staging.tokens[i] = {
            supplied != nullptr ? supplied->physical_token_id : next_physical_token_id_++,
            ubatch.pos[i],
            supplied != nullptr ? supplied->phase : LLAMA_MOE_PROFILE_PHASE_OTHER,
            seq_ids.data(),
            uint32_t(seq_ids.size()),
            request_ids.data(),
            uint32_t(request_ids.size()),
        };
    }
    return true;
}

void llama_moe_profile_state::update_memory_peak() {
    uint64_t bytes = uint64_t(pending_tokens_.capacity()) * sizeof(owned_token_meta) +
            uint64_t(staging_.capacity()) * sizeof(staging_buffer);
    for (const owned_token_meta & token : pending_tokens_) {
        bytes += uint64_t(token.seq_ids.capacity()) * sizeof(llama_seq_id);
        bytes += uint64_t(token.request_instance_ids.capacity()) * sizeof(uint64_t);
    }
    for (const staging_buffer & staging : staging_) {
        bytes += uint64_t(staging.tokens.capacity()) * sizeof(llama_moe_profile_token_meta);
        bytes += uint64_t(staging.token_seq_ids.capacity()) * sizeof(std::vector<llama_seq_id>);
        bytes += uint64_t(staging.token_request_ids.capacity()) * sizeof(std::vector<uint64_t>);
        bytes += uint64_t(staging.token_ordinals.capacity()) * sizeof(uint32_t);
        bytes += uint64_t(staging.selected_expert_ids.capacity()) * sizeof(uint32_t);
        bytes += uint64_t(staging.dispatch_weights.capacity()) * sizeof(float);
        bytes += uint64_t(staging.routes.capacity()) * sizeof(llama_moe_profile_route_data);
        for (const std::vector<llama_seq_id> & seq_ids : staging.token_seq_ids) {
            bytes += uint64_t(seq_ids.capacity()) * sizeof(llama_seq_id);
        }
        for (const std::vector<uint64_t> & request_ids : staging.token_request_ids) {
            bytes += uint64_t(request_ids.capacity()) * sizeof(uint64_t);
        }
    }
    perf_.staging_ordinary_ram_peak_bytes = std::max(perf_.staging_ordinary_ram_peak_bytes, bytes);
}

bool llama_moe_profile_state::capture(
        ggml_backend_sched_t sched,
        const llm_graph_result & result,
        const llama_ubatch & ubatch) {
    const uint64_t graph_execution_id = next_graph_execution_id_++;
    const uint64_t ubatch_id = next_ubatch_id_++;
    perf_.graph_execution_count++;

    const std::vector<llm_moe_route_output> & outputs = result.get_moe_route_outputs();
    if (outputs.empty()) {
        return true;
    }

    staging_buffer * staging = acquire_staging();
    if (staging == nullptr) {
        return false;
    }
    struct release_guard {
        staging_buffer * staging;
        ~release_guard() { staging->state = staging_state::free; }
    } release {staging};

    const auto started = std::chrono::steady_clock::now();
    try {
        if (!stage_tokens(*staging, ubatch)) {
            return false;
        }

        size_t n_ids = 0;
        size_t n_weights = 0;
        size_t n_route_tokens = 0;
        std::vector<const llm_moe_route_output *> active_outputs;
        for (const llm_moe_route_output & output : outputs) {
            if (std::any_of(active_outputs.begin(), active_outputs.end(), [&](const llm_moe_route_output * prior) {
                    return prior->layer_id == output.layer_id;
                })) {
                throw std::runtime_error(
                        "multiple routed expert namespaces in one layer are unsupported by profile schema v1");
            }
            const int64_t route_tokens = output.selected_experts->ne[1];
            if (output.selected_experts->type != GGML_TYPE_I32 ||
                    output.selected_experts->ne[0] != output.n_expert_used ||
                    route_tokens < 0 || route_tokens > ubatch.n_tokens ||
                    output.selected_experts->ne[2] != 1 || output.selected_experts->ne[3] != 1) {
                throw std::runtime_error(
                        "unexpected selected expert tensor: type=" +
                        std::string(ggml_type_name(output.selected_experts->type)) +
                        ", ubatch_tokens=" + std::to_string(ubatch.n_tokens) +
                        ", top_k=" + std::to_string(output.n_expert_used) +
                        ", layer=" + std::to_string(output.layer_id) +
                        ", ne=[" + std::to_string(output.selected_experts->ne[0]) +
                        "," + std::to_string(output.selected_experts->ne[1]) +
                        "," + std::to_string(output.selected_experts->ne[2]) +
                        "," + std::to_string(output.selected_experts->ne[3]) + "]");
            }
            if (route_tokens == 0) {
                continue;
            }
            const size_t count = size_t(route_tokens) * output.n_expert_used;
            n_ids += count;
            n_route_tokens += route_tokens;
            active_outputs.push_back(&output);
            if (output.dispatch_weights != nullptr) {
                if (ggml_nelements(output.dispatch_weights) != int64_t(count)) {
                    throw std::runtime_error("dispatch weight shape does not match selected experts");
                }
                n_weights += count;
            }
        }
        if (active_outputs.empty()) {
            return true;
        }
        staging->selected_expert_ids.resize(n_ids);
        staging->dispatch_weights.resize(n_weights);
        staging->token_ordinals.resize(n_route_tokens);
        staging->routes.clear();
        staging->routes.reserve(active_outputs.size());
        update_memory_peak();

        ggml_tensor * packed_experts = result.get_moe_packed_experts();
        ggml_tensor * packed_weights = result.get_moe_packed_weights();
        if (packed_experts == nullptr || packed_experts->type != GGML_TYPE_I32 ||
                ggml_nelements(packed_experts) != int64_t(n_ids)) {
            throw std::runtime_error("packed selected expert tensor does not match route descriptors");
        }
        if ((n_weights == 0) != (packed_weights == nullptr) ||
                (packed_weights != nullptr && (packed_weights->type != GGML_TYPE_F32 ||
                ggml_nelements(packed_weights) != int64_t(n_weights)))) {
            throw std::runtime_error("packed dispatch weight tensor does not match route descriptors");
        }

        // Portable fallback: all layer outputs are packed on-device, then protected by one boundary.
        ggml_backend_sched_synchronize(sched);
        perf_.synchronization_count++;
        ggml_backend_tensor_get(
                packed_experts, staging->selected_expert_ids.data(), 0, n_ids * sizeof(uint32_t));
        perf_.d2h_bytes += n_ids * sizeof(uint32_t);
        if (packed_weights != nullptr) {
            ggml_backend_tensor_get(
                    packed_weights, staging->dispatch_weights.data(), 0, n_weights * sizeof(float));
            perf_.d2h_bytes += n_weights * sizeof(float);
        }

        size_t id_offset = 0;
        size_t weight_offset = 0;
        size_t token_offset = 0;
        for (const llm_moe_route_output * output_ptr : active_outputs) {
            const llm_moe_route_output & output = *output_ptr;
            const uint32_t route_tokens = output.selected_experts->ne[1];
            const size_t count = size_t(route_tokens) * output.n_expert_used;
            uint32_t mapped_tokens = 0;
            if (route_tokens == ubatch.n_tokens) {
                for (uint32_t i = 0; i < route_tokens; ++i) {
                    staging->token_ordinals[token_offset + mapped_tokens++] = i;
                }
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    if (ubatch.output[i]) {
                        if (mapped_tokens >= route_tokens) {
                            throw std::runtime_error("MoE route has fewer tokens than the ubatch output mapping");
                        }
                        staging->token_ordinals[token_offset + mapped_tokens++] = i;
                    }
                }
                if (mapped_tokens != route_tokens) {
                    throw std::runtime_error("MoE route token count does not match the ubatch output mapping");
                }
            }
            for (size_t i = 0; i < count; ++i) {
                if (staging->selected_expert_ids[id_offset + i] >= uint32_t(output.n_expert)) {
                    throw std::runtime_error("selected expert ID is out of range");
                }
            }

            const float * weights_ptr = output.dispatch_weights != nullptr ?
                    staging->dispatch_weights.data() + weight_offset : nullptr;

            staging->routes.push_back({
                output.layer_id,
                int32_t(route_tokens),
                output.n_expert,
                output.n_expert_used,
                staging->token_ordinals.data() + token_offset,
                staging->selected_expert_ids.data() + id_offset,
                weights_ptr,
            });
            token_offset += route_tokens;
            id_offset += count;
            if (output.dispatch_weights != nullptr) {
                weight_offset += count;
            }
        }

        staging->state = staging_state::ready;
        const llama_moe_profile_ubatch_frame frame {
            graph_execution_id,
            ubatch_id,
            params_.model_context_id,
            staging->tokens.data(),
            uint32_t(staging->tokens.size()),
            staging->routes.data(),
            uint32_t(staging->routes.size()),
        };
        if (!params_.callback(&frame, params_.user_data)) {
            error_ = "MoE profile callback rejected a frame";
            return false;
        }
    } catch (const std::exception & exception) {
        error_ = exception.what();
        return false;
    }

    perf_.capture_time_us += std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
    return true;
}
