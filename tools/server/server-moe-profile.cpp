#include "server-moe-profile.h"

#include "ggml.h"
#include "hash/hash.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace server_moe_profile {

namespace {

uint64_t monotonic_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool valid_run_id(const std::string & value) {
    return !value.empty() && std::all_of(value.begin(), value.end(), [](unsigned char ch) {
        return std::isalnum(ch) || ch == '-' || ch == '_';
    });
}

std::vector<uint8_t> hex_to_bytes(const std::string & value) {
    if (value.size() % 2 != 0) {
        throw std::runtime_error("invalid hexadecimal digest");
    }
    auto nibble = [](char ch) -> uint8_t {
        if (ch >= '0' && ch <= '9') {
            return ch - '0';
        }
        if (ch >= 'a' && ch <= 'f') {
            return ch - 'a' + 10;
        }
        if (ch >= 'A' && ch <= 'F') {
            return ch - 'A' + 10;
        }
        throw std::runtime_error("invalid hexadecimal digest");
    };
    std::vector<uint8_t> result(value.size() / 2);
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = uint8_t((nibble(value[2 * i]) << 4) | nibble(value[2 * i + 1]));
    }
    return result;
}

std::string rolling_hash(const std::string & previous, const uint8_t * data, size_t size) {
    std::vector<uint8_t> input;
    if (!previous.empty()) {
        input = hex_to_bytes(previous);
    }
    input.insert(input.end(), data, data + size);
    return hash_sha256_hex(input.data(), input.size());
}

std::string rolling_hash(const std::string & previous, const std::string & data) {
    return rolling_hash(previous, reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

void write_u64_le(std::ostream & output, uint64_t value) {
    std::array<uint8_t, 8> encoded;
    for (size_t i = 0; i < encoded.size(); ++i) {
        encoded[i] = uint8_t(value >> (8 * i));
    }
    output.write(reinterpret_cast<const char *>(encoded.data()), encoded.size());
}

void append_u16_le(std::vector<uint8_t> & output, uint16_t value) {
    output.push_back(uint8_t(value));
    output.push_back(uint8_t(value >> 8));
}

void append_u32_le(std::vector<uint8_t> & output, uint32_t value) {
    output.push_back(uint8_t(value));
    output.push_back(uint8_t(value >> 8));
    output.push_back(uint8_t(value >> 16));
    output.push_back(uint8_t(value >> 24));
}

uint16_t load_u16_le(const uint8_t * data) {
    return uint16_t(data[0]) | uint16_t(data[1]) << 8;
}

uint32_t load_u32_le(const uint8_t * data) {
    return uint32_t(data[0]) | uint32_t(data[1]) << 8 |
           uint32_t(data[2]) << 16 | uint32_t(data[3]) << 24;
}

json compact_routes_for_cbor(json record) {
    if (record.value("record_type", "") != "routes") {
        return record;
    }
    validate_routes_json(record);
    const int32_t n_expert = record.at("n_expert").get<int32_t>();
    const std::vector<uint32_t> ids = record.at("selected_expert_ids").get<std::vector<uint32_t>>();
    std::vector<uint8_t> encoded_ids;
    if (n_expert <= std::numeric_limits<uint16_t>::max()) {
        encoded_ids.reserve(ids.size() * sizeof(uint16_t));
        for (uint32_t id : ids) {
            append_u16_le(encoded_ids, uint16_t(id));
        }
        record["selected_expert_ids_encoding"] = "u16le";
    } else {
        encoded_ids.reserve(ids.size() * sizeof(uint32_t));
        for (uint32_t id : ids) {
            append_u32_le(encoded_ids, id);
        }
        record["selected_expert_ids_encoding"] = "u32le";
    }
    record["selected_expert_ids"] = json::binary(encoded_ids);

    if (record.contains("dispatch_weights")) {
        const std::vector<float> weights = record.at("dispatch_weights").get<std::vector<float>>();
        std::vector<uint8_t> encoded_weights;
        const bool fits_fp16 = std::all_of(weights.begin(), weights.end(), [](float value) {
            return std::abs(value) <= 65504.0f;
        });
        if (fits_fp16) {
            encoded_weights.reserve(weights.size() * sizeof(ggml_fp16_t));
            for (float weight : weights) {
                const ggml_fp16_t fp16 = ggml_fp32_to_fp16(weight);
                uint16_t bits;
                static_assert(sizeof(bits) == sizeof(fp16), "unexpected ggml_fp16_t size");
                std::memcpy(&bits, &fp16, sizeof(bits));
                append_u16_le(encoded_weights, bits);
            }
            record["dispatch_weights_encoding"] = "f16le";
        } else {
            encoded_weights.reserve(weights.size() * sizeof(float));
            for (float weight : weights) {
                uint32_t bits;
                static_assert(sizeof(bits) == sizeof(weight), "unexpected float size");
                std::memcpy(&bits, &weight, sizeof(bits));
                append_u32_le(encoded_weights, bits);
            }
            record["dispatch_weights_encoding"] = "f32le";
        }
        record["dispatch_weights"] = json::binary(encoded_weights);
    }
    return record;
}

void expand_compact_routes(json & record) {
    if (record.value("record_type", "") != "routes") {
        return;
    }
    if (record.at("selected_expert_ids").is_binary()) {
        const std::vector<uint8_t> bytes = record.at("selected_expert_ids").get_binary();
        const std::string encoding = record.at("selected_expert_ids_encoding").get<std::string>();
        const size_t width = encoding == "u16le" ? 2 : encoding == "u32le" ? 4 : 0;
        if (width == 0 || bytes.size() % width != 0) {
            throw std::runtime_error("invalid compact selected expert encoding");
        }
        std::vector<uint32_t> ids(bytes.size() / width);
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i] = width == 2 ? load_u16_le(bytes.data() + i * width) : load_u32_le(bytes.data() + i * width);
        }
        record["selected_expert_ids"] = ids;
    }
    if (record.contains("dispatch_weights") && record.at("dispatch_weights").is_binary()) {
        const std::vector<uint8_t> bytes = record.at("dispatch_weights").get_binary();
        const std::string encoding = record.at("dispatch_weights_encoding").get<std::string>();
        const size_t width = encoding == "f16le" ? 2 : encoding == "f32le" ? 4 : 0;
        if (width == 0 || bytes.size() % width != 0) {
            throw std::runtime_error("invalid compact dispatch weight encoding");
        }
        std::vector<float> weights(bytes.size() / width);
        for (size_t i = 0; i < weights.size(); ++i) {
            if (width == 2) {
                const uint16_t bits = load_u16_le(bytes.data() + i * width);
                ggml_fp16_t fp16;
                std::memcpy(&fp16, &bits, sizeof(fp16));
                weights[i] = ggml_fp16_to_fp32(fp16);
            } else {
                const uint32_t bits = load_u32_le(bytes.data() + i * width);
                std::memcpy(&weights[i], &bits, sizeof(bits));
            }
        }
        record["dispatch_weights"] = weights;
    }
}

bool read_u64_le(std::istream & input, uint64_t & value) {
    std::array<uint8_t, 8> encoded;
    input.read(reinterpret_cast<char *>(encoded.data()), encoded.size());
    if (input.gcount() == 0) {
        return false;
    }
    if (input.gcount() != static_cast<std::streamsize>(encoded.size())) {
        throw std::runtime_error("truncated length prefix");
    }
    value = 0;
    for (size_t i = 0; i < encoded.size(); ++i) {
        value |= uint64_t(encoded[i]) << (8 * i);
    }
    return true;
}

token_meta token_from_json(const json & value) {
    token_meta result;
    result.physical_token_id = value.at("physical_token_id").get<uint64_t>();
    result.position = value.at("position").get<int32_t>();
    result.execution_phase = phase_from_name(value.at("phase").get<std::string>());
    result.seq_ids = value.at("seq_ids").get<std::vector<int32_t>>();
    result.request_instance_ids = value.at("request_instance_ids").get<std::vector<uint64_t>>();
    return result;
}

json dense_counts_json(const reduction_key & key, const dense_counts & counts) {
    json result {
        {"model_context_id", key.model_context_id},
        {"phase", phase_name(key.execution_phase)},
        {"layer_id", key.layer_id},
        {"physical_route_count", counts.route_count},
        {"access_group_presence_count", counts.access_group_presence_count},
    };
    if (counts.has_dispatch_weights) {
        result["physical_dispatch_weight_sum"] = counts.dispatch_weight_sum;
    }
    return result;
}

void ensure_dense(dense_counts & counts, size_t size) {
    if (counts.route_count.empty()) {
        counts.route_count.resize(size);
        counts.dispatch_weight_sum.resize(size);
        counts.access_group_presence_count.resize(size);
    } else if (counts.route_count.size() != size) {
        throw std::runtime_error("n_expert changed for an existing model/layer summary");
    }
}

void add_envelope(json & record, const char * record_type) {
    record["schema_version"] = SCHEMA_VERSION;
    record["record_type"] = record_type;
}

} // namespace

const char * phase_name(phase value) {
    switch (value) {
        case phase::prefill:       return "prefill";
        case phase::target_decode: return "target_decode";
        case phase::target_verify: return "target_verify";
        case phase::draft_decode:  return "draft_decode";
        case phase::other:         return "other";
    }
    return "other";
}

phase phase_from_name(const std::string & value) {
    if (value == "prefill") {
        return phase::prefill;
    }
    if (value == "target_decode") {
        return phase::target_decode;
    }
    if (value == "target_verify") {
        return phase::target_verify;
    }
    if (value == "draft_decode") {
        return phase::draft_decode;
    }
    if (value == "other") {
        return phase::other;
    }
    throw std::runtime_error("unknown MoE execution phase: " + value);
}

json to_json(const ubatch_record & record) {
    json tokens = json::array();
    for (const token_meta & token : record.tokens) {
        tokens.push_back({
            {"physical_token_id", token.physical_token_id},
            {"position", token.position},
            {"phase", phase_name(token.execution_phase)},
            {"seq_ids", token.seq_ids},
            {"request_instance_ids", token.request_instance_ids},
        });
    }
    json result {
        {"graph_execution_id", record.graph_execution_id},
        {"ubatch_id", record.ubatch_id},
        {"model_context_id", record.model_context_id},
        {"tokens", std::move(tokens)},
    };
    add_envelope(result, "ubatch");
    return result;
}

json to_json(const routes_record & record) {
    validate_routes_record(record);
    json result {
        {"graph_execution_id", record.graph_execution_id},
        {"ubatch_id", record.ubatch_id},
        {"model_context_id", record.model_context_id},
        {"layer_id", record.layer_id},
        {"n_tokens", record.n_tokens},
        {"n_expert", record.n_expert},
        {"top_k", record.top_k},
        {"layout", "token_major_rank_minor"},
        {"distinct_top_k", record.distinct_top_k},
        {"token_ordinals", record.token_ordinals},
        {"selected_expert_ids", record.selected_expert_ids},
    };
    if (!record.dispatch_weights.empty()) {
        result["dispatch_weights"] = record.dispatch_weights;
    }
    add_envelope(result, "routes");
    return result;
}

json to_json(const request_begin_record & record) {
    json labels = json::object();
    auto add_label = [&](const char * name, const std::string & value) {
        if (!value.empty()) {
            labels[name] = value;
        }
    };
    add_label("workload_id", record.labels.workload_id);
    add_label("repository_id_hash", record.labels.repository_id_hash);
    add_label("language", record.labels.language);
    add_label("task_type", record.labels.task_type);
    add_label("security_phase", record.labels.security_phase);
    add_label("dataset_split", record.labels.dataset_split);
    add_label("harness_version", record.labels.harness_version);
    if (record.labels.conversation_turn_index >= 0) {
        labels["conversation_turn_index"] = record.labels.conversation_turn_index;
    }

    json result {
        {"request_instance_id", record.request_instance_id},
        {"request_id", record.request_id},
        {"task_id", record.task_id},
        {"slot_id", record.slot_id},
        {"workload_labels", std::move(labels)},
    };
    add_envelope(result, "request_begin");
    return result;
}

json to_json(const request_end_record & record) {
    json result {
        {"request_instance_id", record.request_instance_id},
        {"status", record.status},
        {"prompt_tokens_total", record.prompt_tokens_total},
        {"prompt_tokens_cached", record.prompt_tokens_cached},
        {"prompt_tokens_evaluated", record.prompt_tokens_evaluated},
        {"target_decode_tokens_executed", record.target_decode_tokens_executed},
        {"target_verify_tokens_executed", record.target_verify_tokens_executed},
        {"draft_tokens_executed", record.draft_tokens_executed},
        {"output_tokens_accepted", record.output_tokens_accepted},
        {"speculative_tokens_rejected", record.speculative_tokens_rejected},
    };
    add_envelope(result, "request_end");
    return result;
}

void validate_routes_record(const routes_record & record) {
    if (record.n_tokens < 0 || record.n_expert <= 0 || record.top_k <= 0 || record.top_k > record.n_expert) {
        throw std::runtime_error("invalid routes shape");
    }
    const size_t expected = size_t(record.n_tokens) * size_t(record.top_k);
    if (!record.token_ordinals.empty() && record.token_ordinals.size() != size_t(record.n_tokens)) {
        throw std::runtime_error("route token ordinal count does not match n_tokens");
    }
    if (!record.token_ordinals.empty()) {
        const std::set<uint32_t> ordinals(record.token_ordinals.begin(), record.token_ordinals.end());
        if (ordinals.size() != record.token_ordinals.size()) {
            throw std::runtime_error("duplicate route token ordinal");
        }
    }
    if (record.selected_expert_ids.size() != expected) {
        throw std::runtime_error("selected expert count does not match n_tokens * top_k");
    }
    if (!record.dispatch_weights.empty() && record.dispatch_weights.size() != expected) {
        throw std::runtime_error("dispatch weight count does not match n_tokens * top_k");
    }
    for (int32_t token = 0; token < record.n_tokens; ++token) {
        std::set<uint32_t> selected;
        for (int32_t rank = 0; rank < record.top_k; ++rank) {
            const size_t index = size_t(token) * record.top_k + rank;
            const uint32_t expert = record.selected_expert_ids[index];
            if (expert >= uint32_t(record.n_expert)) {
                throw std::runtime_error("selected expert ID is out of range");
            }
            if (record.distinct_top_k && !selected.insert(expert).second) {
                throw std::runtime_error("duplicate expert ID in distinct top-k route");
            }
            if (!record.dispatch_weights.empty() && !std::isfinite(record.dispatch_weights[index])) {
                throw std::runtime_error("dispatch weight is not finite");
            }
        }
    }
}

void validate_routes_json(const json & record) {
    routes_record typed;
    typed.graph_execution_id = record.at("graph_execution_id").get<uint64_t>();
    typed.ubatch_id = record.at("ubatch_id").get<uint64_t>();
    typed.model_context_id = record.at("model_context_id").get<uint64_t>();
    typed.layer_id = record.at("layer_id").get<int32_t>();
    typed.n_tokens = record.at("n_tokens").get<int32_t>();
    typed.n_expert = record.at("n_expert").get<int32_t>();
    typed.top_k = record.at("top_k").get<int32_t>();
    typed.distinct_top_k = record.value("distinct_top_k", true);
    if (record.contains("token_ordinals")) {
        typed.token_ordinals = record.at("token_ordinals").get<std::vector<uint32_t>>();
    }
    typed.selected_expert_ids = record.at("selected_expert_ids").get<std::vector<uint32_t>>();
    if (record.contains("dispatch_weights")) {
        typed.dispatch_weights = record.at("dispatch_weights").get<std::vector<float>>();
    }
    validate_routes_record(typed);
}

bool reduction_key::operator<(const reduction_key & other) const {
    return std::tie(model_context_id, execution_phase, layer_id) <
           std::tie(other.model_context_id, other.execution_phase, other.layer_id);
}

bool reducer::ubatch_key::operator<(const ubatch_key & other) const {
    return std::tie(graph_execution_id, ubatch_id, model_context_id) <
           std::tie(other.graph_execution_id, other.ubatch_id, other.model_context_id);
}

void reducer::consume(const json & record) {
    const std::string type = record.at("record_type").get<std::string>();
    if (type == "ubatch") {
        ubatch_key key {
            record.at("graph_execution_id").get<uint64_t>(),
            record.at("ubatch_id").get<uint64_t>(),
            record.at("model_context_id").get<uint64_t>(),
        };
        std::vector<token_meta> tokens;
        for (const json & token : record.at("tokens")) {
            tokens.push_back(token_from_json(token));
        }
        if (!ubatches_.emplace(key, std::move(tokens)).second) {
            throw std::runtime_error("duplicate ubatch record");
        }
        return;
    }
    if (type != "routes") {
        return;
    }

    validate_routes_json(record);
    const int32_t n_tokens = record.at("n_tokens").get<int32_t>();
    const int32_t n_expert = record.at("n_expert").get<int32_t>();
    const int32_t top_k = record.at("top_k").get<int32_t>();
    const uint64_t model_context_id = record.at("model_context_id").get<uint64_t>();
    const int32_t layer_id = record.at("layer_id").get<int32_t>();
    const std::vector<uint32_t> token_ordinals = record.contains("token_ordinals") ?
            record.at("token_ordinals").get<std::vector<uint32_t>>() : std::vector<uint32_t>();
    const std::vector<uint32_t> experts = record.at("selected_expert_ids").get<std::vector<uint32_t>>();
    const std::vector<float> weights = record.contains("dispatch_weights") ?
            record.at("dispatch_weights").get<std::vector<float>>() : std::vector<float>();
    const ubatch_key ubatch {
        record.at("graph_execution_id").get<uint64_t>(),
        record.at("ubatch_id").get<uint64_t>(),
        model_context_id,
    };
    const auto found = ubatches_.find(ubatch);
    if (found == ubatches_.end()) {
        throw std::runtime_error("routes record has no preceding ubatch metadata");
    }
    if (token_ordinals.empty() && found->second.size() != size_t(n_tokens)) {
        throw std::runtime_error("routes without token ordinals must cover the complete ubatch");
    }
    for (uint32_t token_ordinal : token_ordinals) {
        if (token_ordinal >= found->second.size()) {
            throw std::runtime_error("route token ordinal is outside ubatch metadata");
        }
    }

    std::map<phase, std::set<uint32_t>> present;
    std::set<uint32_t> present_unphased;
    for (int32_t token_index = 0; token_index < n_tokens; ++token_index) {
        const uint32_t token_ordinal = token_ordinals.empty() ? uint32_t(token_index) : token_ordinals[token_index];
        const token_meta & token = found->second[token_ordinal];
        const std::set<uint64_t> request_ids(
                token.request_instance_ids.begin(), token.request_instance_ids.end());
        const reduction_key key {model_context_id, token.execution_phase, layer_id};
        dense_counts & physical = physical_[key];
        ensure_dense(physical, n_expert);
        for (int32_t rank = 0; rank < top_k; ++rank) {
            const size_t index = size_t(token_index) * top_k + rank;
            const uint32_t expert = experts[index];
            physical.route_count[expert]++;
            if (!weights.empty()) {
                physical.has_dispatch_weights = true;
                physical.dispatch_weight_sum[expert] += weights[index];
            }
            present[token.execution_phase].insert(expert);
            present_unphased.insert(expert);
            physical_assignment_count_++;

            for (uint64_t request_id : request_ids) {
                dense_counts & logical = logical_[request_id][key];
                ensure_dense(logical, n_expert);
                logical.route_count[expert]++;
                if (!weights.empty()) {
                    logical.has_dispatch_weights = true;
                    logical.dispatch_weight_sum[expert] += weights[index];
                }
                logical_attributed_assignment_count_++;
            }
        }
    }
    for (const auto & item : present) {
        dense_counts & counts = physical_[{model_context_id, item.first, layer_id}];
        for (uint32_t expert : item.second) {
            counts.access_group_presence_count[expert]++;
        }
    }
    const std::pair<uint64_t, int32_t> access_key {model_context_id, layer_id};
    std::vector<uint64_t> & access_counts = physical_access_groups_[access_key];
    if (access_counts.empty()) {
        access_counts.resize(n_expert);
    } else if (access_counts.size() != size_t(n_expert)) {
        throw std::runtime_error("n_expert changed for an existing physical access-group summary");
    }
    for (uint32_t expert : present_unphased) {
        access_counts[expert]++;
    }
    physical_access_group_count_[access_key]++;
}

json reducer::physical_summary_json() const {
    json layers = json::array();
    for (const auto & item : physical_) {
        layers.push_back(dense_counts_json(item.first, item.second));
    }
    json access_groups = json::array();
    for (const auto & item : physical_access_groups_) {
        access_groups.push_back({
            {"model_context_id", item.first.first},
            {"layer_id", item.first.second},
            {"total_access_group_count", physical_access_group_count_.at(item.first)},
            {"physical_access_group_presence_count", item.second},
        });
    }
    return {
        {"physical_assignment_count", physical_assignment_count_},
        {"logical_attributed_assignment_count", logical_attributed_assignment_count_},
        {"layers", std::move(layers)},
        {"access_groups", std::move(access_groups)},
    };
}

json reducer::request_summary_json(uint64_t request_instance_id) const {
    json layers = json::array();
    const auto request = logical_.find(request_instance_id);
    if (request == logical_.end()) {
        return {{"request_instance_id", request_instance_id}, {"layers", std::move(layers)}};
    }
    for (const auto & item : request->second) {
        json layer = dense_counts_json(item.first, item.second);
        layer["logical_route_count"] = std::move(layer["physical_route_count"]);
        if (layer.contains("physical_dispatch_weight_sum")) {
            layer["logical_dispatch_weight_sum"] = std::move(layer["physical_dispatch_weight_sum"]);
        }
        layer.erase("access_group_presence_count");
        layers.push_back(std::move(layer));
    }
    return {{"request_instance_id", request_instance_id}, {"layers", std::move(layers)}};
}

uint64_t reducer::physical_assignment_count() const {
    return physical_assignment_count_;
}

uint64_t reducer::logical_attributed_assignment_count() const {
    return logical_attributed_assignment_count_;
}

read_result read_jsonl_recover(const std::string & path) {
    read_result result;
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open profile file: " + path);
    }
    std::string line;
    while (std::getline(input, line)) {
        if (input.eof() && !line.empty()) {
            result.incomplete = true;
            break;
        }
        if (line.empty()) {
            continue;
        }
        try {
            result.records.push_back(json::parse(line));
        } catch (const std::exception &) {
            result.corrupt_record_count++;
        }
    }
    return result;
}

read_result read_cbor_sequence_recover(const std::string & path) {
    read_result result;
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open profile file: " + path);
    }
    for (;;) {
        uint64_t size = 0;
        try {
            if (!read_u64_le(input, size)) {
                break;
            }
        } catch (const std::exception &) {
            result.incomplete = true;
            break;
        }
        if (size > (uint64_t(1) << 34)) {
            result.corrupt_record_count++;
            result.incomplete = true;
            break;
        }
        std::array<uint8_t, 32> checksum;
        input.read(reinterpret_cast<char *>(checksum.data()), checksum.size());
        if (input.gcount() != static_cast<std::streamsize>(checksum.size())) {
            result.incomplete = true;
            break;
        }
        std::vector<uint8_t> payload(size);
        input.read(reinterpret_cast<char *>(payload.data()), payload.size());
        if (input.gcount() != static_cast<std::streamsize>(payload.size())) {
            result.incomplete = true;
            break;
        }
        if (hex_to_bytes(hash_sha256_hex(payload.data(), payload.size())) !=
                std::vector<uint8_t>(checksum.begin(), checksum.end())) {
            result.corrupt_record_count++;
            continue;
        }
        try {
            json record = json::from_cbor(payload);
            expand_compact_routes(record);
            result.records.push_back(std::move(record));
        } catch (const std::exception &) {
            result.corrupt_record_count++;
        }
    }
    return result;
}

class writer::impl {
public:
    impl(const common_params_moe_profile & params, const std::string & run_id) :
        params(params), run_id(run_id), max_queue_bytes(size_t(params.queue_mib) * 1024 * 1024) {
        if (!valid_run_id(run_id)) {
            throw std::invalid_argument("run ID contains characters unsafe for a file name");
        }
        if (params.mode == COMMON_MOE_PROFILE_MODE_OFF) {
            throw std::invalid_argument("cannot construct an expert usage writer in off mode");
        }
        stats.cache_replay_eligible = params.sample_rate == 1.0;
        const std::filesystem::path directory(params.output);
        std::filesystem::create_directories(directory);
        std::filesystem::permissions(directory, std::filesystem::perms::owner_all,
                std::filesystem::perm_options::replace);
        summary_path = (directory / (run_id + ".summary.jsonl")).string();
        if (params.mode == COMMON_MOE_PROFILE_MODE_TRACE) {
            trace_path = (directory / (run_id + (params.format == COMMON_MOE_PROFILE_FORMAT_CBOR ?
                    ".trace.cborseq" : ".trace.jsonl"))).string();
        }
    }

    ~impl() {
        if (started && !closed) {
            try {
                close({{"status", "process_shutdown"}});
            } catch (const std::exception &) {
            }
        }
    }

    void open_files() {
        summary.open(summary_path, std::ios::binary | std::ios::trunc);
        if (!summary) {
            throw std::runtime_error("failed to create expert usage summary: " + summary_path);
        }
        std::filesystem::permissions(summary_path,
                std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                std::filesystem::perm_options::replace);
        if (!trace_path.empty()) {
            trace.open(trace_path, std::ios::binary | std::ios::trunc);
            if (!trace) {
                throw std::runtime_error("failed to create expert usage trace: " + trace_path);
            }
            std::filesystem::permissions(trace_path,
                    std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                    std::filesystem::perm_options::replace);
        }
    }

    void start(json run_begin) {
        if (started) {
            throw std::logic_error("expert usage writer already started");
        }
        open_files();
        started = true;
        add_record_envelope(run_begin, "run_begin");
        write_record(run_begin, false);
        worker = std::thread([this] { worker_loop(); });
    }

    bool submit(json record) {
        if (!started || closed) {
            throw std::logic_error("expert usage writer is not accepting records");
        }
        const bool is_trace = record.value("record_type", "") == "ubatch" ||
                              record.value("record_type", "") == "routes";
        if (is_trace && params.mode != COMMON_MOE_PROFILE_MODE_TRACE) {
            return true;
        }
        const size_t bytes = record.dump().size();
        std::unique_lock<std::mutex> lock(mutex);
        rethrow_worker_error();
        auto has_room = [&] { return queue.empty() || queued_bytes + bytes <= max_queue_bytes; };
        if (params.backpressure == COMMON_MOE_PROFILE_BACKPRESSURE_BLOCK) {
            queue_space.wait(lock, [&] { return failed || has_room(); });
            rethrow_worker_error();
        } else if (!has_room()) {
            stats.dropped_record_count++;
            stats.cache_replay_eligible = false;
            return false;
        }
        add_record_envelope(record, record.at("record_type").get<std::string>().c_str());
        queue.push_back({std::move(record), is_trace, bytes});
        queued_bytes += bytes;
        stats.queue_high_water_bytes = std::max<uint64_t>(stats.queue_high_water_bytes, queued_bytes);
        lock.unlock();
        queue_ready.notify_one();
        return true;
    }

    void invalidate_cache_replay() {
        std::lock_guard<std::mutex> lock(mutex);
        stats.cache_replay_eligible = false;
    }

    writer_stats close(json run_end) {
        if (!started) {
            throw std::logic_error("expert usage writer was not started");
        }
        if (closed) {
            return stats;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        queue_ready.notify_one();
        if (worker.joinable()) {
            worker.join();
        }
        rethrow_worker_error();

        run_end["written_record_count"] = stats.written_record_count + 1;
        run_end["dropped_record_count"] = stats.dropped_record_count;
        run_end["cache_replay_eligible"] = stats.cache_replay_eligible && stats.dropped_record_count == 0;
        run_end["summary_bytes_before_run_end"] = stats.summary_bytes;
        run_end["trace_bytes"] = stats.trace_bytes;
        run_end["queue_high_water_bytes"] = stats.queue_high_water_bytes;
        run_end["writer_time_us"] = stats.writer_time_us;
        run_end["summary_rolling_sha256"] = summary_hash;
        run_end["trace_rolling_sha256"] = trace_hash;
        add_record_envelope(run_end, "run_end");
        write_record(run_end, false);
        summary.flush();
        trace.flush();
        if (!summary || (!trace_path.empty() && !trace)) {
            throw std::runtime_error("failed to flush expert usage sidecar files");
        }
        closed = true;
        stats.incomplete = false;
        return stats;
    }

    void add_record_envelope(json & record, const char * type) {
        record["schema_version"] = SCHEMA_VERSION;
        record["record_type"] = type;
        record["record_seq_no"] = next_sequence++;
        record["timestamp_monotonic_ns"] = monotonic_ns();
    }

    void worker_loop() {
        try {
            for (;;) {
                queued_record item;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    queue_ready.wait(lock, [&] { return stopping || !queue.empty(); });
                    if (queue.empty() && stopping) {
                        break;
                    }
                    item = std::move(queue.front());
                    queue.pop_front();
                    queued_bytes -= item.bytes;
                }
                queue_space.notify_all();
                write_record(item.record, item.trace);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            error = std::current_exception();
            failed = true;
            queue_space.notify_all();
        }
    }

    void write_record(const json & record, bool is_trace) {
        const auto started_at = std::chrono::steady_clock::now();
        if (!is_trace) {
            const std::string encoded = record.dump() + "\n";
            summary.write(encoded.data(), encoded.size());
            if (!summary) {
                throw std::runtime_error("failed to write expert usage summary");
            }
            summary_hash = rolling_hash(summary_hash, encoded);
            stats.summary_bytes += encoded.size();
            if (record.value("record_type", "") == "request_end" &&
                    ++requests_since_flush >= uint64_t(params.flush_requests)) {
                summary.flush();
                if (!summary) {
                    throw std::runtime_error("failed to flush expert usage request summary");
                }
                requests_since_flush = 0;
            }
        } else if (params.format == COMMON_MOE_PROFILE_FORMAT_JSONL) {
            const std::string encoded = record.dump() + "\n";
            trace.write(encoded.data(), encoded.size());
            if (!trace) {
                throw std::runtime_error("failed to write expert usage trace");
            }
            trace_hash = rolling_hash(trace_hash, encoded);
            stats.trace_bytes += encoded.size();
        } else {
            const json compact = compact_routes_for_cbor(record);
            const std::vector<uint8_t> payload = json::to_cbor(compact);
            const std::vector<uint8_t> checksum = hex_to_bytes(hash_sha256_hex(payload.data(), payload.size()));
            write_u64_le(trace, payload.size());
            trace.write(reinterpret_cast<const char *>(checksum.data()), checksum.size());
            trace.write(reinterpret_cast<const char *>(payload.data()), payload.size());
            if (!trace) {
                throw std::runtime_error("failed to write expert usage trace");
            }
            trace_hash = rolling_hash(trace_hash, payload.data(), payload.size());
            stats.trace_bytes += 8 + checksum.size() + payload.size();
        }
        stats.written_record_count++;
        stats.writer_time_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - started_at).count();
    }

    void rethrow_worker_error() {
        if (error) {
            std::rethrow_exception(error);
        }
    }

    struct queued_record {
        json record;
        bool trace = false;
        size_t bytes = 0;
    };

    common_params_moe_profile params;
    std::string run_id;
    std::string summary_path;
    std::string trace_path;
    std::ofstream summary;
    std::ofstream trace;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable queue_ready;
    std::condition_variable queue_space;
    std::deque<queued_record> queue;
    size_t queued_bytes = 0;
    size_t max_queue_bytes;
    uint64_t next_sequence = 0;
    uint64_t requests_since_flush = 0;
    std::string summary_hash;
    std::string trace_hash;
    writer_stats stats;
    std::exception_ptr error;
    bool started = false;
    bool stopping = false;
    bool closed = false;
    bool failed = false;
};

writer::writer(const common_params_moe_profile & params, const std::string & run_id) :
    impl_(new impl(params, run_id)) {
}

writer::~writer() = default;

void writer::start(json run_begin) {
    impl_->start(std::move(run_begin));
}

bool writer::submit(json record) {
    return impl_->submit(std::move(record));
}

void writer::invalidate_cache_replay() {
    impl_->invalidate_cache_replay();
}

writer_stats writer::close(json run_end) {
    return impl_->close(std::move(run_end));
}

const std::string & writer::summary_path() const {
    return impl_->summary_path;
}

const std::string & writer::trace_path() const {
    return impl_->trace_path;
}

class runtime::impl {
public:
    impl(const common_params_moe_profile & params, json run_begin) : params(params),
        output(params, run_begin.at("run_id").get<std::string>()) {
        output.start(std::move(run_begin));
    }

    ~impl() {
        try {
            close("process_shutdown");
        } catch (const std::exception &) {
        }
    }

    bool configure_context(llama_context * ctx, uint64_t model_context_id) {
        const uint64_t next_execution_id = core_perf[model_context_id].graph_execution_count;
        llama_moe_profile_params core_params {
            model_context_id,
            params.weights,
            uint32_t(params.staging_buffers),
            next_execution_id,
            next_execution_id,
            core_callback,
            this,
        };
        return llama_moe_profile_configure(ctx, &core_params);
    }

    request_registration begin_request(request_begin_record record, common_moe_profile_mode requested_mode) {
        request_registration registration;
        if (requested_mode == COMMON_MOE_PROFILE_MODE_OFF) {
            if (params.mode == COMMON_MOE_PROFILE_MODE_TRACE) {
                output.invalidate_cache_replay();
            }
            return registration;
        }
        registration.request_instance_id = next_request_instance_id++;
        registration.effective_mode = requested_mode;
        registration.sampled_for_trace = requested_mode == COMMON_MOE_PROFILE_MODE_TRACE && sample_request(registration.request_instance_id);
        if (requested_mode == COMMON_MOE_PROFILE_MODE_TRACE && !registration.sampled_for_trace) {
            registration.effective_mode = COMMON_MOE_PROFILE_MODE_SUMMARY;
        }
        if (params.mode == COMMON_MOE_PROFILE_MODE_TRACE &&
                registration.effective_mode != COMMON_MOE_PROFILE_MODE_TRACE) {
            output.invalidate_cache_replay();
        }
        record.request_instance_id = registration.request_instance_id;
        output.submit(to_json(record));
        active_requests[registration.request_instance_id] = registration;
        return registration;
    }

    void end_request(request_end_record record) {
        if (record.request_instance_id == 0) {
            return;
        }
        json result = to_json(record);
        const json logical = reduction.request_summary_json(record.request_instance_id);
        json phases = json::object();
        uint64_t logical_assignments = 0;
        for (const json & layer : logical.at("layers")) {
            const std::string phase = layer.at("phase").get<std::string>();
            if (!phases.contains(phase)) {
                phases[phase] = {{"layers", json::array()}};
            }
            for (uint64_t count : layer.at("logical_route_count").get<std::vector<uint64_t>>()) {
                logical_assignments += count;
            }
            phases[phase]["layers"].push_back(layer);
        }
        result["logical_route_assignments"] = logical_assignments;
        result["phases"] = std::move(phases);
        output.submit(std::move(result));
        active_requests.erase(record.request_instance_id);
    }

    bool set_batch_meta(llama_context * ctx, std::vector<token_meta> tokens) {
        std::vector<std::vector<llama_seq_id>> seq_ids(tokens.size());
        std::vector<std::vector<uint64_t>> request_ids(tokens.size());
        std::vector<llama_moe_profile_token_meta> core(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            token_meta & token = tokens[i];
            if (token.physical_token_id == 0) {
                token.physical_token_id = next_physical_token_id_++;
            }
            seq_ids[i].assign(token.seq_ids.begin(), token.seq_ids.end());
            for (uint64_t request_id : token.request_instance_ids) {
                if (active_requests.count(request_id) != 0) {
                    request_ids[i].push_back(request_id);
                }
            }
            std::sort(request_ids[i].begin(), request_ids[i].end());
            request_ids[i].erase(std::unique(request_ids[i].begin(), request_ids[i].end()), request_ids[i].end());
            core[i] = {
                token.physical_token_id,
                token.position,
                core_phase(token.execution_phase),
                seq_ids[i].data(),
                uint32_t(seq_ids[i].size()),
                request_ids[i].data(),
                uint32_t(request_ids[i].size()),
            };
        }
        return llama_moe_profile_set_batch_meta(ctx, core.data(), core.size());
    }

    void record_context_perf(uint64_t model_context_id, const core_perf_snapshot & perf) {
        core_perf_snapshot & total = core_perf[model_context_id];
        total.graph_execution_count += perf.graph_execution_count;
        total.synchronization_count += perf.synchronization_count;
        total.d2h_bytes += perf.d2h_bytes;
        total.capture_time_us += perf.capture_time_us;
        total.staging_ordinary_ram_peak_bytes = std::max(
                total.staging_ordinary_ram_peak_bytes,
                perf.staging_ordinary_ram_peak_bytes);
    }

    void close(const std::string & status) {
        if (closed) {
            return;
        }
        while (!active_requests.empty()) {
            const uint64_t request_id = active_requests.begin()->first;
            request_end_record end;
            end.request_instance_id = request_id;
            end.status = "process_shutdown";
            end_request(std::move(end));
        }
        json perf = json::array();
        for (const auto & item : core_perf) {
            perf.push_back({
                {"model_context_id", item.first},
                {"graph_execution_count", item.second.graph_execution_count},
                {"backend_synchronization_count", item.second.synchronization_count},
                {"d2h_bytes", item.second.d2h_bytes},
                {"capture_time_us", item.second.capture_time_us},
                {"staging_ordinary_ram_peak_bytes", item.second.staging_ordinary_ram_peak_bytes},
                {"staging_pinned_ram_peak_bytes", 0},
            });
        }
        json footer {
            {"status", status},
            {"physical_summary", reduction.physical_summary_json()},
            {"core_capture_perf", std::move(perf)},
            {"cpu_aggregation_time_us", cpu_aggregation_time_us},
        };
        output.close(std::move(footer));
        closed = true;
    }

    static bool core_callback(const llama_moe_profile_ubatch_frame * frame, void * user_data) {
        return static_cast<impl *>(user_data)->consume_frame(*frame);
    }

    bool consume_frame(const llama_moe_profile_ubatch_frame & frame) {
        try {
            bool has_profiled_request = false;
            for (uint32_t i = 0; i < frame.n_tokens && !has_profiled_request; ++i) {
                has_profiled_request = frame.tokens[i].n_request_instance_ids > 0;
            }
            if (!has_profiled_request) {
                return true;
            }
            ubatch_record ubatch;
            ubatch.graph_execution_id = frame.graph_execution_id;
            ubatch.ubatch_id = frame.ubatch_id;
            ubatch.model_context_id = frame.model_context_id;
            ubatch.tokens.reserve(frame.n_tokens);
            for (uint32_t i = 0; i < frame.n_tokens; ++i) {
                const llama_moe_profile_token_meta & source = frame.tokens[i];
                token_meta token;
                token.physical_token_id = source.physical_token_id;
                token.position = source.position;
                token.execution_phase = public_phase(source.phase);
                if (source.n_seq_ids > 0) {
                    token.seq_ids.assign(source.seq_ids, source.seq_ids + source.n_seq_ids);
                }
                if (source.n_request_instance_ids > 0) {
                    token.request_instance_ids.assign(
                            source.request_instance_ids,
                            source.request_instance_ids + source.n_request_instance_ids);
                }
                ubatch.tokens.push_back(std::move(token));
            }
            const json ubatch_json = to_json(ubatch);
            consume_reduction(ubatch_json);

            bool emit_trace = false;
            ubatch_record trace_ubatch = ubatch;
            for (token_meta & token : trace_ubatch.tokens) {
                std::vector<uint64_t> sampled_requests;
                for (uint64_t request_id : token.request_instance_ids) {
                    const auto registration = active_requests.find(request_id);
                    if (registration != active_requests.end() && registration->second.sampled_for_trace) {
                        sampled_requests.push_back(request_id);
                        emit_trace = true;
                    }
                }
                token.request_instance_ids = std::move(sampled_requests);
            }
            if (params.mode == COMMON_MOE_PROFILE_MODE_TRACE && emit_trace) {
                output.submit(to_json(trace_ubatch));
            }

            for (uint32_t route_index = 0; route_index < frame.n_routes; ++route_index) {
                const llama_moe_profile_route_data & source = frame.routes[route_index];
                const size_t count = size_t(source.n_tokens) * source.n_expert_used;
                routes_record routes;
                routes.graph_execution_id = frame.graph_execution_id;
                routes.ubatch_id = frame.ubatch_id;
                routes.model_context_id = frame.model_context_id;
                routes.layer_id = source.layer_id;
                routes.n_tokens = source.n_tokens;
                routes.n_expert = source.n_expert;
                routes.top_k = source.n_expert_used;
                routes.token_ordinals.assign(source.token_ordinals, source.token_ordinals + source.n_tokens);
                routes.selected_expert_ids.assign(source.selected_expert_ids, source.selected_expert_ids + count);
                if (source.dispatch_weights != nullptr) {
                    routes.dispatch_weights.assign(source.dispatch_weights, source.dispatch_weights + count);
                }
                json routes_json = to_json(routes);
                uint64_t logical_count = 0;
                uint64_t coupled_count = 0;
                for (uint32_t token_ordinal : routes.token_ordinals) {
                    if (token_ordinal >= ubatch.tokens.size()) {
                        throw std::runtime_error("route token ordinal is outside its ubatch");
                    }
                    const token_meta & token = ubatch.tokens[token_ordinal];
                    logical_count += uint64_t(routes.top_k) * token.request_instance_ids.size();
                    coupled_count += token.seq_ids.size() > 1;
                }
                routes_json["physical_assignment_count"] = count;
                routes_json["logical_attributed_assignment_count"] = logical_count;
                routes_json["coupled_sequence_count"] = coupled_count;
                consume_reduction(routes_json);
                const bool emit_route_trace = std::any_of(
                        routes.token_ordinals.begin(), routes.token_ordinals.end(),
                        [&](uint32_t token_ordinal) {
                            return token_ordinal < trace_ubatch.tokens.size() &&
                                    !trace_ubatch.tokens[token_ordinal].request_instance_ids.empty();
                        });
                if (params.mode == COMMON_MOE_PROFILE_MODE_TRACE && emit_route_trace) {
                    output.submit(std::move(routes_json));
                }
            }
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }

    bool sample_request(uint64_t request_id) const {
        if (params.sample_rate >= 1.0) {
            return true;
        }
        uint64_t value = request_id + params.sample_seed + 0x9e3779b97f4a7c15ULL;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        value ^= value >> 31;
        const double unit = double(value >> 11) * (1.0 / 9007199254740992.0);
        return unit < params.sample_rate;
    }

    void consume_reduction(const json & record) {
        const auto started_at = std::chrono::steady_clock::now();
        reduction.consume(record);
        cpu_aggregation_time_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - started_at).count();
    }

    static llama_moe_profile_phase core_phase(phase value) {
        switch (value) {
            case phase::prefill:       return LLAMA_MOE_PROFILE_PHASE_PREFILL;
            case phase::target_decode: return LLAMA_MOE_PROFILE_PHASE_TARGET_DECODE;
            case phase::target_verify: return LLAMA_MOE_PROFILE_PHASE_TARGET_VERIFY;
            case phase::draft_decode:  return LLAMA_MOE_PROFILE_PHASE_DRAFT_DECODE;
            case phase::other:         return LLAMA_MOE_PROFILE_PHASE_OTHER;
        }
        return LLAMA_MOE_PROFILE_PHASE_OTHER;
    }

    static phase public_phase(llama_moe_profile_phase value) {
        switch (value) {
            case LLAMA_MOE_PROFILE_PHASE_PREFILL:       return phase::prefill;
            case LLAMA_MOE_PROFILE_PHASE_TARGET_DECODE: return phase::target_decode;
            case LLAMA_MOE_PROFILE_PHASE_TARGET_VERIFY: return phase::target_verify;
            case LLAMA_MOE_PROFILE_PHASE_DRAFT_DECODE:  return phase::draft_decode;
            case LLAMA_MOE_PROFILE_PHASE_OTHER:         return phase::other;
        }
        return phase::other;
    }

    common_params_moe_profile params;
    writer output;
    reducer reduction;
    std::map<uint64_t, request_registration> active_requests;
    std::map<uint64_t, core_perf_snapshot> core_perf;
    uint64_t next_request_instance_id = 1;
    uint64_t next_physical_token_id_ = 1;
    uint64_t cpu_aggregation_time_us = 0;
    bool closed = false;
};

runtime::runtime(const common_params_moe_profile & params, json run_begin) :
    impl_(new impl(params, std::move(run_begin))) {
}

runtime::~runtime() = default;

bool runtime::configure_context(llama_context * ctx, uint64_t model_context_id) {
    return impl_->configure_context(ctx, model_context_id);
}

request_registration runtime::begin_request(request_begin_record record, common_moe_profile_mode requested_mode) {
    return impl_->begin_request(std::move(record), requested_mode);
}

void runtime::end_request(request_end_record record) {
    impl_->end_request(std::move(record));
}

bool runtime::set_batch_meta(llama_context * ctx, std::vector<token_meta> tokens) {
    return impl_->set_batch_meta(ctx, std::move(tokens));
}

void runtime::record_context_perf(uint64_t model_context_id, const core_perf_snapshot & perf) {
    impl_->record_context_perf(model_context_id, perf);
}

void runtime::close(const std::string & status) {
    impl_->close(status);
}

uint64_t runtime::next_physical_token_id() {
    return impl_->next_physical_token_id_++;
}

bool runtime::enabled() const {
    return true;
}

const std::string & runtime::summary_path() const {
    return impl_->output.summary_path();
}

const std::string & runtime::trace_path() const {
    return impl_->output.trace_path();
}

} // namespace server_moe_profile
