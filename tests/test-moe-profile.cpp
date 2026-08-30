#include "server-moe-profile.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

using namespace server_moe_profile;

static void test_validation() {
    routes_record record;
    record.n_tokens = 1;
    record.n_expert = 4;
    record.top_k = 2;
    record.selected_expert_ids = {1, 3};
    record.dispatch_weights = {0.75f, 0.25f};
    validate_routes_record(record);

    record.selected_expert_ids = {1, 4};
    try {
        validate_routes_record(record);
        assert(false);
    } catch (const std::runtime_error &) {
    }

    record.selected_expert_ids = {1, 1};
    try {
        validate_routes_record(record);
        assert(false);
    } catch (const std::runtime_error &) {
    }

    record.selected_expert_ids = {1, 2};
    record.dispatch_weights[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        validate_routes_record(record);
        assert(false);
    } catch (const std::runtime_error &) {
    }
}

static std::pair<ubatch_record, routes_record> synthetic_trace() {
    ubatch_record ubatch;
    ubatch.graph_execution_id = 7;
    ubatch.ubatch_id = 9;
    ubatch.model_context_id = 2;
    ubatch.tokens = {
        {100, 10, phase::prefill, {0, 1}, {10, 20}},
        {101, 11, phase::target_decode, {1}, {20}},
    };

    routes_record routes;
    routes.graph_execution_id = 7;
    routes.ubatch_id = 9;
    routes.model_context_id = 2;
    routes.layer_id = 5;
    routes.n_tokens = 2;
    routes.n_expert = 4;
    routes.top_k = 2;
    routes.token_ordinals = {0, 1};
    routes.selected_expert_ids = {1, 2, 1, 3};
    routes.dispatch_weights = {0.6f, 0.4f, 0.7f, 0.3f};
    return {ubatch, routes};
}

static void test_reducer() {
    const auto trace = synthetic_trace();
    reducer value;
    value.consume(to_json(trace.first));
    value.consume(to_json(trace.second));

    assert(value.physical_assignment_count() == 4);
    assert(value.logical_attributed_assignment_count() == 6);

    const json physical = value.physical_summary_json();
    assert(physical.at("layers").size() == 2);
    assert(physical.at("layers")[0].at("physical_route_count") == json::array({0, 1, 1, 0}));
    assert(physical.at("layers")[0].at("access_group_presence_count") == json::array({0, 1, 1, 0}));
    assert(physical.at("layers")[1].at("physical_route_count") == json::array({0, 1, 0, 1}));

    const json request_10 = value.request_summary_json(10);
    assert(request_10.at("layers").size() == 1);
    assert(request_10.at("layers")[0].at("logical_route_count") == json::array({0, 1, 1, 0}));

    const json request_20 = value.request_summary_json(20);
    assert(request_20.at("layers").size() == 2);

    routes_record output_only = trace.second;
    output_only.layer_id = 6;
    output_only.n_tokens = 1;
    output_only.token_ordinals = {1};
    output_only.selected_expert_ids = {0, 3};
    output_only.dispatch_weights = {0.8f, 0.2f};
    value.consume(to_json(output_only));

    const json subset_physical = value.physical_summary_json();
    const auto subset_layer = std::find_if(
            subset_physical.at("layers").begin(), subset_physical.at("layers").end(),
            [](const json & layer) { return layer.at("layer_id") == 6; });
    assert(subset_layer != subset_physical.at("layers").end());
    assert((*subset_layer).at("phase") == "target_decode");
    assert((*subset_layer).at("physical_route_count") == json::array({1, 0, 0, 1}));
}

static std::vector<uint8_t> read_bytes(const std::string & path) {
    std::ifstream input(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

static void test_writer_and_recovery() {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "llama-moe-profile-test";
    std::filesystem::remove_all(directory);

    common_params_moe_profile params;
    params.mode = COMMON_MOE_PROFILE_MODE_TRACE;
    params.format = COMMON_MOE_PROFILE_FORMAT_CBOR;
    params.output = directory.string();
    params.queue_mib = 1;

    writer output(params, "test-run");
    output.start({
        {"schema_name", SCHEMA_NAME},
        {"run_id", "test-run"},
        {"privacy", {{"token_ids_stored", false}, {"text_stored", false}}},
    });
    const auto trace = synthetic_trace();
    assert(output.submit(to_json(trace.first)));
    assert(output.submit(to_json(trace.second)));

    request_end_record request_end;
    request_end.request_instance_id = 20;
    request_end.status = "completed";
    request_end.prompt_tokens_total = 1;
    request_end.prompt_tokens_evaluated = 1;
    assert(output.submit(to_json(request_end)));

    const writer_stats stats = output.close({{"status", "completed"}});
    assert(!stats.incomplete);
    assert(stats.dropped_record_count == 0);
    assert(stats.cache_replay_eligible);

    const read_result summary = read_jsonl_recover(output.summary_path());
    assert(!summary.incomplete);
    assert(summary.corrupt_record_count == 0);
    assert(summary.records.size() == 3);
    assert(summary.records.front().at("record_type") == "run_begin");
    assert(summary.records.back().at("record_type") == "run_end");
    assert(summary.records.front().dump().find("physical_token_id") == std::string::npos);

    const read_result recovered = read_cbor_sequence_recover(output.trace_path());
    assert(!recovered.incomplete);
    assert(recovered.corrupt_record_count == 0);
    assert(recovered.records.size() == 2);
    reducer reduced;
    for (const json & record : recovered.records) {
        reduced.consume(record);
    }
    assert(reduced.physical_assignment_count() == 4);

    std::vector<uint8_t> bytes = read_bytes(output.trace_path());
    assert(!bytes.empty());
    bytes.pop_back();
    const std::string truncated_path = (directory / "truncated.cborseq").string();
    {
        std::ofstream truncated(truncated_path, std::ios::binary);
        truncated.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    }
    const read_result truncated = read_cbor_sequence_recover(truncated_path);
    assert(truncated.incomplete);
    assert(truncated.records.size() == 1);

    std::vector<uint8_t> corrupt_bytes = read_bytes(output.trace_path());
    assert(corrupt_bytes.size() > 8);
    corrupt_bytes[8] ^= 1;
    const std::string corrupt_path = (directory / "corrupt.cborseq").string();
    {
        std::ofstream corrupt(corrupt_path, std::ios::binary);
        corrupt.write(reinterpret_cast<const char *>(corrupt_bytes.data()), corrupt_bytes.size());
    }
    const read_result corrupt = read_cbor_sequence_recover(corrupt_path);
    assert(corrupt.corrupt_record_count == 1);
    assert(corrupt.records.size() == 1);

    const std::string jsonl_path = (directory / "truncated.jsonl").string();
    {
        std::ofstream jsonl(jsonl_path, std::ios::binary);
        jsonl << "{\"record_type\":\"complete\"}\n{\"record_type\":";
    }
    const read_result jsonl = read_jsonl_recover(jsonl_path);
    assert(jsonl.incomplete);
    assert(jsonl.records.size() == 1);

    std::filesystem::remove_all(directory);
}

static void test_compact_boundaries() {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "llama-moe-profile-encoding-test";
    std::filesystem::remove_all(directory);

    common_params_moe_profile params;
    params.mode = COMMON_MOE_PROFILE_MODE_TRACE;
    params.format = COMMON_MOE_PROFILE_FORMAT_CBOR;
    params.output = directory.string();

    writer output(params, "encoding-test");
    output.start({{"schema_name", SCHEMA_NAME}, {"run_id", "encoding-test"}});

    ubatch_record ubatch;
    ubatch.graph_execution_id = 1;
    ubatch.ubatch_id = 1;
    ubatch.tokens = {{1, 0, phase::prefill, {0}, {1}}};
    assert(output.submit(to_json(ubatch)));

    routes_record narrow;
    narrow.graph_execution_id = 1;
    narrow.ubatch_id = 1;
    narrow.layer_id = 1;
    narrow.n_tokens = 1;
    narrow.n_expert = 65535;
    narrow.top_k = 1;
    narrow.token_ordinals = {0};
    narrow.selected_expert_ids = {65534};
    narrow.dispatch_weights = {0.5f};
    assert(output.submit(to_json(narrow)));

    routes_record wide = narrow;
    wide.layer_id = 2;
    wide.n_expert = 65537;
    wide.selected_expert_ids = {65536};
    wide.dispatch_weights = {70000.0f};
    assert(output.submit(to_json(wide)));
    output.close({{"status", "completed"}});

    const read_result recovered = read_cbor_sequence_recover(output.trace_path());
    assert(recovered.records.size() == 3);
    assert(recovered.records[1].at("selected_expert_ids") == json::array({65534}));
    assert(recovered.records[2].at("selected_expert_ids") == json::array({65536}));
    assert(recovered.records[2].at("dispatch_weights") == json::array({70000.0f}));

    std::filesystem::remove_all(directory);
}

static void test_drop_backpressure() {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "llama-moe-profile-drop-test";
    std::filesystem::remove_all(directory);

    common_params_moe_profile params;
    params.mode = COMMON_MOE_PROFILE_MODE_SUMMARY;
    params.output = directory.string();
    params.queue_mib = 1;
    params.backpressure = COMMON_MOE_PROFILE_BACKPRESSURE_DROP;

    writer output(params, "drop-test");
    output.start({{"schema_name", SCHEMA_NAME}, {"run_id", "drop-test"}});
    const std::string payload(16 * 1024, 'x');
    bool saw_drop = false;
    for (int i = 0; i < 4096; ++i) {
        saw_drop |= !output.submit({{"record_type", "diagnostic"}, {"payload", payload}});
    }
    const writer_stats stats = output.close({{"status", "completed"}});
    assert(saw_drop);
    assert(stats.dropped_record_count > 0);
    assert(!stats.cache_replay_eligible);

    std::filesystem::remove_all(directory);
}

int main() {
    test_validation();
    test_reducer();
    test_writer_and_recovery();
    test_compact_boundaries();
    test_drop_backpressure();
    return 0;
}
