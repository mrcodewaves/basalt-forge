#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

namespace basalt::models::qwen4exp {

// An override supplies rows only. The pack still defines the hash and the layer weights.
// GGUF and the pack's JSON metadata can use different integer widths for the same value.
inline bool same_ple_value(const MetaValue& a, const MetaValue& b) {
    if (a.type == MetaType::ARRAY && b.type == MetaType::ARRAY)
        return a.count == b.count && a.items.size() == a.count && b.items.size() == b.count &&
               std::equal(a.items.begin(), a.items.end(), b.items.begin(), same_ple_value);
    auto integer = [](MetaType t) { return t <= MetaType::I32 || t == MetaType::U64 || t == MetaType::I64; };
    return integer(a.type) && integer(b.type) && a.u == b.u;
}

// A stripped pack declares the original shape separately. Never infer permission to
// substitute a table from a missing tensor alone (the pack could be incomplete).
inline std::string check_ple_source(const GgufFile& model, const core::Json* external,
                                    int64_t width, const std::string& path) {
    constexpr auto name = "per_layer_token_embd.weight";
    const auto* original = model.find(name);
    std::vector<uint64_t> expected;
    if (external) {
        if (original) return "both embedded and external PLE declared";
        if (path.empty()) return "this pack requires --ple-file PATH (external PLE table)";
        const auto* shape = external->get("shape");
        if (!shape || !shape->is_array() || shape->count != 2 || shape->items.size() != 2)
            return "invalid external_ple.shape";
        for (const auto& d : shape->items) {
            if (d.type != core::Json::Type::Int || d.neg || !d.u64() || d.u64() > UINT32_MAX)
                return "invalid external_ple.shape dimension";
            expected.push_back(d.u64());
        }
        if (expected[0] != static_cast<uint64_t>(width)) return "external_ple width differs from the model";
        kernels::PleConsts c{};
        if (auto error = kernels::ple_consts_from_meta(model, c); !error.empty()) return error;
        // Head ranges need not fill the last padded rows.
        for (int h = 0; h < kernels::PLE_N_HEADS; ++h)
            if (!c.vocab[h] || c.offset[h] >= expected[1] || c.vocab[h] > expected[1] - c.offset[h])
                return "external_ple row count does not cover the model's hash ranges";
    } else {
        if (path.empty()) {
            if (!original && model.find("blk.1.ple_key.weight")) return "missing per_layer_token_embd.weight";
            return {};
        }
        if (!original) return "no embedded table or external_ple declaration";
        expected = original->shape;
    }

    const GgufFile table(path);
    const auto* t = table.find(name);
    if (table.is_virtual() || !table.data_start() || !t || table.tensors().size() != 1)
        return "expected a standalone GGUF containing only per_layer_token_embd.weight";
    if (t->shape.size() != 2 || t->shape != expected)
        return "PLE row width or row count differs from the model";
    if (t->type != 20 && t->type != 8 && t->type != 30) return "expected IQ4_NL, Q8_0 or BF16";
    const uint64_t bytes = tensor_payload_bytes(*t);
    if (t->offset || !bytes || bytes != table.file_size() - table.data_start())
        return "invalid PLE payload offset or length";
    for (const auto& [key, value] : table.metadata()) {
        if (key.rfind("qwen4exp.ple.", 0) != 0) continue;
        const auto* pack_value = model.get(key);
        if (!pack_value || !same_ple_value(value, *pack_value)) return "incompatible metadata: " + key;
    }
    return {};
}

}  // namespace basalt::models::qwen4exp
