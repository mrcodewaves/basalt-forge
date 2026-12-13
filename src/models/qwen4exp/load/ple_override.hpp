#pragma once

#include "basalt/artifact/gguf_reader.hpp"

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

inline std::string check_ple_override(const GgufModel& model, const GgufFile& table) {
    constexpr auto name = "per_layer_token_embd.weight";
    const auto* original = model.find(name);
    if (!original) return "model has no PLE module";
    const auto* t = table.find(name);
    if (table.is_virtual() || !table.data_start() || !t || table.tensors().size() != 1)
        return "expected a standalone GGUF containing only per_layer_token_embd.weight";
    if (t->shape.size() != 2 || t->shape != original->shape)
        return "PLE row width or row count differs from the model";
    if (t->type != 20 && t->type != 8 && t->type != 30) return "expected IQ4_NL, Q8_0 or BF16";
    const uint64_t bytes = tensor_payload_bytes(*t);
    if (t->offset || !bytes || bytes != table.file_size() - table.data_start())
        return "invalid PLE payload offset or length";
    for (const auto& [key, value] : table.metadata()) {
        if (key.rfind("qwen4exp.ple.", 0) != 0) continue;
        const auto* expected = model.meta().get(key);
        if (!expected || !same_ple_value(value, *expected)) return "incompatible metadata: " + key;
    }
    return {};
}

}  // namespace basalt::models::qwen4exp
