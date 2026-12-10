#include "models/gemma4_unified/gemma4_unified_attention.hpp"
#include "models/gemma4_unified/gemma4_unified_device_ops.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infinilm::runtime;
using namespace infinilm::models::gemma4_unified;
using Range = std::pair<size_t, size_t>;

bool visible(size_t q, size_t k, size_t window, const std::vector<Range> &vision) {
    if (std::any_of(vision.begin(), vision.end(), [q, k](const Range &span) {
            return std::min(q, k) >= span.first && std::max(q, k) < span.second;
        })) {
        return true;
    }
    if (!window) {
        return k <= q;
    }
    return k <= q && q - k < window;
}

template <typename Scalar = float>
void check_attention(Runtime &runtime, size_t rows, size_t length, size_t dim,
                     size_t heads, size_t kv_heads, size_t window, const std::vector<Range> &vision) {
    constexpr bool bf16 = std::is_same_v<Scalar, bf16_t>;
    constexpr auto dtype = bf16 ? DataType::kBFloat16 : DataType::kFloat32;
    constexpr double tolerance = bf16 ? 2e-3 : 2e-4;
    std::vector<Scalar> query(rows * heads * dim);
    std::vector<Scalar> key(length * kv_heads * dim);
    std::vector<Scalar> value(key.size());
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = utils::cast<Scalar>(static_cast<float>(static_cast<int>(i % 11) - 5) / 40);
    }
    for (size_t i = 0; i < key.size(); ++i) {
        key[i] = utils::cast<Scalar>(static_cast<float>(static_cast<int>(i % 13) - 6) / 50);
        value[i] = utils::cast<Scalar>(static_cast<float>(static_cast<int>(i % 29) - 14) / 30);
    }
    const Device cpu{Device::Type::kCpu, 0};
    const auto input = [&](std::vector<Scalar> &data, const Shape &shape) {
        auto tensor = Tensor::empty(runtime, shape, dtype);
        tensor->copy_from(runtime, Tensor::from_blob(data.data(), shape, dtype, cpu));
        return tensor;
    };

    auto q = input(query, {rows, heads, dim});
    auto k = input(key, {length, kv_heads, dim});
    auto v = input(value, {length, kv_heads, dim});
    auto legacy = attend(runtime, q, k, v, window, vision);
    auto key_cache = Tensor::empty(runtime, {kv_heads, length + 7, dim}, dtype);
    auto value_cache = Tensor::empty(runtime, key_cache->shape(), dtype);
    key_cache->narrow({{1, 0, length}})->copy_from(runtime, k->permute({1, 0, 2}));
    value_cache->narrow({{1, 0, length}})->copy_from(runtime, v->permute({1, 0, 2}));
    auto head_major = attend_head_major(runtime, q, key_cache, value_cache, length - rows, window, vision);
    std::vector<Scalar> legacy_values(query.size());
    Tensor::from_blob(legacy_values.data(), {rows, heads * dim}, dtype, cpu)->copy_from(runtime, legacy);
    std::vector<Scalar> actual(query.size());
    auto host_output = Tensor::from_blob(actual.data(), {rows, heads * dim}, dtype, cpu);
    host_output->copy_from(runtime, head_major);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t h = 0; h < heads; ++h) {
            const size_t q_base = (r * heads + h) * dim;
            const size_t kv_head = h / (heads / kv_heads);
            std::vector<double> weighted_value(dim, 0);
            double weight_sum = 0;
            for (size_t column = 0; column < length; ++column) {
                if (!visible(length - rows + r, column, window, vision)) {
                    continue;
                }
                const size_t kv_base = (column * kv_heads + kv_head) * dim;
                double score = 0;
                for (size_t d = 0; d < dim; ++d) {
                    score += utils::cast<float>(query[q_base + d]) * utils::cast<float>(key[kv_base + d]);
                }
                const double weight = std::exp(score);
                weight_sum += weight;
                for (size_t d = 0; d < dim; ++d) {
                    weighted_value[d] += weight * utils::cast<float>(value[kv_base + d]);
                }
            }
            for (size_t d = 0; d < dim; ++d) {
                const float got = utils::cast<float>(actual[q_base + d]);
                const float old = utils::cast<float>(legacy_values[q_base + d]);
                if (!std::isfinite(got) || !std::isfinite(old)
                    || std::abs(got - weighted_value[d] / weight_sum) > tolerance
                    || std::abs(old - weighted_value[d] / weight_sum) > tolerance) {
                    throw std::runtime_error("Gemma 4 Unified attention differs from the reference");
                }
            }
        }
    }
}

void check_probability_rounding(Runtime &runtime) {
    constexpr size_t dim = 16;
    constexpr auto dtype = DataType::kBFloat16;
    const Device cpu{Device::Type::kCpu, 0};
    const bf16_t zero = utils::cast<bf16_t>(0.0f);
    const bf16_t one = utils::cast<bf16_t>(1.0f);
    std::vector<bf16_t> query(dim, zero), key(3 * dim, zero), value(3 * dim, zero);
    query[0] = one;
    key[dim] = utils::cast<bf16_t>(0.5703125f);
    key[2 * dim] = utils::cast<bf16_t>(-1.203125f);
    for (size_t column = 0; column < 3; ++column) {
        value[column * dim + column] = one;
    }
    const auto input = [&](std::vector<bf16_t> &data, const Shape &shape) {
        auto tensor = Tensor::empty(runtime, shape, dtype);
        tensor->copy_from(runtime, Tensor::from_blob(data.data(), shape, dtype, cpu));
        return tensor;
    };
    auto q = input(query, {1, 1, dim});
    auto k = input(key, {3, 1, dim});
    auto v = input(value, {3, 1, dim});
    auto kc = Tensor::empty(runtime, {1, 11, dim}, dtype);
    auto vc = Tensor::empty(runtime, kc->shape(), dtype);
    kc->narrow({{1, 0, 3}})->copy_from(runtime, k->permute({1, 0, 2}));
    vc->narrow({{1, 0, 3}})->copy_from(runtime, v->permute({1, 0, 2}));
    std::vector<bf16_t> actual(dim);
    auto host = Tensor::from_blob(actual.data(), {1, dim}, dtype, cpu);
    // The basis vectors expose the three softmax probabilities directly.
    const float expected[] = {0.326171875f, 0.578125f, 0.09765625f};
    for (const auto &result : {attend(runtime, q, k, v, 0, {}), attend_head_major(runtime, q, kc, vc, 2, 0, {})}) {
        host->copy_from(runtime, result);
        for (size_t column = 0; column < 3; ++column) {
            if (utils::cast<float>(actual[column]) != expected[column]) {
                throw std::runtime_error("Gemma 4 Unified softmax rounded before normalization");
            }
        }
    }
}

void check_fused_rounding(Runtime &runtime) {
    constexpr auto dtype = DataType::kBFloat16;
    const Device cpu{Device::Type::kCpu, 0};
    const auto input = [&](const Shape &shape, std::initializer_list<float> values) {
        std::vector<bf16_t> buffer;
        for (float value : values) {
            buffer.push_back(utils::cast<bf16_t>(value));
        }
        auto tensor = Tensor::empty(runtime, shape, dtype);
        tensor->copy_from(runtime, Tensor::from_blob(buffer.data(), shape, dtype, cpu));
        return tensor;
    };
    const auto check = [&](const Tensor &result, float first, float second) {
        std::vector<bf16_t> actual(2);
        Tensor::from_blob(actual.data(), result->shape(), dtype, cpu)->copy_from(runtime, result);
        if (utils::cast<float>(actual[0]) != first || utils::cast<float>(actual[1]) != second) {
            throw std::runtime_error("Gemma 4 Unified fused operation skipped an intermediate BF16 rounding");
        }
    };
    check(geglu_tanh_packed(runtime, input({2, 2}, {0.75f, 1.125f, 0.875f, 1.25f})), 0.6484375f, 0.8828125f);
    check(add_and_scale(runtime, input({2, 1}, {1.0f, 0.5f}), input({2, 1}, {0.00390625f, 0.021484375f}),
                        input({1}, {1.25f})),
          1.25f, 0.65625f);
}

void check_fused_decoder_norm(Runtime &runtime, size_t rows, size_t width, bool scaled) {
    constexpr auto dtype = DataType::kBFloat16;
    constexpr float eps = 1e-6f, next_eps = 1e-5f;
    const Device cpu{Device::Type::kCpu, 0};
    const auto input = [&](const Shape &shape, auto value_at) {
        auto tensor = Tensor::empty(runtime, shape, dtype);
        std::vector<bf16_t> values(tensor->numel());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = utils::cast<bf16_t>(value_at(i));
        }
        tensor->copy_from(runtime, Tensor::from_blob(values.data(), shape, dtype, cpu));
        return tensor;
    };
    const auto read = [&](const Tensor &tensor) {
        std::vector<bf16_t> values(tensor->numel());
        Tensor::from_blob(values.data(), tensor->shape(), dtype, cpu)->copy_from(runtime, tensor);
        return values;
    };
    const auto projected = input({rows, width}, [](size_t i) { return static_cast<int>(i * 37 % 251) / 33.0f - 4.0f; });
    const auto initial = input({rows, width}, [](size_t i) { return static_cast<int>(i * 53 % 127) / 97.0f - 1.0f; });
    const auto post_weight = input({width}, [](size_t i) { return 0.625f + (i % 23) * 0.03125f; });
    const auto next_weight = input({width}, [](size_t i) { return 1.375f - (i % 19) * 0.046875f; });
    const auto scale = scaled ? input({1}, [](size_t) { return 0.9375f; }) : Tensor{};
    auto residual = Tensor::empty(runtime, initial->shape(), dtype);
    auto expected_residual = Tensor::empty(runtime, initial->shape(), dtype);
    expected_residual->copy_from(runtime, initial);
    auto post = rms_norm_on_device(runtime, projected, post_weight, eps);
    Tensor expected_norm;
    if (scaled) {
        expected_residual = add_and_scale(runtime, expected_residual, post, scale);
        expected_norm = rms_norm_on_device(runtime, expected_residual, next_weight, next_eps);
    } else {
        if (!fused_add_rms_norm_on_metax(runtime, post, expected_residual, next_weight, next_eps)) {
            throw std::runtime_error("Gemma 4 Unified could not build the unfused decoder norm reference");
        }
        expected_norm = post;
    }
    const auto fused = [&] {
        return fused_post_norm_on_metax(runtime, projected, residual, post_weight, next_weight, scale, eps, next_eps);
    };
    const auto compare = [&](const Tensor &normalized) {
        if (!normalized || read(residual) != read(expected_residual) || read(normalized) != read(expected_norm)) {
            throw std::runtime_error("Gemma 4 Unified fused decoder norm mismatched the separate BF16 operations");
        }
    };

    residual->copy_from(runtime, initial);
    compare(fused());
    runtime.startGraphRecording(true);
    const auto normalized = fused();
    const auto graph = runtime.stopGraphRecording();
    residual->copy_from(runtime, initial);
    graph->run();
    compare(normalized);
}

void check_decode_qkv_norm_rope_write_kv(Runtime &runtime, size_t dim, bool share_kv, size_t kv_heads = 8) {
    constexpr size_t query_heads = 16, max_seq = 5;
    constexpr size_t table_rows = 7;
    constexpr float epsilon = 1e-6f;
    constexpr auto dtype = DataType::kBFloat16;
    const Device cpu{Device::Type::kCpu, 0};
    const auto input = [&](const Shape &shape, auto value_at) {
        auto tensor = Tensor::empty(runtime, shape, dtype);
        std::vector<bf16_t> values(tensor->numel());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = utils::cast<bf16_t>(value_at(i));
        }
        tensor->copy_from(runtime, Tensor::from_blob(values.data(), shape, dtype, cpu));
        return tensor;
    };
    const size_t packed_heads = query_heads + (share_kv ? 1 : 2) * kv_heads;
    const auto packed = input({1, packed_heads * dim}, [](size_t i) {
        return static_cast<float>(static_cast<int>(i * 37 % 251) - 125) / 113.0f;
    });
    const auto q_weight = input({dim}, [](size_t i) { return 0.625f + (i % 23) * 0.03125f; });
    const auto k_weight = input({dim}, [](size_t i) { return 1.375f - (i % 19) * 0.046875f; });
    const auto unit_weight = input({dim}, [](size_t) { return 1.0f; });
    const auto rope_table = input({table_rows, dim}, [dim](size_t i) {
        const size_t pair = i % (dim / 2);
        const float angle = (i / dim) * (pair + 1) * 0.013f;
        return i % dim < dim / 2 ? std::cos(angle) : std::sin(angle);
    });
    const auto cos = rope_table->narrow({{1, 0, dim / 2}});
    const auto sin = rope_table->narrow({{1, dim / 2, dim / 2}});
    auto positions = Tensor::empty(runtime, {1}, DataType::kInt64);
    auto past = Tensor::empty(runtime, {1}, DataType::kInt32);
    const Shape cache_shape{kv_heads, max_seq, dim};
    const auto kc = input(cache_shape, [](size_t) { return -2.0f; });
    const auto vc = input(cache_shape, [](size_t) { return 3.0f; });
    const auto ref_kc = input(cache_shape, [](size_t) { return -2.0f; });
    const auto ref_vc = input(cache_shape, [](size_t) { return 3.0f; });
    const auto set_positions = [&](int64_t position, int32_t slot) {
        runtime.memcpyH2D(positions->data(), &position, sizeof(position), false);
        runtime.memcpyH2D(past->data(), &slot, sizeof(slot), false);
    };
    const auto split = [&](size_t head, size_t heads) {
        return packed->narrow({{1, head * dim, heads * dim}})->squeeze(0)->view({1, heads, dim});
    };
    const auto fused = [&] {
        return decode_qkv_norm_rope_write_kv(runtime, packed, q_weight, k_weight, positions, cos, sin,
                                             kc, vc, past, query_heads, share_kv, epsilon);
    };
    const auto read = [&](const Tensor &tensor) {
        std::vector<bf16_t> bits(tensor->numel());
        Tensor::from_blob(bits.data(), tensor->shape(), dtype, cpu)->copy_from(runtime, tensor);
        return bits;
    };
    const auto compare = [&](const Tensor &q) {
        auto ref_q = rms_norm_on_device(runtime, split(0, query_heads), q_weight, epsilon);
        auto ref_k = rms_norm_on_device(runtime, split(query_heads, kv_heads), k_weight, epsilon);
        const auto ref_v = rms_norm_on_device(
            runtime, split(query_heads + (share_kv ? 0 : kv_heads), kv_heads), unit_weight, epsilon);
        if (!rotate_qk_on_metax(runtime, ref_q, ref_k, positions, cos, sin)) {
            throw std::runtime_error("Gemma 4 Unified unfused MetaX RoPE was not selected");
        }
        decode_write_kv(runtime, ref_k, ref_v, ref_kc, ref_vc, past);
        if (!q || q->shape() != ref_q->shape() || read(q) != read(ref_q)
            || read(kc) != read(ref_kc) || read(vc) != read(ref_vc)) {
            throw std::runtime_error("Gemma 4 Unified fused decode QKV mismatched unfused BF16 at head dim "
                                     + std::to_string(dim));
        }
    };

    set_positions(1, 2);
    compare(fused());

    set_positions(0, 0);
    runtime.startGraphRecording(true);
    const auto graph_q = fused();
    const auto graph = runtime.stopGraphRecording();
    // Change the RoPE position and the cache slot independently after capture.
    for (const auto &[position, slot] : {std::pair<int64_t, int32_t>{4, 1}, {6, 4}, {3, -1}, {5, max_seq}}) {
        set_positions(position, slot);
        graph->run();
        compare(graph_q);
    }
}

void check_device_decode(Runtime &runtime, size_t dim) {
    constexpr size_t length = 4097;
    constexpr auto dtype = DataType::kBFloat16;
    const Device cpu{Device::Type::kCpu, 0};
    auto q = Tensor::empty(runtime, {1, 2, dim}, dtype);
    auto k = Tensor::empty(runtime, {1, 1, dim}, dtype);
    auto v = Tensor::empty(runtime, {1, 1, dim}, dtype);
    auto kc = Tensor::empty(runtime, {1, length + 3, dim}, dtype);
    auto vc = Tensor::empty(runtime, kc->shape(), dtype);
    auto past = Tensor::empty(runtime, {1}, DataType::kInt32);
    auto total = Tensor::empty(runtime, {1}, DataType::kInt32);
    for (const auto &tensor : {q, k, v, kc, vc}) {
        runtime.setDeviceMemory(const_cast<std::byte *>(tensor->data()), 0, tensor->nbytes());
    }
    std::vector<bf16_t> unit(dim, utils::cast<bf16_t>(0.0f));
    unit[0] = utils::cast<bf16_t>(1.0f);
    v->copy_from(runtime, Tensor::from_blob(unit.data(), v->shape(), dtype, cpu));
    auto lengths = [&](int32_t current) {
        const int32_t previous = current - 1;
        runtime.memcpyH2D(past->data(), &previous, sizeof(previous), false);
        runtime.memcpyH2D(total->data(), &current, sizeof(current), false);
    };
    // Capture once with a short prefix, then replay with a longer prefix
    // that crosses the shared score limit. The value lives in the new slot.
    lengths(1);
    runtime.startGraphRecording(true);
    decode_write_kv(runtime, k, v, kc, vc, past);
    auto logits = decode_attention(runtime, q, kc, vc, total, 0);
    auto graph = runtime.stopGraphRecording();
    std::vector<bf16_t> result(2 * dim);
    auto host = Tensor::from_blob(result.data(), logits->shape(), dtype, cpu);
    for (const int32_t current : {2, static_cast<int32_t>(length)}) {
        lengths(current);
        graph->run();
        host->copy_from(runtime, logits);
        const auto expected = utils::cast<float>(utils::cast<bf16_t>(1.0f / current));
        if (utils::cast<float>(result[0]) != expected || utils::cast<float>(result[dim]) != expected
            || utils::cast<float>(result[1]) != 0.0f) {
            throw std::runtime_error("Gemma 4 Unified device decode failed to use the replay length");
        }
        // Leave only the newly written slot visible to the next assertion.
        auto previous = vc->narrow({{1, static_cast<size_t>(current - 1), 1}});
        runtime.setDeviceMemory(previous->data(), 0, previous->nbytes());
    }
    lengths(length);
    decode_write_kv(runtime, k, v, kc, vc, past);
    host->copy_from(runtime, decode_attention(runtime, q, kc, vc, total, 1));
    if (utils::cast<float>(result[0]) != 1.0f) {
        throw std::runtime_error("Gemma 4 Unified device decode did not apply the sliding window");
    }

    // Verify exact BF16 probability rounding and odd-split shuffle safety across 17, 2049, 4095, 4096, 4097
    // with multiple KV heads and non-zero nonuniform Q/K/V.
    auto q2 = Tensor::empty(runtime, {1, 4, dim}, dtype);
    auto kc2 = Tensor::empty(runtime, {2, length + 1, dim}, dtype);
    auto vc2 = Tensor::empty(runtime, {2, length + 1, dim}, dtype);
    for (const auto &tensor : {q2, kc2, vc2}) {
        runtime.setDeviceMemory(const_cast<std::byte *>(tensor->data()), 0, tensor->nbytes());
    }
    std::vector<bf16_t> q2_host(4 * dim, utils::cast<bf16_t>(0.0f));
    for (size_t h = 0; h < 4; ++h) {
        q2_host[h * dim] = utils::cast<bf16_t>(h % 2 == 0 ? 1.0f : 0.5f);
    }
    q2->copy_from(runtime, Tensor::from_blob(q2_host.data(), q2->shape(), dtype, cpu));
    std::vector<bf16_t> k_hot(dim, utils::cast<bf16_t>(0.0f));
    k_hot[0] = utils::cast<bf16_t>(1.0f);
    std::vector<bf16_t> v_hot(dim, utils::cast<bf16_t>(0.0f));
    v_hot[0] = utils::cast<bf16_t>(1.25f);
    auto k_slot = Tensor::from_blob(k_hot.data(), {1, 1, dim}, dtype, cpu);
    auto v_slot = Tensor::from_blob(v_hot.data(), {1, 1, dim}, dtype, cpu);
    kc2->narrow({{0, 0, 1}, {1, 0, 1}})->copy_from(runtime, k_slot);
    vc2->narrow({{0, 0, 1}, {1, 0, 1}})->copy_from(runtime, v_slot);
    kc2->narrow({{0, 1, 1}, {1, 1, 1}})->copy_from(runtime, k_slot);
    vc2->narrow({{0, 1, 1}, {1, 1, 1}})->copy_from(runtime, v_slot);

    std::vector<bf16_t> out2_host(4 * dim);
    auto out2_blob = Tensor::from_blob(out2_host.data(), {1, 4 * dim}, dtype, cpu);
    for (const size_t window : {0u, 2049u}) {
        for (const int32_t current : {17, 2049, 4095, 4096, 4097}) {
            lengths(current);
            out2_blob->copy_from(runtime, decode_attention(runtime, q2, kc2, vc2, total, window));
            const auto visible = window ? std::min(window, static_cast<size_t>(current)) : current;
            for (size_t h = 0; h < 4; ++h) {
                const float score = h % 2 == 0 ? 1.0f : 0.5f;
                const auto hot_slot = h / 2;
                const float prob = utils::cast<float>(utils::cast<bf16_t>(
                    1.0f / (1.0f + (visible - 1) * std::exp(-score))));
                const float expected = current - visible <= hot_slot
                                         ? utils::cast<float>(utils::cast<bf16_t>(prob * 1.25f))
                                         : 0.0f;
                if (utils::cast<float>(out2_host[h * dim]) != expected
                    || utils::cast<float>(out2_host[h * dim + 1]) != 0.0f) {
                    throw std::runtime_error("Gemma 4 Unified device decode mismatched exact BF16 reference at length "
                                             + std::to_string(current));
                }
            }
        }
    }
}

void check_short_decode_value_order(Runtime &runtime) {
    constexpr size_t length = 22, dim = 16;
    constexpr auto dtype = DataType::kBFloat16;
    const Device cpu{Device::Type::kCpu, 0};
    auto q = Tensor::empty(runtime, {1, 1, dim}, dtype);
    auto k = Tensor::empty(runtime, {1, length, dim}, dtype);
    auto v = Tensor::empty(runtime, k->shape(), dtype);
    auto total = Tensor::empty(runtime, {1}, DataType::kInt32);
    runtime.setDeviceMemory(const_cast<std::byte *>(q->data()), 0, q->nbytes());
    runtime.setDeviceMemory(const_cast<std::byte *>(k->data()), 0, k->nbytes());
    const int32_t count = length;
    runtime.memcpyH2D(total->data(), &count, sizeof(count), false);

    // The two-wide GEMV tree cancels columns 0 and 4 before adding column 2.
    // Summing the same products in sequence drops the small term.
    constexpr float small = 0x1p-26f;
    std::vector<bf16_t> values(length * dim, utils::cast<bf16_t>(0.0f));
    values[0] = utils::cast<bf16_t>(1.0f);
    values[2 * dim] = utils::cast<bf16_t>(small);
    values[4 * dim] = utils::cast<bf16_t>(-1.0f);
    v->copy_from(runtime, Tensor::from_blob(values.data(), v->shape(), dtype, cpu));
    auto result = decode_attention(runtime, q, k, v, total, 0);
    std::vector<bf16_t> actual(dim);
    Tensor::from_blob(actual.data(), result->shape(), dtype, cpu)->copy_from(runtime, result);
    const float probability = utils::cast<float>(utils::cast<bf16_t>(1.0f / length));
    const auto expected = utils::cast<float>(utils::cast<bf16_t>(probability * small));
    if (utils::cast<float>(actual[0]) != expected) {
        throw std::runtime_error("Gemma 4 Unified short decode changed the BF16 value accumulation order");
    }
}

} // namespace

int main(int argc, char **argv) {
    const std::string name = argc == 2 ? argv[1] : "";
    Device::Type device;
    if (name == "metax") {
        device = Device::Type::kMetax;
    } else if (name == "ascend") {
        device = Device::Type::kAscend;
    } else if (name == "nvidia") {
        device = Device::Type::kNvidia;
    } else if (name == "cpu") {
        device = Device::Type::kCpu;
    } else {
        throw std::invalid_argument("expected nvidia, metax, ascend, or cpu device");
    }
    auto runtime = Runtime::create(Device{device, 0});
    check_attention(*runtime, 12, 12, 512, 16, 1, 0, {{3, 7}});
    check_attention(*runtime, 8, 12, 256, 16, 8, 4, {{2, 9}});
    check_attention(*runtime, 1, 12, 512, 16, 1, 0, {});
    check_attention(*runtime, 1, 12, 256, 16, 8, 4, {});
    check_attention(*runtime, 269, 272, 16, 4, 2, 8, {{244, 266}, {267, 271}});
    check_attention<bf16_t>(*runtime, 8, 12, 16, 4, 2, 4, {{4, 7}, {8, 12}});
    check_attention<bf16_t>(*runtime, 12, 12, 512, 16, 1, 0, {});
    check_attention<bf16_t>(*runtime, 8, 12, 256, 16, 8, 4, {{2, 9}});
    check_attention<bf16_t>(*runtime, 280, 280, 16, 4, 2, 128, {{7, 270}});
    check_attention<bf16_t>(*runtime, 1, 12, 512, 16, 1, 0, {});
    check_attention<bf16_t>(*runtime, 1, 12, 256, 16, 8, 4, {});
    std::vector<Range> many_ranges;
    for (size_t index = 0; index < 33; ++index) {
        many_ranges.emplace_back(3 * index, 3 * index + 2);
    }
    check_attention<bf16_t>(*runtime, 100, 102, 16, 4, 2, 4, many_ranges);
    check_probability_rounding(*runtime);
    check_fused_rounding(*runtime);
    if (is_metax_decode_supported(*runtime)) {
        check_fused_decoder_norm(*runtime, 1, 3840, false);
        check_fused_decoder_norm(*runtime, 1, 3840, true);
        check_fused_decoder_norm(*runtime, 32, 3840, true);
        check_fused_decoder_norm(*runtime, 32, 256, false);
        check_decode_qkv_norm_rope_write_kv(*runtime, 256, false);
        check_decode_qkv_norm_rope_write_kv(*runtime, 512, true);
        check_decode_qkv_norm_rope_write_kv(*runtime, 512, true, 1);
        check_short_decode_value_order(*runtime);
        check_device_decode(*runtime, 256);
        check_device_decode(*runtime, 512);
    }
}
