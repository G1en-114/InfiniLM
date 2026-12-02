#include "models/gemma4_unified/gemma4_unified_attention.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infinilm::runtime;
using infinilm::models::gemma4_unified::attend;
using Range = std::pair<size_t, size_t>;

bool visible(size_t q, size_t k, size_t window, const std::vector<Range> &vision) {
    if (!window) {
        return k <= q;
    }
    if (k <= q && q - k >= window) {
        return false;
    }
    return k <= q || std::any_of(vision.begin(), vision.end(), [q, k](const Range &span) {
               return std::min(q, k) >= span.first && std::max(q, k) < span.second;
           });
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

    auto result = attend(runtime, input(query, {rows, heads, dim}), input(key, {length, kv_heads, dim}),
                         input(value, {length, kv_heads, dim}), window, vision);
    std::vector<Scalar> actual(query.size());
    auto host_output = Tensor::from_blob(actual.data(), {rows, heads * dim}, dtype, cpu);
    host_output->copy_from(runtime, result);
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
                if (!std::isfinite(got) || std::abs(got - weighted_value[d] / weight_sum) > tolerance) {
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
    auto result = attend(runtime, input(query, {1, 1, dim}), input(key, {3, 1, dim}),
                         input(value, {3, 1, dim}), 0, {});
    std::vector<bf16_t> actual(dim);
    Tensor::from_blob(actual.data(), {1, dim}, dtype, cpu)->copy_from(runtime, result);
    // The basis vectors expose the three softmax probabilities directly.
    const float expected[] = {0.326171875f, 0.578125f, 0.09765625f};
    for (size_t column = 0; column < 3; ++column) {
        if (utils::cast<float>(actual[column]) != expected[column]) {
            throw std::runtime_error("Gemma 4 Unified softmax rounded before normalization");
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    const std::string name = argc == 2 ? argv[1] : "";
    if (name != "nvidia" && name != "metax") {
        throw std::invalid_argument("expected nvidia or metax device");
    }
    const auto device = name == "metax" ? Device::Type::kMetax : Device::Type::kNvidia;
    auto runtime = Runtime::create(Device{device, 0});
    check_attention(*runtime, 12, 12, 512, 16, 1, 0, {{3, 7}});
    check_attention(*runtime, 8, 12, 256, 16, 8, 4, {{2, 9}});
    check_attention(*runtime, 1, 12, 512, 16, 1, 0, {});
    check_attention(*runtime, 1, 12, 256, 16, 8, 4, {});
    check_attention(*runtime, 77, 80, 16, 4, 2, 8, {{60, 75}, {76, 79}});
    check_attention<bf16_t>(*runtime, 12, 12, 512, 16, 1, 0, {});
    check_attention<bf16_t>(*runtime, 8, 12, 256, 16, 8, 4, {{2, 9}});
    check_attention<bf16_t>(*runtime, 1, 12, 512, 16, 1, 0, {});
    check_attention<bf16_t>(*runtime, 1, 12, 256, 16, 8, 4, {});
    check_probability_rounding(*runtime);
}
