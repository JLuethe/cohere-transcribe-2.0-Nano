#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

extern "C" ggml_backend_reg_t ggml_backend_hexagon_reg();

namespace {
constexpr char tensor_name[] = "enc.blk.0.ff1.up.weight";
constexpr int input_width = 768;
constexpr int output_width = 2304;
constexpr int frames = 128;
constexpr int trials = 6;
constexpr double max_relative_l2 = 0.025;

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Samples = std::array<std::vector<float>, 2>;

std::vector<char> read_projection(const char * path) {
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> model(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!model) throw std::runtime_error("Could not open Nano GGUF metadata.");

    const int64_t index = gguf_find_tensor(model.get(), tensor_name);
    if (index < 0) throw std::runtime_error("The Nano encoder projection is missing.");
    const auto * shape = gguf_get_tensor_ne(model.get(), index);
    const size_t size = ggml_row_size(GGML_TYPE_Q8_0, input_width) * output_width;
    if (gguf_get_tensor_type(model.get(), index) != GGML_TYPE_Q8_0 ||
        shape[0] != input_width || shape[1] != output_width || shape[2] != 1 || shape[3] != 1 ||
        gguf_get_tensor_size(model.get(), index) != size) {
        throw std::runtime_error("Unexpected Nano projection layout. Use the project's Q8_0 model.");
    }

    std::ifstream input(path, std::ios::binary);
    input.seekg(gguf_get_data_offset(model.get()) + gguf_get_tensor_offset(model.get(), index));
    std::vector<char> weights(size);
    if (!input.read(weights.data(), weights.size())) throw std::runtime_error("Short read of encoder weights.");
    return weights;
}

Samples project(ggml_backend_t backend, const std::vector<char> & weights, const Samples & inputs) {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true}), ggml_free);
    if (!context) throw std::runtime_error("Could not create the projection graph.");

    auto * w = ggml_new_tensor_2d(context.get(), GGML_TYPE_Q8_0, input_width, output_width);
    auto * x = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, input_width, frames);
    auto * y = ggml_mul_mat(context.get(), w, x);
    ggml_set_name(w, tensor_name);
    if (!ggml_backend_supports_op(backend, y)) throw std::runtime_error("The backend rejected the projection.");

    auto * graph = ggml_new_graph_custom(context.get(), 32, false);
    ggml_build_forward_expand(graph, y);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(context.get(), backend), ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("Could not allocate the projection buffer.");

    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    Samples outputs;
    for (auto & output : outputs) output.resize(output_width * frames);

    std::array<double, trials - 1> timings{};
    for (int trial = 0; trial < trials; ++trial) {
        const int sample = trial % inputs.size();
        const auto start = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(x, inputs[sample].data(), 0, ggml_nbytes(x));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("The projection failed to execute.");
        }
        ggml_backend_tensor_get(y, outputs[sample].data(), 0, ggml_nbytes(y));
        if (trial > 0) {
            timings[trial - 1] = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
        }
    }
    std::sort(timings.begin(), timings.end());
    std::printf("%s projection median (with input and output transfers) %.1f µs\n",
                ggml_backend_name(backend), timings[timings.size() / 2]);
    return outputs;
}

double relative_l2(const std::vector<float> & reference, const std::vector<float> & output) {
    double power = 0;
    double error = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        if (!std::isfinite(reference[i]) || !std::isfinite(output[i])) {
            throw std::runtime_error("The projection produced a nonfinite result.");
        }
        const double value = reference[i];
        const double delta = value - output[i];
        power += value * value;
        error += delta * delta;
    }
    if (power == 0) throw std::runtime_error("The CPU projection produced an all-zero output.");
    return std::sqrt(error / power);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2 && (argc != 3 || std::string_view(argv[2]) != "--cpu-only")) {
        std::fprintf(stderr, "Usage: %s model.gguf [--cpu-only]\n", argv[0]);
        return 2;
    }

    try {
        const auto weights = read_projection(argv[1]);
        std::printf("Loaded %s (Q8_0, %d by %d) for %d synthetic frames.\n",
                    tensor_name, input_width, output_width, frames);
        Samples inputs;
        std::mt19937 random(119);
        for (auto & input : inputs) {
            input.resize(input_width * frames);
            for (auto & value : input) value = (static_cast<int>(random() % 1024) - 512) / 512.0f;
        }

        const Backend cpu(ggml_backend_cpu_init(), ggml_backend_free);
        if (!cpu) throw std::runtime_error("Could not initialize the CPU backend.");
        ggml_backend_cpu_set_n_threads(cpu.get(), 12);
        const auto reference = project(cpu.get(), weights, inputs);
        if (relative_l2(reference[0], reference[1]) < 0.1) {
            throw std::runtime_error("The CPU output did not change sufficiently between inputs.");
        }
        if (argc == 3) {
            std::puts("CPU projection check passed for both inputs.");
            return 0;
        }

        const auto registry = ggml_backend_hexagon_reg();
        if (!registry || ggml_backend_reg_dev_count(registry) < 1) throw std::runtime_error("No Hexagon device found.");
        const auto device = ggml_backend_reg_dev_get(registry, 0);
        if (!device || std::string_view(ggml_backend_dev_name(device)) != "HTP0") {
            throw std::runtime_error("Could not select HTP0.");
        }
        const Backend npu(ggml_backend_dev_init(device, nullptr), ggml_backend_free);
        if (!npu) throw std::runtime_error("Could not initialize HTP0 over FastRPC.");
        const auto candidate = project(npu.get(), weights, inputs);

        bool passed = true;
        for (size_t i = 0; i < candidate.size(); ++i) {
            const double error = relative_l2(reference[i], candidate[i]);
            std::printf("Input %zu relative L2 error %.6f (limit %.3f)\n", i + 1, error, max_relative_l2);
            passed = passed && error <= max_relative_l2;
        }
        std::puts(passed ? "HTP0 projection matched the CPU within tolerance." : "HTP0 projection parity failed.");
        return passed ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
