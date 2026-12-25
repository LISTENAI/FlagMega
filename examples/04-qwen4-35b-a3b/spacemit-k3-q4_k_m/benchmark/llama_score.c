/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

static std::vector<llama_token> tokens(const char *text) {
    std::stringstream input(text);
    std::vector<llama_token> result;
    std::string token;
    while (std::getline(input, token, ',')) result.push_back(std::stoi(token));
    if (result.empty()) throw std::invalid_argument("expected token IDs");
    return result;
}

static void decode(llama_context *context, llama_token *data, int count) {
    if (llama_decode(context, llama_batch_get_one(data, count))) {
        throw std::runtime_error("llama.cpp decode failed");
    }
}

int main(int argc, char **argv) {
    try {
        if (argc != 6) throw std::invalid_argument("usage: llama_score LIB_DIR MODEL PROMPT TARGETS LOGITS");
        auto prompt = tokens(argv[3]);
        const auto targets = tokens(argv[4]);
        ggml_backend_load_all_from_path(argv[1]);
        llama_backend_init();
        ggml_backend_dev_t devices[]{ggml_backend_dev_by_name("SPACEMIT0"), nullptr};
        if (!devices[0]) throw std::runtime_error("SPACEMIT0 unavailable");
        auto model_params = llama_model_default_params();
        model_params.devices = devices;
        model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
        model_params.lazy_mode = LLAMA_LAZY_MODE_ON;
        model_params.n_gpu_layers = 99;
        model_params.load_mtp = false;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[2], model_params), llama_model_free);
        if (!model) throw std::runtime_error("llama.cpp model load failed");
        const auto vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        auto params = llama_context_default_params();
        params.n_ctx = 1024;
        params.n_batch = 512;
        params.n_ubatch = 128;
        params.n_threads = 8;
        params.n_threads_batch = 8;
        std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), params),
                                                                    llama_free);
        if (!context) throw std::runtime_error("llama.cpp context creation failed");
        decode(context.get(), prompt.data(), prompt.size());
        for (std::size_t i = 0; i < targets.size(); ++i) {
            auto target = targets[i];
            const auto *logits = llama_get_logits_ith(context.get(), -1);
            if (!logits || target < 0 || target >= vocabulary) throw std::runtime_error("invalid scoring row");
            if (i == 0) {
                std::ofstream output(argv[5], std::ios::binary);
                output.write(reinterpret_cast<const char *>(logits), vocabulary * sizeof(float));
                if (!output) throw std::runtime_error("could not save llama.cpp logits");
            }
            const auto best = static_cast<int>(std::max_element(logits, logits + vocabulary) - logits);
            int second = best == 0 ? 1 : 0;
            double sum = 0;
            for (int token = 0; token < vocabulary; ++token) {
                if (!std::isfinite(logits[token])) throw std::runtime_error("nonfinite llama.cpp logits");
                if (token != best && logits[token] > logits[second]) second = token;
                sum += std::exp(double(logits[token]) - logits[best]);
            }
            const double nll = std::log(sum) + (double(logits[best]) - logits[target]);
            std::cout << std::setprecision(17) << "{\"target\":" << target << ",\"argmax\":" << best
                      << ",\"second\":" << second << ",\"top_gap\":" << double(logits[best]) - logits[second]
                      << ",\"nll\":" << nll << '}' << std::endl;
            if (i + 1 < targets.size()) decode(context.get(), &target, 1);
        }
    } catch (const std::exception &error) {
        std::cerr << "llama_score: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
