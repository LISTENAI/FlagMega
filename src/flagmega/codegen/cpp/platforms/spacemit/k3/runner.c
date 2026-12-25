/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <ftt/arch/spacemit/runtime.h>

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

using ftt::k3::Runtime;
using ftt::k3::monotonic_ns;
using ftt::k3::require;

static int parse_int(std::string_view value) {
    int result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size(), "invalid integer");
    return result;
}

static std::vector<int> parse_tokens(std::string_view value) {
    std::vector<int> result;
    while (!value.empty()) {
        const auto comma = value.find(',');
        result.push_back(parse_int(value.substr(0, comma)));
        if (comma == std::string_view::npos) break;
        value.remove_prefix(comma + 1);
    }
    return result;
}

static void save_logits(const Runtime &runtime, const char *path) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(runtime.logits()), runtime.vocab() * sizeof(float));
    require(output.good(), "could not save logits");
}

static void score(Runtime &runtime, const std::vector<int> &prompt, const std::vector<int> &targets,
                  const char *logits_path) {
    int next = runtime.step(prompt);
    if (logits_path) save_logits(runtime, logits_path);
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const auto target = targets[i];
        const auto *logits = runtime.logits();
        require(target >= 0 && target < runtime.vocab(), "target outside vocabulary");
        int second = next == 0 ? 1 : 0;
        double sum = 0;
        for (ftt::k3::Index j = 0; j < runtime.vocab(); ++j) {
            if (!std::isfinite(logits[j])) throw std::runtime_error("nonfinite teacher-forced logits");
            if (j != next && logits[j] > logits[second]) second = static_cast<int>(j);
            sum += std::exp(double(logits[j]) - logits[next]);
        }
        const double nll = std::log(sum) + (double(logits[next]) - logits[target]);
        std::cout << std::setprecision(17) << "{\"target\":" << target << ",\"argmax\":" << next
                  << ",\"nll\":" << nll << ",\"second\":" << second
                  << ",\"top_gap\":" << double(logits[next]) - logits[second]
                  << '}' << std::endl;
        if (i + 1 < targets.size()) next = runtime.step({target});
    }
}

int main(int argc, char **argv) {
    try {
        require(argc >= 3, "usage: k3_runner ARTIFACT TOKEN_IDS [--steps N] [--runs N] "
                           "[--warmup N] [--scan-prompt] [--profile] [--logits FILE] "
                           "[--expect TOKEN_IDS] [--teacher-force TOKEN_IDS]");
        int steps = 0, runs = 1, warmup = 0;
        bool scan = false;
        const char *profile_env = std::getenv("FLAGMEGA_K3_PROFILE");
        const std::string_view profile_mode = profile_env ? profile_env : "";
        bool profile = profile_mode == "1";
        const bool profile_prefill = profile_mode == "2";
        const char *logits_path = nullptr;
        std::vector<int> expected, targets;
        for (int i = 3; i < argc; ++i) {
            const std::string_view flag = argv[i];
            if (flag == "--profile") profile = true;
            else if (flag == "--scan-prompt") scan = true;
            else {
                require(i + 1 < argc, "missing option value");
                if (flag == "--steps") steps = parse_int(argv[++i]);
                else if (flag == "--runs") runs = parse_int(argv[++i]);
                else if (flag == "--warmup") warmup = parse_int(argv[++i]);
                else if (flag == "--logits") logits_path = argv[++i];
                else if (flag == "--expect") expected = parse_tokens(argv[++i]);
                else if (flag == "--teacher-force") {
                    targets = parse_tokens(argv[++i]);
                    require(!targets.empty(), "teacher forcing requires target tokens");
                }
                else throw std::runtime_error("unknown option: " + std::string(flag));
            }
        }
        require(steps >= 0 && runs >= 1 && warmup >= 0, "invalid run count");
        require(expected.empty() || expected.size() == std::size_t(steps) + 1, "unexpected reference length");
        const auto prompt = parse_tokens(argv[2]);
        Runtime runtime(argv[1]);
        require(!prompt.empty() && prompt.size() <= std::size_t(runtime.max_batch()),
                "prompt length exceeds artifact limit");
        if (!targets.empty()) {
            require(steps == 0 && runs == 1 && warmup == 0 && expected.empty() && !scan && !profile && !profile_prefill,
                    "teacher forcing requires a single unprofiled prefill and explicit target sequence");
            score(runtime, prompt, targets, logits_path);
            return 0;
        }
        for (int iteration = -warmup; iteration < runs; ++iteration) {
            runtime.reset();
            int next = 0;
            std::vector<std::uint64_t> prefill_operator_spans_ns;
            const auto start = monotonic_ns();
            if (scan) {
                for (const auto token : prompt) next = runtime.step({token});
            } else {
                next = runtime.step(prompt, profile_prefill && iteration >= 0 ? &prefill_operator_spans_ns : nullptr);
            }
            const auto prefill_ns = monotonic_ns() - start;
            std::vector<int> generated{next};
            if (logits_path && iteration == 0) save_logits(runtime, logits_path);
            bool finite = std::all_of(runtime.logits(), runtime.logits() + runtime.vocab(),
                                      [](float x) { return std::isfinite(x); });
            std::vector<std::uint64_t> operator_spans_ns, decode_ns;
            std::uint64_t first_step_start = 0;
            for (int i = 0; i < steps && (expected.empty() || next == expected[i]); ++i) {
                const auto step_start = monotonic_ns();
                if (i == 0) first_step_start = step_start;
                next = runtime.step({next}, profile && iteration >= 0 && i == 0 ? &operator_spans_ns : nullptr);
                decode_ns.push_back(monotonic_ns() - step_start);
                generated.push_back(next);
                finite &= std::all_of(runtime.logits(), runtime.logits() + runtime.vocab(),
                                      [](float x) { return std::isfinite(x); });
            }
            const auto total_decode_ns = std::accumulate(decode_ns.begin(), decode_ns.end(), std::uint64_t{0});
            timespec resolution{};
            require(clock_getres(CLOCK_MONOTONIC, &resolution) == 0, "could not query profiling clock");
            require(finite, "nonfinite logits");
            if (iteration < 0) continue;
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            const auto array = [](const auto &values) {
                std::cout << '[';
                for (std::size_t i = 0; i < values.size(); ++i) {
                    if (i) std::cout << ',';
                    std::cout << values[i];
                }
                std::cout << ']';
            };
            std::cout << "{\"prefill_ns\":" << prefill_ns << ",\"decode_ns\":" << total_decode_ns
                      << ",\"clock_resolution_ns\":" << (std::uint64_t(resolution.tv_sec) * 1000000000 + resolution.tv_nsec)
                      << ",\"max_rss_kib\":" << usage.ru_maxrss << ",\"finite\":true,\"tokens\":";
            array(generated);
            if (!expected.empty() && next != expected[generated.size() - 1]) {
                const auto reference = expected[generated.size() - 1];
                require(reference >= 0 && reference < runtime.vocab(), "reference token outside vocabulary");
                std::cout << ",\"first_mismatch\":{\"index\":" << generated.size() - 1
                          << ",\"actual_logit\":" << runtime.logits()[next]
                          << ",\"expected_logit\":" << runtime.logits()[reference] << '}';
            }
            std::cout << ",\"decode_step_ns\":";
            array(decode_ns);
            std::cout << ",\"first_step_start_ns\":" << first_step_start << ",\"operator_spans_ns\":";
            array(operator_spans_ns);
            if (profile_prefill) {
                std::cout << ",\"prefill_operator_spans_ns\":";
                array(prefill_operator_spans_ns);
            }
            std::cout << '}' << std::endl;
        }
    } catch (const std::exception &error) {
        std::cerr << "k3_runner: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
