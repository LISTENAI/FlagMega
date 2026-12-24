#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>
#include <new>

#include "kernels.h"

namespace ftt::k3 {
#if defined(FTT_RVV)
template<bool Ordered = false, class Load>
inline void dot_four(const float *a, Index stride, Index width, Index count, Load load, float *out) {
    const auto available = __riscv_vsetvlmax_e32m4();
    const auto lanes = std::min<std::size_t>(width, Ordered ? std::min<std::size_t>(16, available) : available);
    auto y0 = __riscv_vfmv_v_f_f32m4(0.f, lanes), y1 = y0, y2 = y0, y3 = y0;
    for (Index i = 0; i < width; i += lanes) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - i));
        const auto v = load(i, vl);
        y0 = __riscv_vfmacc_vv_f32m4_tu(y0, v, __riscv_vle32_v_f32m4(a + i, vl), vl);
        if (count > 1) y1 = __riscv_vfmacc_vv_f32m4_tu(y1, v, __riscv_vle32_v_f32m4(a + stride + i, vl), vl);
        if (count > 2) y2 = __riscv_vfmacc_vv_f32m4_tu(y2, v, __riscv_vle32_v_f32m4(a + 2 * stride + i, vl), vl);
        if (count > 3) y3 = __riscv_vfmacc_vv_f32m4_tu(y3, v, __riscv_vle32_v_f32m4(a + 3 * stride + i, vl), vl);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    const auto sum = [&](vfloat32m4_t values) {
        const auto total = Ordered ? __riscv_vfredosum_vs_f32m4_f32m1(values, zero, lanes)
                                   : __riscv_vfredusum_vs_f32m4_f32m1(values, zero, lanes);
        return __riscv_vfmv_f_s_f32m1_f32(total);
    };
    out[0] = sum(y0);
    if (count > 1) out[1] = sum(y1);
    if (count > 2) out[2] = sum(y2);
    if (count > 3) out[3] = sum(y3);
}
#endif

template<class Fn>
inline void parallel_sequence(Index work, Fn fn) {
    // Use the same RVV width for the reductions and BF16 rounding in both
    // token scans and prefill. Keep sequence work on the X100 cluster.
    arch::parallel_for_x100(0, work, fn);
}

template<class Fn>
inline void parallel_sequence_streaming(Index tokens, Index work, Fn fn) {
    if (tokens >= 32) arch::parallel_for_all_16(work, fn);
    else decode_for(work, fn);
}

class RopeTable {
public:
    void prepare(Index rows, int dim, double theta, Index step) {
        const Index half = dim / 2;
        if (dim != dim_ || theta != theta_ || step != step_) {
            rows_ = 0;
            capacity_ = 0;
            dim_ = dim;
            theta_ = theta;
            step_ = step;
        }
        if (rows <= rows_) return;
        if (rows > capacity_) {
            capacity_ = std::max(rows, 2 * capacity_);
            values_ = std::make_unique_for_overwrite<float[]>(2 * capacity_ * half);
            rows_ = 0;
        }
        for (Index lane = 0; lane < half; ++lane) {
            const float frequency = std::pow(theta, -2.0 * lane / dim);
            for (Index pos = rows_; pos < rows; ++pos) {
                const float phase = float(pos * step) * frequency;
                const Index at = 2 * (pos * half + lane);
                values_[at] = std::cos(phase);
                values_[at + 1] = std::sin(phase);
            }
        }
        rows_ = rows;
    }

    const float *at(Index pos, Index lane) const {
        return values_.get() + 2 * (pos * (dim_ / 2) + lane);
    }

private:
    Index rows_ = 0, capacity_ = 0, step_ = 0;
    int dim_ = 0;
    double theta_ = 0;
    std::unique_ptr<float[]> values_;
};

[[gnu::noinline]] inline void rotary(Args inputs, Args outputs, int dim, double theta, float scale) {
    const auto &length = arg(inputs, 2);
    const auto &cosine = arg(outputs, 0), &sine = arg(outputs, 1);
    const Index width = cosine.size() / cosine.shape[0];
    const Index position = length.integer(0);
    const auto write_row = [&](const RopeTable &table, Index row) {
        for (Index i = row * width; i < (row + 1) * width; ++i) {
            const auto *phase = table.at(position + row, i % width % (dim / 2));
            cosine.set(i, phase[0] * scale);
            sine.set(i, phase[1] * scale);
        }
    };
    if (auto *worker = arch::a100_team()) {
        worker->run_single([&] {
            thread_local RopeTable storage;
            storage.prepare(position + cosine.shape[0], dim, theta, 1);
            for (Index row = 0; row < cosine.shape[0]; ++row) write_row(storage, row);
        });
    } else {
        thread_local RopeTable storage;
        storage.prepare(position + cosine.shape[0], dim, theta, 1);
        // Every row uses the caller's prepared phases, including rows on worker threads.
        parallel_sequence(cosine.shape[0], [&, table = &storage](Index row) { write_row(*table, row); });
    }
}

[[gnu::noinline]] inline void norm_rope(Args inputs, Args outputs, float epsilon, int rot, float bias) {
    const auto &x = arg(inputs, 0), &weight = arg(inputs, 1), &cosine = arg(inputs, 2), &sine = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = weight.size(), vectors = x.size() / width;
    const Index heads = vectors / x.shape[0], rot_width = cosine.size() / cosine.shape[0];
    const auto dispatch = [&](const auto &fn) {
        if (!arch::a100_team() && x.shape[0] == 1 && out.size() <= 4096) {
            for (Index i = 0; i < vectors; ++i) fn(i);
        } else if (x.shape[0] >= 32 || !arch::parallel_for_a100(0, vectors, fn))
            parallel_sequence_streaming(x.shape[0], vectors, fn);
    };
#if defined(FTT_RVV)
    if (x.rank && x.width() == width && x.stride[x.rank - 1] == 1 &&
        out.contiguous && weight.contiguous && cosine.dense_f32() && sine.dense_f32() &&
        vector_float(x.type) && vector_float(out.type) && vector_float(weight.type) &&
        rot % 2 == 0 && rot <= width && (!rot || rot_width == rot / 2 || rot_width >= rot)) {
        dispatch([&](Index row) {
            const Index at = row * width;
            thread_local Scratch<float> storage;
            auto normalized = storage.get(width);
            const Index start = x.offset(at);
            const float *source = x.type == Type::f32 ? x.floats() + start : normalized.data();
            if (x.type != Type::f32) read_floats(x, start, normalized.data(), width);
            const float inverse = 1 / std::sqrt(reduce_f32<true>(source, width, true, false).first / width + epsilon);
            for (Index j = 0; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - j);
                const auto v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(source + j, vl), inverse, vl);
                const auto w = __riscv_vfadd_vf_f32m4(load_vector(weight, j, vl), bias, vl);
                __riscv_vse32_v_f32m4(normalized.data() + j, __riscv_vfmul_vv_f32m4(v, w, vl), vl);
                j += vl;
            }
            const Index half = rot / 2, phase = row / heads * rot_width;
            for (Index j = 0; j < half;) {
                const auto vl = __riscv_vsetvl_e32m4(half - j);
                const auto u = __riscv_vle32_v_f32m4(normalized.data() + j, vl);
                const auto v = __riscv_vle32_v_f32m4(normalized.data() + half + j, vl);
                const auto c0 = __riscv_vle32_v_f32m4(cosine.floats() + phase + j, vl);
                const auto s0 = __riscv_vle32_v_f32m4(sine.floats() + phase + j, vl);
                const auto second = (j + half) % rot_width;
                // A phase row stores either one copy or both copies of the frequencies.
                const auto c1 = rot_width == half ? c0 : __riscv_vle32_v_f32m4(cosine.floats() + phase + second, vl);
                const auto s1 = rot_width == half ? s0 : __riscv_vle32_v_f32m4(sine.floats() + phase + second, vl);
                const auto lo = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(u, c0, vl), __riscv_vfmul_vv_f32m4(v, s0, vl), vl);
                const auto hi = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(v, c1, vl), __riscv_vfmul_vv_f32m4(u, s1, vl), vl);
                store_vector(out, at + j, lo, vl);
                store_vector(out, at + half + j, hi, vl);
                j += vl;
            }
            for (Index j = rot; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - j);
                store_vector(out, at + j, __riscv_vle32_v_f32m4(normalized.data() + j, vl), vl);
                j += vl;
            }
        });
        return;
    }
#endif
    dispatch([&](Index row) {
        const Index first = row * width;
        thread_local Scratch<float> storage;
        auto normalized = storage.get(width);
        if (x.contiguous) read_floats(x, first, normalized.data(), width);
        else for (Index col = 0; col < width; ++col) normalized[col] = x.get(first + col);
        const float square = reduce_f32<true>(normalized.data(), width, true, false).first;
        const float inverse = 1 / std::sqrt(square / width + epsilon);
        for (Index col = 0; col < width; ++col) normalized[col] = (normalized[col] * inverse) * (weight.get(col) + bias);
        for (Index col = 0; col < width; ++col) {
            float v = normalized[col];
            if (col < rot) {
                const Index paired = (col + rot / 2) % rot;
                const Index phase = row / heads * rot_width + col % rot_width;
                const float sign = col < rot / 2 ? -1 : 1;
                v = v * cosine.get(phase) + sign * normalized[paired] * sine.get(phase);
            }
            out.set(first + col, v);
        }
    });
}

inline Index cache_position(const Tensor &cache, const Tensor &blocks, Index layer, Index kind, Index position) {
    const auto block_size = cache.shape[3];
    return blocks.integer(position / block_size) * cache.stride[0] + layer * cache.stride[1]
           + kind * cache.stride[2] + position % block_size * cache.stride[3];
}

[[gnu::noinline]] inline void cache_update(Args inputs, Args outputs, std::string_view kind) {
    const auto &slots = arg(inputs, 0), &cache = arg(outputs, 0), &starts = arg(outputs, 1);
    const auto &length = arg(outputs, 2), &mapping = arg(outputs, 3), &blocks = arg(inputs, 5);
    const Index layer = arg(inputs, 6).integer(0), base = arg(inputs, 3).integer(0);
    const Index rows = slots.shape[0], width = slots.size() / rows;
    if (base < 0 || base + rows > cache.shape[0] * cache.shape[3]) {
        throw std::out_of_range("paged cache capacity");
    }
    parallel_sequence_streaming(rows, rows, [&](Index row) {
        const Index at = cache_position(cache, blocks, layer, kind == "value", base + row);
#if defined(FTT_RVV)
        if (slots.contiguous && vector_float(slots.type) && vector_float(cache.type)) {
            for (Index col = 0; col < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - col);
                store_vector(cache, at + col, load_vector(slots, row * width + col, vl), vl);
                col += vl;
            }
            return;
        }
#endif
        for (Index col = 0; col < width; ++col) cache.set_at(at + col, slots.get(row * width + col));
    });
    arch::a100_single([&] {
        mapping.set_int(0, base);
        starts.set_int(0, 0);
        starts.set_int(1, rows);
        if (arg(inputs, 7).integer(0)) length.set_int(0, base + rows);
    });
}

template<class T>
inline void write_prefix(T *target, Index length, Index width) {
    std::iota(target, target + length, T{0});
    std::fill(target + length, target + width, T{-1});
}

[[gnu::noinline]] inline void qsa(Args inputs, Args outputs, int ratio, int budget, int rotary_dim, double theta, float epsilon) {
    const auto &query = arg(inputs, 0), &cache = arg(inputs, 1), &mapping = arg(inputs, 4);
    const auto &blocks = arg(inputs, 5), &norm = arg(inputs, 7), &out = *outputs.begin();
    const Index layer = arg(inputs, 6).integer(0), base = mapping.integer(0);
    const Index rows = query.shape[0], width = query.width(), heads = query.size() / (rows * width);
    const bool decode = rows < prefill_rows;
    const auto dispatch = [&](Index work, auto fn) {
        if (decode) decode_for(work, fn);
        else parallel_sequence(work, fn);
    };
    thread_local RopeTable rope_storage;
    thread_local Scratch<float> group_storage;
    const Index groups = (base + rows) / ratio;
    const bool compress = groups * ratio > budget;
    auto *worker = arch::a100_team();
    const RopeTable *rope = &rope_storage;
    auto compressed = worker && compress ? worker->team->shared_scratch<float>(groups * width)
                                         : group_storage.get(compress ? groups * width : 0);
    if (compress && rotary_dim) {
        if (worker) {
            auto shared = worker->team->shared_scratch<const RopeTable *>(1, 1);
            worker->run_single([&] {
                rope_storage.prepare(groups, rotary_dim, theta, ratio);
                shared[0] = &rope_storage;
            });
            rope = shared[0];
        } else {
            rope_storage.prepare(groups, rotary_dim, theta, ratio);
        }
    }
    if (compress) {
        // A complete group has identical normalized keys for every query in
        // the batch. Only scoring and the causal limit vary per token.
        dispatch(groups, [&](Index group) {
            auto pooled = compressed.subspan(group * width, width);
            thread_local Scratch<float> storage;
            auto memory = storage.get(2 * width);
            auto unrotated = memory.first(width);
            auto buffer = memory.subspan(width);
            std::fill(pooled.begin(), pooled.end(), 0);
            for (Index i = 0; i < ratio; ++i) {
                const Index pos = cache_position(cache, blocks, layer, 0, group * ratio + i);
                read_floats(cache, pos, buffer.data(), width);
                scale_add(pooled.data(), buffer.data(), 1.f, width);
            }
#if defined(FTT_RVV)
            for (Index j = 0; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - j);
                const auto v = __riscv_vfdiv_vf_f32m4(__riscv_vle32_v_f32m4(pooled.data() + j, vl), float(ratio), vl);
                __riscv_vse32_v_f32m4(pooled.data() + j, bf16_round_vector(v, vl), vl);
                j += vl;
            }
#else
            for (auto &value : pooled) value = to_float(to_bfloat16(value / ratio));
#endif
            const float square = decode ? reduce_f32<true>(pooled.data(), width, true, false).first
                                        : dot(pooled.data(), pooled.data(), width);
            const float inv = 1 / std::sqrt(square / width + epsilon);
#if defined(FTT_RVV)
            if (norm.contiguous && vector_float(norm.type)) {
                for (Index j = 0; j < width;) {
                    const auto vl = __riscv_vsetvl_e32m4(width - j);
                    const auto v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(pooled.data() + j, vl), inv, vl);
                    const auto w = __riscv_vfadd_vf_f32m4(load_vector(norm, j, vl), 1.f, vl);
                    const auto value = bf16_round_vector(__riscv_vfmul_vv_f32m4(v, w, vl), vl);
                    __riscv_vse32_v_f32m4(unrotated.data() + j, value, vl);
                    j += vl;
                }
            } else
#endif
            for (Index col = 0; col < width; ++col) {
                unrotated[col] = to_float(to_bfloat16(pooled[col] * inv * (1 + norm.get(col))));
            }
            for (Index col = 0; col < width; ++col) {
                float value = unrotated[col];
                if (col < rotary_dim) {
                    const Index half = rotary_dim / 2, paired = (col + half) % rotary_dim;
                    const auto *phase = rope->at(group, col % half);
                    value = value * phase[0] + (col < half ? -1 : 1) * unrotated[paired] * phase[1];
                }
                pooled[col] = to_float(to_bfloat16(value));
            }
        });
    }
    const auto rank_row = [&](Index row) {
        const Index length = base + row + 1, complete = length / ratio;
        const Index at = row * out.width();
        Index written = 0;
        if (complete * ratio <= budget) {
            const auto write = [&] {
                if (out.contiguous && length <= out.width() && out.type == Type::i32) {
                    write_prefix(reinterpret_cast<std::int32_t *>(out.data) + at, length, out.width());
                } else if (out.contiguous && length <= out.width() && out.type == Type::i64) {
                    write_prefix(reinterpret_cast<Index *>(out.data) + at, length, out.width());
                } else {
                    for (; written < length; ++written) out.set_int(at + written, written);
                    for (; written < out.width(); ++written) out.set_int(at + written, -1);
                }
            };
            if (compress) arch::a100_single(write);
            else write();
        } else {
            struct Score { float value; Index group; };
            thread_local Scratch<Score> score_storage;
            thread_local Scratch<float> query_storage;
            auto scores = worker ? worker->team->shared_scratch<Score>(complete, 1)
                                 : score_storage.get(complete);
            auto projected = worker ? worker->team->shared_scratch<float>(heads * width, 4)
                                    : query_storage.get(heads * width);
            arch::a100_single([&] {
                if (query.contiguous) read_floats(query, row * heads * width, projected.data(), heads * width);
                else for (Index i = 0; i < heads * width; ++i) projected[i] = query.get(row * heads * width + i);
            });
            const auto rank_group = [&](Index group) {
                const auto *pooled = compressed.data() + group * width;
                float score = 0;
#if defined(FTT_RVV)
                for (Index head = 0; head < heads; head += 4) {
                    const Index count = std::min<Index>(4, heads - head);
                    float scores[4];
                    const auto load = [&](Index i, std::size_t vl) { return __riscv_vle32_v_f32m4(pooled + i, vl); };
                    if (decode) dot_four<true>(projected.data() + head * width, width, width, count, load, scores);
                    else dot_four(projected.data() + head * width, width, width, count, load, scores);
                    for (Index i = 0; i < count; ++i) score += std::max(scores[i], 0.f);
                }
#else
                for (Index head = 0; head < heads; ++head) {
                    const float partial = dot(projected.data() + head * width, pooled, width);
                    score += std::max(partial, 0.0f);
                }
#endif
                scores[group] = {score, group};
            };
            if (worker || rows == 1) dispatch(complete, rank_group);
            else for (Index group = 0; group < complete; ++group) rank_group(group);
            arch::a100_single([&] {
                const Index count = budget / ratio;
                std::partial_sort(scores.begin(), scores.begin() + count, scores.end(), [](auto l, auto r) {
                    return l.value == r.value ? l.group < r.group : l.value > r.value;
                });
                for (Index group = 0; group < count; ++group) {
                    for (Index i = 0; i < ratio; ++i) out.set_int(at + written++, scores[group].group * ratio + i);
                }
                for (Index tail = complete * ratio; tail < length; ++tail) out.set_int(at + written++, tail);
                for (; written < out.width(); ++written) out.set_int(at + written, -1);
            });
            return;
        }
    };
    if (worker && compress) {
        for (Index row = 0; row < rows; ++row) rank_row(row);
    } else if (rows == 1 && !worker) {
        rank_row(0);
    } else {
        dispatch(rows, rank_row);
    }
}

inline bool attention_tree_reduction() {
    static const bool tree = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ATTN_REDUCE");
        return setting && std::string_view(setting) == "tree";
    }();
    return tree;
}

namespace group8_attention {
inline constexpr Index group = 8, width = 256, lanes = 128, chunks = 4, score_tile = 32;
inline constexpr Index value_lanes = 64;

struct alignas(64) Partial {
    float maximum[group], sum[group], value[group][width];
};

struct alignas(64) Workspace {
    float query[group * width], key[width], value[width];
    Partial partial;
    float scores[group][score_tile];
#if defined(FTT_RVV) && defined(__riscv_zvfh)
    alignas(64) _Float16 v_tile[score_tile][width];
#if defined(FTT_SPACEMIT_IME2)
    alignas(64) _Float16 ime_query[group * width], ime_key[score_tile * width];
#endif
#endif
};

#if defined(FTT_RVV)
inline float slide_sum(vfloat32m4_t value, std::size_t vl) {
    for (std::size_t step = vl / 2; step; step /= 2) {
        const auto upper = __riscv_vslidedown_vx_f32m4(value, step, step);
        value = __riscv_vfadd_vv_f32m4(value, upper, step);
    }
    return __riscv_vfmv_f_s_f32m4_f32(value);
}
#endif

inline void scores_four(const float *query, const float *key, bool tree, float *scores) {
#if defined(FTT_RVV)
    const auto vl = std::min<std::size_t>(lanes, __riscv_vsetvlmax_e32m4());
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    // On A100 the entire logical tree fits in one vector. On X100 fold
    // the same high halves first, then perform the remaining vector slides.
    float values[4][lanes];
    std::fill_n(scores, 4, 0.f);
    for (Index i = 0; i < lanes; i += vl) {
        const auto lo = __riscv_vle32_v_f32m4(key + i, vl);
        const auto hi = __riscv_vle32_v_f32m4(key + lanes + i, vl);
        for (Index h = 0; h < 4; ++h) {
            const auto *q = query + h * width + i;
            const auto dot = __riscv_vfmacc_vv_f32m4(
                __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(q, vl), lo, vl),
                __riscv_vle32_v_f32m4(q + lanes, vl), hi, vl);
            if (!tree) {
                const auto sum = __riscv_vfredusum_vs_f32m4_f32m1(dot, zero, vl);
                scores[h] += __riscv_vfmv_f_s_f32m1_f32(sum);
            } else if (vl == lanes) {
                scores[h] = slide_sum(dot, vl);
            } else {
                __riscv_vse32_v_f32m4(values[h] + i, dot, vl);
            }
        }
    }
    if (tree && vl < lanes) {
        for (Index h = 0; h < 4; ++h) {
            auto *row = values[h];
            for (Index step = lanes / 2; step >= Index(vl); step /= 2) {
                for (Index i = 0; i < step; i += vl) {
                    const auto low = __riscv_vle32_v_f32m4(row + i, vl);
                    const auto high = __riscv_vle32_v_f32m4(row + i + step, vl);
                    __riscv_vse32_v_f32m4(row + i, __riscv_vfadd_vv_f32m4(low, high, vl), vl);
                }
                if (step == Index(vl)) break;
            }
            scores[h] = slide_sum(__riscv_vle32_v_f32m4(row, vl), vl);
        }
    }
#else
    for (Index h = 0; h < 4; ++h) {
        const auto *q = query + h * width;
        float values[lanes];
        for (Index i = 0; i < lanes; ++i)
            values[i] = std::fma(q[i + lanes], key[i + lanes], q[i] * key[i]);
        if (tree) {
            for (Index step = lanes / 2; step; step /= 2)
                for (Index i = 0; i < step; ++i) values[i] += values[i + step];
            scores[h] = values[0];
        } else {
            scores[h] = std::accumulate(values, values + lanes, 0.f);
        }
    }
#endif
}

inline void accumulate(Partial &p, const float *value, const float *scores, float scale) {
    float carry[group], weight[group];
    for (Index h = 0; h < group; ++h) {
        const float score = scores[h] * scale;
        const float maximum = std::max(p.maximum[h], score);
        carry[h] = p.sum[h] ? (maximum == p.maximum[h] ? 1.f : std::exp(p.maximum[h] - maximum)) : 0.f;
        weight[h] = score == maximum ? 1.f : std::exp(score - maximum);
        p.sum[h] = p.sum[h] * carry[h] + weight[h];
        p.maximum[h] = maximum;
    }
#if defined(FTT_RVV)
    for (Index j = 0; j < width;) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - j));
        const auto v = __riscv_vle32_v_f32m4(value + j, vl);
        for (Index h = 0; h < group; ++h) {
            auto *out = p.value[h] + j;
            auto y = __riscv_vle32_v_f32m4(out, vl);
            if (carry[h] != 1.f) y = __riscv_vfmul_vf_f32m4(y, carry[h], vl);
            __riscv_vse32_v_f32m4(out, __riscv_vfmacc_vf_f32m4(y, weight[h], v, vl), vl);
        }
        j += vl;
    }
#else
    for (Index h = 0; h < group; ++h)
        for (Index j = 0; j < width; ++j) p.value[h][j] = std::fma(weight[h], value[j], p.value[h][j] * carry[h]);
#endif
}
#if defined(FTT_RVV) && defined(__riscv_zvfh)
// Do the two width halves in separate vectors. The key vectors are reused by
// all query heads, and each output vector is reduced only once per key.
inline void score_tile_f16(const float *query, const _Float16 *key, float (*scores)[score_tile],
                           Index token, float scale) {
    const auto vl = std::size_t(lanes);
    const auto low = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(key, vl), vl);
    const auto high = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(key + lanes, vl), vl);
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    for (Index h = 0; h < group; ++h) {
        const auto *q = query + h * width;
        const auto lo = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(q, vl), low, vl);
        const auto dot = __riscv_vfmacc_vv_f32m4(lo, __riscv_vle32_v_f32m4(q + lanes, vl), high, vl);
        scores[h][token] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(dot, zero, vl)) * scale;
    }
}

// The four widened halves stay live across the query heads. Reduce one
// dot at a time to leave a register available for the reduction seed.
inline void score_two_f16(const float *query, const _Float16 *k0, const _Float16 *k1,
                          float (*scores)[score_tile], Index token, float scale) {
    const auto vl = std::size_t(lanes);
    const auto widen = [&](const _Float16 *key) {
        return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(key, vl), vl);
    };
    const auto lo0 = widen(k0), hi0 = widen(k0 + lanes);
    const auto lo1 = widen(k1), hi1 = widen(k1 + lanes);
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    for (Index h = 0; h < group; ++h) {
        const auto *q = query + h * width;
        const auto q_lo = __riscv_vle32_v_f32m4(q, vl);
        const auto q_hi = __riscv_vle32_v_f32m4(q + lanes, vl);
        const auto dot = [&](vfloat32m4_t low, vfloat32m4_t high) {
            const auto product = __riscv_vfmul_vv_f32m4(q_lo, low, vl);
            const auto sum = __riscv_vfmacc_vv_f32m4(product, q_hi, high, vl);
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vl)) * scale;
        };
        scores[h][token] = dot(lo0, hi0);
        scores[h][token + 1] = dot(lo1, hi1);
    }
}

static_assert(sizeof(Workspace) <= 384 * 1024);

#if defined(FTT_SPACEMIT_IME2)
inline constexpr Index ime_depth = 8, ime_pack_lanes = 64;

inline bool attention_ime2_enabled() {
    static const bool enabled = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ATTN_IME2");
        return !setting || std::strcmp(setting, "0") != 0;
    }();
    return enabled;
}

// As in dense::ime2_dot, each K8 group contains successive rows (A) or
// columns (B), with eight adjacent half values per row or column.
template<Index Rows>
inline vuint16mf4_t ime2_pack_offsets() {
    constexpr auto vl = ime_pack_lanes / 4;
    const auto ids = __riscv_vid_v_u16mf4(vl);
    const auto stride = __riscv_vmul_vx_u16mf4(__riscv_vsrl_vx_u16mf4(ids, 1, vl),
                                             Rows * ime_depth * sizeof(_Float16), vl);
    return __riscv_vadd_vv_u16mf4(stride, __riscv_vsll_vx_u16mf4(__riscv_vand_vx_u16mf4(ids, 1, vl), 3, vl), vl);
}

template<Index Rows>
inline void ime2_pack_chunk(_Float16 *packed, Index row, Index first, vuint16mf4_t offsets, vfloat16m1_t values) {
    auto *dst = reinterpret_cast<std::uint64_t *>(packed + first * Rows + row * ime_depth);
    const auto words = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(values));
    __riscv_vsuxei16_v_u64m1(dst, offsets, words, ime_pack_lanes / 4);
}

inline void pack_ime2_query(Workspace &w) {
    const auto offsets = ime2_pack_offsets<group>();
    for (Index h = 0; h < group; ++h) {
        for (Index j = 0; j < width; j += ime_pack_lanes) {
            const auto query = __riscv_vle32_v_f32m2(w.query + h * width + j, ime_pack_lanes);
            ime2_pack_chunk<group>(w.ime_query, h, j, offsets,
                                   __riscv_vfncvt_f_f_w_f16m1(query, ime_pack_lanes));
        }
    }
}

inline void pack_ime2_keys(Workspace &w, const _Float16 *cache, const Index *positions) {
    const auto offsets = ime2_pack_offsets<score_tile>();
    for (Index t = 0; t < score_tile; ++t) {
        const auto *key = cache + positions[t];
        for (Index j = 0; j < width; j += ime_pack_lanes)
            ime2_pack_chunk<score_tile>(w.ime_key, t, j, offsets,
                                      __riscv_vle16_v_f16m1(key + j, ime_pack_lanes));
    }
}

// Use the first eight rows of dense::ime2_dot: v0 holds one A block and
// v4-v7 hold four B blocks. Its first two vpack levels give row-major C.
[[gnu::noinline]] inline void score_ime2_tile(const _Float16 *a, const _Float16 *b, float *scores, float scale) {
    static_assert(group == 8 && score_tile == 32 && width % ime_depth == 0);
    int groups = width / ime_depth;
    asm volatile(
        ".option push\n\t"
        ".option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vmv.v.i v8, 0\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "1:\n\t"
        "vl1re16.v v0, (%[a])\n\t"
        "vl4re16.v v4, (%[b])\n\t"
        "addi %[a], %[a], 128\n\t"
        "addi %[b], %[b], 512\n\t"
        "vfwmadot v8, v0, v4\n\t"
        "vfwmadot v10, v0, v5\n\t"
        "vfwmadot v12, v0, v6\n\t"
        "vfwmadot v14, v0, v7\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "bnez %[groups], 1b\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vpack.vv v0, v8, v10, 2\n\t"
        "vpack.vv v2, v12, v14, 2\n\t"
        "vpack.vv v4, v9, v11, 2\n\t"
        "vpack.vv v6, v13, v15, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t"
        "vpack.vv v18, v1, v3, 3\n\t"
        "vpack.vv v20, v4, v6, 3\n\t"
        "vpack.vv v22, v5, v7, 3\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vfmul.vf v16, v16, %[scale]\n\t"
        "vs8r.v v16, (%[scores])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups)
        : [scores] "r"(scores), [scale] "f"(scale)
        : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}
#endif

inline void copy_half_row(_Float16 *out, const _Float16 *source) {
    for (Index j = 0; j < width;) {
        const auto vl = __riscv_vsetvl_e16m8(width - j);
        __riscv_vse16_v_f16m8(out + j, __riscv_vle16_v_f16m8(source + j, vl), vl);
        j += vl;
    }
}

template<bool PvF16>
inline void accumulate_tile_f16_impl(Workspace &w, const _Float16 *cache, Index value_offset,
                                     const Index *positions, Index count, float scale, [[maybe_unused]] bool a100) {
    auto &p = w.partial;
    const auto vl = std::size_t(value_lanes);
#if defined(FTT_SPACEMIT_IME2)
    const bool ime2 = a100 && count >= score_tile && attention_ime2_enabled() &&
                      __riscv_vsetvlmax_e16m1() == ime_pack_lanes;
    if (ime2) pack_ime2_query(w);
#endif
    for (Index first = 0; first < count; first += score_tile) {
        const auto length = std::min(score_tile, count - first);
        auto &scores = w.scores;
        auto &values = w.v_tile;
        for (Index t = 0; t < length; ++t)
            copy_half_row(values[t], cache + positions[first + t] + value_offset);
#if defined(FTT_SPACEMIT_IME2)
        if (ime2 && length == score_tile) {
            pack_ime2_keys(w, cache, positions + first);
            score_ime2_tile(w.ime_query, w.ime_key, scores[0], scale);
        } else
#endif
        {
            Index t = 0;
            for (; t + 1 < length; t += 2)
                score_two_f16(w.query, cache + positions[first + t], cache + positions[first + t + 1],
                              scores, t, scale);
            if (t < length) score_tile_f16(w.query, cache + positions[first + t], scores, t, scale);
        }
        float carry[group];
        alignas(64) [[maybe_unused]] _Float16 w_t[score_tile][group];
        for (Index h = 0; h < group; ++h) {
            const auto values = __riscv_vle32_v_f32m4(scores[h], length);
            const auto old = __riscv_vfmv_v_f_f32m1(p.maximum[h], 1);
            const auto maximum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(values, old, length));
            const auto delta = __riscv_vfrsub_vf_f32m4(values, maximum, length);
            const auto weights = exp_negative_rvv(__riscv_vfmin_vf_f32m4(delta, 87.f, length), length);
            carry[h] = first == 0 ? 0.f : std::exp(p.maximum[h] - maximum);
            const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
            p.sum[h] = p.sum[h] * carry[h] +
                       __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(weights, zero, length));
            p.maximum[h] = maximum;
            if constexpr (PvF16) {
                const auto half = __riscv_vfncvt_f_f_w_f16m2(weights, length);
                __riscv_vsse16_v_f16m2(&w_t[0][h], sizeof(w_t[0]), half, length);
            } else {
                __riscv_vse32_v_f32m4(scores[h], weights, length);
            }
        }
        // Each of the eight FP32 accumulators starts from zero on the first tile.
        for (Index j = 0; j < width; j += value_lanes) {
            const auto start = [&](Index head) {
                if (!first) return __riscv_vfmv_v_f_f32m2(0.f, vl);
                return __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(p.value[head] + j, vl), carry[head], vl);
            };
            auto y0 = start(0), y1 = start(1), y2 = start(2), y3 = start(3);
            auto y4 = start(4), y5 = start(5), y6 = start(6), y7 = start(7);
            for (Index t = 0; t < length; ++t) {
                const auto half = __riscv_vle16_v_f16m1(values[t] + j, vl);
                const auto value = [&] {
                    if constexpr (PvF16) return half;
                    else return __riscv_vfwcvt_f_f_v_f32m2(half, vl);
                }();
                const auto macc = [&](vfloat32m2_t acc, Index h) {
                    if constexpr (PvF16) return __riscv_vfwmacc_vf_f32m2(acc, w_t[t][h], value, vl);
                    else return __riscv_vfmacc_vf_f32m2(acc, scores[h][t], value, vl);
                };
                y0 = macc(y0, 0); y1 = macc(y1, 1); y2 = macc(y2, 2); y3 = macc(y3, 3);
                y4 = macc(y4, 4); y5 = macc(y5, 5); y6 = macc(y6, 6); y7 = macc(y7, 7);
            }
            __riscv_vse32_v_f32m2(p.value[0] + j, y0, vl);
            __riscv_vse32_v_f32m2(p.value[1] + j, y1, vl);
            __riscv_vse32_v_f32m2(p.value[2] + j, y2, vl);
            __riscv_vse32_v_f32m2(p.value[3] + j, y3, vl);
            __riscv_vse32_v_f32m2(p.value[4] + j, y4, vl);
            __riscv_vse32_v_f32m2(p.value[5] + j, y5, vl);
            __riscv_vse32_v_f32m2(p.value[6] + j, y6, vl);
            __riscv_vse32_v_f32m2(p.value[7] + j, y7, vl);
        }
    }
}

inline bool attention_pv_f16_enabled() {
    static const bool enabled = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ATTN_PV_F16");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    return enabled;
}

inline void accumulate_tile_f16(Workspace &w, const _Float16 *cache, Index value_offset,
                                const Index *positions, Index count, float scale, bool a100) {
    if (attention_pv_f16_enabled())
        accumulate_tile_f16_impl<true>(w, cache, value_offset, positions, count, scale, a100);
    else
        accumulate_tile_f16_impl<false>(w, cache, value_offset, positions, count, scale, a100);
    asm volatile("" ::: "memory");
}
#endif
} // namespace group8_attention

inline void attention_group8_decode(const Tensor &query, const Tensor &cache, const Tensor &gate, const Tensor &out,
                                    const Index *positions, const Index *counts, Index index_stride,
                                    Index rows, Index heads, float scale) {
    using namespace group8_attention;
    const Index jobs = heads / group * chunks;
    const bool tree = attention_tree_reduction();
    thread_local Scratch<Partial> storage;
    auto *worker = arch::a100_team();
    const auto partials = worker ? worker->team->shared_scratch<Partial>(jobs * rows, 1)
                                 : storage.get(jobs * rows);
#if defined(FTT_RVV) && defined(__riscv_zvfh) && defined(FTT_SPACEMIT_IME2)
    // IME2 packs keys using 64-bit segment loads. The RVV score path also
    // accepts cache layouts whose key rows are only halfword-aligned.
    const bool aligned_keys = reinterpret_cast<std::uintptr_t>(cache.data) % sizeof(std::uint64_t) == 0 &&
        (cache.stride[0] | cache.stride[1] | cache.stride[3] | cache.stride[4]) % 4 == 0;
#else
    [[maybe_unused]] constexpr bool aligned_keys = false;
#endif
    const auto run = [&](Index worker, Workspace &w, [[maybe_unused]] bool a100) {
        const Index kv_head = worker / chunks, chunk = worker % chunks;
        for (Index row = 0; row < rows; ++row) {
            const Index count = counts[row], first = chunk * count / chunks, end = (chunk + 1) * count / chunks;
            auto &p = w.partial;
            std::fill_n(p.maximum, group, -std::numeric_limits<float>::infinity());
            std::fill_n(p.sum, group, 0.f);
            if (first < end) {
                for (Index h = 0; h < group; ++h) {
                    const Index at = (row * heads + kv_head * group + h) * width;
                    read_floats(query, at, w.query + h * width, width);
                }
#if defined(FTT_RVV) && defined(__riscv_zvfh)
                if (!tree && rows == 1 && cache.type == Type::f16 && cache.stride[cache.rank - 1] == 1 &&
                    __riscv_vsetvlmax_e32m2() >= std::size_t(value_lanes)) {
                    const auto *half = reinterpret_cast<const _Float16 *>(cache.data) + kv_head * cache.stride[4];
                    accumulate_tile_f16(w, half, cache.stride[2], positions + first, end - first, scale,
                                        a100 && aligned_keys);
                } else
#endif
                {
                    for (auto &value : p.value) std::fill_n(value, width, 0.f);
                    for (Index t = first; t < end; ++t) {
                        const Index at = positions[row * index_stride + t] + kv_head * cache.stride[4];
                        read_floats(cache, at, w.key, width);
                        float scores[group];
                        scores_four(w.query, w.key, tree, scores);
                        scores_four(w.query + 4 * width, w.key, tree, scores + 4);
                        read_floats(cache, at + cache.stride[2], w.value, width);
                        accumulate(p, w.value, scores, scale);
                    }
                }
                partials[row * jobs + worker] = p;
            } else {
                std::copy_n(p.sum, group, partials[row * jobs + worker].sum);
            }
        }
    };
    const auto host = [&](Index worker) {
        Workspace workspace;
        run(worker, workspace, false);
    };
    const bool gate_rows = gate.rank >= 3 && gate.shape[2] == width && gate.stride[2] == 1;
    const auto merge = [&](Index item) {
        const Index row = item / heads, head = item % heads;
        const Index at = (row * heads + head) * width, h = head % group;
        const Index gate_at = row * gate.stride[0] + head * gate.stride[1];
        const auto *p = partials.data() + row * jobs + head / group * chunks;
        float maximum = -std::numeric_limits<float>::infinity(), norm = 0.f, weight[chunks]{};
        for (Index c = 0; c < chunks; ++c)
            if (p[c].sum[h]) maximum = std::max(maximum, p[c].maximum[h]);
#if defined(FTT_RVV)
        if (std::isfinite(maximum)) {
            float magnitude[chunks]{};
            for (Index c = 0; c < chunks; ++c)
                if (p[c].sum[h]) magnitude[c] = std::min(maximum - p[c].maximum[h], 87.f);
            const auto delta = __riscv_vle32_v_f32m4(magnitude, chunks);
            __riscv_vse32_v_f32m4(weight, exp_negative_rvv(delta, chunks), chunks);
        } else
#endif
        for (Index c = 0; c < chunks; ++c)
            if (p[c].sum[h]) weight[c] = std::exp(p[c].maximum[h] - maximum);
        for (Index c = 0; c < chunks; ++c) {
            if (p[c].sum[h]) norm += weight[c] * p[c].sum[h];
            else weight[c] = 0.f;
        }
        const float inverse = norm ? 1.f / norm : 0.f;
#if defined(FTT_RVV)
        if (gate_rows && vector_float(gate.type)) {
            for (Index j = 0; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - j));
                auto y = __riscv_vfmv_v_f_f32m4(0.f, vl);
                for (Index c = 0; c < chunks; ++c) {
                    if (weight[c] == 0.f) continue;
                    y = __riscv_vfmacc_vf_f32m4(y, weight[c], __riscv_vle32_v_f32m4(p[c].value[h] + j, vl), vl);
                }
                const auto g = sigmoid_rvv(load_vector(gate, gate_at + j, vl), vl);
                store_vector(out, at + j, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(y, inverse, vl), g, vl), vl);
                j += vl;
            }
            return;
        }
#endif
        for (Index j = 0; j < width; ++j) {
            float y = 0.f;
            for (Index c = 0; c < chunks; ++c)
                if (weight[c] != 0.f) y = std::fma(weight[c], p[c].value[h][j], y);
            const float g = gate_rows ? gate.get_at(gate_at + j) : gate.get(at + j);
            out.set(at + j, y * inverse * ftt::sigmoid(g));
        }
    };
#if defined(FTT_SPACEMIT_SPERT)
    const auto compute = [&](Index first, Index last, spert::Context *ctx) {
        const auto shared = ctx->shared_buffer();
        auto *memory = static_cast<void *>(shared.data);
        auto available = std::size_t(shared.size);
        if (!memory || !std::align(alignof(Workspace), sizeof(Workspace), memory, available)) {
            for (Index job = first; job < last; ++job) host(job);
            return;
        }
        auto *workspace = ::new (memory) Workspace;
        for (Index job = first; job < last; ++job) run(job, *workspace, true);
    };
    if (worker) {
        worker->run_parallel(jobs, [&](Index first, Index last) { compute(first, last, worker->ctx); });
        worker->run_parallel(rows * heads, [&](Index first, Index last) {
            for (Index item = first; item < last; ++item) merge(item);
        });
        return;
    }
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2)
    if (auto *stream = arch::a100_stream()) {
        arch::A100Team team;
        std::array<std::exception_ptr, arch::a100_workers> errors{};
        const auto dispatch = [&](Index id, Index, spert::Context *ctx) {
            constexpr Index workers = arch::a100_workers;
            try {
                compute(id * jobs / workers, (id + 1) * jobs / workers, ctx);
                int sense = 0;
                team.barrier(sense);
                for (Index item = id * rows * heads / workers; item < (id + 1) * rows * heads / workers; ++item)
                    merge(item);
            } catch (const arch::A100TeamCancelled &) {
            } catch (...) {
                errors[id] = std::current_exception();
                team.failed.store(true, std::memory_order_release);
            }
        };
        auto work = arch::launch_a100(*stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
        if (work.valid()) {
            const auto status = work.sync();
            for (const auto &error : errors) if (error) std::rethrow_exception(error);
            if (status != spert::Status::Ok) throw std::runtime_error("K3 A100 attention dispatch failed");
            return;
        }
    }
#endif
#endif
    arch::parallel_for_x100(0, jobs, host);
    for (Index item = 0; item < rows * heads; ++item) merge(item);
}

inline void attention_unaliased(Args inputs, const Tensor &out, float scale) {
    const auto &query = arg(inputs, 0), &indices = arg(inputs, 1), &cache = arg(inputs, 2);
    const auto &mapping = arg(inputs, 5), &blocks = arg(inputs, 6), &gate = arg(inputs, 8);
    const Index layer = arg(inputs, 7).integer(0), base = mapping.integer(0);
    const Index rows = indices.shape[0], heads = gate.shape[1], width = gate.size() / (rows * heads);
    const Index group = heads / cache.shape[4];
    const auto *indices32 = indices.contiguous && indices.type == Type::i32
        ? reinterpret_cast<const std::int32_t *>(indices.data) : nullptr;
    const auto *indices64 = indices.contiguous && indices.type == Type::i64
        ? reinterpret_cast<const Index *>(indices.data) : nullptr;
    const auto token_at = [&](Index i) -> Index {
        if (indices32) return indices32[i];
        if (indices64) return indices64[i];
        return indices.integer(i);
    };
    const Index length = base + rows;
    thread_local Scratch<Index> offset_storage;
    auto *worker = arch::a100_team();
    auto offsets = worker ? worker->team->shared_scratch<Index>(length) : offset_storage.get(length);
    const auto locate = [&](Index i) { offsets[i] = cache_position(cache, blocks, layer, 0, i); };
    if (worker) arch::parallel_for(length, locate);
    else for (Index i = 0; i < length; ++i) locate(i);
    const auto collect_active = [&](std::span<Index> active, Index *counts) {
        for (Index row = 0; row < rows; ++row) {
            const Index limit = base + row + 1, begin = row * indices.width();
            for (Index i = 0; i < indices.width(); ++i) {
                const Index token = token_at(begin + i);
                if (token >= 0 && token < limit) active[begin + counts[row]++] = offsets[token];
            }
        }
    };
    if (rows < prefill_rows && group == 8 && width == 256 && query.contiguous && out.contiguous) {
        thread_local Scratch<Index> active_storage;
        const Index count = rows * indices.width();
        auto memory = worker ? worker->team->shared_scratch<Index>(count + rows, 5)
                             : active_storage.get(count + rows);
        auto active = memory.first(count);
        auto *counts = memory.data() + count;
        arch::a100_single([&] {
            std::fill_n(counts, rows, 0);
            collect_active(active, counts);
        });
        attention_group8_decode(query, cache, gate, out, active.data(), counts, indices.width(), rows, heads, scale);
        return;
    }
#if defined(FTT_RVV)
    const bool vector_gate_rows = gate.contiguous ||
        (gate.rank == 3 && gate.shape[2] == width && gate.stride[2] == 1);
    if (rows < prefill_rows && query.contiguous && out.contiguous && vector_gate_rows &&
        vector_float(query.type) && vector_float(cache.type) && vector_float(gate.type) && vector_float(out.type)) {
        thread_local Scratch<Index> active_storage;
        const Index count = rows * indices.width();
        auto memory = worker ? worker->team->shared_scratch<Index>(count + rows, 5)
                             : active_storage.get(count + rows);
        auto active = memory.first(count);
        auto *counts = memory.data() + count;
        arch::a100_single([&] {
            std::fill_n(counts, rows, 0);
            collect_active(active, counts);
        });
        const Index head_tile = group % 2 == 0 && heads % 2 == 0 ? 2 : 1, tiles = heads / head_tile;
        decode_for(rows * tiles, [&](Index item) {
            const Index row = item / tiles, head = item % tiles * head_tile, begin = (row * heads + head) * width;
            const Index count = counts[row], kv = head / group * cache.stride[4];
            const auto *positions = active.data() + row * indices.width();
            const bool pair = head_tile == 2;
            thread_local Scratch<float> storage;
            auto memory = storage.get(head_tile * (width + count));
            auto *q = memory.data(), *scores = q + head_tile * width;
            read_floats(query, begin, q, head_tile * width);
            float maximum[2]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
            // A100 can accumulate 128 columns at a time. Keep the same
            // logical lanes and final lane order with a narrower VLEN.
            const Index dot_lanes = std::min<Index>(128, width);
            for (Index t = 0; t < count; ++t) {
                auto sum0 = __riscv_vfmv_v_f_f32m1(0.f, 1), sum1 = sum0;
                for (Index first = 0; first < dot_lanes;) {
                    const auto lanes = __riscv_vsetvl_e32m4(dot_lanes - first);
                    auto acc0 = __riscv_vfmv_v_f_f32m4(0.f, lanes), acc1 = acc0;
                    for (Index j = first; j < width; j += dot_lanes) {
                        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - j));
                        const auto key = load_vector(cache, positions[t] + kv + j, vl);
                        acc0 = __riscv_vfmacc_vv_f32m4_tu(acc0, __riscv_vle32_v_f32m4(q + j, vl), key, vl);
                        if (pair) {
                            acc1 = __riscv_vfmacc_vv_f32m4_tu(acc1, __riscv_vle32_v_f32m4(q + width + j, vl), key, vl);
                        }
                    }
                    sum0 = __riscv_vfredosum_vs_f32m4_f32m1(acc0, sum0, lanes);
                    if (pair) sum1 = __riscv_vfredosum_vs_f32m4_f32m1(acc1, sum1, lanes);
                    first += lanes;
                }
                const auto record = [&](Index h, vfloat32m1_t sum) {
                    const float score = __riscv_vfmv_f_s_f32m1_f32(sum) * scale;
                    scores[h * count + t] = score;
                    maximum[h] = std::max(maximum[h], score);
                };
                record(0, sum0);
                if (pair) record(1, sum1);
            }
            float inverse[2]{};
            for (Index h = 0; h < head_tile; ++h) {
                auto *weights = scores + h * count;
                for (Index t = 0; t < count;) {
                    const auto vl = __riscv_vsetvl_e32m4(count - t);
                    const auto magnitude = __riscv_vfrsub_vf_f32m4(
                        __riscv_vle32_v_f32m4(weights + t, vl), maximum[h], vl);
                    const auto clipped = __riscv_vfmin_vf_f32m4(magnitude, 87.f, vl);
                    __riscv_vse32_v_f32m4(weights + t, exp_negative_rvv(clipped, vl), vl);
                    t += vl;
                }
                const float sum = reduce_f32<true>(weights, count, false, false).first;
                if (sum != 0.f) inverse[h] = 1.f / sum;
            }
            for (Index j = 0; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - j);
                auto y0 = __riscv_vfmv_v_f_f32m4(0.f, vl), y1 = y0;
                for (Index t = 0; t < count; ++t) {
                    const auto v = load_vector(cache, positions[t] + kv + cache.stride[2] + j, vl);
                    y0 = __riscv_vfmacc_vf_f32m4(y0, scores[t], v, vl);
                    if (pair) y1 = __riscv_vfmacc_vf_f32m4(y1, scores[count + t], v, vl);
                }
                const auto store = [&](Index h, vfloat32m4_t y) {
                    const Index at = begin + h * width + j;
                    const auto g = sigmoid_rvv(load_vector(gate, gate.offset(at), vl), vl);
                    y = __riscv_vfmul_vf_f32m4(y, inverse[h], vl);
                    store_vector(out, at, __riscv_vfmul_vv_f32m4(y, g, vl), vl);
                };
                store(0, y0);
                if (pair) store(1, y1);
                j += vl;
            }
        });
        return;
    }
    if (!worker && query.contiguous && out.contiguous && vector_gate_rows && vector_float(query.type) &&
        vector_float(cache.type) && vector_float(gate.type) && vector_float(out.type) && rows >= 32) {
        constexpr Index tile = 4;
        const Index tiles = (rows + tile - 1) / tile;
        thread_local Scratch<Index> prefix_storage;
        auto prefix = prefix_storage.get(rows);
        parallel_sequence(rows, [&](Index row) {
            const Index index_at = row * indices.width(), limit = base + row + 1;
            Index count = 0;
            while (count < std::min(limit, indices.width()) && token_at(index_at + count) == count) ++count;
            prefix[row] = count;
            for (Index i = count; i < indices.width(); ++i) {
                const Index token = token_at(index_at + i);
                if (token >= 0 && token < limit) {
                    prefix[row] = -1;
                    break;
                }
            }
        });
        if (std::none_of(prefix.begin(), prefix.end(), [](Index count) { return count < 0; })) {
            parallel_sequence(heads * tiles, [&](Index item) {
                const Index head = item / tiles, row = item % tiles * tile;
                const Index count = std::min(tile, rows - row);
                const auto [shortest, longest] = std::minmax_element(prefix.begin() + row, prefix.begin() + row + count);
                const Index shared_tokens = *shortest, max_tokens = *longest;
                const Index kv = head / group * cache.stride[4], stride = heads * width;
                thread_local Scratch<float> storage;
                auto memory = storage.get(count * (width + max_tokens));
                auto *q = memory.data(), *scores = q + count * width;
                float maximum[tile], inv[tile]{};
                std::fill_n(maximum, tile, -std::numeric_limits<float>::infinity());
                for (Index r = 0; r < count; ++r) {
                    read_floats(query, (row + r) * stride + head * width, q + r * width, width);
                }
                for (Index t = 0; t < max_tokens; ++t) {
                    float score[tile];
                    dot_four(q, width, width, count, [&](Index i, std::size_t vl) {
                        return load_vector(cache, offsets[t] + kv + i, vl);
                    }, score);
                    for (Index r = 0; r < count; ++r) {
                        if (t >= prefix[row + r]) continue;
                        scores[r * max_tokens + t] = score[r] * scale;
                        maximum[r] = std::max(maximum[r], score[r] * scale);
                    }
                }
                for (Index r = 0; r < count; ++r) {
                    float sum = 0.f;
                    for (Index t = 0; t < max_tokens; ++t) {
                        float &score = scores[r * max_tokens + t];
                        score = t < prefix[row + r] ? std::exp(score - maximum[r]) : 0.f;
                        sum += score;
                    }
                    inv[r] = sum ? 1.f / sum : 0.f;
                }
                for (Index j = 0; j < width;) {
                    const auto vl = __riscv_vsetvl_e32m4(width - j);
                    auto y0 = __riscv_vfmv_v_f_f32m4(0.f, vl), y1 = y0, y2 = y0, y3 = y0;
                    for (Index t = 0; t < shared_tokens; ++t) {
                        const auto v = load_vector(cache, offsets[t] + kv + cache.stride[2] + j, vl);
                        y0 = __riscv_vfmacc_vf_f32m4(y0, scores[t], v, vl);
                        if (count > 1) y1 = __riscv_vfmacc_vf_f32m4(y1, scores[max_tokens + t], v, vl);
                        if (count > 2) y2 = __riscv_vfmacc_vf_f32m4(y2, scores[2 * max_tokens + t], v, vl);
                        if (count > 3) y3 = __riscv_vfmacc_vf_f32m4(y3, scores[3 * max_tokens + t], v, vl);
                    }
                    for (Index t = shared_tokens; t < max_tokens; ++t) {
                        const auto v = load_vector(cache, offsets[t] + kv + cache.stride[2] + j, vl);
                        if (t < prefix[row]) y0 = __riscv_vfmacc_vf_f32m4(y0, scores[t], v, vl);
                        if (count > 1 && t < prefix[row + 1]) y1 = __riscv_vfmacc_vf_f32m4(y1, scores[max_tokens + t], v, vl);
                        if (count > 2 && t < prefix[row + 2]) y2 = __riscv_vfmacc_vf_f32m4(y2, scores[2 * max_tokens + t], v, vl);
                        if (count > 3 && t < prefix[row + 3]) y3 = __riscv_vfmacc_vf_f32m4(y3, scores[3 * max_tokens + t], v, vl);
                    }
                    const auto finish = [&](Index r, vfloat32m4_t y) {
                        const Index at = (row + r) * stride + head * width + j;
                        const auto g = sigmoid_rvv(load_vector(gate, gate.offset(at), vl), vl);
                        y = __riscv_vfmul_vf_f32m4(y, inv[r], vl);
                        store_vector(out, at, __riscv_vfmul_vv_f32m4(y, g, vl), vl);
                    };
                    finish(0, y0);
                    if (count > 1) finish(1, y1);
                    if (count > 2) finish(2, y2);
                    if (count > 3) finish(3, y3);
                    j += vl;
                }
            });
            return;
        }
    }
#endif
    const auto online_attention = [&](Index item) {
        const Index row = item / heads, head = item % heads, kv_head = head / group;
        const Index length = base + row + 1, begin = item * width;
        thread_local Scratch<float> storage;
        auto memory = storage.get(3 * width);
        auto *q = memory.data(), *buffer = q + width, *values = buffer + width;
        if (query.contiguous) read_floats(query, begin, q, width);
        else for (Index col = 0; col < width; ++col) q[col] = query.get(begin + col);
        std::fill_n(buffer, width, 0.f);
        float maximum = -std::numeric_limits<float>::infinity(), sum = 0;
        for (Index i = 0; i < indices.width(); ++i) {
            const Index token = token_at(row * indices.width() + i);
            if (token < 0 || token >= length) continue;
            const Index at = offsets[token] + kv_head * cache.stride[4];
            float score;
#if defined(FTT_RVV)
            if (vector_float(cache.type)) {
                dot_four(q, width, width, 1, [&](Index i, std::size_t vl) {
                    return load_vector(cache, at + i, vl);
                }, &score);
                score *= scale;
            } else
#endif
            {
                read_floats(cache, at, values, width);
                score = dot(q, values, width) * scale;
            }
            const float next = std::max(maximum, score);
            const float carry = sum ? std::exp(maximum - next) : 0;
            const float weight = std::exp(score - next);
            sum = sum * carry + weight;
            maximum = next;
#if defined(FTT_RVV)
            if (vector_float(cache.type)) {
                for (Index j = 0; j < width;) {
                    const auto vl = __riscv_vsetvl_e32m4(width - j);
                    auto y = __riscv_vle32_v_f32m4(buffer + j, vl);
                    if (carry != 1.f) y = __riscv_vfmul_vf_f32m4(y, carry, vl);
                    y = __riscv_vfmacc_vf_f32m4(y, weight, load_vector(cache, at + cache.stride[2] + j, vl), vl);
                    __riscv_vse32_v_f32m4(buffer + j, y, vl);
                    j += vl;
                }
                continue;
            }
#endif
            for (Index col = 0; col < width; ++col) buffer[col] *= carry;
            read_floats(cache, at + cache.stride[2], values, width);
            scale_add(buffer, values, weight, width);
        }
        const float inv = sum ? 1 / sum : 0;
#if defined(FTT_RVV)
        if (out.contiguous && vector_gate_rows && vector_float(out.type) && vector_float(gate.type)) {
            const Index gate_begin = gate.offset(begin);
            for (Index j = 0; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - j);
                const auto v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(buffer + j, vl), inv, vl);
                const auto g = sigmoid_rvv(load_vector(gate, gate_begin + j, vl), vl);
                store_vector(out, begin + j, __riscv_vfmul_vv_f32m4(v, g, vl), vl);
                j += vl;
            }
            return;
        }
#endif
        for (Index col = 0; col < width; ++col) {
            out.set(begin + col, buffer[col] * inv * ftt::sigmoid(gate.get(begin + col)));
        }
    };
    if (rows < prefill_rows) decode_for(rows * heads, online_attention);
    else parallel_sequence(rows * heads, online_attention);
}

[[gnu::noinline]] inline void attention(Args inputs, Args outputs, float scale, bool stage_output = false) {
    const auto &out = *outputs.begin();
    if (!stage_output) return attention_unaliased(inputs, out, scale);

    // The decode planner can reuse the first half of the QG slab. Keep all
    // gate reads ahead of publication to that slab, including in the RVV path.
    thread_local Scratch<float> storage;
    auto *worker = arch::a100_team();
    auto memory = worker ? worker->team->shared_scratch<float>(out.size(), 6) : storage.get(out.size());
    auto staged = out;
    staged.data = reinterpret_cast<Byte *>(memory.data());
    attention_unaliased(inputs, staged, scale);
    if (worker) {
        worker->run_parallel(out.size(), [&](Index first, Index end) {
            std::copy_n(memory.data() + first, end - first, out.floats() + first);
        });
    } else {
        std::copy_n(memory.data(), out.size(), out.floats());
    }
}

}
