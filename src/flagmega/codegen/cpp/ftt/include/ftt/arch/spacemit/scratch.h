#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>
#include <span>

namespace ftt::k3 {
// Keep the high-water allocation on its owning worker. Callers initialize
// exactly the live elements, including when a smaller bucket follows prefill.
template<class T>
class Scratch {
public:
    std::span<T> get(std::size_t size) {
        if (size > capacity_) {
            data_ = std::make_unique_for_overwrite<T[]>(size);
            capacity_ = size;
        }
        return {data_.get(), size};
    }

private:
    std::unique_ptr<T[]> data_;
    std::size_t capacity_ = 0;
};
}
