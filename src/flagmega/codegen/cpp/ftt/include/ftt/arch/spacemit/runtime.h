#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <bit>
#include <cerrno>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "kernels.h"

// Use json-c's stable C ABI. Bianbu provides the runtime library on the
// board without its development header package.
extern "C" {
struct json_object;
json_object *json_object_from_file(const char *);
int json_object_put(json_object *);
int json_object_object_get_ex(const json_object *, const char *, json_object **);
std::size_t json_object_array_length(const json_object *);
json_object *json_object_array_get_idx(const json_object *, std::size_t);
const char *json_object_get_string(json_object *);
std::int64_t json_object_get_int64(json_object *);
double json_object_get_double(const json_object *);
int json_object_get_boolean(const json_object *);
}

namespace ftt::k3 {
namespace fs = std::filesystem;

inline void require(bool condition, std::string message) {
    if (!condition) throw std::runtime_error(std::move(message));
}

class Json {
public:
    explicit Json(json_object *value) : value_(value) {}
    bool is_null() const { return value_ == nullptr; }
    Json operator[](const char *key) const {
        json_object *value = nullptr;
        require(json_object_object_get_ex(value_, key, &value), std::string("missing JSON key: ") + key);
        return Json(value);
    }
    Json operator[](std::size_t index) const {
        auto *value = json_object_array_get_idx(value_, index);
        require(value != nullptr, "JSON index out of range");
        return Json(value);
    }
    bool has(const char *key) const {
        json_object *value = nullptr;
        return json_object_object_get_ex(value_, key, &value) && value != nullptr;
    }
    std::size_t size() const { return json_object_array_length(value_); }
    std::string text() const {
        const char *string = json_object_get_string(value_);
        require(string != nullptr, "invalid JSON string");
        return string;
    }
    Index integer() const { return json_object_get_int64(value_); }
    Index integer(const char *key) const { return (*this)[key].integer(); }
    double number() const { return json_object_get_double(value_); }
    bool boolean() const { return json_object_get_boolean(value_) != 0; }

private:
    json_object *value_;
};

class Document {
public:
    explicit Document(const fs::path &path) : value_(json_object_from_file(path.c_str()), json_object_put) {
        require(value_ != nullptr, "cannot read JSON: " + path.string());
    }
    Json root() const { return Json(value_.get()); }

private:
    std::unique_ptr<json_object, decltype(&json_object_put)> value_;
};

inline constexpr std::size_t huge_page_bytes = 2 * 1024 * 1024;

class Region {
public:
    Region(std::size_t bytes, int fd = -1) : bytes_(bytes), mapped_bytes_(bytes) {
        if (!bytes) {
            data_ = nullptr;
            return;
        }
        const int protection = fd < 0 ? PROT_READ | PROT_WRITE : PROT_READ;
        const int flags = fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED;
        if (fd < 0 && bytes_ >= huge_page_bytes) {
            const std::size_t extra = mapped_bytes_ + huge_page_bytes;
            Byte *raw = static_cast<Byte *>(mmap(nullptr, extra, protection, flags, -1, 0));
            if (raw == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
            const auto addr = reinterpret_cast<std::uintptr_t>(raw);
            const auto aligned = (addr + huge_page_bytes - 1) & ~(huge_page_bytes - 1);
            const std::size_t head = aligned - addr;
            if (head) munmap(raw, head);
            const std::size_t tail = extra - head - mapped_bytes_;
            if (tail) munmap(reinterpret_cast<Byte *>(aligned) + mapped_bytes_, tail);
            data_ = reinterpret_cast<Byte *>(aligned);
        } else {
            data_ = static_cast<Byte *>(mmap(nullptr, mapped_bytes_, protection, flags, fd, 0));
            if (data_ == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
        }
    }
    Region(const Region &) = delete;
    Region &operator=(const Region &) = delete;
    ~Region() {
        if (data_ && mapped_bytes_) munmap(data_, mapped_bytes_);
    }

    Byte *data() const { return data_; }
    std::size_t size() const { return bytes_; }

    void advise_huge_pages() const {
#if defined(MADV_HUGEPAGE)
        if (data_ && bytes_ >= huge_page_bytes) madvise(data_, mapped_bytes_, MADV_HUGEPAGE);
#endif
    }

private:
    std::size_t bytes_, mapped_bytes_ = 0;
    Byte *data_ = nullptr;
};

inline bool read_at(int fd, std::uint64_t offset, std::size_t count, Byte *destination) {
    constexpr std::size_t chunk = 8 * 1024 * 1024;
    while (count) {
        const auto n = pread(fd, destination, std::min(count, chunk), offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        destination += n;
        offset += n;
        count -= n;
    }
    return true;
}

class HostTableFile {
public:
    HostTableFile(const fs::path &path, std::uint64_t bytes) : bytes_(bytes) {
        fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd_ >= 0, "cannot open host staging table: " + path.string());
        struct stat st{};
        if (fstat(fd_, &st) != 0 || std::uint64_t(st.st_size) != bytes_) {
            close(fd_);
            throw std::runtime_error("unexpected host staging table size: " + path.string());
        }
    }
    HostTableFile(const HostTableFile &) = delete;
    HostTableFile &operator=(const HostTableFile &) = delete;
    ~HostTableFile() { close(fd_); }

    void read(std::uint64_t offset, std::size_t count, Byte *destination) const {
        require(offset <= bytes_ && count <= bytes_ - offset, "host staging read exceeds table");
        require(read_at(fd_, offset, count, destination), "could not read host staging row");
    }

private:
    int fd_;
    std::uint64_t bytes_;
};

class Bucket {
public:
    using Launch = int (*)(void **, LaunchContext *, int);

    Bucket(const fs::path &root, Json codegen)
        : handle_(dlopen((root / codegen["library"].text()).c_str(), RTLD_NOW | RTLD_LOCAL), close_handle),
          layout(codegen["native_runner"]), launch(symbol<Launch>("flagmega_k3_launch")) {
        const auto schema = layout["schema"].text();
        require(schema == "flagmega.spacemit-k3-runner/v1" || schema == "flagmega.spacemit-k3-runner/v2",
                "unsupported K3 runner schema");
        const auto abi = symbol<int (*)()>("flagmega_abi_version");
        const auto count = symbol<int (*)()>("flagmega_argument_count");
        require(abi() == 1 && count() == int(layout["arguments"].size()), "native ABI mismatch");
        // Each compiled bucket library registers its own packed Q8 tails inside BindingCache.
    }

private:
    static void close_handle(void *handle) { if (handle) dlclose(handle); }

    template <class Function>
    Function symbol(const char *name) {
        if (!handle_) {
            const char *message = dlerror();
            throw std::runtime_error(message ? message : "failed to load native library");
        }
        auto *address = dlsym(handle_.get(), name);
        require(address != nullptr, std::string("missing native symbol: ") + name);
        return reinterpret_cast<Function>(address);
    }

    std::unique_ptr<void, decltype(&close_handle)> handle_;

public:
    Json layout;
    Launch launch;
};

// Standard flagmega.rdata-index/v3|v4 readonly image mapped directly via mmap(PROT_READ).
class Readonly {
public:
    Readonly(const fs::path &assets_dir, Json index) {
        const auto schema = index["schema"].text();
        require(schema == "flagmega.rdata-index/v4" || schema == "flagmega.rdata-index/v3" ||
                schema == "flagmega.rdata-index/v2" || schema == "flagmega.rdata-index/v1",
                "unsupported rdata index schema: " + schema);
        if (index.has("chip_count"))
            require(index.integer("chip_count") == 1, "SpacemiT K3 requires single-chip rdata.bin");
        const auto image_path = assets_dir / index["image"].text();
        nbytes_ = std::uint64_t(index.integer("nbytes"));
        if (index.has("segment_nbytes"))
            require(std::uint64_t(index.integer("segment_nbytes")) == nbytes_, "rdata segment_nbytes mismatch");
        if (nbytes_ > 0) {
            const int fd = open(image_path.c_str(), O_RDONLY | O_CLOEXEC);
            require(fd >= 0, "cannot open rdata image: " + image_path.string());
            struct stat st{};
            const bool ok = fstat(fd, &st) == 0 && std::uint64_t(st.st_size) == nbytes_;
            if (!ok) {
                close(fd);
                throw std::runtime_error("unexpected rdata image size: " + image_path.string());
            }
            const char *mmap_only = std::getenv("FLAGMEGA_K3_MMAP_RDATA");
            const bool use_mmap = (mmap_only && mmap_only[0] == '1') || nbytes_ < huge_page_bytes;
            if (use_mmap) {
                image_ = std::make_unique<Region>(nbytes_, fd);
                close(fd);
                image_->advise_huge_pages();
            } else {
#if defined(POSIX_FADV_DONTNEED)
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                image_ = std::make_unique<Region>(nbytes_);
                image_->advise_huge_pages();
                constexpr std::size_t chunk = 64 * 1024 * 1024;
                for (std::uint64_t off = 0; off < nbytes_; off += chunk) {
                    const std::size_t len = std::min<std::size_t>(chunk, nbytes_ - off);
                    if (!read_at(fd, off, len, image_->data() + off)) {
                        close(fd);
                        throw std::runtime_error("failed to read rdata image: " + image_path.string());
                    }
#if defined(POSIX_FADV_DONTNEED)
                    posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED);
#endif
                }
                close(fd);
            }
        }
    }

    Byte *at(std::uint64_t offset) const {
        if (offset == shared_pool_request) return reinterpret_cast<Byte *>(&arch::thread_pool());
        require(offset < nbytes_, "readonly offset out of range: " + std::to_string(offset));
        return image_->data() + offset;
    }

    std::uint64_t nbytes() const { return nbytes_; }

private:
    std::unique_ptr<Region> image_;
    std::uint64_t nbytes_ = 0;
};

class Runtime {
public:
    explicit Runtime(const fs::path &artifact)
        : manifest_(artifact / "artifact.json"), index_(artifact / "assets/rdata.index.json"),
          staging_(manifest_.root()["host_staging"]), eos_(staging_.integer("eos_token_id")) {
        const auto buckets = manifest_.root()["buckets"];
        for (std::size_t i = 0; i < buckets.size(); ++i) {
            const auto bucket = buckets[i];
            auto executable = std::make_unique<Bucket>(artifact, bucket["codegen"]);
            allocate(*executable);
            if (bucket["id"].text() == "decode") decode_ = std::move(executable);
            else if (bucket["id"].text() == "prefill") {
                if (bucket.has("ranges")) {
                    const auto ranges = bucket["ranges"];
                    if (ranges.has("tokens") && ranges["tokens"].size() >= 2)
                        max_batch_ = std::max<Index>(1, ranges["tokens"][std::size_t{1}].integer());
                }
                prefill_ = std::move(executable);
            }
        }
        require(decode_ && prefill_, "K3 runner requires decode and prefill buckets");
        require(decode_->layout["schema"].text() == prefill_->layout["schema"].text(),
                "K3 buckets use different readonly layouts");
        readonly_ = std::make_unique<Readonly>(artifact / "assets", index_.root());
        const auto sources = staging_["sources"];
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto source = sources[i];
            host_tables_.push_back(std::make_unique<HostTableFile>(
                artifact / source["path"].text(), std::uint64_t(source.integer("nbytes"))));
        }
        const auto token = staging_["token_embedding"];
        require(token["ggml_type"].text() == "Q8_0", "expected Q8_0 token embeddings");
        const auto tables = staging_["tables"];
        require(tables.size() == 1 && tables[std::size_t{0}]["ggml_type"].text() == "IQ4_NL",
                "expected one IQ4_NL PLE table");
        reset();
    }

    void reset() {
        for (auto &[name, region] : buffers_) {
            if (name.starts_with("gdn_state.") || name.starts_with("paged_state.") ||
                name.starts_with("qsa_index_state.") || name.starts_with("ple_history_")) {
                std::memset(region->data(), 0, region->size());
            }
            if (name.ends_with(".block_table")) {
                auto *pages = reinterpret_cast<std::int32_t *>(region->data());
                for (unsigned i = 0; i < region->size() / 4; ++i) pages[i] = i;
            }
        }
        history_.assign(staging_.integer("ngram_size") - 1, eos_);
    }

    Index max_batch() const { return max_batch_; }

    int step(const std::vector<int> &tokens, std::vector<std::uint64_t> *timing = nullptr) {
        require(tokens.size() >= 1 && Index(tokens.size()) <= max_batch_, "invalid token batch");
        Bucket &bucket = tokens.size() == 1 ? *decode_ : *prefill_;
        const auto args = bucket.layout["arguments"];
        std::vector<void *> pointers(args.size());
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto arg = args[i];
            if (arg["role"].text() == "pool" && arg["storage"].text() == "rdata") continue;
            pointers[i] = buffers_.at(buffer_name(arg))->data();
        }
        const auto input = bucket_argument(args, "input_ids");
        std::copy(tokens.begin(), tokens.end(), static_cast<std::int32_t *>(pointers[input]));
        stage(tokens, args, pointers);
        if (timing) timing->assign(2 * bucket.layout["operators"].size(), 0);
        LaunchContext context{readonly_.get(), resolve, timing ? timing->data() : nullptr};
        require(bucket.launch(pointers.data(), &context, tokens.size()) == 0, "native launch failed");
        require(context.ordinal == bucket.layout["operators"].size(), "native operator count mismatch");
        const auto table = staging_["tables"][std::size_t{0}];
        const auto history_param = positional_argument(args, "parameter", table.integer("history_parameter_index"));
        const auto history_result = positional_argument(args, "result", table.integer("next_history_output_index"));
        std::memcpy(pointers[history_param], pointers[history_result], args[history_result].integer("nbytes"));
        const auto logits_index = positional_argument(args, "result", 0);
        const auto next_index = positional_argument(args, "result", 1);
        const auto logits = args[logits_index];
        vocab_ = logits["shape"][logits["shape"].size() - 1].integer();
        const auto total_rows = logits.integer("nbytes") / (vocab_ * sizeof(float));
        const auto last = total_rows == 1 ? 0 : tokens.size() - 1;
        logits_ = static_cast<const float *>(pointers[logits_index]) + last * vocab_;
        return static_cast<const std::int32_t *>(pointers[next_index])[last];
    }

    const float *logits() const { return logits_; }
    Index vocab() const { return vocab_; }

private:
    static Byte *resolve(void *context, std::uint64_t offset) {
        return static_cast<Readonly *>(context)->at(offset);
    }

    static std::string buffer_name(Json arg) {
        if (arg["role"].text() == "pool") return "pool:" + arg["storage"].text();
        return arg["buffer"].text();
    }

    static std::size_t bucket_argument(Json args, const std::string &name) {
        for (std::size_t i = 0; i < args.size(); ++i) if (args[i]["name"].text() == name) return i;
        throw std::runtime_error("missing native argument: " + name);
    }

    static std::size_t positional_argument(Json args, std::string_view role, Index index) {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto arg = args[i];
            if (arg["role"].text() == role && arg.integer("value_index") == index) return i;
        }
        throw std::runtime_error("missing positional native argument");
    }

    void allocate(const Bucket &bucket) {
        const auto args = bucket.layout["arguments"];
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto arg = args[i];
            if (arg["role"].text() == "pool" && arg["storage"].text() == "rdata") continue;
            const auto name = buffer_name(arg);
            const auto size = std::size_t(arg.integer("nbytes"));
            auto &region = buffers_[name];
            if (!region || region->size() < size) {
                region = std::make_unique<Region>(size);
                region->advise_huge_pages();
            }
        }
    }

    HostTableFile &host_table(Index index) { return *host_tables_.at(std::size_t(index)); }

    void stage(const std::vector<int> &tokens, Json args, const std::vector<void *> &pointers) {
        const auto embedding = staging_["token_embedding"];
        const auto table = staging_["tables"][std::size_t{0}];
        const auto vocab = staging_.integer("vocab_size"), ngram = staging_.integer("ngram_size");
        const auto per_ngram = staging_.integer("heads_per_ngram");
        const auto token_width = embedding["host_shape"][1].integer(), token_bytes = embedding.integer("row_bytes");
        const auto embedding_offset = embedding.integer("offset");
        const auto ple_bytes = table.integer("row_bytes");
        const auto ple_width = ple_bytes / quantized::block_bytes<GGML::IQ4_NL> * quantized::block_elements<GGML::IQ4_NL>;
        auto *token_out = static_cast<float *>(
            pointers[positional_argument(args, "parameter", embedding.integer("rows_parameter_index"))]);
        auto *ple_out = static_cast<float *>(
            pointers[positional_argument(args, "parameter", table.integer("rows_parameter_index"))]);
        const auto multipliers = table["multipliers"], sizes = table["sizes"], offsets = table["offsets"];
        const auto ple_shards = table["shards"];
        const auto heads = Index(sizes.size());
        std::vector<Index> batch(tokens.size() * heads);
        std::vector<std::int64_t> history(history_.begin(), history_.end());
        for (Index i = 0; i < Index(tokens.size()); ++i) {
            const auto token = tokens[i];
            require(token >= 0 && token < vocab, "token id outside vocabulary");
            std::int64_t hash = std::int64_t(token) * multipliers[std::size_t{0}].integer();
            for (Index n = 0; n < ngram - 1; ++n) {
                hash ^= history[history.size() - 1 - n] * multipliers[std::size_t(n + 1)].integer();
                for (Index h = 0; h < per_ngram; ++h) {
                    const Index head = n * per_ngram + h;
                    const std::int64_t mod = sizes[std::size_t(head)].integer();
                    const std::int64_t slot = ((hash % mod) + mod) % mod;
                    batch[i * heads + head] = offsets[std::size_t(head)].integer() + slot;
                }
            }
            for (Index n = 0; n + 1 < Index(history.size()); ++n) history[n] = history[n + 1];
            history.back() = token;
        }
        if (tokens.size() == 1) {
            arch::parallel_for(heads + 1, [&](Index task) {
                thread_local Scratch<Byte> storage;
                if (task == 0) {
                    auto row = storage.get(token_bytes);
                    host_table(embedding.integer("source")).read(
                        embedding_offset + tokens[0] * token_bytes, token_bytes, row.data());
                    quantized::decode_row<GGML::Q8_0>(row.data(), token_out, token_width);
                } else {
                    const Index head = task - 1;
                    auto row = storage.get(ple_bytes);
                    const auto [source, offset] = ple_location(ple_shards, batch[head], ple_bytes);
                    host_table(source).read(offset, ple_bytes, row.data());
                    quantized::decode_row<GGML::IQ4_NL>(row.data(), ple_out + head * ple_width, ple_width);
                }
            });
        } else {
            struct Read {
                Index source, offset, slot;
                bool token;
                auto key() const { return std::tie(source, offset, token); }
            };
            std::vector<Read> reads;
            reads.reserve(tokens.size() + batch.size());
            const auto token_source = embedding.integer("source");
            for (Index i = 0; i < Index(tokens.size()); ++i)
                reads.push_back({token_source, embedding_offset + tokens[i] * token_bytes, i, true});
            for (Index i = 0; i < Index(batch.size()); ++i) {
                const auto [source, offset] = ple_location(ple_shards, batch[i], ple_bytes);
                reads.push_back({source, offset, i, false});
            }
            std::sort(reads.begin(), reads.end(), [](const Read &a, const Read &b) { return a.key() < b.key(); });
            std::vector<std::size_t> groups{0};
            groups.reserve(reads.size() + 1);
            for (std::size_t i = 1; i < reads.size(); ++i) {
                if (reads[i - 1].key() != reads[i].key()) groups.push_back(i);
            }
            groups.push_back(reads.size());
            arch::parallel_for(groups.size() - 1, [&](Index group) {
                const auto first = groups[group];
                const auto &read = reads[first];
                const auto bytes = read.token ? token_bytes : ple_bytes;
                const auto width = read.token ? token_width : ple_width;
                auto *output = read.token ? token_out : ple_out;
                auto *decoded = output + read.slot * width;
                thread_local Scratch<Byte> storage;
                auto row = storage.get(bytes);
                host_table(read.source).read(read.offset, bytes, row.data());
                if (read.token) quantized::decode_row<GGML::Q8_0>(row.data(), decoded, width);
                else quantized::decode_row<GGML::IQ4_NL>(row.data(), decoded, width);
                for (auto i = first + 1; i < groups[group + 1]; ++i)
                    std::copy_n(decoded, width, output + reads[i].slot * width);
            });
        }
        std::copy(history.begin(), history.end(), history_.begin());
    }

    static std::pair<Index, Index> ple_location(Json shards, Index row, Index row_bytes) {
        Index begin = 0;
        for (std::size_t i = 0; i < shards.size(); ++i) {
            const auto shard = shards[i];
            const auto end = shard.integer("row_end");
            if (row >= begin && row < end)
                return {shard.integer("source"), shard.integer("offset") + (row - begin) * row_bytes};
            begin = end;
        }
        throw std::runtime_error("PLE row outside source table");
    }

    Document manifest_, index_;
    Json staging_;
    int eos_;
    std::unique_ptr<Bucket> decode_, prefill_;
    std::unique_ptr<Readonly> readonly_;
    std::vector<std::unique_ptr<HostTableFile>> host_tables_;
    std::map<std::string, std::unique_ptr<Region>> buffers_;
    std::vector<int> history_;
    const float *logits_ = nullptr;
    Index vocab_ = 0;
    Index max_batch_ = 512;
};
}
