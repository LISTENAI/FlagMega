#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(FTT_SPACEMIT_SPERT)
#include <spert.hpp>
#else
namespace spert { class Stream; class Context; }
#endif

namespace ftt::arch {
class ThreadPool;

inline thread_local ThreadPool *bound_thread_pool = nullptr;
inline thread_local int g_a100_core_idx = -1;
inline thread_local bool g_is_a100_worker = false;

inline constexpr int a100_workers = 8;

struct A100TeamCancelled {};

inline void a100_pause() noexcept {
#if defined(__riscv) || defined(__x86_64__)
    asm volatile("pause");
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

struct A100TeamWorkspace {
    struct Slot {
        void *data = nullptr;
        std::size_t bytes = 0;

        ~Slot() { ::operator delete(data, std::align_val_t{64}); }

        void reserve(std::size_t size) {
            if (size <= bytes) return;
            auto *next = ::operator new(size, std::align_val_t{64});
            ::operator delete(data, std::align_val_t{64});
            data = next;
            bytes = size;
        }
    };
    std::array<Slot, 8> slots{};

    A100TeamWorkspace() = default;
    A100TeamWorkspace(const A100TeamWorkspace &) = delete;
    A100TeamWorkspace &operator=(const A100TeamWorkspace &) = delete;
};

struct A100Team {
    spert::Stream *stream = nullptr;
    A100TeamWorkspace *workspace = nullptr;
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<int> sense{0};
    std::atomic<bool> failed{false};

    void barrier(int &local_sense) {
        if (failed.load(std::memory_order_acquire)) throw A100TeamCancelled{};
        local_sense ^= 1;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == a100_workers - 1) {
            arrived.store(0, std::memory_order_relaxed);
            sense.store(local_sense, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) != local_sense) {
                if (failed.load(std::memory_order_acquire)) throw A100TeamCancelled{};
                a100_pause();
            }
        }
    }

    struct alignas(64) Turn {
        std::atomic<int> value{0};
    };

    // The dense ticket ring retains its reset protocol. Cluster rings remove
    // each worker from the pending mask on release, leaving an empty ring.
    auto &shared_turns() { return turns; }
    std::atomic<bool> &shared_flag() { return flag; }
    auto &shared_turns(int parity) { return copy_turns[parity]; }
    auto &shared_copy_status(int parity) { return copy_status[parity]; }

    template<class T>
    std::span<T> shared_scratch(std::size_t count, std::size_t slot = 0);

    std::array<Turn, a100_workers / 2> turns{};
    alignas(64) std::atomic<bool> flag{false};
    std::array<std::array<Turn, a100_workers / 2>, 2> copy_turns{};
    std::array<std::array<bool, a100_workers>, 2> copy_status{};
};

struct A100TeamWorker {
    A100Team *team = nullptr;
    spert::Context *ctx = nullptr;
    int id = 0;
    int workers = a100_workers;
    int local_sense = 0;
    int copy_parity = 0;

    void barrier() { team->barrier(local_sense); }

    // Functions invoked inside a collective must not themselves use collectives.
    template<class Fn>
    void run_single(Fn &&fn) {
        barrier();
        if (id == 0) fn();
        barrier();
    }

    template<class Fn>
    void run_range(std::int64_t begin, std::int64_t end, Fn &&fn) {
        const auto first = begin + id * (end - begin) / workers;
        const auto last = begin + (id + 1) * (end - begin) / workers;
        if (first < last) fn(first, last);
    }

    template<class Fn>
    void run_parallel(std::int64_t count, Fn &&fn) {
        run_range(0, count, fn);
        barrier();
    }

    void reset_shared_dispatch() {
        run_single([&] {
            for (auto &turn : team->shared_turns()) turn.value.store(0, std::memory_order_relaxed);
            team->shared_flag().store(false, std::memory_order_relaxed);
        });
    }
};

inline thread_local A100TeamWorker *g_a100_team_worker = nullptr;
inline A100TeamWorker *a100_team() { return g_a100_team_worker; }

class A100TeamScope {
public:
    explicit A100TeamScope(A100TeamWorker *worker)
        : previous_(std::exchange(g_a100_team_worker, worker)) {}
    ~A100TeamScope() { g_a100_team_worker = previous_; }

    A100TeamScope(const A100TeamScope &) = delete;
    A100TeamScope &operator=(const A100TeamScope &) = delete;

private:
    A100TeamWorker *previous_;
};

// Every worker requests the same size and slot. Slot storage remains live
// until the next collective reservation of that slot.
template<class T>
inline std::span<T> A100Team::shared_scratch(std::size_t count, std::size_t slot) {
    static_assert(std::is_trivial_v<T> && alignof(T) <= 64);
    auto &buffer = workspace->slots.at(slot);
    if (count > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length{};
    a100_team()->run_single([&] { buffer.reserve(count * sizeof(T)); });
    return {static_cast<T *>(buffer.data), count};
}

inline bool a100_team_enabled() {
#if defined(FTT_SPACEMIT_SPERT)
    const char *value = std::getenv("FLAGMEGA_K3_A100_TEAM");
    return value && value[0] == '1' && value[1] == '\0';
#else
    return false;
#endif
}

template<class Fn>
inline void a100_single(Fn &&fn) {
    if (auto *worker = a100_team()) worker->run_single(fn);
    else fn();
}

inline double k3_x100_weight() {
    static const double value = [] {
        const char *weight = std::getenv("FLAGMEGA_K3_X100_WEIGHT");
        const double parsed = weight ? std::strtod(weight, nullptr) : 1.15;
        return std::isfinite(parsed) && parsed > 0 ? std::clamp(parsed, 0.01, 100.0) : 1.15;
    }();
    return value;
}

inline double k3_decode_share(const char *name, double fallback) {
    const char *setting = std::getenv(name);
    if (!setting) return fallback;
    char *end = nullptr;
    const double value = std::strtod(setting, &end);
    return end != setting && *end == '\0' && std::isfinite(value) && value >= 0 && value <= .5
        ? value : fallback;
}

class ThreadPoolScope {
public:
    explicit ThreadPoolScope(ThreadPool *pool) : previous_(bound_thread_pool) {
        if (pool) bound_thread_pool = pool;
    }

    ThreadPoolScope(const ThreadPoolScope &) = delete;
    ThreadPoolScope &operator=(const ThreadPoolScope &) = delete;
    ~ThreadPoolScope() { bound_thread_pool = previous_; }

private:
    ThreadPool *previous_;
};

#if defined(__linux__) && defined(__riscv)
struct CallerAffinity {
    cpu_set_t original{};
    int cpu = -1;

    cpu_set_t allowed() const {
        cpu_set_t mask;
        const int error = pthread_getaffinity_np(pthread_self(), sizeof(mask), &mask);
        if (error) throw std::system_error(error, std::generic_category(), "read K3 CPU affinity");
        if (cpu >= 0 && CPU_COUNT(&mask) == 1 && CPU_ISSET(cpu, &mask)) return original;
        return mask;
    }

    void pin(int target) {
        if (cpu == target) return;
        const auto mask = allowed();
        if (!CPU_ISSET(target, &mask)) return;
        cpu_set_t single;
        CPU_ZERO(&single);
        CPU_SET(target, &single);
        const int error = pthread_setaffinity_np(pthread_self(), sizeof(single), &single);
        if (error) throw std::system_error(error, std::generic_category(), "pin K3 caller");
        original = mask;
        cpu = target;
    }
};
inline thread_local CallerAffinity caller_affinity;
#endif

class ThreadPool {
public:
    using Index = std::int64_t;
    enum class Policy { all, dynamic, x100 };

    ThreadPool() {
        const char *configured = std::getenv("FLAGMEGA_K3_THREADS");
#if defined(__linux__) && defined(__riscv)
        count_ = configured ? std::clamp(std::atoi(configured), 1, 16) : 16;
#else
        const unsigned hw = std::thread::hardware_concurrency();
        const int default_threads = hw ? std::clamp(int(hw), 1, 16) : 1;
        count_ = configured ? std::clamp(std::atoi(configured), 1, 16) : default_threads;
#endif
        a100_count_ = std::min(count_, 8);
        weight_ = k3_x100_weight();
#if defined(__linux__) && defined(__riscv)
        const auto allowed = caller_affinity.allowed();

        int available = 0;
        // K3 A100 workers belong exclusively to libspert; fall back to any permitted CPUs if 0..7 are masked out.
        for (int cpu = 0; cpu < 8; ++cpu) {
            if (CPU_ISSET(cpu, &allowed)) cpus_[available++] = cpu;
        }
        if (!available) {
            for (int cpu = 8; cpu < CPU_SETSIZE && available < 16; ++cpu) {
                if (CPU_ISSET(cpu, &allowed)) cpus_[available++] = cpu;
            }
        }
        if (!available) throw std::runtime_error("no permitted CPUs for K3 thread pool");
        count_ = std::min(count_, available);
        a100_count_ = 0;
#endif
        try {
            if (count_ > 1) {
                for (int i = caller_worker_ ? 1 : 0; i < count_; ++i) {
                    workers_[i] = std::thread([this, i] { worker(i); });
#if defined(__linux__) && defined(__riscv)
                    cpu_set_t affinity;
                    CPU_ZERO(&affinity);
                    CPU_SET(cpus_[i], &affinity);
                    const int error = pthread_setaffinity_np(workers_[i].native_handle(), sizeof(affinity), &affinity);
                    if (error) throw std::system_error(error, std::generic_category(), "pin K3 worker");
#endif
                }
            }
#if defined(__linux__) && defined(__riscv)
            if (count_ > 1) caller_affinity.pin(cpus_[0]);
#endif
        } catch (...) {
            stop();
            throw;
        }
    }

    ~ThreadPool() { stop(); }

    static bool on_a100_worker() { return g_is_a100_worker; }
    static bool in_dispatch() { return in_worker_ || g_is_a100_worker; }
    int x100_workers() const { return count_ - a100_count_; }

    template<class Task>
    void run(Index begin, Index end, Task &&task, Policy policy, Index min_grain) {
        const Index size = end - begin;
        if (size <= 0) return;
        if (size < min_grain || size == 1 || count_ == 1 || in_dispatch() ||
            (policy == Policy::x100 && !x100_workers())) {
            for (Index i = begin; i < end; ++i) task(i);
            return;
        }
#if defined(__linux__) && defined(__riscv)
        if (caller_worker_) caller_affinity.pin(cpus_[0]);
#endif
        unsigned spins = 0;
        while (submit_.test_and_set(std::memory_order_acquire)) relax(spins);
        const int first = policy == Policy::x100 ? a100_count_ : 0;
        const int active = first + std::min<Index>(size, count_ - first);
        unsigned mask = 0;
        const bool mixed = first < a100_count_ && active > a100_count_;
        const double total = mixed ? a100_count_ - first + (active - a100_count_) * weight_ : active - first;
        double prefix = 0;
        Index start = begin;
        for (int i = first; i < active; ++i) {
            mask |= 1u << i;
            prefix += i < a100_count_ ? 1.0 : weight_;
            const Index limit = i + 1 == active ? end : begin + (mixed
                ? Index(size * (prefix / total)) : size * (i - first + 1) / (active - first));
            ranges_[i] = {start, limit};
            start = limit;
            errors_[i] = {};
        }
        next_.store(begin, std::memory_order_relaxed);
        end_ = end;
        dynamic_ = policy == Policy::dynamic;
        auto dispatch = [this, &task](int id) { consume(id, task); };
        context_ = &dispatch;
        invoke_ = [](void *context, int id) { (*static_cast<decltype(dispatch) *>(context))(id); };
        const bool caller_participates = first == 0 && caller_worker_;
        pending_.store(active - first - caller_participates, std::memory_order_relaxed);
        generation_ += 1ull << 16;
        ticket_.store(generation_ | mask, std::memory_order_release);
        if (caller_participates) {
            try {
                dispatch(0);
            } catch (...) {
                errors_[0] = std::current_exception();
            }
        }
        spins = 0;
        while (pending_.load(std::memory_order_acquire)) relax(spins);
        std::exception_ptr error;
        for (int i = first; i < active && !error; ++i) error = errors_[i];
        submit_.clear(std::memory_order_release);
        if (error) std::rethrow_exception(error);
    }

private:
    static void relax(unsigned &spins) {
        if (++spins >= 32768) {
#if defined(__linux__)
            sched_yield();
#else
            std::this_thread::yield();
#endif
            spins = 0;
        } else {
#if defined(__riscv)
            asm volatile("pause");
#elif defined(__aarch64__)
            asm volatile("yield");
#elif defined(__x86_64__)
            asm volatile("pause");
#endif
        }
    }

    void stop() {
        ticket_.store(stop_ticket, std::memory_order_release);
        for (auto &thread : workers_) if (thread.joinable()) thread.join();
    }

    template<class Task>
    void consume(int id, Task &task) {
        ThreadPoolScope scope(this);
        struct WorkerScope {
            bool previous;
            ~WorkerScope() { in_worker_ = previous; }
        } worker{in_worker_};
        in_worker_ = true;
        if (dynamic_) {
            for (;;) {
                const auto i = next_.fetch_add(1, std::memory_order_relaxed);
                if (i >= end_) break;
                task(i);
            }
        } else {
            const auto [begin, end] = ranges_[id];
            for (Index i = begin; i < end; ++i) task(i);
        }
    }

    void worker(int id) {
        in_worker_ = true;
        std::uint64_t seen = 0;
        unsigned spins = 0;
        for (;;) {
            const auto ticket = ticket_.load(std::memory_order_acquire);
            if (ticket == seen) {
                relax(spins);
                continue;
            }
            if (ticket == stop_ticket) return;
            seen = ticket;
            spins = 0;
            if (!(ticket & (1u << id))) continue;
            try {
                invoke_(context_, id);
            } catch (...) {
                errors_[id] = std::current_exception();
            }
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    static constexpr std::uint64_t stop_ticket = UINT64_MAX;
    static inline thread_local bool in_worker_ = false;
    alignas(64) std::atomic<std::uint64_t> ticket_{0};
    alignas(64) std::atomic<int> pending_{0};
    alignas(64) std::atomic<Index> next_{0};
    std::atomic_flag submit_{};
    std::array<int, 16> cpus_{};
    std::array<std::thread, 16> workers_{};
    std::array<std::pair<Index, Index>, 16> ranges_{};
    std::array<std::exception_ptr, 16> errors_{};
    void (*invoke_)(void *, int) = nullptr;
    void *context_ = nullptr;
    std::uint64_t generation_ = 0;
    Index end_ = 0;
    int count_ = 1;
    int a100_count_ = 0;
    double weight_ = 1.15;
    bool dynamic_ = false;
    bool caller_worker_ = true;
};

inline ThreadPool &thread_pool() {
    if (bound_thread_pool) return *bound_thread_pool;
    static ThreadPool pool;
    return pool;
}

template <class Task>
inline void parallel_for_16(std::int64_t begin, std::int64_t end, Task &&task, std::int64_t min_grain = 2) {
    if (end <= begin) return;
    if (auto *worker = a100_team()) {
        if (end - begin == 1) {
            worker->run_single([&] { task(begin); });
        } else {
            worker->run_range(begin, end, [&](auto first, auto last) {
                for (auto i = first; i < last; ++i) task(i);
            });
            worker->barrier();
        }
        return;
    }
    thread_pool().run(begin, end, task, ThreadPool::Policy::all, min_grain);
}

template <class Task>
inline void parallel_for_x100(std::int64_t begin, std::int64_t end, Task &&task) {
    if (a100_team()) return parallel_for_16(begin, end, task);
    thread_pool().run(begin, end, task, ThreadPool::Policy::x100, 2);
}

#if defined(FTT_SPACEMIT_SPERT)
inline int a100_core_index(spert::Context *ctx) {
#if defined(__linux__) && defined(__riscv)
    (void)ctx;
    return sched_getcpu() - 8;
#else
    return ctx->program_id();
#endif
}

inline std::atomic<spert::Stream *> shared_a100_stream{nullptr};

inline spert::Stream *a100_stream() {
    if (auto *worker = a100_team()) return worker->team->stream;
    static const auto backend = spert::backend("spacemit-k3");
    static const auto info = spert::backend_info(backend);
    if (info.core_arch_id != 0xa064 || info.vlen != 128 || info.num_cores != a100_workers) return nullptr;
    static spert::Stream stream(backend);
    static auto *const valid_stream = [] {
        auto *value = stream.valid() ? &stream : nullptr;
        shared_a100_stream.store(value, std::memory_order_release);
        return value;
    }();
    return valid_stream;
}

// A resident launch holds one scheduler tile per A100 core. Per-dispatch
// completion lives here because libspert's Future tracks the entire launch.
class ResidentA100 {
public:
    struct Completion {
        ResidentA100 *pool = nullptr;
        mutable std::unique_lock<std::mutex> submission;
        std::uint64_t generation = 0;
        mutable spert::Status status = spert::Status::InvalidArg;
        mutable A100TeamWorker *team_worker = nullptr;
        mutable spert::Future future;

        bool valid() const { return pool || team_worker || future.valid() || status != spert::Status::InvalidArg; }

        spert::Status sync() const {
            if (auto *worker = std::exchange(team_worker, nullptr)) worker->barrier();
            if (future.valid()) {
                status = future.sync();
                future = {};
                if (submission.owns_lock()) submission.unlock();
                return status;
            }
            if (!pool) return status;
            if (!submission.owns_lock()) return status;
            for (const auto &worker : pool->workers_) {
                while (worker.done.load(std::memory_order_acquire) != generation) pause();
                if (worker.error) status = spert::Status::Failed;
            }
            pool->ticket_.store(generation | idle, std::memory_order_release);
            submission.unlock();
            return status;
        }

        Completion() = default;
        Completion(ResidentA100 *pool, std::unique_lock<std::mutex> submission, std::uint64_t generation)
            : pool(pool), submission(std::move(submission)), generation(generation), status(spert::Status::Ok) {}
        explicit Completion(A100TeamWorker *worker) : status(spert::Status::Ok), team_worker(worker) {}
        Completion(spert::Future future, std::unique_lock<std::mutex> submission)
            : submission(std::move(submission)), future(std::move(future)) {}
        Completion(Completion &&other) noexcept
            : pool(std::exchange(other.pool, nullptr)), submission(std::move(other.submission)),
              generation(std::exchange(other.generation, 0)),
              status(std::exchange(other.status, spert::Status::InvalidArg)),
              team_worker(std::exchange(other.team_worker, nullptr)), future(std::move(other.future)) {}
        ~Completion() {
            // A callback throwing before its explicit sync must be able to
            // reach the team scope's cancellation handler without waiting.
            if (team_worker && std::uncaught_exceptions()) return;
            try {
                if (team_worker || future.valid() || (pool && submission.owns_lock())) (void)sync();
            } catch (const A100TeamCancelled &) {}
        }
    };

    ~ResidentA100() { retire(); }

    void retire() { (void)quiesce(); }

    std::unique_lock<std::mutex> quiesce() {
        std::unique_lock lock(submit_);
        stop();
        return lock;
    }

    Completion launch(spert::Stream &stream, std::int64_t begin, std::int64_t end,
                      const void *task, void (*invoke)(const void *, std::int64_t, std::int64_t, spert::Context *)) {
        if (g_is_a100_worker) return {};
        std::unique_lock lock(submit_);
        auto expected = ticket_.load(std::memory_order_acquire);
        begin_ = begin;
        end_ = end;
        task_ = task;
        invoke_ = invoke;
        const auto generation = (++sequence_) << 1;
        // Only worker zero can retire an idle burst. The CAS decides whether
        // it retires or sees this dispatch. No worker can exit mid-dispatch.
        if (expected == stopped ||
            !ticket_.compare_exchange_strong(expected, generation, std::memory_order_release)) {
            stop();
            ready_.store(0, std::memory_order_relaxed);
            // Startup can overlap worker scheduling. Only start the idle
            // retirement timer after the first dispatch has completed.
            ticket_.store(starting, std::memory_order_relaxed);
            future_ = stream.launch(spert::Grid{a100_workers}, [this](spert::Context *ctx) { worker(ctx); });
            if (!future_.valid()) {
                ticket_.store(stopped, std::memory_order_relaxed);
                return {};
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            unsigned spins = 0;
            while (ready_.load(std::memory_order_acquire) != a100_workers) {
                pause();
                if (++spins % 8192 == 0 &&
                    (future_.sync(1) != spert::Status::Timeout || std::chrono::steady_clock::now() >= deadline)) {
                    stop();
                    return {};
                }
            }
            expected = starting;
            if (!ticket_.compare_exchange_strong(expected, generation, std::memory_order_release)) {
                stop();
                return {};
            }
        }
        return {this, std::move(lock), generation};
    }

private:
    static constexpr std::uint64_t stopped = 0, idle = 1, starting = UINT64_MAX;

    static void pause() { a100_pause(); }

    void stop() {
        ticket_.store(stopped, std::memory_order_release);
        if (future_.valid()) (void)future_.sync();
        future_ = {};
    }

    void worker(spert::Context *ctx) {
        const auto id = ctx->program_id();
        auto &worker = workers_[id];
        struct WorkerScope {
            bool previous_worker = g_is_a100_worker;
            int previous_core = g_a100_core_idx;
            ~WorkerScope() {
                g_is_a100_worker = previous_worker;
                g_a100_core_idx = previous_core;
            }
        } scope;
        g_is_a100_worker = true;
        g_a100_core_idx = a100_core_index(ctx);
        std::uint64_t seen = 0, idle_ticket = 0;
        std::chrono::steady_clock::time_point deadline;
        unsigned spins = 0;
        ready_.fetch_add(1, std::memory_order_release);
        for (;;) {
            auto ticket = ticket_.load(std::memory_order_acquire);
            if (ticket == stopped) return;
            if (ticket == starting) {
                pause();
                continue;
            }
            if (!(ticket & idle) && ticket != seen) {
                seen = ticket;
                const auto first = begin_ + id * (end_ - begin_) / a100_workers;
                const auto last = begin_ + (id + 1) * (end_ - begin_) / a100_workers;
                worker.error = false;
                try {
                    if (first < last) invoke_(task_, first, last, ctx);
                } catch (...) {
                    worker.error = true;
                }
                worker.done.store(ticket, std::memory_order_release);
            } else if (id == 0 && (ticket & idle) && ++spins == 256) {
                spins = 0;
                const auto now = std::chrono::steady_clock::now();
                if (ticket != idle_ticket) {
                    idle_ticket = ticket;
                    deadline = now + std::chrono::milliseconds(10);
                } else if (now >= deadline &&
                           ticket_.compare_exchange_strong(ticket, stopped, std::memory_order_acq_rel)) {
                    return;
                }
            } else {
                pause();
            }
        }
    }

    struct alignas(64) Worker {
        std::atomic<std::uint64_t> done{0};
        bool error = false;
    };

    alignas(64) std::atomic<std::uint64_t> ticket_{stopped};
    alignas(64) std::array<Worker, a100_workers> workers_{};
    std::atomic<int> ready_{0};
    std::mutex submit_;
    spert::Future future_;
    std::uint64_t sequence_ = 0;
    std::int64_t begin_ = 0, end_ = 0;
    const void *task_ = nullptr;
    void (*invoke_)(const void *, std::int64_t, std::int64_t, spert::Context *) = nullptr;
};

inline ResidentA100 &resident_a100() {
    static ResidentA100 pool;
    return pool;
}

template <class Task>
inline auto launch_a100(spert::Stream &stream, std::int64_t begin, std::int64_t end, Task task) {
    if (auto *worker = a100_team()) {
        worker->run_range(begin, end, [&](auto first, auto last) { task(first, last, worker->ctx); });
        return ResidentA100::Completion(worker);
    }
    if (g_is_a100_worker) return ResidentA100::Completion{};
    std::unique_lock<std::mutex> submission;
    if (&stream == shared_a100_stream.load(std::memory_order_acquire))
        submission = resident_a100().quiesce();
    auto future = stream.launch(spert::Grid{a100_workers}, [=](spert::Context *ctx) {
        const auto id = ctx->program_id();
        const auto first = begin + id * (end - begin) / a100_workers;
        const auto last = begin + (id + 1) * (end - begin) / a100_workers;
        if (first < last) task(first, last, ctx);
    });
    return ResidentA100::Completion(std::move(future), std::move(submission));
}

struct ResidentDispatch {};
inline constexpr ResidentDispatch resident_dispatch;

// The caller keeps its named closure alive until sync or handle destruction.
template <class Task>
inline auto launch_a100(spert::Stream &stream, std::int64_t begin, std::int64_t end, Task &task,
                        ResidentDispatch) {
    if (auto *worker = a100_team()) {
        worker->run_range(begin, end, [&](auto first, auto last) { task(first, last, worker->ctx); });
        return ResidentA100::Completion(worker);
    }
    if (&stream != shared_a100_stream.load(std::memory_order_acquire)) return ResidentA100::Completion{};
    return resident_a100().launch(stream, begin, end, &task,
        [](const void *opaque, std::int64_t first, std::int64_t last, spert::Context *ctx) {
            (*static_cast<const Task *>(opaque))(first, last, ctx);
        });
}

template<class Body>
inline bool run_in_a100_team(spert::Stream *stream, Body &&body) {
    if (!a100_team_enabled() || !stream || ThreadPool::in_dispatch()) return false;

    thread_local A100TeamWorkspace workspace;
    A100Team team;
    team.stream = stream;
    team.workspace = &workspace;
    std::array<std::exception_ptr, a100_workers> errors{};
    auto *pool = bound_thread_pool;
    const auto dispatch = [&](std::int64_t, std::int64_t, spert::Context *ctx) {
        A100TeamWorker worker{&team, ctx, static_cast<int>(ctx->program_id())};
        A100TeamScope scope(&worker);
        ThreadPoolScope pool_scope(pool);
        try {
            body();
            worker.barrier();
        } catch (...) {
            // Cancellation at a barrier follows publication of the original error.
            if (!team.failed.load(std::memory_order_acquire)) {
                errors[worker.id] = std::current_exception();
                team.failed.store(true, std::memory_order_release);
            }
        }
    };
    auto work = launch_a100(*stream, 0, a100_workers, dispatch, resident_dispatch);
    if (!work.valid()) return false;
    const auto status = work.sync();
    for (const auto &error : errors) if (error) std::rethrow_exception(error);
    if (status != spert::Status::Ok) throw std::runtime_error("K3 A100 decode team failed");
    return true;
}

#endif

// The optional second argument is per-A100 scratch, valid only for this task.
template <class Task>
inline void parallel_for_all_16(std::int64_t count, Task &&task) {
    const auto invoke = [&](std::int64_t index, std::span<float> scratch = {}) {
        if constexpr (std::is_invocable_v<Task &, std::int64_t, std::span<float>>) task(index, scratch);
        else task(index);
    };
#if defined(FTT_SPACEMIT_SPERT)
    if (auto *worker = a100_team()) {
        const auto shared = worker->ctx->shared_buffer();
        const auto scratch = shared.data
            ? std::span(static_cast<float *>(shared.data), shared.size / sizeof(float)) : std::span<float>{};
        worker->run_parallel(count, [&](auto begin, auto end) {
            for (auto i = begin; i < end; ++i) invoke(i, scratch);
        });
        return;
    }
    if (count >= a100_workers && !ThreadPool::in_dispatch()) {
        if (auto *stream = a100_stream()) {
            const int host_workers = thread_pool().x100_workers();
            const double a100_share = a100_workers / (a100_workers + host_workers * k3_x100_weight());
            const auto split = host_workers == a100_workers && count == 2 * (a100_workers + host_workers)
                ? count / 2 : std::clamp<std::int64_t>(std::llround(count * a100_share), 1, count);
            std::array<std::exception_ptr, a100_workers> errors{};
            const auto dispatch = [&](auto first, auto last, spert::Context *ctx) {
                try {
                    const auto shared = ctx->shared_buffer();
                    const auto scratch = shared.data
                        ? std::span(static_cast<float *>(shared.data), shared.size / sizeof(float)) : std::span<float>{};
                    for (auto i = first; i < last; ++i) invoke(i, scratch);
                } catch (...) {
                    errors[ctx->program_id()] = std::current_exception();
                }
            };
            auto work = launch_a100(*stream, 0, split, dispatch, resident_dispatch);
            if (!work.valid()) {
                parallel_for_16(0, count, [&](auto i) { invoke(i); });
                return;
            }
            std::exception_ptr host_error;
            try {
                parallel_for_x100(split, count, [&](auto i) { invoke(i); });
            } catch (...) {
                host_error = std::current_exception();
            }
            if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 hybrid dispatch failed");
            if (host_error) std::rethrow_exception(host_error);
            for (const auto &error : errors) if (error) std::rethrow_exception(error);
            return;
        }
    }
#endif
    parallel_for_16(0, count, [&](auto i) { invoke(i); });
}

template <class Task>
inline bool parallel_for_a100(std::int64_t begin, std::int64_t end, Task &&task) {
    if (end <= begin) return true;
#if defined(FTT_SPACEMIT_SPERT)
    if (auto *worker = a100_team()) {
        const auto dispatch = [&](auto first, auto last, spert::Context *) {
            for (auto i = first; i < last; ++i) {
                if constexpr (std::is_invocable_v<Task &, std::int64_t, int>) task(i, g_a100_core_idx);
                else task(i);
            }
        };
        auto work = launch_a100(*worker->team->stream, begin, end, dispatch, resident_dispatch);
        return work.sync() == spert::Status::Ok;
    }
    if (ThreadPool::in_dispatch()) return false;
    if (auto *stream = a100_stream()) {
        const auto dispatch = [&](std::int64_t first, std::int64_t last, spert::Context *ctx) {
            const int core = g_a100_core_idx >= 0 && g_a100_core_idx < a100_workers
                ? g_a100_core_idx : a100_core_index(ctx);
            if (core < 0 || core >= a100_workers) throw std::runtime_error("unexpected K3 A100 worker");
            g_a100_core_idx = core;
            g_is_a100_worker = true;
            for (auto i = first; i < last; ++i) {
                if constexpr (std::is_invocable_v<Task &, std::int64_t, int>) task(i, g_a100_core_idx);
                else task(i);
            }
        };
        auto work = launch_a100(*stream, begin, end, dispatch, resident_dispatch);
        if (!work.valid()) return false;
        if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 A100 dispatch failed");
        return true;
    }
#endif
    return false;
}

template <class Task>
inline void parallel_for_dynamic(std::int64_t total_tasks, Task &&task) {
    if (a100_team()) return parallel_for_16(0, total_tasks, task);
    thread_pool().run(0, total_tasks, task, ThreadPool::Policy::dynamic, 2);
}

template <class Task>
inline void parallel_for(std::int64_t count, Task &&task) {
    parallel_for_16(0, count, task);
}

template <class Task>
inline void parallel_for(std::int64_t begin, std::int64_t end, Task &&task) {
    parallel_for_16(begin, end, task);
}
}
