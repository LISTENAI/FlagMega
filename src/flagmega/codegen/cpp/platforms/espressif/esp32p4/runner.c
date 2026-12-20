/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*OperatorEvent)(void *, unsigned, int);
int flagmega_launch(void **, void *);
int flagmega_launch_profiled(void **, OperatorEvent, void *);
int flagmega_argument_count(void);
unsigned flagmega_operator_count(void);
void flagmega_argument_layout(unsigned, unsigned *, unsigned *, char *);

struct buffer {
    unsigned nbytes;
    char role;
    void *data;
};

struct span {
    uint64_t ns[2];
};

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static uint64_t cycle(void) {
    uint32_t hi, lo, next_hi;
    do {
        __asm__ volatile("rdcycleh %0" : "=r"(hi) :: "memory");
        __asm__ volatile("rdcycle %0" : "=r"(lo) :: "memory");
        __asm__ volatile("rdcycleh %0" : "=r"(next_hi) :: "memory");
    } while (hi != next_hi);
    return ((uint64_t)hi << 32) | lo;
}

static void record_event(void *context, unsigned index, int end) {
    struct span *spans = context;
    spans[index].ns[end] = monotonic_ns();
}

static unsigned number(const char *text, unsigned min, unsigned max) {
    char *end = NULL;
    errno = 0;
    const unsigned long value = strtoul(text, &end, 10);
    if (errno || end == text || *end || value < min || value > max) {
        fprintf(stderr, "Invalid runner argument: %s\n", text);
        exit(EXIT_FAILURE);
    }
    return (unsigned)value;
}

static void print_span(struct span value) {
    printf("[%llu,%llu]", (unsigned long long)value.ns[0], (unsigned long long)value.ns[1]);
}

static void set_inputs(const struct buffer *buffers, unsigned count, const unsigned char *data) {
    for (unsigned i = 0; i < count; ++i) {
        if (buffers[i].role == 'i') {
            memcpy(buffers[i].data, data, buffers[i].nbytes);
            data += buffers[i].nbytes;
        }
    }
}

static void print_outputs(const struct buffer *buffers, unsigned count) {
    const char *separator = "";
    printf(",\"output_bits\":[");
    for (unsigned i = 0; i < count; ++i) {
        if (buffers[i].role != 'o')
            continue;
        printf("%s[", separator);
        const float *values = buffers[i].data;
        for (unsigned j = 0; j < buffers[i].nbytes / sizeof(float); ++j) {
            uint32_t bits;
            memcpy(&bits, &values[j], sizeof(bits));
            printf("%s%u", j ? "," : "", (unsigned)bits);
        }
        printf("]");
        separator = ",";
    }
    printf("]");
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "Usage: %s CASES WARMUP STEPS RUNS PROFILE\n", argv[0]);
        return EXIT_FAILURE;
    }
    const unsigned cases = number(argv[1], 1, 10000);
    const unsigned warmup = number(argv[2], 0, 10000);
    const unsigned steps = number(argv[3], 1, 10000);
    const unsigned runs = number(argv[4], 1, 10000);
    const unsigned profile = number(argv[5], 0, 1);
    const unsigned count = flagmega_argument_count();
    const unsigned operators = flagmega_operator_count();
    struct buffer *buffers = calloc(count, sizeof(*buffers));
    void **arguments = calloc(count, sizeof(*arguments));
    struct span *spans = NULL;
    unsigned char *inputs = NULL;
    int result = EXIT_FAILURE;
    size_t input_size = 0;
    if (!buffers || !arguments)
        goto cleanup;
    for (unsigned i = 0; i < count; ++i) {
        struct buffer *buffer = &buffers[i];
        unsigned alignment;
        flagmega_argument_layout(i, &buffer->nbytes, &alignment, &buffer->role);
        if (posix_memalign(&buffer->data, alignment, buffer->nbytes ? buffer->nbytes : 1))
            goto cleanup;
        arguments[i] = buffer->data;
        if (buffer->role == 'i') {
            if (buffer->nbytes > SIZE_MAX - input_size)
                goto cleanup;
            input_size += buffer->nbytes;
        }
        if (buffer->role == 'r' && fread(buffer->data, 1, buffer->nbytes, stdin) != buffer->nbytes)
            goto cleanup;
    }
    if (input_size > SIZE_MAX / cases)
        goto cleanup;
    inputs = malloc(input_size ? cases * input_size : 1);
    if (!inputs || (input_size && fread(inputs, input_size, cases, stdin) != cases))
        goto cleanup;
    if (profile) {
        if (operators >= SIZE_MAX / sizeof(*spans) / steps)
            goto cleanup;
        spans = calloc((size_t)steps * (operators + 1), sizeof(*spans));
        if (!spans)
            goto cleanup;
    }
#if defined(FLAGMEGA_ENABLE_FPU)
    __asm__ volatile("csrs mstatus, %0" :: "r"(0x6000) : "memory");
#endif
#if defined(FLAGMEGA_ENABLE_PIE)
    __asm__ volatile("csrw 0x7f2, %0" :: "r"(1) : "memory");
#endif
    struct timespec resolution;
    if (clock_getres(CLOCK_MONOTONIC, &resolution) != 0)
        goto cleanup;
    printf("{\"resolution_ns\":%llu}\n",
           (unsigned long long)resolution.tv_sec * 1000000000ULL + resolution.tv_nsec);
    for (unsigned run = 0; run < runs; ++run) {
        for (unsigned i = 0; i < warmup; ++i) {
            set_inputs(buffers, count, inputs + i % cases * input_size);
            if (flagmega_launch(arguments, NULL))
                goto cleanup;
        }
        uint64_t total_ns = 0, total_cycles = 0;
        for (unsigned step = 0; step < steps; ++step) {
            const unsigned index = (run * steps + step) % cases;
            set_inputs(buffers, count, inputs + index * input_size);
            struct span *window = profile ? spans + (size_t)step * (operators + 1) : NULL;
            const uint64_t start_ns = monotonic_ns();
            const uint64_t start_cycles = cycle();
            const int status = profile ? flagmega_launch_profiled(arguments, record_event, window + 1)
                                       : flagmega_launch(arguments, NULL);
            total_cycles += cycle() - start_cycles;
            const uint64_t end_ns = monotonic_ns();
            total_ns += end_ns - start_ns;
            if (status)
                goto cleanup;
            if (profile)
                *window = (struct span){{start_ns, end_ns}};
        }
        printf("{\"ns\":%llu,\"cycles\":%llu", (unsigned long long)total_ns, (unsigned long long)total_cycles);
        print_outputs(buffers, count);
        if (profile) {
            printf(",\"spans\":[");
            for (unsigned step = 0; step < steps; ++step) {
                printf("%s[", step ? "," : "");
                for (unsigned i = 0; i <= operators; ++i) {
                    if (i) printf(",");
                    print_span(spans[(size_t)step * (operators + 1) + i]);
                }
                printf("]");
            }
            printf("]");
        }
        printf("}\n");
        fflush(stdout);
    }
    result = EXIT_SUCCESS;
cleanup:
    if (result != EXIT_SUCCESS)
        fprintf(stderr, "ESP32-P4 runner failed to bind input data or execute the graph\n");
    free(spans);
    free(inputs);
    if (buffers) {
        for (unsigned i = 0; i < count; ++i)
            free(buffers[i].data);
    }
    free(buffers);
    free(arguments);
    return result;
}
