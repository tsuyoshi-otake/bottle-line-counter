// SPDX-License-Identifier: MIT
// The exact same app runs both modes. The last word of the image selects
// whether CPU0 runs the two channel groups serially or shares work with CPU1.
#include "counter.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern const uint8_t model[] asm("_binary_dense4_bin_start");
extern const uint8_t model_end[] asm("_binary_dense4_bin_end");
static TaskHandle_t coordinator, secondary;
static ChannelWork work_fn;
static volatile unsigned *active_groups;
static volatile unsigned inputs[2];
static volatile unsigned groups[2];
static uint32_t workers;

static void worker(void *arg) {
    if (xPortGetCoreID() != 1)
        abort();
    printf("WORKER core=%d\n", xPortGetCoreID());
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        work_fn(1);
        active_groups[1]++;
        xTaskNotifyGive(coordinator);
    }
}

static void distribute(ChannelWork work, volatile unsigned *counts) {
    if (workers == 1) {
        work(0);
        work(1);
        counts[0] += 2;
        return;
    }
    active_groups = counts;
    work_fn = work;
    xTaskNotifyGive(secondary);
    work(0);
    counts[0]++;
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}

void parallel_channels(ChannelWork work) { distribute(work, groups); }
void parallel_pixels(ChannelWork work) { distribute(work, inputs); }

void app_main(void) {
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "frames");
    if (!part || xPortGetCoreID() != 0 || configNUMBER_OF_CORES != 2)
        abort();
    uint32_t header[4];
    ESP_ERROR_CHECK(esp_partition_read(part, 0, header, sizeof header));
    ESP_ERROR_CHECK(
        esp_partition_read(part, part->size - sizeof workers, &workers, sizeof workers));
    unsigned n = header[1], stride = header[2], fps = header[3];
    if (header[0] != 0x354C5442 || !n ||
        n > (part->size - sizeof header - sizeof workers) / INPUT_N || !stride || !fps ||
        (workers != 1 && workers != 2))
        abort();
    const void *mapped;
    esp_partition_mmap_handle_t handle;
    float *scratch =
        heap_caps_malloc(WORK_FLOATS * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!load_dense(model, model_end - model, scratch))
        abort();
    printf("DENSE4 chip=esp32s3 cores=%d primary=%d model_bytes=%u input=512x192 frames=%u "
           "stride=%u source_fps=%u workers=%u\n",
           (int)configNUMBER_OF_CORES, xPortGetCoreID(), (unsigned)(model_end - model), n, stride,
           fps, (unsigned)workers);
    coordinator = xTaskGetCurrentTaskHandle();
    if (workers == 2 &&
        xTaskCreatePinnedToCore(worker, "cnn1", 8192, NULL, 4, &secondary, 1) != pdPASS)
        abort();
    // All 104 frames including frame zero are measured. No log output in any timed section.
    for (unsigned i = 0; i < n; i++) {
        Box boxes[MAX_DET];
        int frame = i * stride;
        int64_t start = esp_timer_get_time();
        // Map only this input. Charge both the mapping and the release to this frame.
        ESP_ERROR_CHECK(esp_partition_mmap(part, sizeof header + i * INPUT_N, INPUT_N,
                                           ESP_PARTITION_MMAP_DATA, &mapped, &handle));
        int64_t loaded = esp_timer_get_time();
        uint32_t c0 = esp_cpu_get_cycle_count();
        int num = infer(mapped, boxes);
        uint32_t cycles = esp_cpu_get_cycle_count() - c0;
        int64_t inferred = esp_timer_get_time();
        esp_partition_munmap(handle);
        int64_t released = esp_timer_get_time();
        track(boxes, num, frame, frame / (float)fps);
        int64_t tracked = esp_timer_get_time();

        printf("FRAME %d %d", frame, num);
        for (int j = 0; j < num; j++) {
            printf(" %ld,%ld,%ld,%ld,%ld", lroundf(boxes[j].x * 10), lroundf(boxes[j].y * 10),
                   lroundf(boxes[j].w * 10), lroundf(boxes[j].h * 10),
                   lroundf(boxes[j].score * 10000));
        }
        printf("\n");
        print_tracks(frame, num);
        print_events();
        printf("TIME frame=%d read_us=%lld infer_us=%lld track_us=%lld cpu0_infer_cycles=%u\n",
               frame, (long long)(loaded - start + released - inferred),
               (long long)(inferred - loaded), (long long)(tracked - released), (unsigned)cycles);
        fflush(stdout);
    }
    if (groups[0] != n * 13 * (3 - workers) || groups[1] != n * 13 * (workers - 1))
        abort();
    if (inputs[0] != n * (3 - workers) || inputs[1] != n * (workers - 1))
        abort();
    printf("INPUT core0_halves=%u core1_halves=%u\n", inputs[0], inputs[1]);
    printf("RESULT frames=%u core0_groups=%u core1_groups=%u count=%u\n", n, groups[0], groups[1],
           counted());
    printf("SOURCE mapped_rgb_bytes=%u copy_bytes=0\n", INPUT_N);
    printf("MEMORY rgb_bytes=%u workspace_bytes=%u psram_low_water_bytes=%u "
           "internal_low_water_bytes=%u\n",
           INPUT_N, (unsigned)(WORK_FLOATS * sizeof(float)),
           (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM),
           (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    puts("S3_RUN_FINISHED");
    fflush(stdout);
}
