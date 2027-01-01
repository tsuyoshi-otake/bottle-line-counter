// SPDX-License-Identifier: MIT
#include "output.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "esp_cpu.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <stdlib.h>
void app_main(void){
    const esp_partition_t *part=esp_partition_find_first(ESP_PARTITION_TYPE_DATA,0x40,"frames");
    if(!part||xPortGetCoreID()!=0||configNUMBER_OF_CORES!=2)abort();
    unsigned h[4],workers;
    ESP_ERROR_CHECK(esp_partition_read(part,0,h,sizeof h));
    ESP_ERROR_CHECK(esp_partition_read(part,part->size-4,&workers,4));
    if(h[0]!=0x354c5442||h[1]!=104||h[2]!=5||h[3]!=25||workers<1||workers>2)abort();
    if(workers==2)setup_worker();
    printf("HL chip=%s workers=%u input=512x192 frames=%u stride=5 source_fps=25\n",CONFIG_IDF_TARGET,workers,h[1]);
    for(unsigned k=0;k<h[1];k++){
        const void *rgb;
        esp_partition_mmap_handle_t handle;
        int64_t t0=esp_timer_get_time();
        ESP_ERROR_CHECK(esp_partition_mmap(part,16+k*294912,294912,ESP_PARTITION_MMAP_DATA,&rgb,&handle));
        int64_t t1=esp_timer_get_time();
        unsigned c=esp_cpu_get_cycle_count();
        step(rgb,k*200,workers);
        c=esp_cpu_get_cycle_count()-c;
        int64_t t2=esp_timer_get_time();
        esp_partition_munmap(handle);
        int64_t t3=esp_timer_get_time();
        emit(k*5);
        printf("TIME frame=%u map_us=%lld core_us=%lld total_us=%lld cpu0_cycles=%u\n",k*5,
               (long long)(t1-t0+t3-t2),(long long)(t2-t1),(long long)(t3-t0),c);
        fflush(stdout);
    }
    printf("RESULT frames=%u count=%d\nHL_RUN_FINISHED\n",h[1],total);
}
