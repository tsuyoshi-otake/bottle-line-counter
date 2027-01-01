// SPDX-License-Identifier: MIT
#include "core.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
static TaskHandle_t main_task,helper;
static const unsigned char *image;
static void work(void *arg){
    for(;;){
        ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
        scan(image,1);
        xTaskNotifyGive(main_task);
    }
}
void setup_worker(void){
    main_task=xTaskGetCurrentTaskHandle();
    if(xTaskCreatePinnedToCore(work,"neck",4096,0,4,&helper,1)!=pdPASS)
        __builtin_trap();
}
void step(const unsigned char *rgb,int time_ms,int workers){
    if(workers==2){
        image=rgb;
        xTaskNotifyGive(helper);
        scan(rgb,0);
        ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
    }else{
        scan(rgb,0);
        scan(rgb,1);
    }
    finish(time_ms);
}
