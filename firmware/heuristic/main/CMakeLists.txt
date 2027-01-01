idf_component_register(SRCS "app.c" "../core.c" "../scheduler.c" INCLUDE_DIRS ".."
                       REQUIRES esp_psram esp_partition esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -Os -fno-builtin -fno-stack-protector)
