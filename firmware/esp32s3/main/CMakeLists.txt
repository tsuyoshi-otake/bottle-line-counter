idf_component_register(SRCS "app.c" "dense.c" "track.c"
    INCLUDE_DIRS "." REQUIRES esp_psram esp_partition esp_timer
    EMBED_FILES "dense4.bin")
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffp-contract=fast)
# On Xtensa, reduce register spills in spatial convolution before allocation.
set_source_files_properties(dense.c PROPERTIES COMPILE_OPTIONS "-fno-schedule-insns")
