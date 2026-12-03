# Dark-PoUW miner (CPU reference + NEON/AVX2, optional Metal or Vulkan kernel) and tools. Opt-in: -DLLAMA_DARK_POUW=ON

set(DPW_SOURCES dark-pouw.cpp dark-nonlin-client.cpp dark-custodian-channel.cpp zero-custodian.cpp stream-reinspire.cpp dpw-split.cpp dead-drop.cpp)
set(DPW_GPU "")
if (APPLE AND GGML_METAL)
    set(DPW_GPU metal)
elseif (GGML_VULKAN)
    set(DPW_GPU vulkan)
endif()
if (DPW_GPU STREQUAL "vulkan")
    # dpw_mine.comp + LPN shaders -> SPIR-V word lists included by dark-pouw-vulkan.cpp (int8 dot4 and scalar fallback)
    find_package(Vulkan COMPONENTS glslc REQUIRED)
    # A glslc without GL_EXT_integer_dot_product (e.g. shaderc 2025.2 as packaged in Ubuntu 25.10) cannot compile the
    # dot4 variants. Probe it with ggml's feature test and fall back to the scalar SPIR-V instead of failing the build.
    option(DPW_DOT4_GLSLC "Build int8 dot4 SPIR-V variants when glslc supports GL_EXT_integer_dot_product" ON)
    if (DPW_DOT4_GLSLC)
        execute_process(COMMAND ${Vulkan_GLSLC_EXECUTABLE} -fshader-stage=compute --target-env=vulkan1.3 -o ${CMAKE_CURRENT_BINARY_DIR}/dpw_dot4_probe.spv
                                ${PROJECT_SOURCE_DIR}/ggml/src/ggml-vulkan/vulkan-shaders/feature-tests/integer_dot.comp
                        RESULT_VARIABLE DPW_DOT4_PROBE_RC OUTPUT_QUIET ERROR_QUIET)
        if (NOT DPW_DOT4_PROBE_RC EQUAL 0)
            message(WARNING "dark-pouw: ${Vulkan_GLSLC_EXECUTABLE} lacks GL_EXT_integer_dot_product; building the scalar int8 kernels only")
            set(DPW_DOT4_GLSLC OFF)
        endif()
    endif()
    set(DPW_SPV_INCS "")
    foreach (tm 16 32 64 128)
        foreach (variant dot4 scalar)
            set(defs -DTM=${tm})
            set(env vulkan1.2)
            if (variant STREQUAL "dot4" AND DPW_DOT4_GLSLC)
                list(APPEND defs -DDPW_DOT4)
                set(env vulkan1.3)
            endif()
            set(out ${CMAKE_CURRENT_BINARY_DIR}/dpw_mine_tm${tm}_${variant}.spv.inc)
            add_custom_command(OUTPUT ${out}
                COMMAND ${Vulkan_GLSLC_EXECUTABLE} -fshader-stage=compute --target-env=${env} -O ${defs} -mfmt=num
                        -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/dpw_mine.comp
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpw_mine.comp
                COMMENT "glslc dpw_mine.comp (TM=${tm}, ${variant})")
            list(APPEND DPW_SPV_INCS ${out})
        endforeach()
    endforeach()
    foreach (tm 16 32 64)
        foreach (variant dot4 scalar)
            set(defs -DTM=${tm})
            set(env vulkan1.2)
            if (variant STREQUAL "dot4" AND DPW_DOT4_GLSLC)
                list(APPEND defs -DDPW_DOT4)
                set(env vulkan1.3)
            endif()
            set(out ${CMAKE_CURRENT_BINARY_DIR}/lpn_pouw_tm${tm}_${variant}.spv.inc)
            add_custom_command(OUTPUT ${out}
                COMMAND ${Vulkan_GLSLC_EXECUTABLE} -fshader-stage=compute --target-env=${env} -O ${defs} -mfmt=num
                        -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/lpn_pouw.comp
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/lpn_pouw.comp
                COMMENT "glslc lpn_pouw.comp (TM=${tm}, ${variant})")
            list(APPEND DPW_SPV_INCS ${out})
        endforeach()
    endforeach()
    foreach (kernel dpw_lift lpn_m31_gemm lpn_slab_gemm)
        foreach (variant dot4 scalar)
            set(defs "")
            set(env vulkan1.2)
            if (variant STREQUAL "dot4" AND DPW_DOT4_GLSLC)
                set(defs -DDPW_DOT4)
                set(env vulkan1.3)
            endif()
            set(out ${CMAKE_CURRENT_BINARY_DIR}/${kernel}_${variant}.spv.inc)
            add_custom_command(OUTPUT ${out}
                COMMAND ${Vulkan_GLSLC_EXECUTABLE} -fshader-stage=compute --target-env=${env} -O ${defs} -mfmt=num
                        -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.comp
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.comp
                COMMENT "glslc ${kernel}.comp (${variant})")
            list(APPEND DPW_SPV_INCS ${out})
        endforeach()
    endforeach()
    foreach (kernel dpw_settle_probe lpn_sparse_add lpn_probe_dots lpn_sparse_corr lpn_denoise_ops)
        set(out_sp ${CMAKE_CURRENT_BINARY_DIR}/${kernel}.spv.inc)
        add_custom_command(OUTPUT ${out_sp}
            COMMAND ${Vulkan_GLSLC_EXECUTABLE} -fshader-stage=compute --target-env=vulkan1.2 -O -mfmt=num
                    -o ${out_sp} ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.comp
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.comp
            COMMENT "glslc ${kernel}.comp")
        list(APPEND DPW_SPV_INCS ${out_sp})
    endforeach()
    # StreamReinsPIRe kernels, specialized per ring degree
    set(DPW_STREAM_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/stream_common.glsl)
    foreach (ring 256:8 2048:11 4096:12)
        string(REPLACE ":" ";" ring ${ring})
        list(GET ring 0 rn)
        list(GET ring 1 logn)
        foreach (kernel stream_aux_col stream_aux_dft stream_aux_out)
            set(out ${CMAKE_CURRENT_BINARY_DIR}/${kernel}_n${rn}.spv.inc)
            add_custom_command(OUTPUT ${out}
                COMMAND ${Vulkan_GLSLC_EXECUTABLE} -fshader-stage=compute --target-env=vulkan1.2 -O -DN=${rn} -DLOGN=${logn} -mfmt=num
                        -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.comp
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.comp ${DPW_STREAM_COMMON}
                COMMENT "glslc ${kernel}.comp (N=${rn})")
            list(APPEND DPW_SPV_INCS ${out})
        endforeach()
    endforeach()
    foreach (variant dot4 scalar)
        set(defs "")
        set(env vulkan1.2)
        if (variant STREQUAL "dot4" AND DPW_DOT4_GLSLC)
            set(defs -DDPW_DOT4)
            set(env vulkan1.3)
        endif()
        set(out ${CMAKE_CURRENT_BINARY_DIR}/stream_scan_${variant}.spv.inc)
        add_custom_command(OUTPUT ${out}
            COMMAND ${Vulkan_GLSLC_EXECUTABLE} -fshader-stage=compute --target-env=${env} -O ${defs} -mfmt=num
                    -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/stream_scan.comp
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/stream_scan.comp ${DPW_STREAM_COMMON}
            COMMENT "glslc stream_scan.comp (${variant})")
        list(APPEND DPW_SPV_INCS ${out})
    endforeach()
    list(APPEND DPW_SOURCES dark-pouw-vulkan.cpp stream-gpu.cpp ${DPW_SPV_INCS})
endif()
if (DPW_GPU STREQUAL "metal")
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/dark-pouw.metal DPW_METAL_CONTENT)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/dark-pouw-stream.metal DPW_STREAM_METAL_CONTENT)
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/dark-pouw-metal-src.h "static const char * DPW_METAL_SRC = R\"DPWSRC(${DPW_METAL_CONTENT})DPWSRC\";\nstatic const char * DPW_STREAM_METAL_SRC = R\"DPWSRC(${DPW_STREAM_METAL_CONTENT})DPWSRC\";\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dark-pouw.metal
                 ${CMAKE_CURRENT_SOURCE_DIR}/dark-pouw-stream.metal)
    list(APPEND DPW_SOURCES dark-pouw-metal.mm stream-gpu.cpp)
    set_source_files_properties(dark-pouw-metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

add_library(dark-pouw STATIC ${DPW_SOURCES})
target_include_directories(dark-pouw PUBLIC . ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(dark-pouw PUBLIC ggml ${CMAKE_THREAD_LIBS_INIT})
if (NOT APPLE)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    target_link_libraries(dark-pouw PRIVATE OpenSSL::Crypto)
endif()
target_compile_features(dark-pouw PUBLIC cxx_std_17)
set_target_properties(dark-pouw PROPERTIES POSITION_INDEPENDENT_CODE ON)
# The int8 kernels select AArch64 dotprod / AVX2 / AVX-VNNI at compile time; enable host ISA tuning when GGML_NATIVE is ON.
if (GGML_NATIVE AND NOT MSVC)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(dark-pouw PUBLIC -march=native)
    elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        target_compile_options(dark-pouw PUBLIC -mcpu=native)
    endif()
endif()
if (DPW_GPU STREQUAL "vulkan")
    target_compile_definitions(dark-pouw PUBLIC DPW_HAVE_GPU DPW_HAVE_VULKAN)
    if (NOT DPW_DOT4_GLSLC)
        target_compile_definitions(dark-pouw PRIVATE DPW_NO_DOT4_SPV)
    endif()
    target_link_libraries(dark-pouw PUBLIC Vulkan::Vulkan)
endif()
if (DPW_GPU STREQUAL "metal")
    target_compile_definitions(dark-pouw PUBLIC DPW_HAVE_GPU DPW_HAVE_METAL)
    target_link_libraries(dark-pouw PUBLIC "-framework Metal" "-framework Foundation")
endif()

add_executable(llama-dark-pouw-test test-dark-pouw.cpp)
target_link_libraries(llama-dark-pouw-test PRIVATE dark-pouw)

add_executable(llama-dark-pouw-test-metal-helpers test-metal-helpers.cpp)
target_link_libraries(llama-dark-pouw-test-metal-helpers PRIVATE dark-pouw)

add_executable(llama-dark-pouw-test-metal-emu test-metal-emu.cpp)
target_link_libraries(llama-dark-pouw-test-metal-emu PRIVATE dark-pouw)
add_executable(llama-dark-pouw-test-metal-emu-256 test-metal-emu.cpp)
target_link_libraries(llama-dark-pouw-test-metal-emu-256 PRIVATE dark-pouw)
target_compile_definitions(llama-dark-pouw-test-metal-emu-256 PRIVATE DPW_NT=256)

add_executable(llama-dark-pouw-bench dark-pouw-bench.cpp)
target_link_libraries(llama-dark-pouw-bench PRIVATE dark-pouw ggml)

add_executable(llama-dark-pouw-test-custodian-tcp test-custodian-tcp.cpp)
target_link_libraries(llama-dark-pouw-test-custodian-tcp PRIVATE dark-pouw)

add_executable(llama-dark-pouw-test-zc test-zero-custodian.cpp)
target_link_libraries(llama-dark-pouw-test-zc PRIVATE dark-pouw)

add_executable(llama-dark-pouw-test-cmlwe test-cmlwe.cpp)
target_link_libraries(llama-dark-pouw-test-cmlwe PRIVATE dark-pouw)

add_executable(llama-dark-pouw-worker dark-pouw-worker.cpp)
target_link_libraries(llama-dark-pouw-worker PRIVATE dark-pouw ggml)

add_executable(llama-dark-pouw-test-stream test-stream-reinspire.cpp)
target_link_libraries(llama-dark-pouw-test-stream PRIVATE dark-pouw)

add_executable(llama-dark-pouw-test-dead-drop-pir test-dead-drop-pir.cpp)
target_link_libraries(llama-dark-pouw-test-dead-drop-pir PRIVATE dark-pouw)

# dlopen-ed by libllama when LLAMA_MUL_MAT_HOOK_LIB points at it
add_library(dark-pouw-hook MODULE dark-pouw-hook.cpp)
target_include_directories(dark-pouw-hook PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(dark-pouw-hook PRIVATE dark-pouw ggml)
set_target_properties(dark-pouw-hook PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
