# Qwen3.8 Flash-Next IQ quants extension (external, community).
#
# 0.3.x runs on the shared Flash-Next runtime: it depends on the in-tree
# qwen38_flash_next extension and contributes only a WeightSource that binds
# the Unsloth Dynamic encodings and Stages overrides that run them, plus the
# kernel assets those stages call. The GGML-derived MMQ tier under
# src/kernels/rocm/mmq/ is vendored (MIT, see licenses/llama.cpp.txt and
# src/kernels/rocm/mmq/VENDOR.md); the F16 WMMA GEMMs and the vector quantized
# tier live in src/kernels/rocm/kernels.hip.cpp.

set(FNIQ "${GUFO_EXTENSION_BUILD_ROOT}/src")
set(FNIQ_KERNELS_DIR "${FNIQ}/kernels/rocm")
set(FNIQ_MMQ_DIR "${FNIQ_KERNELS_DIR}/mmq")

if (ENGINE_ENABLE_HIP)
  # Vendored GGML-derived MMQ/MoE kernels (same recipe as in-tree flash-next).
  set(FNIQ_MMQ_SOURCES
    ${FNIQ_MMQ_DIR}/fniq_ggml_stubs.hip.cpp
    ${FNIQ_MMQ_DIR}/fniq_mmq.hip.cpp
    ${FNIQ_MMQ_DIR}/mmid.hip.cpp
    ${FNIQ_MMQ_DIR}/mmvq.hip.cpp
    ${FNIQ_MMQ_DIR}/moe_wave64.hip.cpp
    ${FNIQ_MMQ_DIR}/quantize.hip.cpp)
  add_library(gufo_flash_next_iq_mmq STATIC ${FNIQ_MMQ_SOURCES})
  set_source_files_properties(${FNIQ_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${FNIQ_MMQ_DIR}/moe_wave64.hip.cpp
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  set_target_properties(gufo_flash_next_iq_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gufo_flash_next_iq_mmq PRIVATE
    GGML_HIP_NO_VMM ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_flash_next_iq_mmq PRIVATE
    -O3 -ffast-math -fno-finite-math-only -Wno-unused-value -Wno-unused-command-line-argument)
  target_include_directories(gufo_flash_next_iq_mmq SYSTEM PUBLIC ${FNIQ_MMQ_DIR})
  target_include_directories(gufo_flash_next_iq_mmq PUBLIC "${FNIQ}")
  # Helper archives link into the loadable module (`gufo extension install`)
  # as well as into `gufo`, so they are built position-independent.
  set_target_properties(gufo_flash_next_iq_mmq PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(gufo_flash_next_iq_mmq PUBLIC
    gufo_ext_runtime hip::host roc::hipblas)
endif()

# Host registration layer: the provider entry and the file probes. The weight
# source and stages need the Flash-Next runtime headers (which pull in HIP),
# so they live in the HIP target.
gufo_extension_target(
  NAME gufo_flash_next_iq
  SOURCES
    src/extension.cpp
    src/probe.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
)

if(TARGET gufo_flash_next_iq)
  target_include_directories(gufo_flash_next_iq PUBLIC "${FNIQ}")
endif()

if (ENGINE_ENABLE_HIP)
  gufo_extension_target(
    NAME gufo_flash_next_iq_hip
    SOURCES
      src/weight_source.cpp
      src/stages.cpp
      src/provider.cpp
    LINK_LIBRARIES
      gufo_flash_next_iq
      gufo::qwen38_flash_next
      gufo::qwen38_flash_next_hip
      gufo::qwen_family
      gufo_flash_next_iq_mmq
      gufo_ext_runtime
      hip::host
  )
endif()

if(TARGET gufo_flash_next_iq_hip)
  gufo_extension_hip_sources(gufo_flash_next_iq_hip
    SOURCES
      src/kernels/rocm/kernels.hip.cpp
  )
  target_compile_definitions(gufo_flash_next_iq_hip PRIVATE
    ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_flash_next_iq_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-ffast-math>
    $<$<COMPILE_LANGUAGE:HIP>:-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  target_include_directories(gufo_flash_next_iq_hip SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
  target_include_directories(gufo_flash_next_iq_hip PUBLIC "${FNIQ}")
endif()

# Source license and the notices of the vendored GGML-derived kernels.
install(FILES
    "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
    "${GUFO_EXTENSION_BUILD_ROOT}/licenses/llama.cpp.txt"
    "${FNIQ_MMQ_DIR}/VENDOR.md"
  DESTINATION share/licenses/gufo/extensions/flash_next_iq)

# Operator tests: every expert format's vector, MMQ and F16 matrix-core
# routes, the Q6_K head and dense GEMMs, and the token-embedding gather,
# against CPU/F64 references. They are role "test" targets (built with
# BUILD_TESTING), run on any gfx1151 device and allocate only small tensors,
# so they coexist with a loaded server. gufo_ext_runtime only declares the
# public services; gufo_ext_core/cache/hip link their implementations into
# these standalone executables.
set(_flash_next_iq_test_libs gufo_ext_core gufo_ext_cache)
if(ENGINE_ENABLE_HIP)
  list(APPEND _flash_next_iq_test_libs gufo_ext_hip)
endif()

foreach(test_name IN ITEMS iq_ops routed_wmma_ops)
  gufo_extension_target(
    NAME flash_next_iq_${test_name}_test
    SOURCES
      tests/${test_name}_test.cpp
    LINK_LIBRARIES
      gufo_flash_next_iq_hip
      gufo_flash_next_iq_mmq
      gufo_flash_next_iq
      gufo_ext_runtime
      ${_flash_next_iq_test_libs}
      hip::host
  )
  if(TARGET flash_next_iq_${test_name}_test)
    target_compile_definitions(flash_next_iq_${test_name}_test PRIVATE
      ENGINE_ENABLE_HIP=1)
    add_test(NAME flash_next_iq.${test_name}
      COMMAND flash_next_iq_${test_name}_test)
    set_tests_properties(flash_next_iq.${test_name} PROPERTIES
      LABELS "flash_next_iq;hip;gpu;gfx1151")
  endif()
endforeach()
