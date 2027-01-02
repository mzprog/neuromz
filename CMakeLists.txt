# NeuroMZ — a neural network manager system in C: the C11 library (libc + libm only).
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build                    library, tests, examples
#   cmake --build build --target test      build, then run the tests (= ctest)
#   cmake --build build --target sanitize  ASan + UBSan build in build-san, then its tests (GCC/Clang)
#   cmake --build build --target bench     matrix-product and convolution benchmarks (slow)
#   cmake --build build --target data      download MNIST into data/, checksum-verified
#   cmake --build build --target data-text download the texts (Alice; Kalila wa-Dimna) into data/
#   cmake --build build --target data-cifar10  download CIFAR-10 (binary version) into data/, checksum-verified
#   cmake --install build --prefix DIR     headers, library and a CMake package: find_package(neuromz)
#
# Options: NMZ_OPENMP (multi-threaded matmul/attention/conv, off), NMZ_CUDA (the CUDA
# backend, off; NMZ_CUDA_ARCHITECTURES = GPUs to compile for, default the local
# one), NMZ_WERROR (on when top-level), NMZ_SANITIZE (ASan + UBSan, off),
# NMZ_BUILD_TESTS / NMZ_BUILD_EXAMPLES (on when this is the top-level project).
#
# CMake 3.21 is the minimum: it is the first version that passes C11/C17
# to MSVC (/std:c11).
cmake_minimum_required(VERSION 3.21)
project(neuromz VERSION 2.3.0 DESCRIPTION "Neural network manager system in C" LANGUAGES C)

# The version string: CMake's VERSION holds numbers only, so the whole string
# (X.Y.Z-dev between releases; 2.0.0-dev until the first release) is here and in
# include/neuromz.h (NMZ_VERSION_STRING, NMZ_VERSION_MAJOR/MINOR/PATCH); they
# must agree with each other and with the VERSION above.
set(NMZ_VERSION_STRING "2.3.0-dev")
file(STRINGS "${PROJECT_SOURCE_DIR}/include/neuromz.h" _nmz_h REGEX "^#define NMZ_VERSION_(STRING|MAJOR|MINOR|PATCH) ")
if(NOT _nmz_h STREQUAL "#define NMZ_VERSION_MAJOR ${PROJECT_VERSION_MAJOR};#define NMZ_VERSION_MINOR ${PROJECT_VERSION_MINOR};#define NMZ_VERSION_PATCH ${PROJECT_VERSION_PATCH};#define NMZ_VERSION_STRING \"${NMZ_VERSION_STRING}\""
   OR NOT NMZ_VERSION_STRING MATCHES "^${PROJECT_VERSION}(-|$)")
  message(FATAL_ERROR "include/neuromz.h (${_nmz_h}) does not match the version here (${PROJECT_VERSION}, ${NMZ_VERSION_STRING})")
endif()

set(NMZ_TOP ${PROJECT_IS_TOP_LEVEL})
option(NMZ_OPENMP "Multi-threaded matrix products, attention heads and convolutions (OpenMP)" OFF)
option(NMZ_CUDA "CUDA backend: train on an NVIDIA GPU (needs the CUDA Toolkit; the library still runs without a GPU)" OFF)
set(NMZ_CUDA_ARCHITECTURES "" CACHE STRING
    "GPU architectures for NMZ_CUDA, e.g. 75;86;89 (each: machine code + PTX); empty = the local GPU (else 75)")
option(NMZ_WERROR "Treat compiler warnings as errors (default: only when this is the top-level project)" ${NMZ_TOP})
option(NMZ_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
option(NMZ_BUILD_TESTS "Build the test suite" ${NMZ_TOP})
option(NMZ_BUILD_EXAMPLES "Build the C examples and benchmarks" ${NMZ_TOP})

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ------------------------------------------------------------------ warnings
# One interface target carries the warning set to everything built here (not
# to projects that use the library). GCC/Clang: the set of the old Makefile
# plus -Wvla (MSVC has no VLAs). MSVC: /W4 minus the implicit-narrowing
# warnings C4244/C4267/C4305, which GCC and Clang only give with -Wconversion
# (not enabled there either).
# (C sources only: the CUDA sources get nvcc's own set below.)
add_library(nmz_warnings INTERFACE)
set(NMZ_C "$<COMPILE_LANGUAGE:C>")
if(MSVC)
  target_compile_options(nmz_warnings INTERFACE $<${NMZ_C}:/W4 /wd4244 /wd4267 /wd4305 /utf-8 $<$<BOOL:${NMZ_WERROR}>:/WX>>)
  target_compile_definitions(nmz_warnings INTERFACE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(nmz_warnings INTERFACE $<${NMZ_C}:-Wall -Wextra -pedantic -Wshadow -Wstrict-prototypes
                                                -Wmissing-prototypes -Wvla $<$<BOOL:${NMZ_WERROR}>:-Werror>>)
endif()
# no fused multiply-add contraction: a·b + c rounds twice everywhere, so
# the blocked matmul stays bit-identical to the naive loops (the KV cache
# to recomputation, the AVX2 kernels to the portable ones) on CPUs with
# FMA too. GCC already does this in ISO C mode; Clang (Apple's in
# particular, on arm64) contracts by default, and so does clang-cl, which
# takes Clang's option through /clang:. MSVC's cl does not contract under
# /fp:precise.
if(NOT MSVC)
  target_compile_options(nmz_warnings INTERFACE $<${NMZ_C}:-ffp-contract=off>)
elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
  target_compile_options(nmz_warnings INTERFACE $<${NMZ_C}:/clang:-ffp-contract=off>)
endif()
if(NMZ_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "NMZ_SANITIZE is for GCC/Clang (MSVC's /fsanitize=address has no UBSan)")
  endif()
  # -O1, with the debug information and the frame pointers kept: the sanitizers' usual level, several times faster
  # than none, with whole stacks
  set(NMZ_SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_compile_options(nmz_warnings INTERFACE $<${NMZ_C}:${NMZ_SAN_FLAGS}> $<${NMZ_C}:-O1> $<${NMZ_C}:-g>)
  target_link_options(nmz_warnings INTERFACE ${NMZ_SAN_FLAGS})
endif()

# ------------------------------------------------------------------- library
set(NMZ_LIB_SOURCES # by directory
    src/core/error.c src/core/tensor.c src/core/rng.c src/core/loss.c src/core/loss_heads.c src/core/diffusion.c src/core/net.c
    src/core/train.c src/core/trace.c src/core/inspect.c src/core/memory.c src/explain/view.c src/explain/pass.c src/explain/keep.c src/explain/stats.c src/explain/trace.c
    src/explain/conv.c src/explain/seq.c src/explain/attn.c src/core/gradcheck.c src/core/predict.c src/core/normalize.c
    src/core/build_id.c src/core/explore.c
    src/layers/activation.c src/layers/dense.c src/layers/conv2d.c src/layers/shape_layers.c
    src/layers/recurrent.c src/layers/lstm.c src/layers/gru.c src/layers/attention.c src/layers/posenc.c src/layers/layernorm.c src/layers/ffn.c src/layers/transformer.c
    src/layers/pool2d.c src/layers/batchnorm.c src/layers/residual.c src/layers/time_layers.c src/layers/patches.c src/layers/unpatch.c src/layers/join.c src/layers/decoder_parts.c
    src/backends/cpu/matmul.c src/backends/backend.c src/backends/cpu/backend_cpu.c src/backends/cuda_loader.c src/backends/cuda/reasons.c
    src/backends/cpu_fast/cpu_fast.c src/backends/cpu_fast/cpu_fast_avx2.c
    src/backends/cpu_fast/cpu_fast_ops_c.c src/backends/cpu_fast/cpu_fast_ops_avx2.c
    src/io/nmz.c src/io/dataset.c src/io/table.c src/io/csv.c src/io/nmzd.c src/io/safetensors.c src/io/gpt2.c src/io/import.c src/io/weights.c src/io/pytorch_zip.c src/io/onnx.c src/io/llama.c src/io/dequant.c src/io/png.c src/io/collection.c
    src/text/text.c src/text/generate.c src/text/bpe.c src/text/embed.c
    src/model/defaults.c src/model/model.c src/model/spec.c src/model/spec_old.c src/model/train_opts.c src/model/train_settings.c src/model/review.c
    src/platform/platform.c)
add_library(neuromz STATIC ${NMZ_LIB_SOURCES})
# The fast CPU kernels' AVX2 + FMA micro-kernel: only its own
# file is compiled for AVX2, and it is called only on a CPU that has it
# (checked at run time), so the library still runs on any x86-64 and builds
# anywhere (no x86: the portable kernel alone).
include(CheckCCompilerFlag)
set(NMZ_AVX2_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
  if(MSVC)
    set(NMZ_AVX2_FLAGS /arch:AVX2)
  else()
    check_c_compiler_flag("-mavx2 -mfma" NMZ_CC_HAS_AVX2)
    if(NMZ_CC_HAS_AVX2)
      set(NMZ_AVX2_FLAGS -mavx2 -mfma)
    endif()
  endif()
endif()
# The element-wise fast kernels compare floats in selects (clamps, branches
# made branch-free); -fno-trapping-math lets the compiler evaluate both sides
# and vectorise them. It changes no value, only which FP exception flags may
# be raised (none are read anywhere).
set(NMZ_FAST_OPS_FLAGS "")
if(NOT MSVC)
  set(NMZ_FAST_OPS_FLAGS -fno-trapping-math)
endif()
set_source_files_properties(src/backends/cpu_fast/cpu_fast_ops_c.c PROPERTIES COMPILE_OPTIONS "${NMZ_FAST_OPS_FLAGS}")
if(NMZ_AVX2_FLAGS)
  set_source_files_properties(src/backends/cpu_fast/cpu_fast_avx2.c PROPERTIES COMPILE_OPTIONS "${NMZ_AVX2_FLAGS}")
  set_source_files_properties(src/backends/cpu_fast/cpu_fast_ops_avx2.c PROPERTIES COMPILE_OPTIONS "${NMZ_AVX2_FLAGS};${NMZ_FAST_OPS_FLAGS}")
  target_compile_definitions(neuromz PRIVATE NMZ_FAST_AVX2=1)
endif()
add_library(neuromz::neuromz ALIAS neuromz)
set_target_properties(neuromz PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
                                         POSITION_INDEPENDENT_CODE ON)
target_include_directories(neuromz PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
                                          $<INSTALL_INTERFACE:include>)
# The build id (nmz_build_id): the source's git short SHA and the build date,
# written at every build into a generated header (rewritten only when it
# changes); "unknown" without git or outside a checkout.
find_package(Git QUIET)
set(NMZ_BUILD_ID_H ${CMAKE_CURRENT_BINARY_DIR}/generated/nmz_build_id.h)
add_custom_target(nmz_build_id
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${NMZ_BUILD_ID_H} -DPREFIX=NMZ "-DGIT=${GIT_EXECUTABLE}"
          -P ${PROJECT_SOURCE_DIR}/cmake/build_id.cmake
  BYPRODUCTS ${NMZ_BUILD_ID_H} VERBATIM)
add_dependencies(neuromz nmz_build_id)
target_include_directories(neuromz PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
# the sources are in directories by what they do; src/ holds
# the private header they share, internal.h
target_include_directories(neuromz PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(neuromz PRIVATE $<BUILD_INTERFACE:nmz_warnings>)
if(NOT WIN32)
  target_link_libraries(neuromz PUBLIC m) # libm (part of the C runtime on Windows)
endif()
# ---------------------------------------------------------------- CUDA backend
# The CUDA backend is a module of its own: neuromz_cuda.dll /
# libneuromz_cuda.so, the kernels compiled by nvcc (src/backends/cuda/
# backend_cuda.cu) with the CUDA runtime linked statically into it, and its
# glue (module.c). The library links nothing of CUDA: its loader
# (src/backends/cuda_loader.c, in every build) loads the module the first
# time "cuda" is used, from next to the program or from cuda_module, and
# checks its ABI. cuBLAS and cuDNN are loaded at run time by the module. So
# a program is the same file with or without
# NMZ_CUDA; NMZ_CUDA=ON builds the module too, into the top-level project's
# output folder, next to its programs.
if(NOT WIN32)
  target_link_libraries(neuromz PUBLIC ${CMAKE_DL_LIBS}) # dlopen: the CUDA module (src/platform/platform.c)
endif()
if(NMZ_CUDA)
  set(_nmz_arch "${NMZ_CUDA_ARCHITECTURES}")
  if(NOT _nmz_arch)
    find_program(NMZ_NVIDIA_SMI nvidia-smi)
    if(NMZ_NVIDIA_SMI)
      execute_process(COMMAND ${NMZ_NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
                      OUTPUT_VARIABLE _nmz_cc RESULT_VARIABLE _nmz_r OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(_nmz_r EQUAL 0 AND _nmz_cc MATCHES "^([0-9]+)\\.([0-9]+)")
        set(_nmz_arch "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
      endif()
    endif()
    if(NOT _nmz_arch)
      set(_nmz_arch 75) # Turing: the oldest architecture CUDA 13 compiles for
    endif()
    message(STATUS "neuromz: CUDA architectures ${_nmz_arch} (the local GPU, or 75; set NMZ_CUDA_ARCHITECTURES for others)")
  endif()
  # every entry without -real/-virtual = machine code + PTX (the PTX of the
  # newest one lets later GPUs run the library through the driver's JIT)
  set(_nmz_min 9999)
  foreach(_a IN LISTS _nmz_arch)
    if(_a MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS _nmz_min)
      set(_nmz_min ${CMAKE_MATCH_1})
    endif()
  endforeach()
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES ${_nmz_arch})
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(neuromz_cuda MODULE src/backends/cuda/backend_cuda.cu src/backends/cuda/module.c
                                src/backends/cuda/reasons.c)
  set_target_properties(neuromz_cuda PROPERTIES CUDA_ARCHITECTURES "${_nmz_arch}" CUDA_STANDARD 17
                                                CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Static
                                                C_STANDARD 11 C_STANDARD_REQUIRED ON
                                                C_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden
                                                POSITION_INDEPENDENT_CODE ON
                                                # next to the top-level project's programs (its own tests,
                                                # the server's, the program's): the loader looks there first
                                                LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
                                                RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  if(WIN32)
    set_target_properties(neuromz_cuda PROPERTIES PREFIX "") # neuromz_cuda.dll; libneuromz_cuda.so elsewhere
  endif()
  target_include_directories(neuromz_cuda PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
  target_compile_definitions(neuromz_cuda PRIVATE NMZ_CUDA_MIN_CC=${_nmz_min})
  # --fmad=false: no fused multiply-add in the kernels, as on the CPU: the optimizers then
  # round exactly like the CPU's and the element-wise ops differ from it only where the math library does
  target_compile_options(neuromz_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false $<$<BOOL:${NMZ_WERROR}>:-Werror=all-warnings>>)
  target_link_libraries(neuromz_cuda PRIVATE CUDA::cudart_static $<BUILD_INTERFACE:nmz_warnings> ${CMAKE_DL_LIBS})
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # every name the module uses is its own, the host table's or a system library's: a missing one fails the
    # link, not dlopen (--no-undefined); and it exports its two entry points only, not the static CUDA
    # runtime's names (--exclude-libs; visibility hidden does the rest)
    target_link_libraries(neuromz_cuda PRIVATE m)
    target_link_options(neuromz_cuda PRIVATE "LINKER:--no-undefined" "LINKER:--exclude-libs,ALL")
  endif()
  # a program that uses the library builds the module with it (add_dependencies in the server and the program)
endif()

# the backend registry's lock (src/platform/platform.c): pthreads (Windows: SRW locks, no library)
if(NOT WIN32)
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  target_link_libraries(neuromz PUBLIC Threads::Threads)
endif()

set(NMZ_OPENMP_LINKED 0)
if(NMZ_OPENMP)
  find_package(OpenMP COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(neuromz PUBLIC OpenMP::OpenMP_C)
    set(NMZ_OPENMP_LINKED 1)
  else()
    message(WARNING "NMZ_OPENMP=ON but this compiler has no OpenMP: building single-threaded")
  endif()
endif()

# --------------------------------------------------------------------- tests
if(NMZ_BUILD_TESTS)
  enable_testing()
  add_executable(test_neuromz
      tests/test_main.c tests/test_core.c tests/test_math.c tests/test_train.c tests/test_io.c
      tests/test_layers.c tests/test_optim.c tests/test_text.c tests/test_seq.c tests/test_gated.c
      tests/test_transformer.c tests/test_backend.c tests/test_threads.c tests/test_threads_util.c tests/test_model.c
      tests/test_bpe.c tests/test_bpe_review.c tests/test_next_units.c tests/test_gpt2.c tests/test_table.c tests/test_parts.c tests/test_one_epoch.c tests/test_gpu_memory.c tests/test_checkpoint.c tests/test_predict.c tests/test_losses.c tests/test_ts_layers.c tests/test_cpu_fast.c tests/test_decoder.c tests/test_long_gen.c
      tests/test_memory.c tests/memory_cases.c tests/test_join.c
      tests/test_diffusion.c tests/test_limits.c tests/test_limits_io.c tests/test_limits_text.c
      tests/test_formats64.c tests/test_explore.c tests/test_collections.c tests/golden_models.c)
  set_target_properties(test_neuromz PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
  target_include_directories(test_neuromz PRIVATE src)
  target_link_libraries(test_neuromz PRIVATE neuromz nmz_warnings)

  # `--target test` (and plain ctest) first brings the build up to date
  add_test(NAME build COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} "$<$<BOOL:$<CONFIG>>:--config;$<CONFIG>>"
           COMMAND_EXPAND_LISTS)
  set_tests_properties(build PROPERTIES FIXTURES_SETUP built)
  # fixtures and example data are read relative to the source tree; scratch
  # files go to the build tree
  # a CUDA module of another ABI: the loader must refuse it (backend/cuda_module); its own
  # folder, so it is never next to a program
  add_library(nmz_fake_cuda_module MODULE tests/fake_cuda_module.c)
  target_include_directories(nmz_fake_cuda_module PRIVATE include src)
  target_link_libraries(nmz_fake_cuda_module PRIVATE nmz_warnings)
  set_target_properties(nmz_fake_cuda_module PROPERTIES C_STANDARD 11 C_VISIBILITY_PRESET hidden
                        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/fake-module
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/fake-module)
  add_dependencies(test_neuromz nmz_fake_cuda_module)
  # a module of this ABI whose GPU cannot be used: no driver, an old driver, an old GPU, PTX
  # the driver cannot compile; test_cuda_fallback checks "cuda"'s reason, "auto"'s note and training on the CPU
  add_library(nmz_fake_cuda_noinit MODULE tests/fake_cuda_noinit.c src/backends/cuda/reasons.c)
  target_include_directories(nmz_fake_cuda_noinit PRIVATE include src)
  target_link_libraries(nmz_fake_cuda_noinit PRIVATE nmz_warnings)
  set_target_properties(nmz_fake_cuda_noinit PROPERTIES C_STANDARD 11 C_VISIBILITY_PRESET hidden
                        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/fake-module-noinit
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/fake-module-noinit)
  add_executable(test_cuda_fallback tests/test_cuda_fallback.c)
  # in the fake module's folder: never next to a real module (a CUDA build puts it next to the other tests, and
  # the loader looks next to the program first)
  set_target_properties(test_cuda_fallback PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/fake-module-noinit)
  target_include_directories(test_cuda_fallback PRIVATE src)
  target_link_libraries(test_cuda_fallback PRIVATE neuromz nmz_warnings)
  add_dependencies(test_cuda_fallback nmz_fake_cuda_noinit)
  foreach(_case no_driver old_driver old_gpu old_ptx)
    add_test(NAME cuda_fallback_${_case} COMMAND test_cuda_fallback $<TARGET_FILE:nmz_fake_cuda_noinit> ${_case})
    set_tests_properties(cuda_fallback_${_case} PROPERTIES FIXTURES_REQUIRED built ENVIRONMENT
                         "NMZ_FAKE_CUDA_CASE=${_case}")
  endforeach()
  # the CPU-only package where NVIDIA's driver is: no module, an empty driver library on the loader's path (only
  # its presence is looked at)
  if(WIN32)
    set(_nmz_driver_file nvcuda.dll)
    set(_nmz_driver_path PATH)
  else()
    set(_nmz_driver_file libcuda.so.1)
    set(_nmz_driver_path LD_LIBRARY_PATH)
  endif()
  file(WRITE ${CMAKE_BINARY_DIR}/fake-driver/${_nmz_driver_file} "")
  add_test(NAME cuda_fallback_cpu_package COMMAND test_cuda_fallback ${CMAKE_BINARY_DIR}/fake-driver/no-module cpu_package)
  set_tests_properties(cuda_fallback_cpu_package PROPERTIES FIXTURES_REQUIRED built ENVIRONMENT_MODIFICATION
                       "${_nmz_driver_path}=path_list_prepend:${CMAKE_BINARY_DIR}/fake-driver")
  add_test(NAME unit COMMAND test_neuromz WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(unit PROPERTIES FIXTURES_REQUIRED built ENVIRONMENT
                       "NMZ_TEST_DIR=${CMAKE_BINARY_DIR};NMZ_TEST_FAKE_MODULE=$<TARGET_FILE:nmz_fake_cuda_module>")
  if(NMZ_CUDA)
    add_dependencies(test_neuromz neuromz_cuda) # the module next to the tests (the loader looks there first)
    # the GPU tests (label gpu): every op against the CPU, gradient checks on
    # the GPU, training parity; exit 77 (skipped) without a usable GPU
    add_executable(test_gpu tests/test_gpu.c tests/test_gpu_main.c tests/test_threads_util.c tests/test_long_gen.c tests/memory_cases.c)
    set_target_properties(test_gpu PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_include_directories(test_gpu PRIVATE src)
    target_link_libraries(test_gpu PRIVATE neuromz nmz_warnings)
    add_dependencies(test_gpu neuromz_cuda)
    add_test(NAME gpu COMMAND test_gpu WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    add_test(NAME gpu_parity COMMAND test_gpu --parity WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(gpu gpu_parity PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 FIXTURES_REQUIRED built
                                                   ENVIRONMENT "NMZ_TEST_DIR=${CMAKE_BINARY_DIR}")
    # the same build on a machine "without a GPU": the CPU suite still passes
    # and auto falls back to the CPU
    add_test(NAME unit_no_gpu COMMAND test_neuromz backend WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(unit_no_gpu PROPERTIES FIXTURES_REQUIRED built
                         ENVIRONMENT "NMZ_TEST_DIR=${CMAKE_BINARY_DIR};CUDA_VISIBLE_DEVICES=-1")
  endif()
  if(NMZ_SANITIZE)
    set_property(TEST unit APPEND PROPERTY ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1"
                                                       "UBSAN_OPTIONS=print_stacktrace=1")
  endif()
endif()

# ---------------------------------------------------------- examples, bench
if(NMZ_BUILD_EXAMPLES)
  add_executable(bench_cpu bench/bench_cpu.c) # the CPU benchmarks (bench/run.sh)
  target_link_libraries(bench_cpu PRIVATE neuromz nmz_warnings)
  add_executable(bench_windows bench/bench_windows.c) # lazy windows against windows made at once
  target_link_libraries(bench_windows PRIVATE neuromz nmz_warnings)
  add_executable(bench_gpu bench/bench_gpu.c) # training steps on the GPU: the driver guide, CUDA graphs
  target_link_libraries(bench_gpu PRIVATE neuromz nmz_warnings)
  foreach(ex api_xor api_mnist bench_conv bench_matmul bench_device)
    add_executable(${ex} examples/${ex}.c)
    set_target_properties(${ex} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_link_libraries(${ex} PRIVATE neuromz nmz_warnings)
  endforeach()
  if(NMZ_BUILD_TESTS)
    add_test(NAME example_xor COMMAND api_xor WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    # MNIST regression: only when `--target data` has been run (exit 77 = skipped)
    add_test(NAME example_mnist COMMAND api_mnist data WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    # what they save goes to the build's folder, as the tests' does (run by hand, api_xor saves to the current one)
    set_tests_properties(example_xor example_mnist PROPERTIES FIXTURES_REQUIRED built
                                                              ENVIRONMENT "NMZ_TEST_DIR=${CMAKE_BINARY_DIR}")
    set_tests_properties(example_mnist PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_custom_target(bench
      COMMAND bench_matmul 5
      COMMAND bench_conv
      DEPENDS bench_matmul bench_conv
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
      USES_TERMINAL
      COMMENT "Benchmarks of the C API (slow)")
endif()

# ------------------------------------------------------------ data, sanitize
# Downloads go to data/ in the source tree (gitignored); sh on Unix-like
# systems, PowerShell on Windows — both verify the same checksums.
if(WIN32)
  find_program(NMZ_POWERSHELL NAMES pwsh powershell) # PowerShell 7 if installed, else Windows PowerShell 5.1
  set(NMZ_DATA_MNIST ${NMZ_POWERSHELL} -NoProfile -ExecutionPolicy Bypass -File scripts/get_mnist.ps1 data)
  set(NMZ_DATA_TEXT ${NMZ_POWERSHELL} -NoProfile -ExecutionPolicy Bypass -File scripts/get_text.ps1 data)
  set(NMZ_DATA_CIFAR10 ${NMZ_POWERSHELL} -NoProfile -ExecutionPolicy Bypass -File scripts/get_cifar10.ps1 data)
else()
  set(NMZ_DATA_MNIST sh scripts/get_mnist.sh data)
  set(NMZ_DATA_TEXT sh scripts/get_text.sh data)
  set(NMZ_DATA_CIFAR10 sh scripts/get_cifar10.sh data)
endif()
if(NMZ_TOP)
  add_custom_target(data COMMAND ${NMZ_DATA_MNIST} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading MNIST into data/")
  add_custom_target(data-text COMMAND ${NMZ_DATA_TEXT} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading the texts into data/")
  add_custom_target(data-cifar10 COMMAND ${NMZ_DATA_CIFAR10} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading CIFAR-10 (~163 MB) into data/cifar-10-batches-bin/")
  if(NOT MSVC AND NOT NMZ_SANITIZE)
    # a second build tree with ASan + UBSan, then its tests
    add_custom_target(sanitize
        COMMAND ${CMAKE_COMMAND} -S ${PROJECT_SOURCE_DIR} -B ${PROJECT_SOURCE_DIR}/build-san
                -DCMAKE_BUILD_TYPE=Debug -DNMZ_SANITIZE=ON -DNMZ_OPENMP=${NMZ_OPENMP}
                -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        COMMAND ${CMAKE_COMMAND} --build ${PROJECT_SOURCE_DIR}/build-san
        COMMAND ${CMAKE_CTEST_COMMAND} --test-dir ${PROJECT_SOURCE_DIR}/build-san --output-on-failure
        USES_TERMINAL
        COMMENT "ASan + UBSan build and tests in build-san/")
  endif()
endif()

# ------------------------------------------------------------------- install
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(TARGETS neuromz EXPORT neuromzTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(TARGET neuromz_cuda) # next to the programs, where the loader looks first
  install(TARGETS neuromz_cuda LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(FILES include/neuromz.h include/neuromz_layer.h include/neuromz_backend.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT neuromzTargets NAMESPACE neuromz:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/neuromz)
configure_package_config_file(cmake/neuromzConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/neuromzConfig.cmake
                              INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/neuromz)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/neuromzConfigVersion.cmake
                                 COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/neuromzConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/neuromzConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/neuromz)
