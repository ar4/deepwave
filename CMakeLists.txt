cmake_minimum_required(VERSION 3.23)
if(DEFINED SKBUILD_PROJECT_NAME)
    project(${SKBUILD_PROJECT_NAME} LANGUAGES C CXX)
else()
    project(deepwave LANGUAGES C CXX)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

option(DW_SANITIZE "Build CPU engine with ASan/UBSan (GCC/Clang only; forces DW_SKIP_CUDA=ON)" OFF)
option(DW_COVERAGE "Build CPU engine with gcov coverage (GCC/Clang only; forces DW_SKIP_CUDA=ON)" OFF)
option(DW_SKIP_CUDA "Skip building CUDA fatbin bundle (CPU-only build)" OFF)
option(DW_FAST_MATH "Enable FMA/fast FP contractions without thread-dependent reassociation" ON)
option(DW_X86_MULTIVERSION "Enable x86 target_clones runtime ISA dispatch when supported" ON)
option(DW_FIXED_AVX2_OPT_IN "Build fixed-ISA AVX2 CPU kernels (only for known AVX2 hosts)" OFF)

if(DW_SANITIZE AND NOT DW_SKIP_CUDA)
    message(WARNING "DW_SANITIZE=ON forces a CPU-only build; enabling DW_SKIP_CUDA.")
    set(DW_SKIP_CUDA ON)
endif()
if(DW_COVERAGE AND NOT DW_SKIP_CUDA)
    message(WARNING "DW_COVERAGE=ON forces a CPU-only build; enabling DW_SKIP_CUDA.")
    set(DW_SKIP_CUDA ON)
endif()
if(DW_X86_MULTIVERSION AND DW_FIXED_AVX2_OPT_IN)
    message(FATAL_ERROR "Choose only one of DW_X86_MULTIVERSION and DW_FIXED_AVX2_OPT_IN")
endif()

# Optional ccache launcher
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

# --- OpenMP ---
add_library(Deepwave_OpenMP_Interface INTERFACE)
set(OPENMP_CONFIGURED FALSE)
if(WIN32)
    set(INTEL_OMP_LIB_PATH "${CMAKE_CURRENT_SOURCE_DIR}/src/deepwave/libiomp5md.lib")
    if(EXISTS "${INTEL_OMP_LIB_PATH}")
        target_compile_options(Deepwave_OpenMP_Interface INTERFACE /openmp:experimental)
        target_link_libraries(Deepwave_OpenMP_Interface INTERFACE "${INTEL_OMP_LIB_PATH}")
        target_link_options(Deepwave_OpenMP_Interface INTERFACE "/nodefaultlib:vcomp")
        set(OPENMP_CONFIGURED TRUE)
    else()
        find_package(OpenMP QUIET COMPONENTS C CXX)
        if(OpenMP_C_FOUND AND OpenMP_CXX_FOUND)
            target_link_libraries(Deepwave_OpenMP_Interface INTERFACE OpenMP::OpenMP_C OpenMP::OpenMP_CXX)
            if(MSVC)
                # MSVC requires /openmp:experimental to accept `#pragma omp simd`.
                target_compile_options(Deepwave_OpenMP_Interface INTERFACE /openmp:experimental)
            endif()
            set(OPENMP_CONFIGURED TRUE)
        endif()
    endif()
else()
    find_package(OpenMP QUIET COMPONENTS C CXX)
    if(OpenMP_C_FOUND AND OpenMP_CXX_FOUND)
        target_link_libraries(Deepwave_OpenMP_Interface INTERFACE OpenMP::OpenMP_C OpenMP::OpenMP_CXX)
        set(OPENMP_CONFIGURED TRUE)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(Deepwave_OpenMP_Interface INTERFACE -Wno-unknown-pragmas)
    endif()
endif()

# --- x86 ISA dispatch probe (C++ compiler, matching C++ kernel TUs) ---
include(CheckCXXSourceCompiles)
set(DW_X86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|X86_64|AMD64|amd64|i[3-6]86")
    set(DW_X86 TRUE)
endif()
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    if(NOT CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
        set(DW_X86 FALSE)
    endif()
endif()

if(DW_X86 AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(TARGET_CLONES_V3_TEST_CODE "
        static __attribute__((target_clones(\"default,arch=x86-64-v3,avx512f\")))
        int dw_probe_v3(int x) { return x + 1; }
        int main(void) { return dw_probe_v3(0) - 1; }")
    check_cxx_source_compiles("${TARGET_CLONES_V3_TEST_CODE}" HAVE_TARGET_CLONES_V3)
    set(TARGET_CLONES_TEST_CODE "
        static __attribute__((target_clones(\"default,avx2,avx512f\")))
        int dw_probe(int x) { return x + 1; }
        int main(void) { return dw_probe(0) - 1; }")
    check_cxx_source_compiles("${TARGET_CLONES_TEST_CODE}" HAVE_TARGET_CLONES)
endif()

set(DW_ENABLE_X86_MULTIVERSION FALSE)
if(DW_X86_MULTIVERSION AND (HAVE_TARGET_CLONES_V3 OR HAVE_TARGET_CLONES) AND NOT DW_SANITIZE AND NOT DW_COVERAGE)
    set(DW_ENABLE_X86_MULTIVERSION TRUE)
endif()

set(DW_KERNEL_BASELINE_ISA "")
if(DW_FIXED_AVX2_OPT_IN AND DW_X86)
    set(DW_KERNEL_BASELINE_ISA "avx2")
endif()

# --- Compiler flags (zero libstdc++ runtime dependency on C++ sources) ---
set(C_OPT_FLAGS)
set(CXX_NO_STDLIB_FLAGS)
set(WARN_FLAGS)

if(DW_SANITIZE AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set(C_OPT_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g -O1)
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fsanitize=address,undefined")
elseif(DW_COVERAGE AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set(C_OPT_FLAGS --coverage -g -O1 -fno-inline)
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} --coverage")
elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|Intel" AND NOT MSVC)
        if(DW_FAST_MATH)
            set(C_OPT_FLAGS -O3 -fno-math-errno -fno-trapping-math -ffp-contract=fast)
        else()
            set(C_OPT_FLAGS -O3 -fno-math-errno)
        endif()
    elseif(MSVC)
        set(C_OPT_FLAGS /O2)
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|Intel" AND NOT MSVC)
    set(CXX_NO_STDLIB_FLAGS -fno-exceptions -fno-rtti)
    set(WARN_FLAGS
        -Wall -Wextra -Wshadow -Wundef -Wimplicit-fallthrough -Wformat=2
        -Wnull-dereference -Wdouble-promotion -Wfloat-conversion -Wconversion
        -Wsign-conversion -Wcast-qual -Wmissing-declarations -Wredundant-decls)
    set(C_EXTRA_WARN_FLAGS -Wstrict-prototypes -Wmissing-prototypes)
elseif(MSVC)
    set(CXX_NO_STDLIB_FLAGS /EHs-c- /GR-)
    set(C_EXTRA_WARN_FLAGS)
endif()

set(NAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/deepwave/native")

# --- Layer A: Baseline-ISA C helpers (SIGILL-free on all CPUs) ---
add_library(dw_base_c OBJECT
    "${NAT_DIR}/dw_cpu_features.c"
    "${NAT_DIR}/dw_cuda_driver.c"
    "${NAT_DIR}/dw_storage.c"
)
target_include_directories(dw_base_c PRIVATE "${NAT_DIR}")
set_target_properties(dw_base_c PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|Intel" AND NOT MSVC)
    if(DW_SANITIZE OR DW_COVERAGE)
        target_compile_options(dw_base_c PRIVATE ${C_OPT_FLAGS} ${WARN_FLAGS} ${C_EXTRA_WARN_FLAGS})
    elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(dw_base_c PRIVATE -g -O0 ${WARN_FLAGS} ${C_EXTRA_WARN_FLAGS})
    else()
        target_compile_options(dw_base_c PRIVATE -O3 -fno-math-errno ${WARN_FLAGS} ${C_EXTRA_WARN_FLAGS})
    endif()
elseif(C_OPT_FLAGS)
    target_compile_options(dw_base_c PRIVATE ${C_OPT_FLAGS})
endif()
if(NOT WIN32)
    target_compile_definitions(dw_base_c PRIVATE _FILE_OFFSET_BITS=64)
endif()
if(DW_KERNEL_BASELINE_ISA)
    target_compile_definitions(dw_base_c PRIVATE DW_BASELINE_ISA="${DW_KERNEL_BASELINE_ISA}")
endif()
if(OPENMP_CONFIGURED)
    target_link_libraries(dw_base_c PRIVATE Deepwave_OpenMP_Interface)
endif()

# --- Layers A/B/C: Engine drivers + Boundary + Constitutive (6 C++ TUs) ---
add_library(dw_drivers_cxx OBJECT
    "${NAT_DIR}/dw_boundary.cpp"
    "${NAT_DIR}/dw_constitutive.cpp"
    "${NAT_DIR}/dw_engine.cpp"
    "${NAT_DIR}/dw_nodal_driver.cpp"
    "${NAT_DIR}/dw_acoustic_driver.cpp"
    "${NAT_DIR}/dw_elastic_driver.cpp"
)
target_include_directories(dw_drivers_cxx PRIVATE "${NAT_DIR}")
set_target_properties(dw_drivers_cxx PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
)
target_compile_options(dw_drivers_cxx PRIVATE ${C_OPT_FLAGS} ${CXX_NO_STDLIB_FLAGS} ${WARN_FLAGS})
if(DW_ENABLE_X86_MULTIVERSION)
    target_compile_definitions(dw_drivers_cxx PRIVATE DW_X86_MULTIVERSION)
    if(HAVE_TARGET_CLONES_V3)
        target_compile_definitions(dw_drivers_cxx PRIVATE DW_X86_MULTIVERSION_V3)
    endif()
elseif(DW_FIXED_AVX2_OPT_IN AND DW_X86)
    if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_compile_options(dw_drivers_cxx PRIVATE /arch:AVX2)
    else()
        target_compile_options(dw_drivers_cxx PRIVATE -mavx2 -mfma)
    endif()
endif()
if(DW_FAST_MATH AND DW_X86 AND NOT DW_SANITIZE)
    target_compile_definitions(dw_drivers_cxx PRIVATE DW_ENABLE_FTZ_DAZ)
endif()
if(OPENMP_CONFIGURED)
    target_link_libraries(dw_drivers_cxx PRIVATE Deepwave_OpenMP_Interface)
endif()

# --- Layer D: 3 Physics Wave Engines x acc={2,4,6,8} (12 C++ TUs) ---
set(DW_CORE_OBJECTS)
foreach(CORE_NAME dw_nodal dw_acoustic dw_elastic)
    foreach(ACC 2 4 6 8)
        set(TGT "${CORE_NAME}_a${ACC}_obj")
        add_library(${TGT} OBJECT "${NAT_DIR}/${CORE_NAME}.cpp")
        target_include_directories(${TGT} PRIVATE "${NAT_DIR}")
        target_compile_definitions(${TGT} PRIVATE DW_ACC=${ACC})
        if(DW_ENABLE_X86_MULTIVERSION)
            target_compile_definitions(${TGT} PRIVATE DW_X86_MULTIVERSION)
            if(HAVE_TARGET_CLONES_V3)
                target_compile_definitions(${TGT} PRIVATE DW_X86_MULTIVERSION_V3)
            endif()
        elseif(DW_FIXED_AVX2_OPT_IN AND DW_X86)
            if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
                target_compile_options(${TGT} PRIVATE /arch:AVX2)
            else()
                target_compile_options(${TGT} PRIVATE -mavx2 -mfma)
            endif()
        endif()
        set_target_properties(${TGT} PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            CXX_VISIBILITY_PRESET hidden
        )
        target_compile_options(${TGT} PRIVATE ${C_OPT_FLAGS} ${CXX_NO_STDLIB_FLAGS} ${WARN_FLAGS})
        if(OPENMP_CONFIGURED)
            target_link_libraries(${TGT} PRIVATE Deepwave_OpenMP_Interface)
        endif()
        list(APPEND DW_CORE_OBJECTS $<TARGET_OBJECTS:${TGT}>)
    endforeach()
endforeach()

# --- Shared library (LINKER_LANGUAGE C => zero libstdc++ dependency!) ---
add_library(deepwave_C SHARED
    $<TARGET_OBJECTS:dw_base_c>
    $<TARGET_OBJECTS:dw_drivers_cxx>
    ${DW_CORE_OBJECTS}
)
if(WIN32)
    set_target_properties(deepwave_C PROPERTIES OUTPUT_NAME "libdeepwave_C")
endif()
set_target_properties(deepwave_C PROPERTIES
    LINKER_LANGUAGE C
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
)
if(OPENMP_CONFIGURED)
    target_link_libraries(deepwave_C PRIVATE Deepwave_OpenMP_Interface)
endif()
if(NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(deepwave_C PRIVATE ${CMAKE_DL_LIBS} m Threads::Threads)
    if(NOT APPLE)
        target_link_options(deepwave_C PRIVATE -Wl,--as-needed)
    endif()
endif()

install(TARGETS deepwave_C
    LIBRARY DESTINATION deepwave
    ARCHIVE DESTINATION deepwave
    RUNTIME DESTINATION deepwave
)

# --- CUDA Fatbin Bundle (zero libcudart, zero NVCC fatbin compression) ---
if(NOT DW_SKIP_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND AND CUDAToolkit_NVCC_EXECUTABLE)
        set(DW_NVCC "${CUDAToolkit_NVCC_EXECUTABLE}")
    else()
        find_program(DW_NVCC nvcc HINTS ENV CUDA_PATH ENV CUDA_HOME PATH_SUFFIXES bin)
    endif()

    if(DW_NVCC)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)

        # Query nvcc major version for portable PTX floor.
        if(CUDAToolkit_FOUND)
            set(DW_CUDA_VER "${CUDAToolkit_VERSION}")
        else()
            execute_process(
                COMMAND "${DW_NVCC}" --version
                OUTPUT_VARIABLE _NVCC_VER_OUT
                ERROR_QUIET
            )
            string(REGEX MATCH "release ([0-9]+\\.[0-9]+)" _ "${_NVCC_VER_OUT}")
            set(DW_CUDA_VER "${CMAKE_MATCH_1}")
        endif()

        if(NOT DEFINED DW_CUDA_ARCHITECTURES)
            if(DW_CUDA_VER VERSION_LESS 13.0)
                # Portable PTX floors (compute_50 for Maxwell/Pascal, compute_80 for
                # Blackwell/future with hardware double atomics) + native SASS for
                # V100/Turing/A100/H100 (sm_80 SASS executes natively on sm_86/89).
                # Zero NVCC fatbin compression!
                set(DW_CUDA_ARCHITECTURES "70;75;80;90;50-virtual;80-virtual")
            else()
                set(DW_CUDA_ARCHITECTURES "75;80;90;75-virtual;90-virtual")
            endif()
        endif()

        if(DEFINED DW_CUDA_F64_ARCHITECTURES AND NOT DEFINED DW_CUDA_PTX_ARCHITECTURES)
            set(DW_CUDA_PTX_ARCHITECTURES "${DW_CUDA_F64_ARCHITECTURES}")
        endif()
        if(NOT DEFINED DW_CUDA_PTX_ARCHITECTURES)
            if(DW_CUDA_VER VERSION_LESS 13.0)
                # Cold FP64 and acc=2/6 TUs ship portable PTX-only (JIT-compiled
                # on demand with cached cubins), cutting uncompressed fatbin size by ~75%.
                set(DW_CUDA_PTX_ARCHITECTURES "50-virtual;80-virtual")
            else()
                set(DW_CUDA_PTX_ARCHITECTURES "75-virtual;90-virtual")
            endif()
        endif()

        macro(_dw_expand_gencodes OUT_VAR ARCH_LIST)
            set(${OUT_VAR})
            foreach(ARCH ${${ARCH_LIST}})
                if(ARCH MATCHES "^([0-9]+)-virtual$")
                    list(APPEND ${OUT_VAR}
                        "-gencode=arch=compute_${CMAKE_MATCH_1},code=compute_${CMAKE_MATCH_1}")
                elseif(ARCH MATCHES "^([0-9]+)-real$")
                    list(APPEND ${OUT_VAR}
                        "-gencode=arch=compute_${CMAKE_MATCH_1},code=sm_${CMAKE_MATCH_1}")
                elseif(ARCH MATCHES "^([0-9]+)$")
                    list(APPEND ${OUT_VAR}
                        "-gencode=arch=compute_${CMAKE_MATCH_1},code=sm_${CMAKE_MATCH_1}")
                else()
                    message(FATAL_ERROR "Unrecognised CUDA architecture entry: ${ARCH}")
                endif()
            endforeach()
        endmacro()

        _dw_expand_gencodes(DW_NVCC_GENCODES DW_CUDA_ARCHITECTURES)
        _dw_expand_gencodes(DW_NVCC_PTX_GENCODES DW_CUDA_PTX_ARCHITECTURES)

        # NEVER pass -Xfatbin=-compress-all or --compress-mode=size: NVCC
        # fatbin compression breaks loading on older CUDA drivers.
        set(DW_NVCC_BASE_FLAGS -O3 -std=c++17 --restrict -I "${NAT_DIR}")
        if(NOT MSVC)
            list(APPEND DW_NVCC_BASE_FLAGS -Xcompiler -Wall,-Wextra,-Wshadow)
        endif()
        set(DW_NVCC_NOFTZ_BASE_FLAGS ${DW_NVCC_BASE_FLAGS} --ftz=false)
        if(DW_FAST_MATH)
            list(APPEND DW_NVCC_BASE_FLAGS --fmad=true --ftz=true)
            list(APPEND DW_NVCC_NOFTZ_BASE_FLAGS --fmad=true)
        else()
            list(APPEND DW_NVCC_BASE_FLAGS --fmad=false --ftz=false)
            list(APPEND DW_NVCC_NOFTZ_BASE_FLAGS --fmad=false)
        endif()
        set(DW_NVCC_FLAGS ${DW_NVCC_BASE_FLAGS} ${DW_NVCC_GENCODES})
        set(DW_NVCC_PTX_FLAGS ${DW_NVCC_BASE_FLAGS} ${DW_NVCC_PTX_GENCODES})
        # Boundary/codec TUs keep --ftz=false so FP32 INT8 subnormal scaling
        # never flushes subnormals to zero before the double-precision path.
        set(DW_NVCC_BOUNDARY_FLAGS ${DW_NVCC_NOFTZ_BASE_FLAGS} ${DW_NVCC_GENCODES})
        set(DW_NVCC_BOUNDARY_PTX_FLAGS ${DW_NVCC_NOFTZ_BASE_FLAGS} ${DW_NVCC_PTX_GENCODES})

        set(DW_FATBIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/fatbins")
        file(MAKE_DIRECTORY "${DW_FATBIN_DIR}")
        set(DW_FATBIN_FILES)
        set(DW_FATBIN_PACK_ARGS)

        file(GLOB DW_NATIVE_HEADERS CONFIGURE_DEPENDS
            "${NAT_DIR}/*.h" "${NAT_DIR}/*.cuh" "${NAT_DIR}/physics_gen/*.h")

        macro(add_dw_fatbin MOD_NAME SRC_FILE FLAGS_VAR)
            set(_FB_OUT "${DW_FATBIN_DIR}/${MOD_NAME}.fatbin")
            set(_EXTRA_DEFS ${ARGN})
            add_custom_command(
                OUTPUT "${_FB_OUT}"
                COMMAND "${DW_NVCC}" --fatbin ${${FLAGS_VAR}} ${_EXTRA_DEFS}
                        "${NAT_DIR}/${SRC_FILE}" -o "${_FB_OUT}"
                DEPENDS "${NAT_DIR}/${SRC_FILE}" ${DW_NATIVE_HEADERS}
                COMMENT "Building CUDA fatbin ${MOD_NAME}.fatbin"
                VERBATIM
            )
            list(APPEND DW_FATBIN_FILES "${_FB_OUT}")
            list(APPEND DW_FATBIN_PACK_ARGS "${MOD_NAME}=${_FB_OUT}")
        endmacro()

        add_dw_fatbin(boundary_f32 dw_boundary.cu DW_NVCC_BOUNDARY_FLAGS -DDW_DTYPE=0)
        add_dw_fatbin(boundary_f64 dw_boundary.cu DW_NVCC_BOUNDARY_PTX_FLAGS -DDW_DTYPE=1)
        add_dw_fatbin(constitutive_f32 dw_constitutive.cu DW_NVCC_FLAGS -DDW_DTYPE=0)
        add_dw_fatbin(constitutive_f64 dw_constitutive.cu DW_NVCC_PTX_FLAGS -DDW_DTYPE=1)
        # Hot accuracies (4, 8) ship native SASS + portable PTX; cold accuracies
        # (2, 6) and all FP64 TUs ship portable PTX-only (JIT-cached on first use),
        # keeping uncompressed deepwave_cuda.dwfb compact (~16.5 MiB).
        foreach(ACC 2 4 6 8)
            if(ACC EQUAL 4 OR ACC EQUAL 8)
                set(_F32_FLAGS DW_NVCC_FLAGS)
            else()
                set(_F32_FLAGS DW_NVCC_PTX_FLAGS)
            endif()
            add_dw_fatbin(nodal_f32_a${ACC} dw_nodal.cu ${_F32_FLAGS} -DDW_DTYPE=0 -DDW_ACC=${ACC})
            add_dw_fatbin(nodal_f64_a${ACC} dw_nodal.cu DW_NVCC_PTX_FLAGS -DDW_DTYPE=1 -DDW_ACC=${ACC})
            add_dw_fatbin(acoustic_f32_a${ACC} dw_acoustic.cu ${_F32_FLAGS} -DDW_DTYPE=0 -DDW_ACC=${ACC})
            add_dw_fatbin(acoustic_f64_a${ACC} dw_acoustic.cu DW_NVCC_PTX_FLAGS -DDW_DTYPE=1 -DDW_ACC=${ACC})
            add_dw_fatbin(elastic_f32_a${ACC} dw_elastic.cu ${_F32_FLAGS} -DDW_DTYPE=0 -DDW_ACC=${ACC})
            add_dw_fatbin(elastic_f64_a${ACC} dw_elastic.cu DW_NVCC_PTX_FLAGS -DDW_DTYPE=1 -DDW_ACC=${ACC})
        endforeach()

        set(DW_FATBIN_BUNDLE "${CMAKE_CURRENT_BINARY_DIR}/deepwave_cuda.dwfb")
        add_custom_command(
            OUTPUT "${DW_FATBIN_BUNDLE}"
            COMMAND "${Python3_EXECUTABLE}" "${NAT_DIR}/pack_fatbins.py"
                    "${DW_FATBIN_BUNDLE}" ${DW_FATBIN_PACK_ARGS}
            DEPENDS ${DW_FATBIN_FILES} "${NAT_DIR}/pack_fatbins.py"
            COMMENT "Packing deepwave_cuda.dwfb (${DW_CUDA_ARCHITECTURES})"
            VERBATIM
        )
        add_custom_target(deepwave_cuda_bundle ALL DEPENDS "${DW_FATBIN_BUNDLE}")
        install(FILES "${DW_FATBIN_BUNDLE}" DESTINATION deepwave)
    else()
        message(WARNING "nvcc not found. Building CPU-only (without deepwave_cuda.dwfb).")
    endif()
endif()

# --- Runtime license notices ---
if(WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/deepwave/libiomp5md.dll")
    set(DW_INTEL_OPENMP_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/runtime-notices/INTEL_OPENMP_LICENSE.txt")
    if(NOT EXISTS "${DW_INTEL_OPENMP_LICENSE}")
        message(FATAL_ERROR "Bundled Intel OpenMP runtime requires runtime-notices/INTEL_OPENMP_LICENSE.txt")
    endif()
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/runtime-notices")
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/runtime-notices/"
        DESTINATION deepwave/licenses
        FILES_MATCHING PATTERN "*.txt"
    )
endif()
