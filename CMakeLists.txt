cmake_minimum_required(VERSION 3.24)

project(cuda_kernel_optimization LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

# 所有可执行文件统一输出到 build/bin/，多配置生成器也不加配置子目录。
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${config} ${CMAKE_BINARY_DIR}/bin)
endforeach()

# ---------------------------------------------------------------- 编译选项

function(setup_target target)
    target_include_directories(${target} PRIVATE ${ARGN})
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
            # CUDA 13 的 CCCL / CUB 头文件要求标准一致性预处理器。
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
            # 多个 .cu 并行编译时共享同一个 PDB，/FS 允许串行写入。
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/FS>
        )
    else()
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
        )
    endif()
endfunction()

function(link_cublas_if_needed target)
    set(needs_cublas FALSE)
    foreach(source IN LISTS ARGN)
        file(READ "${source}" content)
        if(content MATCHES "cublas_v2\\.h")
            set(needs_cublas TRUE)
        endif()
    endforeach()
    if(needs_cublas)
        target_link_libraries(${target} PRIVATE CUDA::cublas)
    endif()
endfunction()

# ---------------------------------------------------------------- 测试

enable_testing()

file(GLOB test_sources RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} tests/*/*_test.cu)
list(SORT test_sources)

foreach(test_source IN LISTS test_sources)
    get_filename_component(test_dir "${test_source}" DIRECTORY)
    get_filename_component(family "${test_dir}" NAME)
    get_filename_component(name "${test_source}" NAME_WE)

    if(NOT IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/${family}")
        message(FATAL_ERROR
            "测试文件必须放在 tests/<family>/ 下，且 src/<family>/ 存在：${test_source}")
    endif()

    file(GLOB_RECURSE family_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/${family}/*.cu")

    add_executable(${name} ${test_source} ${family_sources})
    setup_target(${name}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
        ${CMAKE_CURRENT_SOURCE_DIR}/bench
    )
    link_cublas_if_needed(${name} ${test_source} ${family_sources})
    add_test(NAME ${name} COMMAND ${name})
endforeach()

# ---------------------------------------------------------------- 基准

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench.cu")
    file(GLOB_RECURSE all_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")

    add_executable(bench
        ${CMAKE_CURRENT_SOURCE_DIR}/bench/bench.cu
        ${all_sources}
    )
    setup_target(bench
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/bench
    )
    link_cublas_if_needed(bench ${CMAKE_CURRENT_SOURCE_DIR}/bench/bench.cu ${all_sources})
endif()
