cmake_minimum_required(VERSION 3.18)
project(cc_gpu_recover LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas=-v")

add_executable(cc_gpu_recover
    main.cu
    yasmarang.cu
    cc_search_kernel.cu
)

target_include_directories(cc_gpu_recover PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(cc_gpu_recover PRIVATE
    CUDA::cudart
    Threads::Threads
)

target_compile_options(cc_gpu_recover PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3 -march=native>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math -restrict -arch=sm_86 -lineinfo -Xptxas=-v -diag-suppress=550,177,20091 -DUSE_WINDOWED_G_MUL -DJACOBIAN_NOINLINE>
)