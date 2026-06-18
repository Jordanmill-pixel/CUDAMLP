cmake_minimum_required(VERSION 3.18)
project(CUDAMLP VERSION 1.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# CUDA
find_package(CUDA REQUIRED)
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -arch=sm_61 -lineinfo)
add_definitions(-DUSE_CUDA)

# OpenMP
find_package(OpenMP REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")

include_directories(${CMAKE_SOURCE_DIR}/include)

file(GLOB SOURCES src/*.cpp src/cpu/*.cpp src/gpu/*.cu)
cuda_add_executable(nn ${SOURCES})
target_link_libraries(nn PRIVATE ${OpenMP_CXX_LIBRARIES})
