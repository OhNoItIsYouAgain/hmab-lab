cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures (RTX 3090: 86)")
endif()
project(hmab_nvidia LANGUAGES CXX CUDA)
add_executable(hmab src/main.cu)
target_include_directories(hmab PRIVATE ../common)
set_target_properties(hmab PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17
    CXX_STANDARD_REQUIRED YES CUDA_STANDARD_REQUIRED YES)
target_compile_options(hmab PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
if(MSVC)
    target_compile_options(hmab PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/fp:precise>)
else()
    target_compile_options(hmab PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(check
    COMMAND ${CMAKE_COMMAND} -E env "HMAB_BIN=$<TARGET_FILE:hmab>"
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/hmab.py check
    DEPENDS hmab USES_TERMINAL)
