cmake_minimum_required(VERSION 3.24)
project(hmab_vulkan LANGUAGES CXX)

# vulkan-lab: the HMAB workload on Vulkan compute (docs/work/PLAN_vulkan.md).
# - Host code: C++17. On Windows the whole binary is built by clang-cl (CMAKE_CXX_COMPILER from
#   build.ps1) with the CPU-phase flags of cuda-lab/cpu-flags.txt, so the CPU phase
#   (cuda-lab/src/cpu_phase.cpp, shared) is the same code as in cuda-lab's hmab.exe.
# - Vulkan: headers vendored in third_party/vulkan-headers; the loader is opened at run time
#   (vulkan-1.dll / libvulkan.so.1 / libvulkan.1.dylib), so nothing links against the SDK.
# - Shaders: shaders/hmab.hlsl, one SPIR-V module per entry point, compiled by the Vulkan SDK's
#   dxc into C arrays that are compiled into the binary (its hash covers them).
set(HMAB_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(HMAB_COMMON ${HMAB_ROOT}/common)
set(HMAB_CUDA_SRC ${HMAB_ROOT}/cuda-lab/src)
set(HMAB_FLAGS_FILE ${HMAB_ROOT}/cuda-lab/cpu-flags.txt)

find_program(HMAB_DXC dxc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" NO_DEFAULT_PATH)
if(NOT HMAB_DXC)
    find_program(HMAB_DXC dxc)
endif()
if(NOT HMAB_DXC)
    message(FATAL_ERROR "dxc with SPIR-V code generation not found: install the LunarG Vulkan SDK (VULKAN_SDK)")
endif()

set(HMAB_SHADER ${CMAKE_CURRENT_SOURCE_DIR}/shaders/hmab.hlsl)
set(HMAB_GEN ${CMAKE_CURRENT_BINARY_DIR}/spv)
set(HMAB_SPV_HEADERS)
foreach(entry integrate integrate_mapped spawn count_positive read_pass gather)
    set(out ${HMAB_GEN}/${entry}.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${HMAB_GEN}
        COMMAND ${HMAB_DXC} -nologo -T cs_6_0 -E ${entry} -spirv -fspv-target-env=vulkan1.1 -O3
                -I ${HMAB_COMMON} -Vn spv_${entry} -Fh ${out} ${HMAB_SHADER}
        DEPENDS ${HMAB_SHADER} ${HMAB_COMMON}/hmab_spec.h
        COMMENT "dxc -spirv ${entry}" VERBATIM)
    list(APPEND HMAB_SPV_HEADERS ${out})
endforeach()
add_custom_target(hmab_shaders DEPENDS ${HMAB_SPV_HEADERS})

add_executable(hmab src/main.cpp ${HMAB_CUDA_SRC}/cpu_phase.cpp)
add_dependencies(hmab hmab_shaders)
set_target_properties(hmab PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES)
target_include_directories(hmab PRIVATE ${HMAB_COMMON} ${HMAB_CUDA_SRC} ${HMAB_GEN}
                           ${HMAB_ROOT}/third_party/vulkan-headers/include)
target_compile_definitions(hmab PRIVATE VK_NO_PROTOTYPES NDEBUG $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)

if(MSVC)
    # clang-cl: the flags of cuda-lab's hmab.exe CPU phase (cpu-flags.txt, lines clang-cl and clang-cl-isa).
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${HMAB_FLAGS_FILE})
    file(STRINGS ${HMAB_FLAGS_FILE} _lines REGEX "^[a-z-]+:")
    foreach(_line IN LISTS _lines)
        string(REGEX REPLACE "#.*$" "" _line "${_line}")
        string(REGEX MATCH "^([a-z-]+):(.*)$" _ "${_line}")
        string(TOUPPER "${CMAKE_MATCH_1}" _key)
        string(REPLACE "-" "_" _key "${_key}")
        separate_arguments(HMAB_FLAGS_${_key} UNIX_COMMAND "${CMAKE_MATCH_2}")
    endforeach()
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "vulkan-lab builds with clang-cl on Windows (cuda-lab/README.md: C++ Clang tools for Windows); "
                            "build.ps1 sets it")
    endif()
    string(REPLACE "/O2" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    target_compile_options(hmab PRIVATE ${HMAB_FLAGS_CLANG_CL} ${HMAB_FLAGS_CLANG_CL_ISA} /W3)
else()
    target_compile_options(hmab PRIVATE -O2 -Wall -Wextra)
    find_package(Threads REQUIRED)
    target_link_libraries(hmab PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
endif()
