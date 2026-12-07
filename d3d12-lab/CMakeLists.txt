cmake_minimum_required(VERSION 3.24)
project(hmab_d3d12 LANGUAGES CXX)

# d3d12-lab: the HMAB workload on D3D12 compute (docs/work/PLAN_d3d12.md). Windows only.
# - Host code: C++17, built by clang-cl (CMAKE_CXX_COMPILER from build.ps1) with the CPU-phase
#   flags of cuda-lab/cpu-flags.txt, so the CPU phase (cuda-lab/src/cpu_phase.cpp, shared) is the
#   same code as in cuda-lab's and vulkan-lab's hmab.exe.
# - D3D12 and DXGI from the Windows SDK; NVAPI (variant F) vendored in third_party/nvapi.
# - Shaders: shaders/hmab.hlsl, one DXIL blob per entry point, compiled by the Windows SDK's dxc
#   (signed with its dxil.dll) into C arrays that are compiled into the binary.
# - diag/d3d12copy.cpp: the CopyBufferRegion cost diagnostic (make diag), the same build flags.
if(NOT WIN32)
    message(FATAL_ERROR "d3d12-lab is Windows-only (D3D12)")
endif()
set(HMAB_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(HMAB_COMMON ${HMAB_ROOT}/common)
set(HMAB_CUDA_SRC ${HMAB_ROOT}/cuda-lab/src)
set(HMAB_FLAGS_FILE ${HMAB_ROOT}/cuda-lab/cpu-flags.txt)
set(HMAB_NVAPI ${HMAB_ROOT}/third_party/nvapi)

# The Windows SDK's dxc (vcvars sets WindowsSdkVerBinPath), not the Vulkan SDK's.
find_program(HMAB_DXC dxc HINTS "$ENV{WindowsSdkVerBinPath}/x64" NO_DEFAULT_PATH)
if(NOT HMAB_DXC)
    message(FATAL_ERROR "dxc not found in the Windows SDK (WindowsSdkVerBinPath/x64); build.ps1 loads vcvars64")
endif()

set(HMAB_SHADER ${CMAKE_CURRENT_SOURCE_DIR}/shaders/hmab.hlsl)
set(HMAB_GEN ${CMAKE_CURRENT_BINARY_DIR}/dxil)
set(HMAB_DXIL_HEADERS)
foreach(entry integrate integrate_mapped spawn count_positive read_pass gather)
    set(out ${HMAB_GEN}/${entry}.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${HMAB_GEN}
        COMMAND ${HMAB_DXC} -nologo -T cs_6_0 -E ${entry} -O3
                -I ${HMAB_COMMON} -Vn dxil_${entry} -Fh ${out} ${HMAB_SHADER}
        DEPENDS ${HMAB_SHADER} ${HMAB_COMMON}/hmab_spec.h
        COMMENT "dxc ${entry}" VERBATIM)
    list(APPEND HMAB_DXIL_HEADERS ${out})
endforeach()
add_custom_target(hmab_shaders DEPENDS ${HMAB_DXIL_HEADERS})

add_executable(hmab src/main.cpp ${HMAB_CUDA_SRC}/cpu_phase.cpp)
add_dependencies(hmab hmab_shaders)
target_include_directories(hmab PRIVATE ${HMAB_COMMON} ${HMAB_CUDA_SRC} ${HMAB_GEN} ${HMAB_NVAPI})
target_link_libraries(hmab PRIVATE d3d12 dxgi ${HMAB_NVAPI}/amd64/nvapi64.lib)

add_executable(d3d12copy diag/d3d12copy.cpp ${HMAB_CUDA_SRC}/cpu_phase.cpp)
target_include_directories(d3d12copy PRIVATE ${HMAB_COMMON} ${HMAB_CUDA_SRC})
target_link_libraries(d3d12copy PRIVATE d3d12 dxgi d3dcompiler)

# Optional: the D3D12 Agility SDK for d3d12copy's CopyBufferRegions paths. HMAB_AGILITY_SDK names the
# unpacked NuGet package Microsoft.Direct3D.D3D12 (1.620 or newer; the folder holding build/native),
# kept outside the repository: its headers come before the Windows SDK's, and its D3D12Core.dll and
# d3d12SDKLayers.dll are copied into build/D3D12 beside the executable. Never commit them
# (Microsoft's license). Read from the environment on every configure; hmab.exe does not use it.
set(HMAB_AGILITY_SDK "$ENV{HMAB_AGILITY_SDK}")
if(HMAB_AGILITY_SDK)
    set(_agility_inc ${HMAB_AGILITY_SDK}/build/native/include)
    set(_agility_bin ${HMAB_AGILITY_SDK}/build/native/bin/x64)
    if(NOT EXISTS ${_agility_inc}/d3d12.h OR NOT EXISTS ${_agility_bin}/D3D12Core.dll)
        message(FATAL_ERROR "HMAB_AGILITY_SDK=${HMAB_AGILITY_SDK}: no build/native/include/d3d12.h or bin/x64/D3D12Core.dll")
    endif()
    message(STATUS "d3d12copy: Agility SDK from ${HMAB_AGILITY_SDK}")
    target_include_directories(d3d12copy BEFORE PRIVATE ${_agility_inc})
    target_compile_definitions(d3d12copy PRIVATE HMAB_AGILITY=1)
    add_custom_command(TARGET d3d12copy POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:d3d12copy>/D3D12
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_agility_bin}/D3D12Core.dll ${_agility_bin}/d3d12SDKLayers.dll
                $<TARGET_FILE_DIR:d3d12copy>/D3D12
        VERBATIM)
endif()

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
    message(FATAL_ERROR "d3d12-lab builds with clang-cl (cuda-lab/README.md: C++ Clang tools for Windows); build.ps1 sets it")
endif()
string(REPLACE "/O2" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
foreach(t hmab d3d12copy)
    set_target_properties(${t} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES MSVC_RUNTIME_LIBRARY "MultiThreaded")
    target_compile_definitions(${t} PRIVATE NDEBUG _CRT_SECURE_NO_WARNINGS)
    target_compile_options(${t} PRIVATE ${HMAB_FLAGS_CLANG_CL} ${HMAB_FLAGS_CLANG_CL_ISA} /W3)
endforeach()
