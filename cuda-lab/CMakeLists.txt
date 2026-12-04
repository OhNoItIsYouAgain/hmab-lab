cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures (RTX 3090: 86)")
endif()
project(hmab_cuda LANGUAGES CXX CUDA)

# The CPU half of the contract (src/cpu_phase.cpp) has its own host compiler.
#   hmab       main build: clang-cl -msse4.2 on Windows (128-bit vectors with a 32-bit
#              integer multiply, the x86 counterpart of the M1's NEON), see
#              docs/work/findings_0312_2350.md. nvcc itself only accepts cl.exe.
#   hmab-msvc  reference build: the same file compiled by MSVC.
# Flags of both: cpu-flags.txt.
# Elsewhere both are built by the regular C++ compiler.
set(HMAB_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/../common)
set(HMAB_CPU_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_phase.cpp)
# Variant rebar (src/rebar.cpp): Vulkan headers vendored in third_party, the loader
# (vulkan-1.dll / libvulkan.so.1) is opened at run time, so nothing to link.
set(HMAB_REBAR_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/rebar.cpp)
set(HMAB_VULKAN_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/vulkan-headers/include)

# CPU-phase flags come from cpu-flags.txt, shared with scripts/diag.py (make diag).
# Lines "name: flags" become HMAB_FLAGS_<NAME> (clang-cl-isa -> HMAB_FLAGS_CLANG_CL_ISA).
set(HMAB_FLAGS_FILE ${CMAKE_CURRENT_SOURCE_DIR}/cpu-flags.txt)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${HMAB_FLAGS_FILE})
file(STRINGS ${HMAB_FLAGS_FILE} _hmab_flag_lines REGEX "^[a-z-]+:")
foreach(_line IN LISTS _hmab_flag_lines)
    string(REGEX REPLACE "#.*$" "" _line "${_line}")
    string(REGEX MATCH "^([a-z-]+):(.*)$" _ "${_line}")
    string(TOUPPER "${CMAKE_MATCH_1}" _key)
    string(REPLACE "-" "_" _key "${_key}")
    separate_arguments(HMAB_FLAGS_${_key} UNIX_COMMAND "${CMAKE_MATCH_2}")
endforeach()
foreach(_key CLANG_CL CLANG_CL_ISA MSVC)
    if(NOT HMAB_FLAGS_${_key})
        message(FATAL_ERROR "cpu-flags.txt: missing line for ${_key}")
    endif()
endforeach()

function(hmab_target name)
    target_include_directories(${name} PRIVATE ${HMAB_COMMON} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_include_directories(${name} SYSTEM PRIVATE ${HMAB_VULKAN_INCLUDE})
    if(NOT WIN32)
        target_link_libraries(${name} PRIVATE ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(${name} PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17
        CXX_STANDARD_REQUIRED YES CUDA_STANDARD_REQUIRED YES)
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    if(MSVC)
        target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/fp:precise>
                                               $<$<COMPILE_LANGUAGE:CXX>:/W4 /fp:precise>)
    else()
        target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
                                               $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
    endif()
endfunction()

if(MSVC)
    find_program(HMAB_CLANG_CL clang-cl
        HINTS "$ENV{VCINSTALLDIR}Tools/Llvm/x64/bin" "C:/BuildTools/VC/Tools/Llvm/x64/bin"
        DOC "clang-cl for the CPU phase of hmab.exe")
    if(NOT HMAB_CLANG_CL)
        message(FATAL_ERROR "clang-cl not found: install the Visual Studio component "
                            "\"C++ Clang tools for Windows\" (see cuda-lab/README.md)")
    endif()
    set(HMAB_CPU_OBJ ${CMAKE_CURRENT_BINARY_DIR}/cpu_phase_clang.obj)
    # /MD matches the runtime CMake and nvcc use for the rest of the executable.
    add_custom_command(OUTPUT ${HMAB_CPU_OBJ}
        COMMAND ${HMAB_CLANG_CL} /nologo /c /std:c++17 ${HMAB_FLAGS_CLANG_CL} /MD /DNDEBUG ${HMAB_FLAGS_CLANG_CL_ISA}
                -I${HMAB_COMMON} -I${CMAKE_CURRENT_SOURCE_DIR}/src ${HMAB_CPU_SRC} /Fo${HMAB_CPU_OBJ}
        DEPENDS ${HMAB_CPU_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_phase.h ${HMAB_COMMON}/hmab_spec.h ${HMAB_FLAGS_FILE}
        COMMENT "clang-cl ${HMAB_FLAGS_CLANG_CL_ISA} cpu_phase.cpp" VERBATIM)
    set_source_files_properties(${HMAB_CPU_OBJ} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    add_executable(hmab src/main.cu ${HMAB_CPU_OBJ} ${HMAB_REBAR_SRC})
    add_executable(hmab-msvc src/main.cu ${HMAB_CPU_SRC} ${HMAB_REBAR_SRC})
    hmab_target(hmab-msvc)
    # CXX in hmab-msvc: cpu_phase.cpp (and rebar.cpp, untimed setup); main.cu keeps nvcc's host flags.
    target_compile_options(hmab-msvc PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${HMAB_FLAGS_MSVC}>")
else()
    add_executable(hmab src/main.cu ${HMAB_CPU_SRC} ${HMAB_REBAR_SRC})
endif()
hmab_target(hmab)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(check
    COMMAND ${CMAKE_COMMAND} -E env "HMAB_BIN=$<TARGET_FILE:hmab>"
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/hmab.py check
    DEPENDS hmab USES_TERMINAL)
