# Isolate the CPU kernels from speech.cpp's names and ggml's gguf.h.
include(FetchContent)
find_program(PATCH_EXECUTABLE patch REQUIRED)
find_package(Threads REQUIRED)
FetchContent_Declare(irodori_src
    URL https://codeload.github.com/nyosegawa/irodori-cpu/tar.gz/0a6682ba966c2331b38c477e4624da4b025a5b9c
    URL_HASH SHA256=1411c933c037d3af025f8cdcf8f59c1de608cbdc19ba2abc08376883dc4b7966
    SOURCE_SUBDIR unused)
FetchContent_MakeAvailable(irodori_src)
set(cpu_dir "${CMAKE_CURRENT_BINARY_DIR}/packed")

file(MAKE_DIRECTORY "${cpu_dir}")
file(GLOB_RECURSE sources RELATIVE "${irodori_src_SOURCE_DIR}" "${irodori_src_SOURCE_DIR}/src/*.cpp" "${irodori_src_SOURCE_DIR}/src/*.h")
foreach(source IN LISTS sources)
    file(READ "${irodori_src_SOURCE_DIR}/${source}" content)
    # A model can run on a different server thread for each request.
    string(REPLACE "int g_threads = 0;" "thread_local int g_threads = 0;" content "${content}")
    file(WRITE "${cpu_dir}/${source}" "${content}")
endforeach()
foreach(change prefix window)
    set(file "${CMAKE_CURRENT_SOURCE_DIR}/cmake/irodori-${change}.patch")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
    execute_process(COMMAND "${PATCH_EXECUTABLE}" -p1 --batch -i "${file}"
                    WORKING_DIRECTORY "${cpu_dir}" RESULT_VARIABLE failed)
    if(failed)
        message(FATAL_ERROR "Cannot apply Irodori ${change} support")
    endif()
endforeach()
set(src "${cpu_dir}/src")
add_library(irodori-packed STATIC
    ${src}/gguf.cpp ${src}/codec.cpp ${src}/dit.cpp ${src}/linear.cpp
    ${src}/parallel.cpp ${src}/stages.cpp ${src}/kernels/dispatch.cpp ${src}/kernels/plain.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(simd ${src}/kernels/avx512.cpp ${src}/kernels/avx512-products.cpp ${src}/kernels/avx512-pack.cpp)
    target_sources(irodori-packed PRIVATE ${simd})
    set_source_files_properties(${simd} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mavx512vnni;-mfma")
endif()
target_compile_definitions(irodori-packed PRIVATE irodori=packed_irodori)
target_include_directories(irodori-packed PRIVATE "${src}")
target_link_libraries(irodori-packed PRIVATE Threads::Threads)
target_sources(irodoritts PRIVATE src/families/irodori-tts/packed.cpp)
target_include_directories(irodoritts PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(irodoritts PRIVATE SPEECH_IRODORI_CPU)
target_link_libraries(irodoritts PRIVATE irodori-packed)
