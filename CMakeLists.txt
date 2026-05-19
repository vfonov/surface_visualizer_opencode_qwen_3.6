cmake_minimum_required(VERSION 3.10)
project(nifti_visualizer LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

# NIfTI library (C source files)
set(NIFTI_SOURCES
    nifti/nifti1_io.c
    nifti/znzlib.c
)

# External dependencies
set(EXTERNAL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/external)

# libigl header-only library
set(IGL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libigl/include)

# Eigen
set(EIGEN_DIR ${EXTERNAL_DIR}/Eigen)

# stb_image_write
set(STB_DIR ${EXTERNAL_DIR})

add_executable(nifti_visualizer src/main.cpp ${NIFTI_SOURCES})

target_include_directories(nifti_visualizer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/nifti
    ${IGL_DIR}
    ${EIGEN_DIR}
    ${STB_DIR}
)

# Link with zlib for gzip support
set(ZLIB_LIBRARY /usr/lib/x86_64-linux-gnu/libz.so.1)
target_link_libraries(nifti_visualizer PRIVATE ${ZLIB_LIBRARY})

# Compiler flags
target_compile_options(nifti_visualizer PRIVATE -O2)
