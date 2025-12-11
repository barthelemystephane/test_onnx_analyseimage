cmake_minimum_required(VERSION 3.10)
project(analyse_image)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package (PkgConfig REQUIRED)
pkg_check_modules (GTK3 REQUIRED gtk+-3.0)
pkg_check_modules (ONNX REQUIRED libonnxruntime)

include_directories(${GTK3_INCLUDE_DIRS})
link_directories(${GTK3_LIBRARY_DIRS})
add_definitions(${GTK3_CFLAGS_OTHER})

include_directories(${ONNX_INCLUDE_DIRS} includes)
link_directories(${ONNX_LIBRARY_DIRS})
add_definitions(${ONNX_CFLAGS_OTHERS})

set (SRCS
   src/analyse_image.cpp
)       

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/models DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/images DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/labels.txt DESTINATION ${CMAKE_CURRENT_BINARY_DIR})


add_executable(analyse_image ${SRCS})
target_link_libraries(analyse_image ${GTK3_LIBRARIES} ${ONNX_LIBRARIES}  )