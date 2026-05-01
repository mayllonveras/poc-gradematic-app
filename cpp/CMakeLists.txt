cmake_minimum_required(VERSION 3.10)

project(GradeAiFrameProcessor)

# Encontrar OpenCV
set(OpenCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/opencv-android/sdk/native/jni")
find_package(OpenCV REQUIRED)

include_directories(
    ${OpenCV_INCLUDE_DIRS}
    .
)

# Adicionar a biblioteca principal
add_library(GradeAiFrameProcessor SHARED
    GradeAiNative.cpp
)

# Linkar o OpenCV e as bibliotecas do Android (log)
target_link_libraries(GradeAiFrameProcessor
    ${OpenCV_LIBS}
    log
)
