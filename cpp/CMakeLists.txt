cmake_minimum_required(VERSION 3.10)

project(GradeAiFrameProcessor)

# Find OpenCV
set(OpenCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/opencv-android/sdk/native/jni")
find_package(OpenCV REQUIRED)

include_directories(
    ${OpenCV_INCLUDE_DIRS}
    .
    "${CMAKE_CURRENT_SOURCE_DIR}/../node_modules/react-native-vision-camera/android/src/main/cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../node_modules/react-native-vision-camera/android/src/main/cpp/FrameProcessors"
    "${CMAKE_CURRENT_SOURCE_DIR}/../node_modules/react-native-worklets-core/cpp"
)

add_library(GradeAiFrameProcessor SHARED
    GradeAiFrameProcessor.cpp
)

target_link_libraries(GradeAiFrameProcessor
    ${OpenCV_LIBS}
    react_native_vision_camera # Vision Camera library
)
