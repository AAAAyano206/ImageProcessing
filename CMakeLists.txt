cmake_minimum_required(VERSION 3.16)
project(ip LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 兼容 OpenCV 4（Ubuntu libopencv-dev）与 OpenCV 5（brew 当前版本）
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(Threads REQUIRED)

add_library(ip_core
  src/common.cpp
  src/lowlight.cpp
  src/resize.cpp
  src/evaluate.cpp
)
target_include_directories(ip_core PUBLIC include)
target_link_libraries(ip_core PUBLIC ${OpenCV_LIBS} Threads::Threads)
target_compile_options(ip_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(ip src/main.cpp)
target_link_libraries(ip PRIVATE ip_core)

enable_testing()
add_executable(ip_smoke tests/smoke.cpp)
target_link_libraries(ip_smoke PRIVATE ip_core)
add_test(NAME smoke COMMAND ip_smoke)
