cmake_minimum_required(VERSION 3.14)
project(mnist-fann CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(FANN REQUIRED IMPORTED_TARGET fann)

add_library(mnist STATIC src/mnist.cpp)
target_include_directories(mnist PUBLIC src)
target_link_libraries(mnist PUBLIC PkgConfig::FANN)
target_compile_options(mnist PUBLIC -Wall -Wextra)

add_executable(mnist_train src/train.cpp)
target_link_libraries(mnist_train PRIVATE mnist)

add_executable(mnist_predict src/predict.cpp)
target_include_directories(mnist_predict SYSTEM PRIVATE third_party)
target_link_libraries(mnist_predict PRIVATE mnist)

add_executable(mnist_grid src/grid.cpp)
target_include_directories(mnist_grid SYSTEM PRIVATE third_party)
target_link_libraries(mnist_grid PRIVATE mnist)

find_package(OpenCV QUIET COMPONENTS core imgproc highgui videoio)
if(OpenCV_FOUND)
    add_executable(mnist_camera src/camera.cpp)
    target_include_directories(mnist_camera SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(mnist_camera PRIVATE mnist ${OpenCV_LIBS})
    message(STATUS "OpenCV ${OpenCV_VERSION} found: building mnist_camera")
else()
    message(STATUS "OpenCV not found: skipping mnist_camera")
endif()
