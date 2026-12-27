cmake_minimum_required(VERSION 3.16)

project(orbbec_intrinsics_test)

set(CMAKE_CXX_STANDARD 17)

find_package(OrbbecSDK REQUIRED)

add_executable(
    orbbec_intrinsics_test
    orbbec_intrinsics_test.cpp
)

target_link_libraries(
    orbbec_intrinsics_test
    PRIVATE
    ob::OrbbecSDK
)