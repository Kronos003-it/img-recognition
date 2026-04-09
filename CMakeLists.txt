cmake_minimum_required(VERSION 3.10)
project(ImageRecognition)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

if(APPLE)
    include_directories("/opt/homebrew/opt/libomp/include" "/usr/local/opt/libomp/include")
    link_directories("/opt/homebrew/opt/libomp/lib" "/usr/local/opt/libomp/lib")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp")
else()
    find_package(OpenMP REQUIRED)
endif()

add_executable(algo4 main.cpp)

target_include_directories(algo4 PRIVATE ${OpenCV_INCLUDE_DIRS})

if(APPLE)
    target_link_libraries(algo4 ${OpenCV_LIBS} -lomp)
else()
    target_link_libraries(algo4 ${OpenCV_LIBS} OpenMP::OpenMP_CXX)
endif()