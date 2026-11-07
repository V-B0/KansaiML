add_library(kansai_backend_cpu STATIC
  src/Ops.cpp
  src/FixedGemm.cpp
  src/Fused.cpp
  src/Cast.cpp
  src/Quant.cpp
  src/KQuant.cpp
  src/KQuantize.cpp
  src/LlmOps.cpp
  src/Parallel.cpp
  src/TrainOps.cpp
)
target_include_directories(kansai_backend_cpu PUBLIC include)

# SME (Apple M4 and later) for the fixed-order products: one file built for it, called only where the chip has it.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64" OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-march=armv8.6-a+sme")
  check_cxx_source_compiles("#include <arm_sme.h>
__arm_new(\"za\") __arm_locally_streaming void f() { svzero_za(); }
int main() { return 0; }" KANSAI_COMPILER_HAS_SME)
  unset(CMAKE_REQUIRED_FLAGS)
  if(KANSAI_COMPILER_HAS_SME)
    target_sources(kansai_backend_cpu PRIVATE src/FixedGemmSme.cpp)
    set_source_files_properties(src/FixedGemmSme.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.6-a+sme")
    target_compile_definitions(kansai_backend_cpu PRIVATE KANSAI_HAS_SME)
  endif()
endif()
target_compile_features(kansai_backend_cpu PUBLIC cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(kansai_backend_cpu PUBLIC Threads::Threads)

if(KANSAI_APPLE)
  find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
  target_link_libraries(kansai_backend_cpu PUBLIC ${ACCELERATE_FRAMEWORK})
  target_compile_definitions(kansai_backend_cpu PUBLIC KANSAI_USE_ACCELERATE)
else()
  # OpenBLAS (or another CBLAS) for matrix products; without one, plain loops that are correct but slow.
  set(BLA_VENDOR OpenBLAS)
  find_package(BLAS)
  find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
  if(BLAS_FOUND AND CBLAS_INCLUDE_DIR)
    target_link_libraries(kansai_backend_cpu PUBLIC ${BLAS_LIBRARIES})
    target_include_directories(kansai_backend_cpu PRIVATE ${CBLAS_INCLUDE_DIR})
    target_compile_definitions(kansai_backend_cpu PUBLIC KANSAI_USE_CBLAS)
    message(STATUS "Kansai: matrix products through ${BLAS_LIBRARIES}")
  else()
    message(WARNING "Kansai: no OpenBLAS found (apt install libopenblas-dev); matrix products use plain loops and will be slow")
  endif()
endif()
# The quantizer must round every operation on its own, so its bytes are the same on any machine (KQuantize.cpp).
set_source_files_properties(src/KQuantize.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
