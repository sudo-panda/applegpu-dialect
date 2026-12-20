add_mlir_conversion_library(MLIRAppleGPUExpandSubgroupReduce
  ExpandSubgroupReduce.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/applegpu/Conversion/ExpandSubgroupReduce

  DEPENDS
  MLIRAppleGPUConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRGPUDialect
  MLIRGPUTransforms
  MLIRIR
  MLIRPass
  MLIRTransformUtils
  )
