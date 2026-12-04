llvm_canonicalize_cmake_booleans(BUILD_FAT_LIBROCKCOMPILER)
# Static library target, enabled only when building static libs
if(BUILD_FAT_LIBROCKCOMPILER)
  # Search ROCM_PATH first so the Windows HIP SDK (e.g. C:/opt/rocm) is honored;
  # /opt/rocm stays as the Linux fallback.
  find_package(ROCmCMakeBuildTools 0.8 REQUIRED PATHS "${ROCM_PATH}" /opt/rocm)
  include(GNUInstallDirs)
  include(ROCMInstallTargets)
  include(ROCMCreatePackage)

  set(ROCMCHECKS_WARN_TOOLCHAIN_VAR OFF)
  set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")

  string(TOLOWER ${CMAKE_PROJECT_NAME} CMAKE_PROJECT_NAME_LOWER)
  set(PACKAGE_NAME ${CMAKE_PROJECT_NAME_LOWER})

  set(LIBRARY_NAME rockCompiler)

  # The fat-library package must ship rocmlirTriton's own public headers so
  # downstream consumers (MIGraphX) can resolve rocmlir_INCLUDE_DIR.
  # This is deliberately independent of LLVM_INSTALL_TOOLCHAIN_ONLY, which is
  # forced ON in cmake/triton.cmake solely to stop the in-tree LLVM/MLIR from
  # installing its own toolchain and exporting MLIRTargets.
  option(ROCMLIR_INSTALL_PACKAGE_HEADERS
         "Install rocmlirTriton public headers as part of the fat-library package" ON)

  include(librockcompiler_deps.cmake)

  # lldELF (Driver.cpp) calls llvm::InitializeAllTargets / TargetInfos /
  # TargetMCs / AsmPrinters / AsmParsers, which expand over every target in
  # LLVM_TARGETS_TO_BUILD (e.g. X86;AMDGPU). Ensure every enabled target's
  # libraries are bundled whenever built.
  foreach(_target IN LISTS LLVM_TARGETS_TO_BUILD)
    foreach(_comp CodeGen AsmParser Disassembler Desc Info Utils)
      if(TARGET LLVM${_target}${_comp})
        list(APPEND __mlir_libs LLVM${_target}${_comp})
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES __mlir_libs)

  set(__rocmlir_targets ${__rocmlir_libs})
  # Capture the LLVM/MLIR member target names before the Linux branch below
  # rewrites __mlir_libs into archive file paths. The fat-library archive step
  # bundles these members but must also depend on them: members that are not in
  # rocMLIR's own link closure (e.g. LLVMX86*, MLIRFuncInlinerExtension) are
  # otherwise unordered relative to llvm-ar and may not be built when it runs.
  set(__mlir_targets ${__mlir_libs})

  # Static libraries on Windows have a 4GB size limit. The Debug version of the FAT library
  # exceeds that limit significantly. Therefore, the change is to expose CMake's INTERFACE
  # library instead as an interface to clients. Underneath, on Linux, the single monolithic
  # library is delivered (as it was before). However, we deliver a series of smaller static
  # libraries on Windows due to the size limit mentioned.
  # The client interface has not changed and is OS agnostic. Both MIOpen and MIGraphX do not
  # need to modify their CMake code to find the rocMLIR package and build with it.
  add_library(${LIBRARY_NAME} INTERFACE)

  if (WIN32)
    # Members are installed by file path below, so ordering must be explicit.
    add_dependencies(${LIBRARY_NAME} ${__rocmlir_targets} ${__mlir_targets})

    foreach(__library ${__mlir_libs})
      list(APPEND __mlir_libraries ${LLVM_LIBRARY_DIR}/${__library}.lib)
      target_link_libraries(${LIBRARY_NAME}
          INTERFACE
              $<BUILD_INTERFACE:${__library}>
              $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/lib/llvm/${__library}.lib>)
    endforeach()

    foreach(__library ${__rocmlir_libs})
      list(APPEND __rocmlir_libraries ${ROCMLIR_LIB_DIR}/${__library}.lib)
      target_link_libraries(${LIBRARY_NAME}
          INTERFACE
              $<BUILD_INTERFACE:${__library}>
              $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/lib/${__library}.lib>)
    endforeach()

    target_link_libraries(${LIBRARY_NAME}
        INTERFACE
            $<BUILD_INTERFACE:dlfcn>
            $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/lib/dlfcn.lib>)

    # TRITON_LIBS only contains OBJECT libs, which are already embedded into rocMLIR libs
    # Link only static libraries produced by Triton (may be needed in future)
    # TODO: Cleanup if not used for some time
    get_property(__triton_libs GLOBAL PROPERTY TRITON_LIBS)
    foreach(__library ${__triton_libs})
      if(TARGET ${__library})
        get_target_property(__target_type ${__library} TYPE)
      else()
        set(__target_type "")
      endif()

      if(__target_type STREQUAL "STATIC_LIBRARY")
        add_dependencies(${LIBRARY_NAME} ${__library})
        list(APPEND __triton_libraries $<TARGET_FILE:${__library}>)
        target_link_libraries(${LIBRARY_NAME}
            INTERFACE
                $<BUILD_INTERFACE:${__library}>
                $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/lib/llvm/${__library}.lib>)
      endif()
      unset(__target_type)
    endforeach()

    rocm_install(FILES ${__mlir_libraries}
            DESTINATION lib/llvm)

    rocm_install(FILES ${__rocmlir_libraries}
            DESTINATION lib)

    rocm_install(FILES $<TARGET_FILE:dlfcn>
            DESTINATION lib)

    rocm_install(FILES ${__triton_libraries}
            DESTINATION lib/llvm)

    # triton_amd_codegen is a DLL on Windows, so it belongs in the bin directory.
    rocm_install(FILES ${ROCMLIR_TRITON_AMD_CODEGEN_LIBRARY}
            DESTINATION ${CMAKE_INSTALL_BINDIR})

    unset(__rocmlir_libraries)
    unset(__mlir_libraries)
    unset(__triton_libs)
    unset(__triton_libraries)

    # Linux compatibility custom target
    add_custom_target(lib${LIBRARY_NAME} ALL DEPENDS ${LIBRARY_NAME})

  else()

    set(__library_name ${CMAKE_STATIC_LIBRARY_PREFIX}${LIBRARY_NAME})
    set(full_output_path ${ROCMLIR_LIB_DIR}/${__library_name}${CMAKE_STATIC_LIBRARY_SUFFIX})
    set(mri_file ${CMAKE_CURRENT_BINARY_DIR}/${LIBRARY_NAME}.mri)

    # Get the proper path to all these libraries
    list(TRANSFORM __rocmlir_libs PREPEND "${ROCMLIR_LIB_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}")
    list(TRANSFORM __rocmlir_libs APPEND ${CMAKE_STATIC_LIBRARY_SUFFIX})
    list(TRANSFORM __mlir_libs PREPEND "${LLVM_LIBRARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}")
    list(TRANSFORM __mlir_libs APPEND ${CMAKE_STATIC_LIBRARY_SUFFIX})

    # Step one: construct mri file.
    add_custom_command(OUTPUT ${mri_file}
                       COMMAND echo "create ${full_output_path}" > ${mri_file}
                       COMMAND for archive in ${__rocmlir_libs} ${__mlir_libs} \; do echo "addlib $$archive" >> ${mri_file} \; done
                       COMMAND echo "save" >> ${mri_file}
                       COMMAND echo "end" >> ${mri_file}
                       DEPENDS ${__rocmlir_targets} ${__mlir_targets})

    # Step two: use mri file to generate the fat library.
    add_custom_command(OUTPUT ${full_output_path}
                       COMMAND ${CMAKE_AR} -M < ${mri_file}
                       DEPENDS ${mri_file})

    add_custom_target(__generate_fat_library DEPENDS ${full_output_path})
    add_dependencies(${LIBRARY_NAME} __generate_fat_library)

    target_link_libraries(${LIBRARY_NAME}
        INTERFACE
            $<BUILD_INTERFACE:${full_output_path}>
            $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/lib/${__library_name}${CMAKE_STATIC_LIBRARY_SUFFIX}>)

    rocm_install(FILES ${full_output_path}
            DESTINATION lib)
    rocm_install(FILES ${ROCMLIR_TRITON_AMD_CODEGEN_LIBRARY}
            DESTINATION ${CMAKE_INSTALL_LIBDIR})

    # Backward compatibility to provide `librockCompiler` build target.
    # INTERFACE libraries are not exposed as build targets.
    add_custom_target(${__library_name} ALL DEPENDS ${LIBRARY_NAME})

    unset(mri_file)
    unset(full_output_path)
    unset(__library_name)

  endif()

  # Install a target, i.e. ${package_name}::${component_name}, as part of
  # devel component and export it to be searchable by find_package().
  # The include directories are propagated to the downstream targets
  # that links to ${package_name}::${component_name}
  # Be default, include/${package_name} is added. If extra include directories
  # are needed, add them using the keyword EXTRA_INCLUDES.
  #
  # As an example, when CMAKE_INSTALL_PREFIX is set to /a/dummy/ and
  # CMAKE_BUILD_TYPE is set to CONFIG
  # The following files are generated and installed as a result of
  # cmake --install . --component ${component_name} --prefix /a/dummy
  # /a/dummy/lib/${package_name}/${component_name}.a
  # /a/dummy/lib/cmake/${package_name}/${package_name}-targets.cmake
  #   This file is autogenerated by install(EXPORT).
  #   It creates the imported library as a target that can be used by
  #   target_link_libraries()
  #   It also sets the INTERFACE_INCLUDE_DIRECTORIES property of the target
  # /a/dummy/lib/cmake/${package_name}/${package_name}-targets-release.cmake
  #   This file is autogenerated by install(EXPORT).
  #   It sets the location of the library as a property of the imported target
  # /a/dummy/lib/cmake/${package_name}/${package_name}-config.cmake
  #   This file is generated by rocm_export_targets and is searched
  #   and loaded by find_package(). It includes ${package_name}-targets.cmake.
  # /a/dummy/lib/cmake/${package_name}/${package_name}-config-version.cmake
  #   This file is autogenerated by rocm_export_targets and is used by
  #   find_package to implement a package version matching mechanism.
  #
  # rocm_export_targets() always writes its own config template from
  # scratch; it does not read cmake/${package_name}Config.cmake.in (that
  # file is a historical leftover -- nothing configure_file()s or
  # include()s it). Extra content, such as the triton_amd_codegen
  # location below, is instead folded in via rocm_export_targets()'s
  # INCLUDE parameter, which the config template unconditionally
  # include()s -- hence CONFIG_INCLUDES here.
  function(export_target package_name lib_name)
    cmake_parse_arguments(ARG "" "" "EXTRA_INCLUDES;CONFIG_INCLUDES" ${ARGN})

    # Install ${component_name} to ${CMAKE_INSTALL_PREFIX}/lib/${package_name}/
    # and group it into the ${export-set}
    # The INTERFACE_INCLUDE_DIRECTORIES will be set as the property of the exported library
    # so that when consumer libraries (Rock) link in ${COMPONENT_NAME}, ${INCLUDE_DIR} is
    # automatically propagated to the consumer library's include_dirs

    # Call install() instead of rocm_install() here in order to install
    # header files in a subdirectory.
    install(TARGETS ${lib_name}
      EXPORT ${package_name}-targets
      ARCHIVE DESTINATION lib
      COMPONENT devel
      INCLUDES DESTINATION include/${package_name} ${ARG_EXTRA_INCLUDES}
    )

    # Generate package config and version file
    rocm_export_targets(
      NAMESPACE ${CMAKE_PROJECT_NAME}::
      NAME ${package_name}
      TARGETS ${package_name}
      COMPATIBILITY AnyNewerVersion
      INCLUDE ${ARG_CONFIG_INCLUDES}
      )

  endfunction()

  if (ROCMLIR_INSTALL_PACKAGE_HEADERS)
    rocm_install(DIRECTORY
      ${PROJECT_SOURCE_DIR}/mlir/include/mlir
      ${PROJECT_SOURCE_DIR}/mlir/include/mlir-c
      DESTINATION include/${PACKAGE_NAME}
      FILES_MATCHING
      PATTERN "*.def"
      PATTERN "*.h"
      PATTERN "*.inc"
      PATTERN "*.td"
      PATTERN "LICENSE.TXT"
    )

    rocm_install(DIRECTORY ${MLIR_INCLUDE_DIRS}
      DESTINATION include/${PACKAGE_NAME}/external
      FILES_MATCHING
      PATTERN "*.def"
      PATTERN "*.h"
      PATTERN "*.gen"
      PATTERN "*.inc"
      PATTERN "*.td"
      PATTERN "CMakeFiles" EXCLUDE
      PATTERN "config.h" EXCLUDE
    )

    rocm_install(DIRECTORY ${PROJECT_BINARY_DIR}/mlir/include
      DESTINATION include/${PACKAGE_NAME}/build
      FILES_MATCHING
      PATTERN "*.def"
      PATTERN "*.h"
      PATTERN "*.gen"
      PATTERN "*.inc"
      PATTERN "*.td"
      PATTERN "CMakeFiles" EXCLUDE
      PATTERN "config.h" EXCLUDE
    )

    set(extra_include_dir include/${PACKAGE_NAME}/external/include)
  endif()

  # Tell package consumers where triton_amd_codegen is installed. The value is
  # substituted into rocMLIRConfig.cmake.in (relative to the package prefix),
  # and the configured result is folded into the installed rocmlir-config.cmake
  # via export_target()'s CONFIG_INCLUDES (see export_target() above).
  get_filename_component(TRITON_AMD_CODEGEN_LIBNAME "${ROCMLIR_TRITON_AMD_CODEGEN_LIBRARY}" NAME)
  if(WIN32)
    set(TRITON_AMD_CODEGEN_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")
  else()
    set(TRITON_AMD_CODEGEN_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}")
  endif()

  set(TRITON_AMD_CODEGEN_CONFIG_FILE
      "${CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}-triton-amd-codegen.cmake")
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/rocMLIRConfig.cmake.in"
    "${TRITON_AMD_CODEGEN_CONFIG_FILE}"
    @ONLY)

  # Install ${LIBRARY_NAME} as component of ${PACKAGE_NAME}
  # and export it to be searchable by find_package()
  export_target(${PACKAGE_NAME} # package name
    ${LIBRARY_NAME}             # library name
    EXTRA_INCLUDES              # extra include directories
    ${extra_include_dir}
    CONFIG_INCLUDES             # extra snippets folded into rocmlir-config.cmake
    ${TRITON_AMD_CODEGEN_CONFIG_FILE}
  )

  rocm_create_package(
    NAME ${CMAKE_PROJECT_NAME}
    DESCRIPTION "MLIR packages"
    MAINTAINER "ROCm Dev Support <rocm-dev.support@amd.com>"
    HEADER_ONLY
  )
endif()
