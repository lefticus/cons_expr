include(CheckCXXCompilerFlag)

# Applies -ftrivial-auto-var-init=<mode> to the given INTERFACE target.
#
# mode:
#   OFF / ""      - do nothing, use the compiler's default behavior
#   uninitialized - explicitly request the default (no initialization)
#   pattern       - fill uninitialized automatic variables with a repeating
#                   non-zero byte pattern (makes reliance on garbage obvious)
#   zero          - zero-initialize trivial automatic variables
#
# Running the test suite with both `pattern` and `zero` is a cheap way to
# detect code that accidentally relies on the value of an uninitialized
# automatic variable: if behavior differs between the two, something is
# reading indeterminate memory.
function(cons_expr_enable_trivial_auto_var_init target mode)
  if(NOT mode OR mode STREQUAL "OFF")
    return()
  endif()

  set(valid_modes uninitialized pattern zero)
  if(NOT mode IN_LIST valid_modes)
    message(FATAL_ERROR "Invalid trivial auto var init mode '${mode}'. Valid values: OFF;${valid_modes}")
  endif()

  if(MSVC)
    message(WARNING "Trivial auto var init mode '${mode}' requested, but it is not supported for MSVC; ignoring")
    return()
  endif()

  set(flag "-ftrivial-auto-var-init=${mode}")
  string(MAKE_C_IDENTIFIER "HAS_TRIVIAL_AUTO_VAR_INIT_${mode}" check_var)
  check_cxx_compiler_flag("${flag}" ${check_var})

  if(NOT ${check_var})
    message(FATAL_ERROR "Compiler ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} does not support ${flag}"
                        " (requires GCC >= 12 or Clang >= 16)")
  endif()

  message(STATUS "*** Trivial auto var init enabled: ${flag}")
  target_compile_options(${target} INTERFACE ${flag})
endfunction()
