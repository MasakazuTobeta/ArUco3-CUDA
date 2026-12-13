# SPDX-License-Identifier: Apache-2.0

function(compare_generated format output committed)
  execute_process(
    COMMAND "${DICTGEN}" --dictionary "${DICTIONARY}" --format "${format}" --output "${output}"
    RESULT_VARIABLE generate_result
    OUTPUT_QUIET)
  if(NOT generate_result EQUAL 0)
    message(FATAL_ERROR "dictgen failed to run: ${generate_result}")
  endif()

  file(SHA256 "${output}" generated_hash)
  file(SHA256 "${committed}" committed_hash)
  if(NOT generated_hash STREQUAL committed_hash)
    message(FATAL_ERROR
      "generated output for ${committed} does not match the committed content\n"
      "  generated: ${generated_hash}\n"
      "  committed: ${committed_hash}")
  endif()
  message(STATUS "generated output matches ${committed}: ${committed_hash}")
endfunction()

if(DICTIONARY STREQUAL "DICT_APRILTAG_36h11")
  get_filename_component(committed_dir "${COMMITTED}" DIRECTORY)
  compare_generated(table-wrapper "${GENERATED}" "${COMMITTED}")
  compare_generated(codewords "${GENERATED}.inc" "${committed_dir}/dict_apriltag_36h11_codes.inc")
else()
  compare_generated(standalone "${GENERATED}" "${COMMITTED}")
endif()
