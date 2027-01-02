cmake_minimum_required(VERSION 3.22)
project(rag-lab VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(SQLite3 REQUIRED)
find_package(Threads REQUIRED)
find_package(Iconv REQUIRED)
find_package(CURL REQUIRED)
find_package(libzip CONFIG REQUIRED)
find_package(pugixml CONFIG REQUIRED)

if(TARGET SQLite3::SQLite3)
    set(RAG_SQLITE_TARGET SQLite3::SQLite3)
else()
    set(RAG_SQLITE_TARGET SQLite::SQLite3)
endif()

set(RAG_DEFAULT_MODEL_DIR "${CMAKE_SOURCE_DIR}/models/bge-small-en-v1.5"
    CACHE PATH "Default embedding model directory")
set(RAG_ORT_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime"
    CACHE PATH "ONNX Runtime installation")
set(RAG_FETCH_DEPS ON CACHE BOOL
    "Run scripts/fetch-deps.sh during configure")

# ==============================================================================
#                          Enabled tree-sitter grammars
# ==============================================================================
set(RAG_TS_LANGUAGES "c;cpp;python;pascal;luau;rust" CACHE STRING
    "Semicolon-separated tree-sitter grammars to fetch and build")
list(REMOVE_DUPLICATES RAG_TS_LANGUAGES)
if(NOT RAG_TS_LANGUAGES)
    message(FATAL_ERROR "RAG_TS_LANGUAGES must not be empty")
endif()

set(RAG_TS_TARGETS "")
set(RAG_TS_BINDING_DIRS "")
set(RAG_TS_DEFINITIONS "")
set(RAG_REQUIRED_THIRD_PARTY
    third_party/tree-sitter/lib/src/lib.c
    third_party/sqlite-vec/sqlite-vec.c
    third_party/CLI11/CLI/CLI.hpp
    third_party/nlohmann/nlohmann/json.hpp
    third_party/onnxruntime/include/onnxruntime_cxx_api.h)

foreach(language IN LISTS RAG_TS_LANGUAGES)
    string(TOLOWER "${language}" language)
    if(language STREQUAL "c")
        set(ts_dir "tree-sitter-c")
        set(ts_scanner "")
    elseif(language STREQUAL "cpp")
        set(ts_dir "tree-sitter-cpp")
        set(ts_scanner "scanner.c")
    elseif(language STREQUAL "python")
        set(ts_dir "tree-sitter-python")
        set(ts_scanner "scanner.c")
    elseif(language STREQUAL "pascal")
        set(ts_dir "tree-sitter-pascal")
        set(ts_scanner "")
    elseif(language STREQUAL "luau")
        set(ts_dir "tree-sitter-luau")
        set(ts_scanner "scanner.c")
    elseif(language STREQUAL "rust")
        set(ts_dir "tree-sitter-rust")
        set(ts_scanner "scanner.c")
    else()
        message(FATAL_ERROR "Unknown tree-sitter language: ${language}")
    endif()

    set(RAG_TS_DIR_${language} "third_party/${ts_dir}")
    set(RAG_TS_SCANNER_${language} "${ts_scanner}")
    list(APPEND RAG_TS_TARGETS "treesitter_${language}")
    list(APPEND RAG_TS_BINDING_DIRS
        "${CMAKE_SOURCE_DIR}/third_party/${ts_dir}/bindings")
    string(TOUPPER "${language}" upper_language)
    list(APPEND RAG_TS_DEFINITIONS "RAG_TS_LANG_${upper_language}=1")
    list(APPEND RAG_REQUIRED_THIRD_PARTY
        "third_party/${ts_dir}/src/parser.c")
    if(ts_scanner)
        list(APPEND RAG_REQUIRED_THIRD_PARTY
            "third_party/${ts_dir}/src/${ts_scanner}")
    endif()
endforeach()

# ==============================================================================
#           Fetch dependencies (before CMake verifies their presence)
# ==============================================================================
string(REPLACE ";" "," RAG_TS_LANGUAGES_ARG "${RAG_TS_LANGUAGES}")
if(RAG_FETCH_DEPS)
    find_program(BASH_PROGRAM bash REQUIRED)
    message(STATUS "Fetching dependencies for: ${RAG_TS_LANGUAGES_ARG}")
    execute_process(
        COMMAND "${BASH_PROGRAM}" "${CMAKE_SOURCE_DIR}/scripts/fetch-deps.sh"
                --languages "${RAG_TS_LANGUAGES_ARG}"
        RESULT_VARIABLE RAG_FETCH_RESULT)
    if(NOT RAG_FETCH_RESULT EQUAL 0)
        message(FATAL_ERROR
            "scripts/fetch-deps.sh failed with exit code ${RAG_FETCH_RESULT}")
    endif()
endif()

foreach(required IN LISTS RAG_REQUIRED_THIRD_PARTY)
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/${required}")
        message(FATAL_ERROR
            "Missing ${required}.\n"
            "Run scripts/fetch-deps.sh --languages ${RAG_TS_LANGUAGES_ARG}, "
            "or configure with -DRAG_FETCH_DEPS=ON.")
    endif()
endforeach()

# ==============================================================================
#                             Third-party C targets
# ==============================================================================
add_library(tree_sitter STATIC third_party/tree-sitter/lib/src/lib.c)
target_include_directories(tree_sitter
    PUBLIC third_party/tree-sitter/include
    PRIVATE third_party/tree-sitter/lib/src)

foreach(language IN LISTS RAG_TS_LANGUAGES)
    string(TOLOWER "${language}" language)
    set(dir_var "RAG_TS_DIR_${language}")
    set(scanner_var "RAG_TS_SCANNER_${language}")
    set(ts_dir "${${dir_var}}")
    set(ts_scanner "${${scanner_var}}")
    set(ts_sources "${CMAKE_SOURCE_DIR}/${ts_dir}/src/parser.c")
    if(ts_scanner)
        list(APPEND ts_sources
            "${CMAKE_SOURCE_DIR}/${ts_dir}/src/${ts_scanner}")
    endif()
    add_library(treesitter_${language} STATIC ${ts_sources})
    target_include_directories(treesitter_${language}
        PRIVATE "${CMAKE_SOURCE_DIR}/${ts_dir}/src")
endforeach()

add_library(sqlite_vec STATIC third_party/sqlite-vec/sqlite-vec.c)
target_compile_definitions(sqlite_vec PRIVATE SQLITE_CORE SQLITE_VEC_STATIC)
target_include_directories(sqlite_vec PRIVATE third_party/sqlite-vec)
target_link_libraries(sqlite_vec PUBLIC ${RAG_SQLITE_TARGET})

add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${RAG_ORT_DIR}/lib/libonnxruntime.so"
    IMPORTED_SONAME "libonnxruntime.so.1"
    INTERFACE_INCLUDE_DIRECTORIES "${RAG_ORT_DIR}/include")

# ==============================================================================
#                               Embedding support
# ==============================================================================
add_library(rag_embed STATIC
    src/tune/embedders/onnx_embedder.cpp
    src/tune/embedders/tokenizer.cpp
    src/util.cpp)

target_include_directories(rag_embed
    PUBLIC include
    PRIVATE third_party/nlohmann)

target_compile_options(rag_embed PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rag_embed PUBLIC onnxruntime Threads::Threads)
set_target_properties(rag_embed PROPERTIES
    BUILD_RPATH "${RAG_ORT_DIR}/lib"
    INSTALL_RPATH "${RAG_ORT_DIR}/lib")

# ==============================================================================
#                                    RAG core
# ==============================================================================
add_library(rag_core STATIC
    src/rag/config.cpp
    src/rag/encoding.cpp
    src/rag/source.cpp
    src/rag/indexer.cpp
    src/rag/search.cpp
    src/rag/eval.cpp
    src/rag/workspace.cpp
    src/rag/resolve.cpp
    src/tune/chunkers/chunker_registry.cpp
    src/tune/chunkers/markdown_chunker.cpp
    src/tune/chunkers/tree_sitter_chunker.cpp
    src/tune/extractors/docx_extractor.cpp
    src/tune/extractors/extractor_registry.cpp
    src/tune/stores/sqlite_store.cpp
    src/tune/indexing/inotify_watcher.cpp
    src/tune/query/classify.cpp
    src/tune/query/expand.cpp
    src/tune/query/subtokenize.cpp
    src/tune/retrieval/fusion.cpp
    src/tune/retrieval/weighting.cpp)

target_include_directories(rag_core
    PUBLIC include
    PRIVATE src
            ${RAG_TS_BINDING_DIRS}
            third_party/CLI11
            third_party/nlohmann
            third_party/sqlite-vec)

target_compile_definitions(rag_core
    PRIVATE RAG_DEFAULT_MODEL_DIR="${RAG_DEFAULT_MODEL_DIR}"
            SQLITE_CORE
            ${RAG_TS_DEFINITIONS})

target_compile_options(rag_core PRIVATE -Wall -Wextra -Wpedantic)

target_link_libraries(rag_core
    PUBLIC ${RAG_SQLITE_TARGET}
    PRIVATE rag_embed
            tree_sitter
            ${RAG_TS_TARGETS}
            sqlite_vec
            Threads::Threads
            Iconv::Iconv
            libzip::zip
            pugixml::pugixml)

set_target_properties(rag_core PROPERTIES
    BUILD_RPATH "${RAG_ORT_DIR}/lib"
    INSTALL_RPATH "${RAG_ORT_DIR}/lib")

# ==============================================================================
#                                      Apps
# ==============================================================================
add_executable(rag apps/rag/main.cpp)
target_include_directories(rag PRIVATE third_party/CLI11 third_party/nlohmann)
target_link_libraries(rag PRIVATE rag_core)
set_target_properties(rag PROPERTIES
    BUILD_RPATH "${RAG_ORT_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib")

add_library(grouper_core STATIC
    src/grouper/clustering.cpp
    src/grouper/input.cpp)
target_include_directories(grouper_core PUBLIC include)
target_compile_options(grouper_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(grouper apps/grouper/main.cpp)
target_include_directories(grouper PRIVATE third_party/CLI11 third_party/nlohmann)
target_compile_definitions(grouper PRIVATE
    GROUPER_DEFAULT_MODEL_DIR="${RAG_DEFAULT_MODEL_DIR}")
target_compile_options(grouper PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(grouper PRIVATE grouper_core rag_embed)
set_target_properties(grouper PROPERTIES
    BUILD_RPATH "${RAG_ORT_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib")

add_executable(rag_mcp apps/mcp/main.cpp)
target_include_directories(rag_mcp PRIVATE third_party/CLI11 third_party/nlohmann)
target_compile_options(rag_mcp PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rag_mcp PRIVATE rag_core)
set_target_properties(rag_mcp PROPERTIES
    OUTPUT_NAME rag-mcp
    BUILD_RPATH "${RAG_ORT_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib")

add_library(coverage_core STATIC src/coverage/coverage.cpp)
target_include_directories(coverage_core PUBLIC include)
target_compile_options(coverage_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(coverage_core PUBLIC rag_core)

add_executable(coverage apps/coverage/main.cpp)
target_include_directories(coverage PRIVATE third_party/CLI11 third_party/nlohmann)
target_compile_options(coverage PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(coverage PRIVATE coverage_core)
set_target_properties(coverage PROPERTIES
    BUILD_RPATH "${RAG_ORT_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib")

# ==============================================================================
#                     Q&A app: retrieval + Ollama generation
# ==============================================================================
add_executable(rag_ask apps/ask/main.cpp apps/ask/ollama.cpp)
target_include_directories(rag_ask PRIVATE
    apps/ask third_party/CLI11 third_party/nlohmann)
target_compile_options(rag_ask PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(rag_ask PRIVATE rag_core CURL::libcurl)
set_target_properties(rag_ask PROPERTIES
    OUTPUT_NAME rag-ask
    BUILD_RPATH "${RAG_ORT_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib")

# ==============================================================================
#                                     Tests                                     
# ==============================================================================
include(CTest)
if(BUILD_TESTING)
    add_executable(rag_tests tests/test_core.cpp)
    target_include_directories(rag_tests PRIVATE third_party/nlohmann)
    target_link_libraries(rag_tests PRIVATE rag_core coverage_core
        libzip::zip pugixml::pugixml)
    add_test(NAME rag_tests COMMAND rag_tests)
    set_tests_properties(rag_tests PROPERTIES
        ENVIRONMENT "RAG_MODEL_DIR=${RAG_DEFAULT_MODEL_DIR}")
    add_test(NAME rag_smoke
        COMMAND ${CMAKE_COMMAND} -E env
            RAG_MODEL_DIR=${RAG_DEFAULT_MODEL_DIR}
            ${CMAKE_SOURCE_DIR}/tests/smoke.sh $<TARGET_FILE:rag>
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME mcp_smoke
        COMMAND ${CMAKE_COMMAND} -E env
            RAG_MODEL_DIR=${RAG_DEFAULT_MODEL_DIR}
            python3 ${CMAKE_SOURCE_DIR}/tests/mcp_smoke.py
                $<TARGET_FILE:rag_mcp> $<TARGET_FILE:rag>
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME ask_smoke
        COMMAND ${CMAKE_COMMAND} -E env
            RAG_MODEL_DIR=${RAG_DEFAULT_MODEL_DIR}
            python3 ${CMAKE_SOURCE_DIR}/tests/ask_smoke.py
                $<TARGET_FILE:rag_ask> $<TARGET_FILE:rag>
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME watch_smoke
        COMMAND ${CMAKE_COMMAND} -E env
            RAG_MODEL_DIR=${RAG_DEFAULT_MODEL_DIR}
            ${CMAKE_SOURCE_DIR}/tests/watch_smoke.sh $<TARGET_FILE:rag>
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

install(TARGETS rag grouper coverage rag_mcp rag_ask RUNTIME DESTINATION bin)
install(DIRECTORY "${RAG_ORT_DIR}/lib/" DESTINATION lib
        USE_SOURCE_PERMISSIONS)
