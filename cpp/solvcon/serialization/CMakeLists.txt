# Copyright (c) 2024, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

cmake_minimum_required(VERSION 4.0.1)

set(SOLVCON_SERIALIZATION_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/XmlDocument.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/pymod/serialization_pymod.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/SerializableItem.hpp
    CACHE FILEPATH "" FORCE)

set(SOLVCON_SERIALIZATION_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/XmlDocument.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/SerializableItem.cpp
    CACHE FILEPATH "" FORCE)

set(SOLVCON_SERIALIZATION_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/pymod/wrap_XmlDocument.cpp
    ${SOLVCON_SERIALIZATION_HEADERS}
    ${SOLVCON_SERIALIZATION_SOURCES}
    CACHE FILEPATH "" FORCE)

# vim: set ff=unix fenc=utf8 nobomb et sw=4 ts=4 sts=4:
