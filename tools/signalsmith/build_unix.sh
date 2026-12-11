#!/bin/sh
# Builds signalsmith_stretch (UVR's Signalsmith engine) on macOS or Linux and puts it in the root of
# the tree, beside rubberband. Needs a C++ compiler: the Xcode command line tools on macOS
# (xcode-select --install), g++ or clang++ on Linux.
#
# NOT YET RUN ON A MAC (3 December 2026): written on Windows, where the same source builds with
# Visual Studio. Until this has been run once, UVR on macOS and Linux uses Rubber Band and says so.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
CXX="${CXX:-c++}"
"$CXX" -std=c++17 -O2 -I "$HERE/src" -I "$HERE/src/linear/include" "$HERE/signalsmith_stretch.cpp" -o "$HERE/../../signalsmith_stretch"
"$HERE/../../signalsmith_stretch" --version
