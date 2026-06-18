#!/bin/bash
set -e
mkdir -p build bin
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
echo "Build complete!"
