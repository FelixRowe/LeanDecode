#!/bin/bash
set -eu
eng=${1:-engine}
src=$eng/src/kernels/cpu
base="-std=c++2a -O3 -DNDEBUG -DSTRATA_Q6K_EXPERTS=1 -I$eng/include -I$src -pthread"
isa="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma"
mkdir -p build/confirm
for n in 0 2; do
  cp build/v$n.cpp build/confirm/expert.cpp
  g++ $base $isa -c build/confirm/expert.cpp -o build/confirm/ref$n.o
  cp build/guarded.cpp build/confirm/expert.cpp
  flag=''
  if [ "$n" = 2 ]; then flag=-DSTRATA_BUILD_Q2_FIXED40=1;fi
  g++ $base $isa $flag -c build/confirm/expert.cpp -o build/confirm/final$n.o
  sha256sum build/confirm/ref$n.o build/confirm/final$n.o
  cmp build/confirm/ref$n.o build/confirm/final$n.o
  echo "v$n object matches"
done
