#!/bin/bash
# Use after running prepare.py. Pass the Strata/engine source directory as argument.
set -eu
eng=${1:-engine}
src=$eng/src/kernels/cpu
base="-std=c++2a -O3 -DNDEBUG -DSTRATA_Q6K_EXPERTS=1 -I$eng/include -I$src -pthread"
isa="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma"
mkdir -p build
compile() {
  file=$1
  shift
  o=build/$(basename "$file" .cpp).o
  if [ ! -e "$o" ] || [ "$file" -nt "$o" ]; then
    echo "Building $file"
    g++ $base "$@" -c "$file" -o "$o"
  fi
}
for name in v0 v1 v2; do compile build/$name.cpp $isa; done
compile "$src/expert_layout.cpp"
compile "$src/hadamard.cpp"
compile "$src/q2_avx2.cpp" -DSTRATA_AVXVNNI=0 -mavx2 -mfma -mf16c
compile "$src/q2_avx1.cpp" -msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c
refs="build/expert_layout.o build/hadamard.o build/q2_avx1.o build/q2_avx2.o"
for test in expert_multi_test expert_parity; do
  compile "$src/$test.cpp"
  g++ -pthread build/$test.o build/v2.o $refs -o build/$test
done
compile "$src/pool.cpp"
if [ -f runner.cpp ]; then
  compile runner.cpp
  for n in 0 1 2; do
    g++ -pthread build/runner.o build/v$n.o build/pool.o $refs -o build/run$n
  done
fi
bash verify_guard.sh "$eng"
g++ -pthread build/runner.o build/confirm/final2.o build/pool.o $refs -o build/final2
