#!/usr/bin/env bash
# Rebuild the reduced-precision division library with the TPC toolchain in the Gaudi image.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
cd "$build"
inc=${TPC_INCLUDE_DIR:-/usr/lib/habanatools/include}
cc=${TPC_COMPILER_PATH:-/usr/bin/tpc-clang}
for kind in bf hf g1; do
    arch=gaudi2
    flags=()
    if [[ "$kind" == hf ]]; then flags=(-DHALF); fi
    if [[ "$kind" == g1 ]]; then arch=gaudi; fi
    "$cc" -Wall -Werror -march="$arch" -O2 "${flags[@]}" -I"$inc" "$here/reduced_division.c" -c -o "$kind.o"
    objcopy -I binary -O elf64-x86-64 -B i386:x86-64 "$kind.o" "$kind.link.o"
done
"${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -Wl,-z,noexecstack -I"$inc" "$here/reduced_division_glue.cpp" \
    bf.link.o hf.link.o g1.link.o -o libdiv_tpc.so
cp libdiv_tpc.so "$here/.libdiv_tpc.so.$$"
mv -f "$here/.libdiv_tpc.so.$$" "$here/libdiv_tpc.so"
sha256sum "$here/libdiv_tpc.so"
