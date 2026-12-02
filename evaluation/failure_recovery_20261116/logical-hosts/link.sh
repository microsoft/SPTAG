#!/bin/sh
# Inside a private build container, with product source and configured CMake tree.
set -eu
cd "$1"
src=Test/failure_recovery/FailureRecoveryCases.cpp
# Restore the normal entry point after either a successful or failed build.
# A second invocation must not append a second copy of the probe.
test "$(grep -c '^int main(' "$src")" -eq 1
backup="$src.logical-hosts-original"
ln "$src" "$backup"
trap 'mv -f "$backup" "$src"; touch "$src"' EXIT
sed 's/^int main(/int fixture_main(/' "$backup" > "$src.logical-hosts-new"
mv "$src.logical-hosts-new" "$src"
cat "$2/probe.inc" >> "$src"
cmake --build "$3" --target FailureRecoveryCases -j2
cp "$4/FailureRecoveryCases" "$2/probe"
