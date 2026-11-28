#!/bin/sh
# get_cifar10.sh — download CIFAR-10 (the binary version) into data/ (gitignored)
# and verify checksums. Usage: sh scripts/get_cifar10.sh [DIR]   (default: data)
#
# Source: https://www.cs.toronto.edu/~kriz/cifar.html (Krizhevsky 2009). The
# archive's MD5 is the one published there; after extraction every batch is
# checked against a SHA-256 too. The result is DIR/cifar-10-batches-bin/
# (data_batch_1..5.bin, test_batch.bin), which NeuroMZ reads directly
# (nmz_dataset_load_cifar10; `neuromz train cifar10`). About 163 MB; the
# server is slow, so this can take a while. On Windows use get_cifar10.ps1
# or `cmake --build build --target data-cifar10`.
set -eu
DIR=${1:-data}
URL=https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
MD5=c32a1d4ab5d03f1284b67883e8d87530

mkdir -p "$DIR"

sha_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

md5_of() {
    if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1
    else md5 -q "$1"; fi # macOS
}

fetch() { # fetch URL OUT
    if command -v curl >/dev/null 2>&1; then curl -fSL --retry 2 -o "$2" "$1"
    else wget -O "$2" "$1"; fi
}

check_all() { # 0 if every batch is there with its sum
    while read -r name sha; do
        [ -n "$name" ] || continue
        f="$DIR/cifar-10-batches-bin/$name"
        [ -f "$f" ] && [ "$(sha_of "$f")" = "$sha" ] || return 1
    done <<'EOF'
data_batch_1.bin cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5
data_batch_2.bin a591ca11fa1708a91ee40f54b3da4784ccd871ecf2137de63f51ada8b3fa57ed
data_batch_3.bin bbe8596564c0f86427f876058170b84dac6670ddf06d79402899d93ceea26f67
data_batch_4.bin 014e562d6e23c72197cc727519169a60359f5eccd8945ad5a09d710285ff4e48
data_batch_5.bin 755304fc0b379caeae8c14f0dac912fbc7d6cd469eb67a1029a08a39453a9add
test_batch.bin 8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b
EOF
}

if check_all; then
    echo "ok      $DIR/cifar-10-batches-bin (already present)"
    exit 0
fi
tgz="$DIR/cifar-10-binary.tar.gz"
if [ ! -f "$tgz" ] || [ "$(md5_of "$tgz")" != "$MD5" ]; then
    rm -f "$tgz"
    echo "fetch   $URL"
    fetch "$URL" "$tgz.part"
    mv "$tgz.part" "$tgz"
fi
got=$(md5_of "$tgz")
if [ "$got" != "$MD5" ]; then
    echo "error: checksum mismatch for cifar-10-binary.tar.gz: got $got, expected $MD5" >&2
    rm -f "$tgz"
    exit 1
fi
echo "verify  cifar-10-binary.tar.gz md5 $got"
tar -xzf "$tgz" -C "$DIR"
if ! check_all; then
    echo "error: an extracted batch does not have its SHA-256" >&2
    exit 1
fi
rm -f "$tgz"
echo "CIFAR-10 is ready in $DIR/cifar-10-batches-bin/"
