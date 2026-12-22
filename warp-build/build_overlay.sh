#!/bin/bash
# Ultra-fast (<2s) overlay JAR + optional native C++20 AVX2/AVX-512 JNI builder
# Produces a self-contained runnable COATJAVA runtime in $OUT_DIR based on stock 10.0.7 JARs
# with all git-modified/added Java classes compiled and overlaid cleanly (manifest-preserving).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_CJ="${BASE_CJ:-/cvmfs/oasis.opensciencegrid.org/jlab/hallb/clas12/sw/noarch/coatjava/10.0.7}"
OUT_DIR="${1:-/work/clas12b/users/pbarham/warp_speed_20261222/coatjava-cpu/runtime-warp}"
JAVA_HOME="${JAVA_HOME:-/cvmfs/oasis.opensciencegrid.org/jlab/hallb/clas12/sw/almalinux9-gcc11/local/jdk/21.0.13.1p2}"
JAVAC="$JAVA_HOME/bin/javac"
JAR="$JAVA_HOME/bin/jar"

mkdir -p "$OUT_DIR/lib/clas" "$OUT_DIR/lib/services" "$OUT_DIR/lib/utils" "$OUT_DIR/lib/native" "$OUT_DIR/bin" "$OUT_DIR/etc"
# Symlink static assets & unmodified jars; copy only jars we patch
for sub in bin etc; do
    rm -rf "$OUT_DIR/$sub"
    ln -s "$BASE_CJ/$sub" "$OUT_DIR/$sub"
done
for d in clas services utils; do
    for f in "$BASE_CJ/lib/$d"/*.jar; do
        bn="$(basename "$f")"
        ln -sf "$f" "$OUT_DIR/lib/$d/$bn"
    done
done

# Detect changed/added Java files relative to 10.0.7 tag (committed + uncommitted)
cd "$REPO_ROOT"
CHANGED_JAVA=$(
    { git diff --name-only 10.0.7 -- '*.java'; git ls-files --others --exclude-standard -- '*.java'; } \
    | sort -u | while read -r p; do [ -f "$p" ] && echo "$p"; done
)

if [ -z "$CHANGED_JAVA" ]; then
    echo "[build_overlay] No changed Java files relative to 10.0.7."
    exit 0
fi

TMP_CLASSES="$OUT_DIR/.build_classes"
rm -rf "$TMP_CLASSES"
mkdir -p "$TMP_CLASSES"

# Map module path -> target jar
jar_for_file() {
    case "$1" in
        common-tools/*) echo "lib/clas/coat-libs-10.0.7-SNAPSHOT.jar" ;;
        reconstruction/dc/*) echo "lib/services/clas12detector-dc-1.0-SNAPSHOT.jar" ;;
        reconstruction/cvt/*) echo "lib/services/clas12detector-cvt-1.0-SNAPSHOT.jar" ;;
        reconstruction/mltn/*) echo "lib/services/clas12detector-mltn-1.0-SNAPSHOT.jar" ;;
        reconstruction/tof/*) echo "lib/services/clas12detector-tof-1.0-SNAPSHOT.jar" ;;
        reconstruction/ec/*) echo "lib/services/clas12detector-ec-1.0-SNAPSHOT.jar" ;;
        reconstruction/eb/*) echo "lib/services/clas12detector-eb-1.0-SNAPSHOT.jar" ;;
        reconstruction/htcc/*) echo "lib/services/clas12detector-htcc-1.0-SNAPSHOT.jar" ;;
        reconstruction/cnd/*) echo "lib/services/clas12detector-cnd-1.0-SNAPSHOT.jar" ;;
        reconstruction/band/*) echo "lib/services/clas12detector-band-1.0-SNAPSHOT.jar" ;;
        reconstruction/fmt/*) echo "lib/services/clas12detector-fmt-1.0-SNAPSHOT.jar" ;;
        reconstruction/rich/*) echo "lib/services/clas12detector-rich-1.0-SNAPSHOT.jar" ;;
        reconstruction/mc/*) echo "lib/services/clas12detector-mc-1.0-SNAPSHOT.jar" ;;
        *) echo "UNKNOWN" ;;
    esac
}

# Group files by target JAR
declare -A JAR_FILES
while IFS= read -r f; do
    j=$(jar_for_file "$f")
    if [ "$j" = "UNKNOWN" ]; then
        echo "ERROR: Unknown JAR mapping for $f" >&2
        exit 1
    fi
    JAR_FILES["$j"]+=" $f"
done <<< "$CHANGED_JAVA"

CP="$BASE_CJ/lib/clas/*:$BASE_CJ/lib/services/*:$BASE_CJ/lib/utils/*"

# Compile coat-libs first so downstream services see any new methods/classes in coat-libs
ORDER=()
if [ -n "${JAR_FILES[lib/clas/coat-libs-10.0.7-SNAPSHOT.jar]:-}" ]; then
    ORDER+=("lib/clas/coat-libs-10.0.7-SNAPSHOT.jar")
fi
for j in "${!JAR_FILES[@]}"; do
    [ "$j" = "lib/clas/coat-libs-10.0.7-SNAPSHOT.jar" ] && continue
    ORDER+=("$j")
done

EXTRA_CP=""
for j in "${ORDER[@]}"; do
    sub_out="$TMP_CLASSES/$(echo "$j" | tr '/.' '__')"
    mkdir -p "$sub_out"
    files=(${JAR_FILES[$j]})
    echo "[build_overlay] Compiling ${#files[@]} file(s) -> $j"
    "$JAVAC" --release 11 -Xlint:none -cp "${EXTRA_CP}${CP}" -d "$sub_out" "${files[@]}"
    rm -f "$OUT_DIR/$j"
    cp "$BASE_CJ/$j" "$OUT_DIR/$j"
    chmod u+w "$OUT_DIR/$j"
    "$JAR" uf "$OUT_DIR/$j" -C "$sub_out" .
    EXTRA_CP="$OUT_DIR/$j:${EXTRA_CP}"
done

# Optional native C++20 JNI build if warp-native/Makefile or C++ sources exist
if [ -x "$REPO_ROOT/warp-native/build_native.sh" ]; then
    echo "[build_overlay] Building native JNI library..."
    JAVA_HOME="$JAVA_HOME" "$REPO_ROOT/warp-native/build_native.sh" "$OUT_DIR/lib/native"
fi

echo "[build_overlay] SUCCESS -> $OUT_DIR"
