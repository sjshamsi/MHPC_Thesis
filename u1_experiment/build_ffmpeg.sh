#!/usr/bin/env bash
# One-time build of ffmpeg with libx264 on Ulysses, for Walrus's validation videos
# (trainer.video_validation). Ulysses has no ffmpeg, and without it the run crashes at
# the first rollout validation (job 19586462).
# Adapted from the user's Leonardo build script. Differences:
#   - gnu8 module instead of gcc/12.2.0 (the newest stable GCC here);
#   - no -march flags: the login node is Sandy Bridge and the compute nodes may differ,
#     and x264 picks its SIMD kernels at run time anyway;
#   - no OpenCL or LTO in x264 (not needed, faster build);
#   - the binary is linked into ~/.local/bin, which is on the PATH of our Slurm jobs.

set -euo pipefail

OPT=$HOME/.local/opt
NASM_VER=3.02
FFMPEG_VER=${FFMPEG_VER:-9.0.1}
JOBS=8

NASM_PREFIX="$OPT/nasm-${NASM_VER}"
X264_PREFIX="$OPT/x264"
FFMPEG_PREFIX="$OPT/ffmpeg-${FFMPEG_VER}"

mkdir -p "$NASM_PREFIX"/{source,build} "$X264_PREFIX"/{source,build} "$FFMPEG_PREFIX"/{source,build}

module purge
module load gnu8/8.3.0
gcc --version | head -1

FLAGS="-O3"

if [ ! -x "$NASM_PREFIX/bin/nasm" ]; then
  curl -fL "https://www.nasm.us/pub/nasm/releasebuilds/${NASM_VER}/nasm-${NASM_VER}.tar.gz" \
    | tar xz -C "$NASM_PREFIX/source" --strip-components=1
  cd "$NASM_PREFIX/build"
  "$NASM_PREFIX/source/configure" --prefix="$NASM_PREFIX" CFLAGS="$FLAGS"
  make -j"$JOBS"
  make install
fi
export PATH="$NASM_PREFIX/bin:$PATH"

if [ ! -f "$X264_PREFIX/lib/libx264.a" ]; then
  if [ ! -d "$X264_PREFIX/source/.git" ]; then
    git clone --depth 1 https://code.videolan.org/videolan/x264.git "$X264_PREFIX/source"
  fi
  cd "$X264_PREFIX/build"
  "$X264_PREFIX/source/configure" \
    --prefix="$X264_PREFIX" \
    --enable-static --disable-shared \
    --disable-opencl \
    --extra-cflags="$FLAGS"
  make -j"$JOBS"
  make install
fi

if [ ! -x "$FFMPEG_PREFIX/bin/ffmpeg" ]; then
  curl -fL "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VER}.tar.bz2" \
    | tar xj -C "$FFMPEG_PREFIX/source" --strip-components=1
  cd "$FFMPEG_PREFIX/build"
  PKG_CONFIG_PATH="$X264_PREFIX/lib/pkgconfig" "$FFMPEG_PREFIX/source/configure" \
    --prefix="$FFMPEG_PREFIX" \
    --pkg-config-flags="--static" \
    --extra-cflags="-I$X264_PREFIX/include $FLAGS" \
    --extra-ldflags="-L$X264_PREFIX/lib" \
    --extra-libs="-lpthread -lm" \
    --enable-gpl \
    --enable-libx264 \
    --enable-hardcoded-tables \
    --disable-shared --enable-static \
    --disable-doc --disable-debug --disable-ffplay
  make -j"$JOBS"
  make install
fi

mkdir -p "$HOME/.local/bin"
ln -sf "$FFMPEG_PREFIX/bin/ffmpeg" "$HOME/.local/bin/ffmpeg"
"$HOME/.local/bin/ffmpeg" -hide_banner -version | head -1
"$HOME/.local/bin/ffmpeg" -hide_banner -encoders | grep libx264
echo "ffmpeg ready at $HOME/.local/bin/ffmpeg"
