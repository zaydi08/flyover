#!/bin/sh
# Build the small ffmpeg and ffprobe that ship inside the app: packaging/build_ffmpeg.sh OUTPUT_DIR
#
# Built from source rather than downloaded, so the license stays LGPL (no GPL parts), nothing
# can reach the network, and only what flyover.audio uses is included. It reads every format
# FFmpeg knows by itself, but can only write raw sound.
set -eu
TAG=n8.1.4
COMMIT=b591b1fc0f69af869a2462963b96ef8aeeb456b6
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
SRC=$(mktemp -d)
trap 'rm -rf "$SRC"' EXIT
git -c advice.detachedHead=false clone -q --depth 1 -b "$TAG" https://github.com/FFmpeg/FFmpeg "$SRC"
cd "$SRC"
test "$(git rev-parse HEAD)" = "$COMMIT" || { echo "FFmpeg $TAG is not the expected commit" >&2; exit 1; }
./configure --disable-autodetect --enable-zlib --disable-network --disable-doc --disable-debug --disable-ffplay --enable-small \
  --disable-encoders --disable-muxers --disable-filters --disable-protocols --disable-devices --disable-hwaccels \
  --enable-encoder=pcm_f32le,wrapped_avframe --enable-muxer=pcm_f32le,null --enable-protocol=file,pipe \
  --enable-filter=aresample,aformat,anull,atrim,scale,format,null,trim,select,showinfo ${FFMPEG_FLAGS:-} >/dev/null
make -j"$(getconf _NPROCESSORS_ONLN)" ffmpeg ffprobe >/dev/null
strip ffmpeg ffprobe
cp ffmpeg ffprobe "$OUT/"
cp COPYING.LGPLv2.1 "$OUT/FFMPEG-LICENSE.txt"
{ echo; echo "Source: https://github.com/FFmpeg/FFmpeg/tree/$COMMIT, built by packaging/build_ffmpeg.sh"; } >>"$OUT/FFMPEG-LICENSE.txt"
