#!/bin/bash
# Starts the model: ./mac/server.sh MODEL_DIR [1.5bit|2bit] [llama-server options]
# Then open http://127.0.0.1:8080 in a browser, run mac/chat.py, or point any OpenAI-style program at http://127.0.0.1:8080/v1
# CONTEXT=65536 gives a longer conversation, GUESS=off turns guess-ahead off.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:?usage: ./mac/server.sh MODEL_DIR [1.5bit|2bit] [options]}
shift
if [ "$1" = 1.5bit ] || [ "$1" = 2bit ]; then BUILD=$1; shift; fi
FILES=("$DIR"/${BUILD:-*}/*-band-*-00001-of-00002.gguf)
[ -f "${FILES[0]}" ] || { echo "no band model in $DIR${BUILD:+/$BUILD}"; exit 1; }
[ ${#FILES[@]} = 1 ] || { echo "both builds are there, choose one: ./mac/server.sh $DIR 2bit"; exit 1; }
[ -f "${FILES[0]/00001-of/00002-of}" ] || { echo "the word table ${FILES[0]/00001-of/00002-of} is missing"; exit 1; }
HELPER=$DIR/helper/dflash2-Qwen4-35B-A3B-bf16.gguf
EXTRA=()
if [ "${GUESS:-on}" = on ]; then
    if [ -f "$HELPER" ]; then
        EXTRA=(-md "$HELPER" -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0.6)
    else
        echo "guess-ahead is off: $HELPER was not downloaded"
    fi
fi
# -lm mmap -lzm on: the 11.5 GB word table stays on the SSD. --cache-ram 0: old conversations are not kept in memory (up to 8 GB otherwise)
exec "$HERE/llama.cpp/build/bin/llama-server" -m "${FILES[0]}" -ngl 99 -fa on -lm mmap -lzm on -np 1 --cache-ram 0 -c "${CONTEXT:-32768}" \
    --jinja --host 127.0.0.1 --port "${PORT:-8080}" --alias qwen4-35b-a3b-band "${EXTRA[@]}" "$@"
