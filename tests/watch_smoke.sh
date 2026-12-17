#!/usr/bin/env bash
set -euo pipefail

RAG="${1:?usage: watch_smoke.sh /path/to/rag}"
TMP="$(mktemp -d)"
PID=""

cleanup() {
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
        kill -INT "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
    rm -rf "$TMP"
}
trap cleanup EXIT

mkdir -p "$TMP/src"
printf 'int alpha_marker() { return 1; }\n' > "$TMP/src/a.cpp"

MODEL_ARGS=()
if [[ -n "${RAG_MODEL_DIR:-}" ]]; then
    MODEL_ARGS=(--model-dir "$RAG_MODEL_DIR")
fi

"$RAG" watch "$TMP" --db "$TMP/index.db" --debounce-ms 100 \
    "${MODEL_ARGS[@]}" > "$TMP/watch.log" 2>&1 &
PID=$!

# Wait for the initial index.
for _ in $(seq 1 100); do
    if "$RAG" stats --db "$TMP/index.db" >/dev/null 2>&1; then
        files="$("$RAG" stats --db "$TMP/index.db" |
            awk '/^files:/ {print $2}')"
        [[ "${files:-0}" -ge 1 ]] && break
    fi
    sleep 0.1
done

# New directory + file must be watched automatically.
mkdir -p "$TMP/src/sub"
printf 'int beta_marker() { return 2; }\n' > "$TMP/src/sub/b.cpp"

found=0
for _ in $(seq 1 100); do
    if "$RAG" search beta_marker --db "$TMP/index.db" --mode bm25 \
        --json "${MODEL_ARGS[@]}" 2>/dev/null |
        grep -q 'src/sub/b.cpp'; then
        found=1
        break
    fi
    sleep 0.1
done

if [[ "$found" != 1 ]]; then
    echo "watch did not index the new file" >&2
    cat "$TMP/watch.log" >&2
    exit 1
fi

kill -INT "$PID"
wait "$PID" || true
PID=""
grep -q "inotify" "$TMP/watch.log"
echo "watch smoke test passed"
