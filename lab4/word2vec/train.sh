#!/usr/bin/env bash
# 实验四路线 A：下载/编译 Google word2vec，训练 skip-gram + 负采样词向量。
#
# 在 lab4 目录下执行（Windows 用 MSYS2 的 MSYS 环境，或 WSL）：
#   pacman -S --needed git gcc make   # 首次运行前安装
#   bash word2vec/train.sh
# 可用环境变量覆盖超参数，例如：
#   WINDOW=2 RUN_NAME=w2 bash word2vec/train.sh
#   SIZE=100 RUN_NAME=d100 bash word2vec/train.sh
set -euo pipefail

LAB4_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$LAB4_DIR"

CORPUS="${CORPUS:-data/corpus.txt}"
OUTPUT="${OUTPUT:-output/sg_w5.txt}"
RUN_NAME="${RUN_NAME:-baseline}"
SIZE="${SIZE:-200}"
WINDOW="${WINDOW:-5}"
NEGATIVE="${NEGATIVE:-5}"
SAMPLE="${SAMPLE:-1e-4}"
MIN_COUNT="${MIN_COUNT:-5}"
ITER="${ITER:-5}"
THREADS="${THREADS:-8}"

W2V_COMMIT="${W2V_COMMIT:-20c129a}"
SRC_DIR="${SRC_DIR:-third_party/word2vec}"
SRC_URL="${SRC_URL:-https://github.com/tmikolov/word2vec.git}"

RESULTS_DIR="word2vec/results"
LOG="${RESULTS_DIR}/train_log_${RUN_NAME}.txt"
META="${RESULTS_DIR}/train_meta_${RUN_NAME}.txt"

if [ ! -f "$CORPUS" ]; then
    echo "找不到训练语料：$CORPUS" >&2
    echo "请先运行：python word2vec/preprocess.py" >&2
    exit 1
fi

mkdir -p "$RESULTS_DIR" "$(dirname "$OUTPUT")"

# ---------- 1. 获取官方源码（固定 commit） ----------
if ! command -v git >/dev/null 2>&1; then
    echo "找不到 git。请在 MSYS 中执行：pacman -S --needed git gcc make" >&2
    exit 1
fi
if [ ! -d "$SRC_DIR/.git" ]; then
    mkdir -p "$(dirname "$SRC_DIR")"
    echo "克隆 word2vec：$SRC_URL"
    git clone "$SRC_URL" "$SRC_DIR"
fi
git -C "$SRC_DIR" fetch --all --tags --quiet
git -C "$SRC_DIR" checkout --quiet "$W2V_COMMIT"
COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD)"
echo "使用 word2vec commit：$COMMIT"

# ---------- 2. 编译 ----------
BIN_BASE="$SRC_DIR/word2vec"
resolve_bin() {
    if [ -f "${BIN_BASE}.exe" ]; then
        BIN="${BIN_BASE}.exe"
    else
        BIN="$BIN_BASE"
    fi
}
resolve_bin

if [ ! -f "$BIN" ]; then
    MAKE_CMD=""
    if command -v make >/dev/null 2>&1; then
        MAKE_CMD="make"
    elif command -v mingw32-make >/dev/null 2>&1; then
        MAKE_CMD="mingw32-make"
    fi
    if [ -n "$MAKE_CMD" ]; then
        "$MAKE_CMD" -C "$SRC_DIR" clean >/dev/null 2>&1 || true
        "$MAKE_CMD" -C "$SRC_DIR" || true
        resolve_bin
    fi
fi

if [ ! -f "$BIN" ]; then
    if ! command -v gcc >/dev/null 2>&1; then
        echo "找不到 gcc/make。请在 MSYS 中执行：pacman -S --needed git gcc make" >&2
        exit 1
    fi
    echo "make 未生成可执行文件，改用 gcc 直接编译"
    gcc "$SRC_DIR/word2vec.c" -o "$BIN_BASE" -lm -pthread -O3 -march=native \
        -Wall -funroll-loops -Wno-unused-result \
        || gcc "$SRC_DIR/word2vec.c" -o "$BIN_BASE" -lm -pthread -O3 \
            -Wall -funroll-loops -Wno-unused-result
    resolve_bin
fi

if [ ! -f "$BIN" ]; then
    echo "编译失败，未找到可执行文件：$BIN_BASE(.exe)" >&2
    exit 1
fi

# ---------- 3. 训练 ----------
START_TIME="$(date '+%Y-%m-%d %H:%M:%S')"
START_SECONDS="$(date +%s)"

echo "开始训练：$(basename "$OUTPUT")"
set -o pipefail
"$BIN" \
    -train "$CORPUS" \
    -output "$OUTPUT" \
    -cbow 0 \
    -size "$SIZE" \
    -window "$WINDOW" \
    -negative "$NEGATIVE" \
    -hs 0 \
    -sample "$SAMPLE" \
    -min-count "$MIN_COUNT" \
    -iter "$ITER" \
    -threads "$THREADS" \
    -binary 0 2>&1 | tee "$LOG"

END_TIME="$(date '+%Y-%m-%d %H:%M:%S')"
END_SECONDS="$(date +%s)"
ELAPSED="$((END_SECONDS - START_SECONDS))"

# ---------- 4. 记录训练元信息（报告需要） ----------
{
    echo "# 训练元信息"
    echo "run=$RUN_NAME"
    echo "commit=$COMMIT"
    echo "corpus=$CORPUS"
    echo "output=$OUTPUT"
    echo "size=$SIZE"
    echo "window=$WINDOW"
    echo "negative=$NEGATIVE"
    echo "sample=$SAMPLE"
    echo "min_count=$MIN_COUNT"
    echo "iter=$ITER"
    echo "threads=$THREADS"
    echo "start=$START_TIME"
    echo "end=$END_TIME"
    echo "seconds=$ELAPSED"
    echo "uname=$(uname -srm 2>/dev/null || echo unknown)"
    echo "nproc=$(nproc 2>/dev/null || echo unknown)"
} > "$META"

echo "训练完成：$OUTPUT"
echo "耗时：${ELAPSED}s"
echo "训练日志：$LOG"
echo "元信息：$META"
echo "评测：python word2vec/evaluate.py --label $RUN_NAME"
