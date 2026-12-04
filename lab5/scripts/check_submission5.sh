#!/usr/bin/env bash
# 实验五提交自检脚本。在你的仓库 nlp-fall2026-lab5 的根目录运行：
#   bash scripts/check_submission5.sh               # 全部检查（含 pytest，约 1.5 分钟）
#   bash scripts/check_submission5.sh --skip-tests  # 跳过 pytest
# 输出中 [FAIL]（红色）必须修复；[WARN]（黄色）请确认是否合理；[ OK ]（绿色）为通过。
# 检查项与实验手册"硬性要求""提交物目录结构""规范要求"一一对应；助教会用课程仓库中的版本复查。
set -u

SKIP_TESTS=0
[ "${1:-}" = "--skip-tests" ] && SKIP_TESTS=1

if [ -t 1 ]; then R=$'\e[31m'; Y=$'\e[33m'; G=$'\e[32m'; B=$'\e[1m'; N=$'\e[0m'; else R= Y= G= B= N=; fi
NFAIL=0; NWARN=0
ok()   { echo "${G}[ OK ]${N} $*"; }
warn() { echo "${Y}[WARN]${N} $*"; NWARN=$((NWARN + 1)); }
fail() { echo "${R}[FAIL]${N} $*"; NFAIL=$((NFAIL + 1)); }
section() { echo; echo "${B}== $*${N}"; }

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
  fail "当前目录不是 Git 仓库"; exit 1
fi
cd "$(git rev-parse --show-toplevel)"
# core.quotepath=off：中文文件名原样输出（否则会被转义成 "\346..."，匹配不上）
TRACKED=$(git -c core.quotepath=off ls-files)
# 用实验环境中的 Python 3（python 可能是 Python 2 或不存在）
PY=""
for c in python python3; do
  if command -v "$c" >/dev/null && "$c" -c "import sys; sys.exit(sys.version_info < (3, 8))" 2>/dev/null; then PY=$(command -v "$c"); break; fi
done

# ---------------------------------------------------------------- 1. Git
section "1. Git 仓库"
NCOMMIT=$(git rev-list --count HEAD 2>/dev/null || echo 0)
if [ "$NCOMMIT" -ge 6 ]; then ok "共 $NCOMMIT 次提交"; else fail "只有 $NCOMMIT 次提交，至少需要 6 次有意义的提交"; fi
# commit message 规范：<类型>: <描述>，类型为小写英文单词，可带 (范围)
BAD=$(git log --format=%s | grep -cvE '^(Merge |Revert )|^[a-z]+(\([^)]+\))?!?: .+' || true)
if [ "$BAD" -eq 0 ]; then ok "commit message 均符合 <类型>: <描述>"
else warn "$BAD 条 commit message 不符合 <类型>: <描述>，例如："; git log --format='       %h %s' | grep -vE '^ +[0-9a-f]+ ((Merge |Revert )|[a-z]+(\([^)]+\))?!?: .+)' | head -3; fi
if git remote -v | grep -q .; then ok "已配置远程仓库：$(git remote get-url origin 2>/dev/null || git remote | head -1)"
else warn "没有配置远程仓库（git remote add origin https://gitee.com/<用户名>/nlp-fall2026-lab5.git）"; fi
if [ -n "$(git status --porcelain)" ]; then warn "工作区有未提交的修改（助教以最后一次 push 为准）"; else ok "工作区干净"; fi

# ---------------------------------------------------------------- 2. 目录结构
section "2. 目录结构"
for f in README.md .gitignore configs/lab5.yaml nmt/model.py nmt/train.py nmt/decode.py nmt/translate.py nmt/viz.py \
         results/scores.tsv report/report.tex report/refs.bib report/report.pdf; do
  if echo "$TRACKED" | grep -qxF "$f"; then ok "$f"; else fail "缺少 $f（或未 git add）"; fi
done
for d in tests results/logs results/configs results/hyp figures; do
  if echo "$TRACKED" | grep -q "^$d/"; then ok "$d/"; else fail "缺少 $d/ 或其中没有已提交的文件"; fi
done
if grep -qE '姓名|学号' README.md 2>/dev/null; then ok "README.md 中写了姓名 / 学号"; else warn "README.md 中没有找到“姓名”“学号”"; fi
if grep -qE 'nmt\.train|nmt\.translate' README.md 2>/dev/null; then ok "README.md 中有复现命令"; else warn "README.md 中没有找到复现命令（python -m nmt.train / nmt.translate）"; fi

# ---------------------------------------------------------------- 3. 不应提交的文件
section "3. 不应提交的文件"
check_absent() {  # $1 = 说明，$2 = grep -E 模式
  local hits; hits=$(echo "$TRACKED" | grep -E "$2" || true)
  if [ -z "$hits" ]; then ok "无$1"; else fail "提交了$1："; echo "$hits" | head -5 | sed 's/^/       /'; fi
}
check_absent "数据（data/）" '^data(/|$)'
check_absent "训练输出（runs/）" '^runs/'
check_absent " SwanLab 本地日志（swanlog/）" '^swanlog/'
check_absent "模型检查点（*.pt / *.pth / *.bin）" '\.(pt|pth|bin|safetensors)$'
check_absent " numpy 数组（*.npy）" '\.npy$'
check_absent " __pycache__ / *.pyc / .DS_Store" '(__pycache__/|\.pyc$|\.DS_Store$|\.pytest_cache/)'
check_absent " LaTeX 中间产物" '\.(aux|toc|out|lof|lot|bbl|blg|fls|fdb_latexmk|synctex\.gz|xdv|nav|snm)$|^report/.*\.log$'
BIG=$(git ls-files -z | xargs -0 -r du -k 2>/dev/null | awk '$1 > 5120 {print $2 " (" int($1/1024) " MB)"}')
if [ -z "$BIG" ]; then ok "无 5MB 以上的文件"; else fail "有 5MB 以上的文件："; echo "$BIG" | sed 's/^/       /'; fi
for p in data runs/x logs/x swanlog/x x.pt report/x.aux; do
  if git check-ignore -q --no-index "$p"; then :; else fail ".gitignore 没有忽略 ${p%/x}"; fi
done
git check-ignore -q --no-index data && git check-ignore -q --no-index runs/x && git check-ignore -q --no-index x.pt && ok ".gitignore 忽略了 data、runs/、*.pt 等"
for p in results/logs/x.log results/hyp/x.hyp figures/x.png report/report.pdf; do
  if git check-ignore -q --no-index "$p"; then fail ".gitignore 误忽略了必须提交的 ${p%/x*}（如 logs/ 应写成 /logs/）"; fi
done

# ---------------------------------------------------------------- 3.5 SwanLab
section "3.5 SwanLab（个人空间 / 项目 lab05）"
# README 中要有 SwanLab 项目链接；configs/lab5.yaml 中的 swanlab.group 必须是学号，每个训练保存的 config.json 中的 group 应与之一致
SWURL=$(grep -oE 'swanlab\.cn/@[A-Za-z0-9_.-]+/lab05' README.md 2>/dev/null | grep -vE '@(zhangsan|yangtianlin)/' | head -1)
if [ -n "$SWURL" ]; then ok "README.md 中有 SwanLab 项目链接：https://$SWURL"
else fail "README.md 中没有 SwanLab 项目链接（形如 https://swanlab.cn/@<你的用户名>/lab05）"; fi
if [ -z "$PY" ]; then SWCHK="FAIL 找不到 Python 3.8+，请先激活实验环境（conda activate ...）后再运行本脚本"; else
SWCHK=$("$PY" - <<'PY' 2>&1
import glob, json, re
try:
    import yaml
    sw = (yaml.safe_load(open("configs/lab5.yaml", encoding="utf-8")) or {}).get("swanlab") or {}
    assert isinstance(sw, dict), "swanlab 段的格式不对"
except Exception as e:
    print(f"FAIL 读取 configs/lab5.yaml 失败：{e}"); raise SystemExit
g = sw.get("group")
if g is None or not re.fullmatch(r"\d{6,}", str(g)):
    print(f"FAIL configs/lab5.yaml 的 swanlab.group 应为你的学号（当前为 {g!r}）")
else:
    print(f"OK swanlab.group = {g}")
if sw.get("project") != "lab05":
    print(f"FAIL configs/lab5.yaml 的 swanlab.project 应为 lab05（当前为 {sw.get('project')!r}）")
if sw.get("workspace") not in (None, ""):
    print(f"WARN configs/lab5.yaml 的 swanlab.workspace 为 {sw.get('workspace')!r}；学生实验应记在自己的个人空间（留空）")
for f in sorted(glob.glob("results/configs/*.json")):
    try:
        c = json.load(open(f, encoding="utf-8"))
    except Exception:
        print(f"WARN {f} 不是合法的 JSON"); continue
    if not isinstance(c, dict) or not isinstance(c.get("swanlab") or {}, dict):
        print(f"WARN {f} 不是 runs/<名称>/config.json 的格式"); continue
    cg = (c.get("swanlab") or {}).get("group")
    mode = (c.get("swanlab") or {}).get("mode")
    if g is not None and str(cg) != str(g):
        print(f"WARN {f} 中的 swanlab.group 为 {cg!r}，与学号 {g} 不一致（这个实验可能没有记在你名下）")
    if mode in ("disabled", "local"):
        print(f"WARN {f} 的 swanlab.mode 为 {mode}，这个实验没有上传到 SwanLab")
PY
)
fi
# 其它输出（如 Python 报错）一律算作未通过，避免检查没有真正运行却显示通过
while IFS= read -r line; do
  case "$line" in OK*) ok "${line#OK }";; FAIL*) fail "${line#FAIL }";; WARN*) warn "${line#WARN }";; "") ;; *) fail "SwanLab 配置检查出错：$line";; esac
done <<< "$SWCHK"

# ---------------------------------------------------------------- 4. 实验结果
section "4. 实验结果（results/）"
NLOG=$(echo "$TRACKED" | grep -cE '^results/logs/.*\.log$' || true)
if [ "$NLOG" -ge 3 ]; then ok "results/logs/ 中有 $NLOG 个训练日志"; else fail "results/logs/ 中只有 $NLOG 个 .log，至少需要 3 个（基线 + 两组对比）"; fi
for log in $(echo "$TRACKED" | grep -E '^results/logs/.*\.log$'); do
  grep -q '^\[valid\]' "$log" || warn "$log 中没有 [valid] 行，可能不是完整的训练日志"
done
NCFG=$(echo "$TRACKED" | grep -cE '^results/configs/.*\.json$' || true)
if [ "$NCFG" -ge 3 ]; then ok "results/configs/ 中有 $NCFG 个 config.json"; else fail "results/configs/ 中只有 $NCFG 个 .json，每个训练都要把 runs/<名称>/config.json 复制为 results/configs/<名称>.json"; fi
HEADER=$'model\tckpt\tbeam\tlen_penalty\tBLEU\tchrF\tBP\tratio\tseconds'
if [ -f results/scores.tsv ]; then
  if [ "$(head -1 results/scores.tsv | tr -d '\r')" = "$HEADER" ]; then ok "scores.tsv 表头正确"
  else fail "scores.tsv 表头应为（Tab 分隔）：$(echo "$HEADER" | tr '\t' ' ')"; fi
  NROW=$(($(grep -cv '^\s*$' results/scores.tsv) - 1))
  # 必做的评测（去掉重复的设置）：题一 1 + 题二 2 + 题三 (a)3 + (b) 新的 α 3 个 + frozen（α=2.0）1 + (c) base_best、small3M 2 = 12 行
  if [ "$NROW" -ge 12 ]; then ok "scores.tsv 中有 $NROW 条评测结果"; else warn "scores.tsv 中只有 $NROW 条评测结果，题一到题三的必做设置约 12 条"; fi
  BADROW=$(awk -F'\t' 'NR > 1 && NF > 0 && NF != 9' results/scores.tsv | wc -l)
  [ "$BADROW" -eq 0 ] || fail "scores.tsv 中有 $BADROW 行不是 9 列"
fi
NHYP=0
for hyp in $(echo "$TRACKED" | grep -E '^results/hyp/.*\.hyp$'); do
  NHYP=$((NHYP + 1)); n=$(wc -l < "$hyp")
  [ "$n" -eq 2000 ] || fail "$hyp 有 $n 行，newstest2019 应为 2000 行"
done
if [ "$NHYP" -ge 10 ]; then ok "results/hyp/ 中有 $NHYP 个译文文件"; else warn "results/hyp/ 中只有 $NHYP 个 .hyp，scores.tsv 中的每条结果都应有对应的译文"; fi

# ---------------------------------------------------------------- 5. 图
section "5. 图（figures/）"
for f in curve_lab5.png curve_ablation.png; do
  if echo "$TRACKED" | grep -qxF "figures/$f"; then ok "figures/$f"; else fail "缺少 figures/$f"; fi
done
NATT=$(echo "$TRACKED" | grep -ciE '^figures/.*attn.*\.png$' || true)
if [ "$NATT" -ge 4 ]; then ok "figures/ 中有 $NATT 张注意力热力图"; else fail "figures/ 中只有 $NATT 张文件名含 attn 的 png；题四需要 3 句的头平均热力图 + 至少 1 张单头图"; fi
# 每句话一个输出目录（如 figures/attn_cat/），直接放在 figures/ 下的按文件名计
NSENT=$(echo "$TRACKED" | grep -iE '^figures/.*attn.*\.png$' | sed -E 's#^(figures/[^/]+)/.*#\1#' | sort -u | wc -l)
[ "$NSENT" -ge 3 ] || warn "注意力图只分布在 $NSENT 个目录 / 文件中；题四要求 3 个句子（建议每句一个目录，如 figures/attn_cat/）"
NOTPNG=$(echo "$TRACKED" | grep -E '^figures/' | grep -viE '\.png$' || true)
[ -z "$NOTPNG" ] || warn "figures/ 中有非 png 文件：$(echo $NOTPNG)"

# ---------------------------------------------------------------- 6. 代码
section "6. 代码"
# 检查的是已 git add 的内容（git show :<文件>），没有提交的修改助教拿不到
gitcat() { git show ":$1" 2>/dev/null; }
if gitcat nmt/viz.py | grep -q -- '--avg-heads'; then ok "nmt/viz.py 支持 --avg-heads（题四 a）"; else fail "nmt/viz.py 中没有 --avg-heads 参数（题四 a）"; fi
# 扩展的命名约定见实验手册题五：A 新增 tests/test_kv_cache.py，并给解码函数加 use_cache 参数；
# B 在 nmt/decode.py 中新增 sample_decode()，并给 nmt/translate.py 加 --top-k / --top-p / --temperature
EXT_A=0; EXT_B=0
if echo "$TRACKED" | grep -qx 'tests/test_kv_cache.py' && gitcat nmt/decode.py | grep -q 'use_cache'; then EXT_A=1; fi
if gitcat nmt/decode.py | grep -q 'def sample_decode' && gitcat nmt/translate.py | grep -qE -- '--top-p|--top-k'; then EXT_B=1; fi
if [ $EXT_A -eq 1 ] && [ $EXT_B -eq 1 ]; then ok "编程扩展：A（KV cache）+ B（采样解码）"
elif [ $EXT_A -eq 1 ]; then ok "编程扩展：A（KV cache）"
elif [ $EXT_B -eq 1 ]; then ok "编程扩展：B（采样解码）"
else fail "没有找到编程扩展（A：tests/test_kv_cache.py + nmt/decode.py 中的 use_cache；B：nmt/decode.py 中的 sample_decode + nmt/translate.py 中的 --top-k / --top-p）"; fi
if [ $EXT_B -eq 1 ] && ! echo "$TRACKED" | grep -q '^results/sampling/'; then warn "扩展 B 的采样结果应放在 results/sampling/"; fi
if grep -q 'raise NotImplementedError' nmt/*.py 2>/dev/null; then warn "nmt/ 中还有 raise NotImplementedError"; fi
if [ "$SKIP_TESTS" -eq 1 ]; then warn "跳过了 pytest（--skip-tests）"
elif [ -z "$PY" ]; then fail "找不到 Python 3.8+，无法运行测试（请先激活实验环境）"
elif ! "$PY" -c "import pytest" 2>/dev/null; then warn "当前环境没有 pytest，无法运行测试"
else
  echo "       运行 pytest tests -q ……"
  if OUT=$("$PY" -m pytest tests -q -p no:cacheprovider 2>&1); then ok "pytest：$(echo "$OUT" | tail -1)"
  else fail "pytest 未全部通过："; echo "$OUT" | tail -5 | sed 's/^/       /'; fi
fi

# ---------------------------------------------------------------- 7. 报告
section "7. 报告（report/）"
if [ -f report/report.tex ]; then
  grep -q '张三\|2026xxxxxx' report/report.tex && fail "report.tex 中还有模板里的示例姓名 / 学号（张三 / 2026xxxxxx）"
  # 去掉注释行与宏定义（\fig 的定义跨多行，整块删除）
  BODY=$(grep -v '^\s*%' report/report.tex | sed '/newcommand{\\fig}/,/end{figure}}/d' | grep -vE 'newcommand|DeclareRobustCommand')
  NTODO=$(echo "$BODY" | grep -o 'TODO' | wc -l)
  [ "$NTODO" -eq 0 ] && ok "report.tex 中没有遗留的 TODO" || fail "report.tex 中还有 $NTODO 处 TODO"
  NFIG=$(echo "$BODY" | grep -oE '\\begin\{figure\}|\\fig\{' | wc -l); NREF=$(echo "$BODY" | grep -o '\\ref{' | wc -l)
  [ "$NFIG" -ge 4 ] && ok "报告中有 $NFIG 个图" || warn "报告中只有 $NFIG 个图（figure 环境或 \\fig），题一至题四至少需要 4 个"
  [ "$NREF" -ge "$NFIG" ] && ok "正文中有 $NREF 处 \\ref" || warn "\\ref 的数量（$NREF）少于图的数量（$NFIG），图表是否都在正文中引用了？"
  grep -qiE '提示词|prompt' report/report.tex || warn "报告中没有找到 AI 工具使用说明（附录：提示词）；没有使用请写明“未使用”"
fi
if [ -f report/report.pdf ] && [ -f report/report.tex ]; then
  if [ report/report.pdf -ot report/report.tex ]; then warn "report.pdf 比 report.tex 旧，请重新编译"; else ok "report.pdf 是最新的"; fi
fi

# ---------------------------------------------------------------- 汇总
echo
if [ "$NFAIL" -eq 0 ]; then echo "${G}${B}全部必需项通过${N}（$NWARN 条警告）"
else echo "${R}${B}$NFAIL 项未通过${N}，$NWARN 条警告。请修复所有 [FAIL] 后再提交。"; fi
exit $(( NFAIL > 0 ))
