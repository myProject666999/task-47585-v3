#!/usr/bin/env bash
# 一键运行 gradsync 的全部验收脚本，输出落到 results/run_all_<时间戳>.log。
#
# 用法：
#   bash scripts/run_all.sh                 # 完整流程（含 10 万步 soak 与双策略 bench）
#   QUICK=1 bash scripts/run_all.sh         # 快速：对拍用 quick 矩阵、soak 2 万步、只 bench cyclic
#   PYTHON=/path/to/python bash scripts/run_all.sh
#
# 脚本只负责运行与汇总；每个子脚本自身的退出码即判据（0=通过）。
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PY="${PYTHON:-python3}"
WORLD="${WORLD:-4}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG="results/run_all_${TS}.log"
mkdir -p results logs

run() {
  local name="$1"; shift
  echo ""
  echo "################################################################"
  echo "# [$name] $*"
  echo "################################################################"
  "$PY" "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "[$name] exit=$rc" | tee -a "$LOG"
  return "$rc"
}

FAIL=0
: > "$LOG"

# 1) 单元测试（W=1，快）
run "pytest" -m pytest tests/ || FAIL=1

# 2) 边界情况（空/小张量/单元素/共享别名/fp64/双策略跨进程逐位）
run "edge_cases" scripts/edge_cases.py --world "$WORLD" || FAIL=1

# 3) NaN/Inf 共识（error 全体报错 + skip 守恒不污染）
run "nan_check" scripts/nan_check.py --world "$WORLD" || FAIL=1

# 4) kill -9 故障退出（30s 内、明确错误）
run "kill_test" scripts/kill_test.py --world "$WORLD" || FAIL=1

# 5) 检查点保存/恢复逐位连续（跨进程重启）
run "checkpoint" scripts/checkpoint_check.py --world "$WORLD" || FAIL=1

# 6) 累计守恒对拍（核心交付物）
if [ "${QUICK:-0}" = "1" ]; then
  run "conservation_quick" scripts/conservation_check.py --quick --world "$WORLD" || FAIL=1
else
  run "conservation" scripts/conservation_check.py --world "$WORLD" || FAIL=1
fi

# 7) 合成回归 500 步 loss <= 5%
run "regression_linear" scripts/regression_check.py --task linear --world "$WORLD" || FAIL=1
if [ "${QUICK:-0}" != "1" ]; then
  run "regression_mlp" scripts/regression_check.py --task mlp --world "$WORLD" || FAIL=1
fi

# 8) 1 亿参数通信量/耗时/内存基准（配对完整同步）
run "bench_cyclic" scripts/bench_comm.py --policy cyclic --world "$WORLD" || FAIL=1
if [ "${QUICK:-0}" != "1" ]; then
  run "bench_fair_topk" scripts/bench_comm.py --policy fair_topk --world "$WORLD" || FAIL=1
fi

# 9) 10 万步内存平稳（QUICK 时 2 万步）
SOAK_STEPS="${SOAK_STEPS:-100000}"
[ "${QUICK:-0}" = "1" ] && SOAK_STEPS=20000
run "soak" scripts/soak_100k.py --steps "$SOAK_STEPS" --world "$WORLD" || FAIL=1

echo "" | tee -a "$LOG"
echo "================================================================" | tee -a "$LOG"
if [ "$FAIL" -eq 0 ]; then
  echo "ALL CHECKS PASSED — full log: $LOG" | tee -a "$LOG"
else
  echo "SOME CHECKS FAILED — see $LOG and results/*/summary.json" | tee -a "$LOG"
fi
exit "$FAIL"
