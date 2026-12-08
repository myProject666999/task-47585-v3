# gradsync — CPU/gloo 梯度压缩同步库（误差反馈 + 公平选择）

多机数据并行下，每步全量 `allreduce` 梯度会把带宽打满。`gradsync` 让每个
进程每步只发出一小部分梯度，同时保证：

- **r = 1 时与完整同步逐位相同**（直接走 `all_reduce(SUM) + /W` 稠密路径）；
- **r ∈ [0.01, 0.5] 时所有进程拿到的梯度逐位一致**（确定性的集合通信合并顺序）；
- **没发出的梯度不丢**：每参数维护误差反馈残差，满足守恒恒等式
  `Σ_t u_t + mean_r e_r(T) = Σ_t mean_r g_{r,t}`，fp32 下 N≈800 步实测
  L2 相对误差 ~1e-7（要求 ≤ 1e-6）；
- **不饥饿**：确定性轮转公平槽位保证任一持续非零元素的最大更新间隔有算术
  上界（r=0.01 时 ≤ ~330 步，要求 < 400；cyclic 策略恰为 ~100）；
- **边界正确**：0 元素张量、`n < 1/r` 的小张量（整张量每步全发，等价精确
  同步）、单元素张量、共享/别名参数（按 `data_ptr` 去重，只同步一次）；
- **NaN/Inf 全局共识**：任一进程出现非有限梯度，所有进程一致 `skip`（状态
  不变、累计不被污染）或一致抛 `NonFiniteGradientError`；
- **故障可见**：peer 被 `kill -9` 后，存活进程的集合通信抛
  `PeerFailedError`（带清晰信息），配合进程组超时在 30 s 内退出；
- **省带宽/省时间/省内存**：r=0.01、1 亿参数、4 进程实测每进程逻辑载荷
  约为完整梯度的 **1.0%（cyclic）/ 2.0%（fair_topk）**（限 3%）；同步耗时
  配对测量 ≤ 完整同步的 50%；库额外 RSS 约 1.1× 梯度大小（限 2×）。

纯 Python + PyTorch（CPU）+ gloo，无第三方通信依赖。

## 安装

```bash
# CPU 版 PyTorch（本机已在 Python 3.14 + torch 2.15+cpu 验证；torch>=2.0 均可）
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt      # numpy, pytest（可选）
# 或把本仓库加入 PYTHONPATH / pip install -e .
```

## 快速使用

```python
import torch
import torch.distributed as dist
from gradsync import GradientSync, init_gloo   # init_gloo 仅脚本/本机测试用

# 标准 torchrun 启动时，环境里已有 RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT：
dist.init_process_group(backend="gloo")
# 本机 4 进程脚本也可以用 gradsync.init_gloo(rank, world_size, port)

gs = GradientSync(default_ratio=0.01,
                  policy="fair_topk",   # 或 "cyclic"
                  fair_fraction=0.35,  # fair_topk 中公平轮转槽位占比
                  on_nonfinite="skip")  # 或 "error"

for step in range(500):
    optimizer.zero_grad()
    loss = model(x)
    loss.backward()

    result = gs.synchronize([p.grad for p in model.parameters()], ratio=0.01)
    if result.skipped:
        continue                      # 所有 rank 一致跳过本步（库状态未改）

    # result.grads[i] 就是第 i 个参数这一步用来更新的梯度
    # （正常路径下就是传入的 p.grad 张量，已被原地改写为同步结果）
    optimizer.step()
```

每个训练运行创建**一个** `GradientSync` 实例（残差与游标是跨步状态）。
检查点：

```python
torch.save({"model": model.state_dict(),
            "opt": optimizer.state_dict(),
            "gs": gs.state_dict(), "step": step}, "ckpt.pt")

ckpt = torch.load("ckpt.pt", weights_only=False)
model.load_state_dict(ckpt["model"]); optimizer.load_state_dict(ckpt["opt"])
gs2 = GradientSync(default_ratio=0.01, policy=ckpt["gs"]["policy"],
                   fair_fraction=0.35)
gs2.load_state_dict(ckpt["gs"])      # 残差/游标/步数全部恢复
# 之后每一步与不中断运行逐位相同（见 scripts/checkpoint_check.py 的跨进程验证）
```

### 两种选择策略

| 策略 | 选择方式 | 通信 | r=.01 字节比* | 特点 |
|---|---|---|---|---|
| `cyclic` | 所有 rank 同一确定性轮转块 | 1 次 packed `all_reduce`（只传值） | ≈ r = 1.0% | 最快、最省、饥饿上界最紧（~100 步）；大块批量刷新，难任务上收敛偏慢 |
| `fair_topk`（默认） | 每步 `fair_fraction` 槽走轮转公平块 + 其余槽取累积缓冲 `|v|` 最大 | 2 次 packed `all_gather`（int32 索引+值） | ≈ 2r = 2.0% | 幅度优先，收敛更接近完整同步；公平流保证不饥饿（f=.35 时上界 ~328 步） |

\* 相对 fp32 完整梯度字节；不含每步 4 字节的 NaN 共识控制量。

`ratio=1` 时两种策略都走独立的稠密精确路径，与策略无关。

### NaN/Inf 语义

每步先做一次 int32 标量 `all_gather` 共识（任何 rank 的任一梯度非有限即
`bad`），**在修改残差之前**达成一致：

- `on_nonfinite="skip"`（默认）：所有 rank 返回 `SyncResult(skipped=True)`，
  不更新残差/游标/计数；训练循环应跳过 `optimizer.step()`。NaN 步的梯度不
  进入任何累计量，守恒对拍两边一致排除该步。
- `on_nonfinite="error"`：所有 rank 抛出 `NonFiniteGradientError`，异常携带
  步骤号与坏 rank 列表。

### 故障语义

集合通信包裹在 `PeerFailedError` 中。建议 `init_process_group(timeout=...)`
设 15–25 s；本机 loopback 下 `kill -9` 通常立即打断 TCP 连接，存活进程
秒级报错退出（验收实测见 `REPORT.md`）。

## 验收脚本

所有脚本都同时支持「直接运行 = 编排器自动起 4 个 worker 子进程」和
`--worker` 内部模式；结果 JSON 写到 `results/<check>/`，worker 日志在
`results/logs/`。

| 脚本 | 验证内容 | 硬判据 |
|---|---|---|
| `scripts/conservation_check.py` | **累计守恒对拍**（核心交付物）：r=1 逐位对拍；r=.01–.5 跨进程 SHA-256 逐位；守恒恒等式误差；400 步饥饿；NaN 注入共识；字节比 | 全部断言通过，退出码 0 |
| `scripts/edge_cases.py` | 空张量 / n<1/r / 单元素 / 共享别名 / fp64 / 双策略，跨进程回传真实张量 `torch.equal` | 0 不一致 |
| `scripts/nan_check.py` | NaN/Inf：error 模式全体抛错且 rank 一致；skip 模式守恒不污染、恢复后逐位 | 通过 |
| `scripts/kill_test.py` | SIGKILL rank 2，测其余 3 进程退出延迟与错误信息 | ≤30 s、非 0 退出、日志有明确错误 |
| `scripts/checkpoint_check.py` | reference/save/resume 三阶段、新进程组恢复，61–120 步逐位比对 | 60×2×4 张量 0 不一致 |
| `scripts/regression_check.py` | 合成回归 500 步 W=4，full vs comp 同种子同超参 | final loss 相对差 ≤ 5% |
| `scripts/bench_comm.py` | 1 亿参数/4 进程：端到端耗时配对、字节数、lo 实测流量、RSS 内存 | 耗时比 ≤0.5、字节比 ≤.03、额外内存 ≤2×G |
| `scripts/soak_100k.py` | 10 万步 RSS 序列 + 周期守恒快检 | RSS 增长 <10%、守恒 ≤1e-6 |
| `scripts/run_all.sh` | 顺序跑以上全部 + pytest | 汇总退出码 |

```bash
# 推荐用安装了 torch 的解释器：
PY=/path/to/venv/bin/python bash scripts/run_all.sh          # 全量
QUICK=1 PY=... bash scripts/run_all.sh                        # 快速冒烟
$PY scripts/conservation_check.py --steps 1200                 # 自定义 N
$PY -m pytest tests/                                           # W=1 单元测试
```

## 目录

```
gradsync/            库（engine.py 同步引擎 / selection.py 选择策略 / launch.py 进程组辅助 / errors.py）
scripts/             验收与基准脚本（多进程编排 + worker）
tests/               pytest 快速不变量测试（W=1）
results/             运行产物（JSON 摘要、日志、RSS CSV；git 忽略）
checkpoints/         检查点产物（git 忽略）
REPORT.md            实测数字、验收结论与未测情形
```

## 设计要点与已知限制

见 `REPORT.md` 的「没测到的情形」。简要：仅支持 CPU fp32/fp64（fp16/bf16
内部升 fp32 累计后回 cast）；一次 `synchronize` 调用内所有张量需同一浮点
dtype；ratio 需所有 rank 一致；状态按参数列表位置跟踪（要求各步参数结构
/顺序稳定，共享参数按存储去重）；多机跨网卡场景未在本机实测（脚本针对
单机 4 进程 loopback）。
