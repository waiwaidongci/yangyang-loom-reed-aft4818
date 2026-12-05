# 两版钢筘寿命模型盲比规程

`src/domain/trial/` 是一个只依赖 Python 标准库的状态机，用来在两版寿命模型之间做
**同批筘盲比**。它不依赖数据库或 Web 框架，状态保存在一个权限 0600 的 JSON 文件里，
写入采用临时文件 + 原子替换，并以文件锁串行化并发修改，因此进程中断后可原样恢复。

## 规则与实现对照

| 规程要求 | 实现位置与行为 |
|---|---|
| 两版模型用同批筘盲比 | 每场（round）维护一份共享 `reed_ids`，两版模型必须对同一批筘逐一封存 |
| 含右删失的平均负对数似然，低者胜，平分并列 | `distributions.nll`：毛刺事件用密度 `f(t)`，右删失用生存 `S(t)`；`engine._score_round` 对同批筘取均值，按容差 1e-12 判定，相等时 `winner=null`、`decision=draw` |
| 避开任一版训练用过的筘 | 注册时用 `trained_by` 标记；`create_round` 遇到训练筘直接拒绝 |
| 揭盲前藏住实测时数和毛刺记录 | `readback` 在 `planned/sealed` 状态下返回 `outcomes=null`、`scores=null`；可提前 `deposit-outcomes` 封存，仅回读 SHA-256 与封存时间 |
| 多场共用筘号 | 筘号全局注册一次，可在多场重复引用；同场内不允许重复 |
| 封存预测与首次揭盲并发 | 封存带 `sealed_at` 时间戳；揭盲时凡晚于揭盲时刻的封条一律判违规，等于或早于的有效 |
| 揭盲前两版都封好的照评 | 两版 × 每筘封条齐全时状态转 `sealed`，可直接揭盲评分 |
| 没封齐的场次换同机台备用筘 | `remediate` 只在该机台**预排列表**（注册顺序）里选备用筘，跳过已入批、已换下和训练筘，逐筘替换并记录换筘原因 |
| 凑不齐就不判胜 | 无可用备用筘时场次转 `no_verdict`；揭盲只公开实测、不产出胜者 |
| 揭盲后中断再恢复沿用原筘号和预测 | 全部状态落盘；终态后封条冻结，重启后用相同 `Store` 路径读到同一批次与封条 |
| 回读可核对得分和换筘原因 | `readback` 返回逐筘 NLL、均分、决定、换筘记录（含原因、机台、被弃封条）与审计序号 |

## 封存的预测长什么样

每个封条是一组参数化的首次毛刺时间生存分布，支持三种分布：

- Weibull：`{"distribution":"weibull","scale":正数,"shape":正数}`
- 指数：`{"distribution":"exponential","rate":正数}`
- 对数正态：`{"distribution":"lognormal","mu":有限数,"sigma":正数}`

这与 `src/domain/algorithm.py` 的 Weibull AFT 输出口径一致：模型版本把拟合得到的
尺度/形状按筘转换为上述参数后封存即可。极端删失值做了上溢保护，不会产生 NaN。

## 场次生命周期

```
planned ──两版封齐──> sealed ──揭盲──> judged（胜者或平局）
   │                     │
   └──remediate──────────┴──无备用筘──> no_verdict ──揭盲留档──> no_verdict（不评分）
```

揭盲前允许重新封存同一筘，旧封条移到 `superseded_seals` 并写入审计，不会被静默覆盖。

## CLI 用法

在 `backend/` 目录下，所有命令输出单个 JSON 对象，违规时退出码为 1：

```bash
# 建试验与两版模型
python -m src.domain.trial.cli --state /data/trial.json create-trial liwan-trial aft-v1 aft-v2
# 注册筘：训练筘、同机台备用筘（备用次序即注册次序）
python -m src.domain.trial.cli --state /data/trial.json add-reed tr-01 loom-a --trained-by aft-v1,aft-v2
python -m src.domain.trial.cli --state /data/trial.json add-reed bk-a1 loom-a --backup
# 开一场共享批次
printf '["r-101","r-102"]' > reeds.json
python -m src.domain.trial.cli --state /data/trial.json create-round shift-01 reeds.json
# 两版逐筘封存（可用 --at 指定封存时刻，便于核验并发规则）
printf '{"distribution":"weibull","scale":420,"shape":2.2}' > p.json
python -m src.domain.trial.cli --state /data/trial.json seal shift-01 aft-v1 r-101 p.json
# 没封齐：按预排次序换同机台备用筘；凑不齐自动 no_verdict
python -m src.domain.trial.cli --state /data/trial.json remediate shift-01
# 揭盲前封存实测时数与毛刺记录（可选，也可在揭盲时直接给）
printf '[{"reed_id":"r-101","hours":350,"burr_found":1,"burr_record":"首检毛刺"}]' > o.json
python -m src.domain.trial.cli --state /data/trial.json deposit-outcomes shift-01 o.json
# 揭盲评分；回读核对
python -m src.domain.trial.cli --state /data/trial.json unblind shift-01
python -m src.domain.trial.cli --state /data/trial.json readback shift-01
python -m src.domain.trial.cli --state /data/trial.json summary
python -m src.domain.trial.cli --state /data/trial.json audit
```

完整可运行示例：`python -m scripts.trial_demo /tmp/reed-trial-demo`。

## 测试

```bash
cd backend
python -m unittest discover -s tests -v
```

- `tests/test_trial_distributions.py`：手算核对三种分布的事件/删失 NLL、极端值保护与入参校验。
- `tests/test_trial_engine.py`：训练筘拦截、封存完整性、备用筘次序与回流防护、凑不齐不判胜、
  平局、并发封存、揭盲前数据遮蔽、中断恢复与审计连续性，共覆盖规程的每条规则。
