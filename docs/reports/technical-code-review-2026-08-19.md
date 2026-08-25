# MACE-ICTC 技术代码审查报告

**审查日期：** 2026-08-19  
**审查方法：** `code-review-and-quality`（正确性、可读性、架构、安全、性能五个维度）  
**审查范围：** 当前 `fix/mbd-slq-operator-consistency` 分支、长程/色散/训练编译/AOTI/LAMMPS 相关路径、测试与用户文档，以及仓库任务记录。  
**审查结论：** **Request changes（暂不建议合并或宣称生产就绪）**

## 1. 执行摘要

当前分支已经完成一组有价值的 P3 可靠性修复：MBD-SLQ 光谱 ceiling 偏差、非周期 direct-Coulomb 激活内存、可选 `mace-torch` 测试收集、cuEquivariance FX API 兼容，以及长程行为文档化。重点回归和静态检查通过，工作区在审查开始前干净。

但仓库还没有达到“全量测试通过、GPU 路径已验证、可直接交付”的状态：

- 全量测试在已修改分支上仍复现 5 个已知失败；这 5 个失败此前已在未修改的 `d8eaf21` 基线上复现，因此不能归因于本次 P3 提交，但它们仍然阻止绿色验收。
- MBD-SLQ TorchScript 的“可变原子数/边数”契约与实现不一致；多图显式 MBD 的 `make_fx` 路径会被 `aten.bincount` 阻断。
- 组合多极矩 + C6 长程旋转测试存在约 `1.92e-5` 的能量差，超过 `1e-6` 阈值，仍需完成数值/网格方向性审计。
- 当前环境没有 CUDA，也没有安装 `mace-torch`；cuEq GPU、GPU make_fx/AOTI、原生 MACE 转换 parity 均未完成验证。
- 远端 `main` 与当前分支严重分叉，当前修复分支尚未推送到 fork；`todo/` 中部分 Slurm 状态记录仍停留在作业运行/等待阶段，需要与已完成的终态审计同步。

因此，建议将本报告作为合并前的交付门槛清单，而不是批准报告。

## 2. 仓库当前状态

| 项目 | 当前状态 |
|---|---|
| 当前分支 | `fix/mbd-slq-operator-consistency` |
| 当前 HEAD | `c3ab2f3` — `docs: document long-range contracts and limits` |
| 审计基线 | `d8eaf21` — `fix: preserve scheduler progress across resume` |
| 相对审计基线 | 当前分支领先 5 个本地提交；未推送 |
| 远端 | `fork=git@github.com:LeutOrca/MACE-ICTC.git`；`origin=git@github.com:Parity-LRX/MACE-ICTC.git` |
| 分支关系 | `origin/main` 与当前分支非快进关系：远端 main 独有 6 个提交，当前分支独有 123 个提交；合并前必须明确目标基线 |
| 工作区 | 审查开始前干净；本报告是随后新增的唯一文档变更 |
| 源码/数据隔离 | 数据集、checkpoint、Slurm 输出仍在 `MACE-ICTC/` 外部路径，未发现本次修复移动这些路径 |

### 本次审查覆盖的本地提交

1. `6a671e8`：去除 SLQ 光谱 safety ceiling 对正常谱的物理偏差，并增加回归测试。
2. `4a0b8f6`：非周期 monopole/multipole Coulomb 改为分块计算，并使用 recompute-on-backward 控制激活内存。
3. `0aeb2e1`：将可选 `mace` converter 测试改为显式 skip 合同。
4. `a65f27d`：增加 cuEq 与当前 PyTorch FX tracing probe 的窄兼容桥。
5. `c3ab2f3`：同步中英文手册并新增 [ADR-0001](../decisions/0001-p3-long-range-reliability.md)。

## 3. 环境与验证证据

### 当前实际环境

所有命令均在 `ictc` 环境中运行并验证了 Python 路径。

| 组件 | 实际版本/状态 |
|---|---|
| Python | 3.11.15 |
| PyTorch | 2.6.0+cu124 |
| CUDA | 不可用（`torch.cuda.is_available() == False`） |
| e3nn | 0.5.9 |
| cuEquivariance / torch binding | 0.10.0 / 0.10.0 |
| torch-scatter / torch-cluster | 2.1.2 / 1.6.3（已安装） |
| `mace` | 未安装 |

仓库的最低依赖声明允许 `torch>=2.4`、`e3nn>=0.4.4,<0.6`；README 建议 PyTorch 2.7。实际环境与项目运行说明中记录的版本存在差异，尤其会影响 make_fx、AOTI、cuEq 和历史 MACE checkpoint 的可复现性。

### 已通过的检查

| 检查 | 结果 |
|---|---|
| `python -m compileall -q mace_ictc scripts` | 通过 |
| `git diff --check` | 通过 |
| 测试收集 | `126 tests collected` |
| total-charge/direct-Coulomb | `10 passed` |
| multipole long-range | `16 passed`，12 个 tracer/pytest warning |
| cuEq CPU parity | `2 passed, 3 skipped`（无 CUDA） |
| AOTI export | `4 passed` |
| 上述重点集合合计 | `32 passed, 3 skipped` |

### 未通过或未完成的检查

- `python -m pytest mace_ictc/test -q --maxfail=5`：`59 passed, 8 skipped, 5 failed`。
- 无 `maxfail` 全量运行在 600 秒后因剩余慢测试超时；它已经复现同一组 5 个失败，未留下活动测试进程。
- `mace-torch` converter parity 只完成了 collection skip，不能解释为 parity 通过。
- CUDA cuEq、GPU make_fx、GPU AOTI/LAMMPS runtime smoke 未执行。
- 当前再次刷新 Slurm 时，控制器返回 `Invalid user`/`Unable to contact slurm controller`；本报告的作业状态采用 [P3 任务记录中的 2026-08-19 终态审计](../../../todo/06-repair-long-range-review-findings.md) 作为依据，不能把本次刷新失败当作新的作业状态证据。

## 4. 主要问题与建议

### **Required: CR-01 — MBD-SLQ TorchScript 的动态边数契约不成立**

失败测试：`test_mbd_slq_torchscript_core_accepts_variable_atom_and_edge_counts`。

测试在 `N=6, E=30` 上 trace，然后用不同的原子数和边数调用 traced core。MBD 的 eager 动态分支在 [`dispersion.py`](../../mace_ictc/models/dispersion.py#L1914-L1965) 中通过 Python 列表和 `e_max` 构造批量张量；trace 会把这些尺寸特化。重放到 `E=12` 时出现 `30 vs 12` 的尺寸错误。

**影响：** 当前不能同时声称“SLQ TorchScript core 支持可变边数”和“该路径适合 N-flexible 部署”。这不是 SLQ 数学结果失败，而是部署 ABI 与实现形状契约不一致。

**建议：** 选择并明确一种契约：

1. 采用固定的 padded edge ABI（显式 edge mask、固定最大边数），并对不同 `N/E` 做运行时回归；或
2. 将 N-flexible 只归入 eager/TorchScript fallback，收窄测试名称和文档，不再把当前 traced SLQ core 宣称为可变边数；或
3. 将动态 per-graph 构造与导出构造拆成明确的 dispatcher，避免同一函数同时承担 eager 动态形状和 traced 静态形状。

不能只通过放宽测试或关闭 `check_trace` 来解决。

### **Required: CR-02 — 组合长程旋转不变性仍未达到测试阈值**

失败测试：`test_model_complete_long_range_smoke`。多极矩单独旋转测试通过，但同时启用 mesh-FFT reciprocal 与 C6 dispersion 时，旋转前后能量差约 `1.92e-5`，超过测试要求的 `1e-6`（见 [`test_dispersion.py`](../../mace_ictc/test/test_dispersion.py#L1389-L1424)）。

**影响：** 这是物理正确性/数值稳定性的未决问题，不能简单归类为 pytest 容差噪声。可能涉及 mesh assignment/FFT 方向性、旋转后 edge topology/order 复用或累加顺序；目前没有足够证据证明是哪一个因素。

**建议：**

- 旋转后重新构建 short-range 和 dispersion edge graph，先排除 edge reuse/topology 假设；
- 分别比较 reciprocal-only、C6-only、combined 三条路径，并记录能量尺度、mesh size、dtype 和 edge hash；
- 只有在确认误差来自可接受的离散 reciprocal 误差后，才采用尺度相关的容差；不要直接把 `1e-6` 改大来“绿测试”。

### **Required: CR-03 — 单图 make_fx 测试仍调用旧的 `total_charge` ABI**

失败测试：`test_force_trainer_makefx_with_explicit_mbd_dispersion_edges`。当前 [`ForceTrainer._makefx_forward`](../../mace_ictc/mace_ictc/training/train_loop.py#L555-L568) 要求 `total_charge`，但测试在 [`test_dispersion.py`](../../mace_ictc/test/test_dispersion.py#L2471-L2482) 中没有传入该参数，直接触发 `TypeError`。

**影响：** 测试不能覆盖当前 make_fx 接口；直接调用者会得到与训练 `_compute` 不同的 ABI 行为。

**建议：** 为测试构造按 graph 的零 `total_charge`（或使用统一 batch helper），并补充一个非零多图总电荷用例，确认电荷不会在 graph 之间串扰。

### **Required: CR-04 — 多图显式 MBD 的 make_fx 路径被 `aten.bincount` 阻断**

失败测试：`test_force_trainer_compute_makefx_normalizes_explicit_mbd_edges_multi_graph`。

该测试的显式边已经进入 `_compute`；当前 extras 缺少 `total_charge` 时会按 graph 数量补零，真正的失败发生在 symbolic `make_fx`：MBD 静态路径 [`dispersion.py`](../../mace_ictc/models/dispersion.py#L1888-L1908) 使用 `torch.bincount`，PyTorch fake tracer 抛出 `DynamicOutputShapeException: aten.bincount.default`，随后 [`train_loop.py`](../../mace_ictc/training/train_loop.py#L1120-L1125) 将其包装为 required make_fx 编译失败。

**影响：** 不均匀多图、显式 MBD 边和 `require_train_makefx_compile=True` 的训练会确定性失败。这个问题与 CR-03 的旧参数调用不同，不能继续统称为 `total_charge` 缺失。

**建议：** 采用对 symbolic tracing 真正 shape-stable 的 graph metadata（例如由 collate/bucket 预先提供 counts/offsets，或使用固定大小的 tensor 算术），避免在 traced body 中调用动态输出的 `bincount`；若暂时不能做到，应在该组合上明确、可观测地回退 eager，并让测试验证回退而不是伪装成 compiled path。

### **Required: CR-05 — AOTI/LAMMPS 测试绑定了过时的 C++ 注释字符串**

失败测试：`test_mfftorch_aoti_mbd_reciprocal_requires_fallback_guard`。测试硬编码查找旧文本（[`test_dispersion.py`](../../mace_ictc/test/test_dispersion.py#L2735-L2745)），而当前 C++ 已有新的分支：有 fallback 时使用 TorchScript，无 fallback 时使用 detached `reciprocal_source` 的直接 AOTI 路径（[`mff_torch_engine.cpp`](../../lammps_user_mfftorch/src/USER-MFFTORCH/mff_torch_engine.cpp#L1296-L1318)）。

**影响：** 测试失败不能证明 C++ runtime 错误；但测试名称和实现策略已经发生语义漂移，继续保留精确注释断言会掩盖真正的 ABI/运行时回归。

**建议：** 将测试改为行为级/结构级断言：检查 metadata、explicit-edge 分支、fallback 分支、detached reciprocal source 的实际调用和输出稳定性。不要只把旧注释重新塞回 C++ 文件。

### **Required before release: CR-06 — GPU 与原生 MACE parity 尚未形成证据链**

当前 `ictc` 环境无 CUDA，`mace` 未安装。cuEq 只完成 CPU 兼容桥验证（CUDA 测试跳过），converter 只完成显式 skip。仓库文档也明确要求在 CUDA 环境验证 cuEq/make_fx/AOTI，并在匹配历史版本的环境中加载 MACE checkpoint。

**建议：** 在隔离的、经批准的验证环境中运行：

- CUDA cuEq product eager/make_fx/AOTI 和 LAMMPS smoke；
- `mace-torch==0.3.16` + 兼容 `e3nn==0.4.4` 的 converter load/parity；
- 当前 PyTorch/cuEq 组合的版本矩阵、GPU 型号、dtype、导出产物 hash 和运行日志。

这些结果应作为 release gate，而不是用 skip 替代。

### **Required before merge: CR-07 — 分支、环境和 todo 状态需要重新对齐**

- 当前分支没有 upstream tracking，也没有推送到 fork；与 `origin/main` 非快进分叉。
- 运行时实际是 PyTorch 2.6.0/e3nn 0.5.9，而工作记录对运行时版本、`torch-cluster` 状态等描述不一致。
- `todo/01` 和 `todo/03` 仍保留 `55963` 运行中/`55994` 等待依赖的旧叙述，而 [P3 任务记录](../../../todo/06-repair-long-range-review-findings.md#L37-L51) 已记载这些作业完成的终态审计。

**建议：** 由仓库所有者先确定合并基线（当前 clean-source 分支还是最新 `origin/main`），在独立分支完成 rebase/merge 和冲突审计；随后更新环境清单和所有任务终态，再执行一次干净工作树上的全量测试。不要直接把当前分支推到 main。

### **Consider: CR-08 — checkpoint 加载边界默认为不可信 pickle**

多个 CLI/接口路径使用 `torch.load(..., weights_only=False)`，例如 [`convert_mace.py`](../../mace_ictc/cli/convert_mace.py#L25-L30)、[`lammps_potential.py`](../../mace_ictc/interfaces/lammps_potential.py#L121-L129) 和 [`lammps_mliap.py`](../../mace_ictc/interfaces/lammps_mliap.py#L1143-L1145)。这对历史 MACE pickle 兼容是有意选择，但对外部 checkpoint 会带来任意 pickle 代码执行风险。

**建议：** 明确“只加载可信 checkpoint”的安全边界；在不需要完整 Python 对象的路径优先使用 `weights_only=True`/state_dict；对必须使用旧 pickle 的 converter 增加显式 trust 选项、来源/hash 记录和隔离运行说明。

### **Consider: CR-09 — 长程核心模块过大且仍包含高复杂度分支**

当前 `long_range.py` 约 2305 行、`dispersion.py` 约 2416 行、`train_loop.py` 约 1700 行。MBD 同时维护 eager 动态、静态多图、edge-sparse、PME/FFT、TorchScript/make_fx 分支；这种结构已经产生 CR-01/CR-04 所示的形状契约漂移。

非周期 Coulomb 的分块/recompute 修复解决了激活内存问题，但计算量仍是二次级别；MBD 静态多图路径使用 `m_max=N` 作为安全上界，在不均匀 batch 上可能产生明显的 padding 计算开销。

**建议：** 后续单独拆出 pair-kernel、MBD operator、deployment ABI/metadata 三个边界；在拆分前补充不同 `N`、edge density、graph-size skew 和 chunk size 的性能曲线，不要在同一提交中混合结构重构和物理行为修改。

## 5. 五维审查结论

| 维度 | 结论 |
|---|---|
| 正确性 | **未通过合并门槛**：5 个基线失败中，CR-01/02/04 仍涉及真实编译或数值契约；CR-03/05 说明测试契约落后 |
| 可读性 | 文档和 ADR 改善明显；但核心文件过大，eager/trace/deploy 分支边界不够清晰 |
| 架构 | 长程训练、导出和 C++ runtime 的 ABI 需要显式化；当前静态/动态 shape 责任交叉 |
| 安全 | 未发现本次提交新增的密钥、命令注入或依赖安装问题；checkpoint pickle 边界需要加强 |
| 性能 | direct-Coulomb 激活峰值已受控；二次计算、MBD padding 和编译 cache 规模仍需基准数据支撑 |

## 6. 建议的修复顺序

1. **先修 CR-01/CR-04 的 shape ABI**：稳定 TorchScript edge ABI；让多图 make_fx 使用固定 shape metadata，或正式记录并测试 eager fallback。
2. **再处理 CR-02 的旋转差异**：重建旋转后的边图，隔离 reciprocal/C6/combined 误差来源；通过物理审计后再决定容差。
3. **同步修复 CR-03/CR-05 测试契约**：补 `total_charge`，把 C++ 文本断言改成语义/行为测试。
4. **完成验证矩阵**：在 CUDA 主机执行 cuEq/make_fx/AOTI/LAMMPS；在隔离历史环境执行 MACE converter parity。
5. **整理交付状态**：更新 `todo/01`、`todo/02`、`todo/03` 的终态、输出清单、hash 和迁移验收；确定目标基线后 rebase/merge，并在干净树上重跑全量测试。
6. **随后处理安全和结构性债务**：收紧 checkpoint trust boundary，拆分长程核心模块，建立性能回归基准。

## 7. 合并/发布验收标准

- [ ] CR-01 至 CR-05 均已修复，或由仓库所有者明确接受并在文档中标注限制；不允许用放宽数值阈值或删除测试代替修复。
- [ ] `python -m pytest mace_ictc/test -q` 在目标环境完成；所有 skip 都有环境原因和单独验证记录。
- [ ] CUDA cuEq/make_fx/AOTI/LAMMPS smoke 与 `mace-torch` converter parity 有可复现命令、版本和产物 hash。
- [ ] 中英文手册、ADR、todo 任务记录和 benchmark report 与实际行为一致。
- [ ] 目标分支关系已由所有者确认，提交已审查、推送到 fork，并通过最终 diff/安全/性能审查。

本报告没有修改源码、数据集、checkpoint 或 Slurm 输出；仅新增本报告文件，供仓库所有者审阅和决定后续合并策略。
