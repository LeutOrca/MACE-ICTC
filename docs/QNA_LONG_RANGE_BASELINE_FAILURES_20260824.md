# 长程基线错误 Q&A

日期：2026-08-24

## 状态摘要

当前确认的五个失败集中在既有 MBD/长程模型的编译、数值不变性和部署测试契约中，
不是 Graphene energy-only 数据接口或 allocation 构建逻辑产生的新失败。

在 `ictc` 环境中定向运行以下五个测试，结果为 `5 failed, 25 warnings in 23.76s`：

- `test_mbd_slq_torchscript_core_accepts_variable_atom_and_edge_counts`
- `test_model_complete_long_range_smoke`
- `test_force_trainer_makefx_with_explicit_mbd_dispersion_edges`
- `test_force_trainer_compute_makefx_normalizes_explicit_mbd_edges_multi_graph`
- `test_mfftorch_aoti_mbd_reciprocal_requires_fallback_guard`

此前新增的 Graphene energy-component 数据路径和 allocation 脚本的定向测试为
`12 passed`；相关既有训练/H5 smoke 为 `1 passed`。全量测试曾在已出现五个失败后进入
耗时较长的 CPU 用例并被中止，因此当前证据不能证明全仓只有这五个失败。

## Q1：目前错误集中在哪里？

| 编号 | 集中位置 | 当前表现 | 处理方向 |
|---|---|---|---|
| CR-01 | MBD-SLQ TorchScript 动态 shape ABI | 使用一种原子数/边数 trace 后，换尺寸执行发生 shape 错误 | 分离 eager 动态路径和部署路径；移除 traced body 中的 Python shape 特化，改用 tensor 化 counts/offsets |
| CR-02 | reciprocal 与 C6 组合长程路径 | 旋转前后能量差约 `1.92e-5`，超过 `1e-6` 阈值 | 旋转后重建边图，分别隔离 reciprocal-only、C6-only 和 combined，并检查 mesh/dtype 收敛 |
| CR-03 | `ForceTrainer._makefx_forward` 调用 ABI | 测试未传必需的 `total_charge` | 统一 batch helper，显式传逐图零电荷，并补非零多图隔离测试 |
| CR-04 | 多图显式 MBD 的 make_fx 路径 | fake tracer 被动态输出 shape 的 `aten.bincount` 阻断 | 在 collate/bucket 阶段准备固定 shape 的 graph metadata，或显式且可观测地回退 eager |
| CR-05 | AOTI/LAMMPS 测试契约 | 测试断言已经过时的 C++ 注释字符串 | 改成 metadata、fallback 分支和运行行为测试，不再绑定注释文本 |

## Q2：这些错误是在执行什么任务时触发的？

需要分三层回答。

### 直接触发任务

本轮直接触发点是完成 Graphene energy-only 数据接口与 allocation 代码后执行仓库级回归验证：

```bash
python -m pytest mace_ictc/test/ -q
```

全量运行首先显示五个失败；随后单独运行上述五个 `test_dispersion.py` 测试，五项全部稳定复现。
因此，Graphene 工作只是通过“全仓回归检查”再次暴露这些问题，并没有执行到这些长程分支或制造这些问题。

### 历史上首次系统确认的任务

这五项是在 P3 长程可靠性代码审查与修复任务中被系统记录的。该任务的主线是：

1. 修正 MBD-SLQ 谱上限对正常物理谱的偏置；
2. 限制非周期 Coulomb 力训练的二次激活内存；
3. 明确可选 `mace-torch` converter 依赖；
4. 处理 cuEquivariance/PyTorch FX 兼容性；
5. 补齐长程训练和部署边界文档。

修复分支的定向测试通过后，完整 pytest 验证发现这五项失败；随后它们又在未修改的
`d8eaf21` 基线上复现。因此当前证据将它们归类为“既有基线 release blockers”，不能归类为
P3 修复回归，也不能归类为 Graphene allocation 回归。

### 它们不来自哪项任务

这些错误不是 Graphene S0 Slurm allocation 作业的运行错误。截至本次刷新：

- `57005`：`PENDING (Priority)`，尚未运行；
- `57007`：`PENDING (Dependency)`，正常等待 `afterok:57005`；
- 尚无运行日志、allocation gate 结果或失败 artifact。

排队和依赖等待不是错误。不得因等待而重投、换分区或绕过 allocation gate；只有 57005
实际完成且 57007 验证通过后，才能把 Graphene allocation 标记为通过并继续 MD22。

## 建议修复顺序

1. 先修 CR-03、CR-05 的测试/ABI 漂移，清除已知假失败。
2. 再修 CR-01、CR-04 的动态 shape 契约；这是训练编译与部署的结构性阻塞。
3. 独立诊断 CR-02 的旋转差异；未经物理和 mesh 收敛证据，不直接放宽阈值。
4. 五个定向测试通过后，运行相关长程测试，再完整运行 pytest。
5. 最后在 A100 上完成 cuEq、make_fx、AOTI/LAMMPS runtime 和 native-MACE parity。

## 当前结论边界

- Graphene energy-only 定向接口验证通过，不代表 S0 allocation 科学门已经通过。
- S0 当前是等待调度，不是运行失败。
- 五个长程失败已在当前工作树定向复现，但全量测试尚未完整跑到终点。
- 这些失败阻塞仓库级 release/merge 结论，但不应与 Graphene allocation gate 混为同一故障。

## 证据入口

- `docs/decisions/0001-p3-long-range-reliability.md`
- `../../todo/06-repair-long-range-review-findings.md`
- 主仓库 `docs/reports/technical-code-review-2026-08-19.md`
- `mace_ictc/test/test_dispersion.py`
