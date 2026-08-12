# MBD 正定性边界与根因定位

## 1. 研究问题

确定各向异性 MBD 在何种体系规模、密度、周期性和耦合强度下接近或越过正定性边界，并判断 PD guard 是否在不显著扭曲长程力的前提下恢复稳定性。

## 2. 判据与术语

当前参数化满足 `B=b0(I+D)`、`||D||_F<gate<0.9`，因此精确算术下 B 为正定。`lambda_min_B` 下降应称为“接近奇异”或“条件数恶化”，不能直接称为非正定。

全局耦合矩阵 C 的边界以保护前真实谱为准：

- `lambda_min_C_raw > 0`：正定
- `lambda_min_C_raw = 0`：临界
- `lambda_min_C_raw < 0`：非正定

同时记录 `lambda_min_C_guarded`；`rho_M` 是现有守卫判据/估计量，必须与真实谱交叉校准。

现有 `pd_guard_triggered` 表示一次诊断快照中越过阈值的 graph 数。后续应区分 snapshot graph 数、epoch batch 数、全程累计数和首次触发 epoch。

## 3. 最小代码方案

第一阶段不修改核心模型，新增 `scripts/scan_pd_boundary.py`，复用现有 checkpoint、数据加载、MBD block 构造和 `debug/pd_localization/` 逻辑。

对 `N<=128` 的体系直接构造 `3N×3N` dense 矩阵并调用 `torch.linalg.eigvalsh`。更大体系后续使用 matrix-free Lanczos，但必须先在 dense 结果上验证。

输出目录：

```text
2-analysis/pd-boundary/
  scan.csv
  scan.json
  phase_diagram.png
  eigenmodes/
  metadata.json
```

每条记录至少包含 checkpoint、Git commit、结构 ID、cell scale、超胞、周期维度、`coupling_scale`、dtype、B/C 谱、`rho_M`、guard scale 和 NaN 状态。

## 4. 扫描设计

- cell scale：0.70–1.20，步长 0.05
- coupling scale：0.01、0.03、0.05、0.10、0.20、0.30、0.50
- isotropic / anisotropic
- float32 / float64
- 0D / 1D / slab / 3D 周期
- 1×1×1 至 5×5×5 超胞

对 `lambda_min_C_raw` 发生符号变化的区间做二分搜索，定位临界边界；使用多个结构和至少五个种子检查稳健性。

## 5. 根因定位

保存临界点最小本征模，并计算原子/分子模振幅、元素分解、晶轴投影、跨周期边界贡献以及 pair block/Gershgorin 排名。通过关闭各向异性、周期镜像或贡献最大的耦合做因果消融。

## 6. Guard 有效性

同一结构比较 guard on/off：

- `lambda_min_C_raw/guarded`
- NaN 与稳定性
- MBD 能量和力变化
- 有限差分能量—力一致性
- guard scale 的连续性

目标不仅是证明 guard 避免 NaN，还要量化其对物理长程力的截断程度。

## 7. 已知记录问题

- 200-epoch 日志显示至少 epoch 161 已有 `pd_guard=2`，需重新确定首次触发点。
- `final_summary.csv` 尚未包含分子晶体 100/200-epoch 结果。
- 研究记录中的 ICTD/ICTC 命名需统一为 MACE-ICTC。

## 8. 完成标准

- 真实 `lambda_min_C_raw` 定义的 PD 相图
- `rho_M` 与真实谱的校准
- 临界软模的物理解释
- guard 对能量和长程力的定量影响
- metadata、checkpoint 和脚本可完整复现
