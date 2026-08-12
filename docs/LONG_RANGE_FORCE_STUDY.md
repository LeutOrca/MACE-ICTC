# 长程力验证与论文方案

## 1. 核心问题

证明模型收益来自截断半径外的非局域相互作用，而不是短程骨干参数增加或随机测试集平均误差变化。

核心可证伪命题：当目标原子的局域环境保持不变、只有远程环境改变时，纯局域模型无法正确预测目标原子力的变化，而带长程静电/MBD 通道的模型可以。

## 2. 最小实现

新增离线脚本 `scripts/evaluate_remote_force_response.py`，不修改训练主干：

1. 读取现有 checkpoint 和结构。
2. 选择中心原子、分子或吸附物。
3. 锁定中心对象截断半径内的局域环境。
4. 只改变截断外分子、表面层、离子或晶胞镜像。
5. 计算扰动前后 `ΔE`、`ΔF`、stress 和 MBD/静电能量。
6. 与 DFT、xTB 或可信解析基准比较。

输出：

```text
2-analysis/long-range-force/
  remote_response.csv
  dissociation_curves.csv
  periodic_convergence.csv
  figures/
  metadata.json
```

## 3. 基准体系

### 3.1 分子二聚体

扫描分子间距离与相对取向，报告能量、径向力和切向力。局域截断之外仍应出现正确衰减尾部和方向响应。

### 3.2 分子晶体

比较晶胞缩放、剪切和分子旋转下的结合能、力、stress、晶格常数与软模，并与 PD 相图关联。

### 3.3 RNA–Au / 表面体系

改变吸附高度、远程表面层或远处离子位置，测量吸附物及界面原子的 `ΔF`；扫描真空层和 slab 尺寸检查周期收敛。

## 4. 必要消融

1. short-range MACE-ICTC
2. short-range + pairwise C6
3. short-range + isotropic MBD
4. short-range + anisotropic MBD
5. short-range + long-range electrostatics
6. short-range + electrostatics + anisotropic MBD
7. MBD guard on/off（仅用于安全、受控诊断）

## 5. 指标

除总 Energy/Force/Stress MAE/RMSE 外，必须报告：

- 远程扰动力 `ΔF` 的 MAE、方向余弦和相对误差
- 分子间力径向/切向分量
- 截断外距离区间误差
- 晶胞尺寸与真空层收敛
- 有限差分能量—力一致性
- 旋转协变性和平移不变性
- NVE 能量漂移
- 吞吐、显存和尺寸标度
- ASE、checkpoint、AOTI、LAMMPS 一致性

## 6. 数据策略

优先复用现有 checkpoint 做离线评估。先生成大量无标签扰动结构，用模型筛选最有区分度的几十个点，再补充 DFT/xTB 单点参考。拆分应避免相邻轨迹帧泄漏，并测试未见过的距离、晶胞、远程取向与更大超胞。

## 7. 论文叙事

1. ICTC 等变框架内可训练的各向异性长程响应。
2. 长程力由总能量求导并保持能量—力一致性。
3. 远程反事实测试证明模型突破局域截断限制。
4. 给出周期 MBD 的谱稳定边界、软模来源和保护机制代价。

核心表述：局域模型即使在随机测试集上准确，也不能感知截断半径外的环境变化；本方法恢复方向相关且守恒的非局域力，并对其谱稳定性给出可测量、可复现的边界。

## 8. 建议主图

1. 短程 ICTC、长程静电/MBD 与能量—力路径。
2. 局域环境相同、远程环境不同的反事实力测试。
3. short-range / C6 / isotropic MBD / anisotropic MBD 消融。
4. `lambda_min_C_raw` 的 PD 相图及临界软模。
5. 精度—稳定性—速度折衷与部署一致性。

## 9. 完成标准

- 至少两类体系显示可靠的远程 `ΔF` 改善
- MBD 相比 pairwise C6 的增益可分离
- anisotropic 相比 isotropic 的方向性收益可分离
- 主结果通过有限差分和旋转协变性验证
- PD guard 的稳定性收益与力偏差均被量化
