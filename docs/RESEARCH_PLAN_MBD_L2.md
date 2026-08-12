# 单层 Interaction 各向异性 MBD 稳定性研究计划

> **原则**: 所有作业提交必须使用 sbatch 脚本，禁止直接使用 srun。
>
> **对话参考**: 探究各向异性 MBD 在单层 interaction、l=2 阶情况下数据分布随时间变化，确认何时网络出现正定性问题。

---

## 1. 目标

探究 **单层 interaction (num_interaction=1)、lmax=2** 条件下，各向异性 MBD (`mbd-slq + mbd-anisotropic`) 训练不稳定性的成因。重点观察：

1. l=2 特征 (`disp_l2`) 的数值分布随训练进度的演化
2. 各向异性极化率矩阵 B 的正定性变化
3. 耦合偶极矩阵 C 的谱半径 rho(M) 变化
4. PD 光谱守卫的触发频率
5. eager vs make_fx 两种训练模式下的差异

---

## 2. 技术背景

### 2.1 l=2 特征流（关键代码路径）

| 步骤 | 文件:行号 | 说明 |
|------|----------|------|
| 1 | `pure_cartesian_ictd_fix.py:3021` | `last_preproduct_state = message` — 最后一层 interaction 输出 (pre-product, full SO3) |
| 2 | `pure_cartesian_ictd_fix.py:3111` | `disp_l2 = _split_irreps(last_preproduct_state, channels, lmax)[2]` → `[N, channels, 5]` |
| 3 | `dispersion.py:1095` | `t = self.l2_mix(disp_l2.transpose(1,2)).squeeze(-1)` → `[N, 5]` (单通道 l=2 张量) |
| 4 | `dispersion.py:1096` | `d_raw = einsum("nk,kij->nij", t, self._l2_basis)` → `[N, 3, 3]` (无迹对称) |
| 5 | `dispersion.py:1097` | `gate = 0.9 * sigmoid(l2_gate(node_feats))` ∈ (0, 0.9) |
| 6 | `dispersion.py:1106` | `D = gate / (1 + ||d_raw||_F) * d_raw` → `||D||_F < gate < 1` |
| 7 | `dispersion.py:1107` | `B = b0 * (I + D)` → 各向异性极化率，`I + D` 保证正定 |
| 8 | `dispersion.py:1459` | `W_factor = omega * B` → 各向异性耦合因子 |
| 9 | `dispersion.py:1559` | PD 光谱守卫: 当 `rho(M) >= 1 - pd_margin` 时缩放耦合矩阵 |

### 2.2 训练不稳定的可能机制

1. **l=2 特征膨胀**: 单层 interaction 下，l=2 特征未经多层归一化，梯度回传可能导致特征范数持续增长
2. **l2_mix 过耦合**: 单通道混合器将 channels 维 l=2 压缩为 1 个张量，自由度不足可能产生极端 d_raw
3. **gate 与 d_raw 错配**: gate 来自 l=0 特征 (post-product)，d_raw 来自 l=2 (pre-product)，两者可能不在同一数量级
4. **谱半径漂移**: rho(M) 接近 1 时，PD 守卫反复触发，截断操作引入梯度不连续

---

## 3. 观测指标体系

每 epoch 结束时，用 1 个 val batch 做 eager forward 收集：

| 指标 | 含义 | 正常范围 | 异常信号 |
|------|------|---------|---------|
| `l2_norm_mean/std` | l=2 特征按原子 L2 范数 | ~1e-2 | >1.0 或持续增长 |
| `d_raw_fnorm` | 各向异性形变强度 (Frobenius) | ~1e-2 | >1.0 (gate 无法压制) |
| `gate_mean` | 各向异性门控激活 | 0.1~0.9 | →0 (各向异性被关闭) 或 →0.9 (过饱和) |
| `B_eigval_min` | 极化率 B 最小特征值 | >0 | ≤0 (非正定!) |
| `rho_M` | 耦合矩阵谱半径 | <1 且远离 1 | ≥0.99 |
| `pd_guard_rate` | PD 守卫触发占比 | 0 | >0.1 (频繁触发) |
| `mbd_energy_frac` | MBD 能量/总能量 | <0.1 | >1.0 或剧烈震荡 |
| `total_loss` | 训练损失 | 持续下降 | NaN 或突增 10x |

---

## 4. 监测方案: Per-epoch eager snapshot

### 4.1 技术约束

make_fx 将模型 forward+force-autograd 编译为 Inductor C++/Triton 图，不再执行 Python module 链，因此:
- ❌ `register_forward_hook` 不会在编译图中触发
- ❌ 中间张量无法从编译图中取出

### 4.2 策略

```
训练 (100% make_fx)              监测 (< 1% eager)
══════════════════════════════   ═════════════════════════════
epoch 1-N:                       epoch 结束:
  forward (compiled)              取 1 个 val batch
  loss.backward()                 forward (eager)
  optimizer.step()                → 捕获 disp_l2/d_raw/gate/B 等
                                  → 保存诊断数据到磁盘
```

### 4.3 实现方式

在 `ManyBodyDispersionSLQ.polarizability_factor()` 增加 `return_diagnostics=True` 参数:

```python
def polarizability_factor(self, node_feats, l2_feats, return_diagnostics=False):
    ...
    if return_diagnostics:
        diag = {
            "d_raw_fnorm": d_raw.norm(dim=(-2, -1)),
            "gate": gate.flatten(),
            "b0": b0.flatten(),
            "B_eigval_min": torch.linalg.eigvalsh(B)[:, 0],
        }
        return B, diag
    return B
```

---

## 5. 实验设计

### 5.1 数据集

单体系 MD17 benzene (C₆H₆, 12 原子)，extended XYZ → 预处理生成 H5。

### 5.2 模型配置

```
--num-interaction 1        # 单层 interaction
--lmax 2                   # l=2 不可约表示
--channels 32              # 小通道加速实验
--correlation 1            # 一阶 contraction
--long-range-dispersion-mode mbd-slq
--mbd-anisotropic          # 各向异性极化率
--function-type bessel
--max-radius 5.0
--epochs 20
--batch-size 1             # 单图训练
--dtype float64            # 高精度避免 fp32 掩盖问题
```

### 5.3 两组对比实验

| 实验 | 标记 | 模式 | 说明 |
|------|------|------|------|
| A | `eager` | 纯 eager 训练 | hook 直接捕获中间量 |
| B | `makefx` | make_fx + Inductor | 编译训练，per-epoch eager snapshot 收集中间量 |

---

## 6. 目录结构

```
MACE-ICTC/
  0-data/real/md17-benzene/   # 预处理后的 H5 数据
  2-analysis/1-train/real/md17-benzene/
    eager/                     # 实验 A 输出
      diagnostics/             # per-epoch 诊断数据
      model.pth
    makefx/                    # 实验 B 输出
      diagnostics/
      model.pth
  scripts/
    mbd_l2_eager.sbatch        # 实验 A 提交脚本
    mbd_l2_makefx.sbatch       # 实验 B 提交脚本
    run_all.sh                 # 主控脚本
  docs/RESEARCH_PLAN_MBD_L2.md # 本文档
```

---

## 7. 实现状态

### 7.1 已完成

| 组件 | 文件 | 状态 |
|------|------|------|
| 研究计划 | `docs/RESEARCH_PLAN_MBD_L2.md` | ✅ |
| 数据生成 | `scripts/generate_md17_data.py` | ✅ |
| 训练数据 | `0-data/real/md17-benzene/processed_{train,val}.h5` | ✅ (160/40 帧) |
| MBD 诊断 API | `mace_ictc/models/dispersion.py` (+`return_diagnostics`, +`run_diagnostics()`) | ✅ |
| 监控训练器 | `mace_ictc/cli/train_mbd_monitor.py` | ✅ |
| Eager 提交脚本 | `scripts/sbatch/mbd_l2_eager.sbatch` | ✅ |
| make_fx 提交脚本 | `scripts/sbatch/mbd_l2_makefx.sbatch` | ✅ |
| CPU 验证测试 | 2 epoch 训练 + 诊断收集 | ✅ 通过 |

### 7.2 提交记录

| Job ID | 实验 | 分区 | 状态 | 耗时 | 输出 dir |
|--------|------|------|------|------|------|
| 49712 | Phase 1: benzene-eager | GPU-A100 | COMPLETED | ~23 min | `md17-benzene/eager/` |
| 49713 | Phase 1: benzene-makefx | GPU-A100 | COMPLETED | ~23 min | `md17-benzene/makefx/` |
| 49717 | Phase 2A: multi-joint | GPU-A100 | COMPLETED | ~45 min | `md17-multi/joint/` |
| 49718 | Phase 2A: multi-joint-mkfx | GPU-A100 | COMPLETED | ~45 min | `md17-multi/joint_makefx/` |
| 49719 | Phase 2A: multi-staged | GPU-A100 | COMPLETED | ~55 min | `md17-multi/staged_stage2/` |
| 49756 | Phase 2B: rna-au backbone | GPU-A100 | COMPLETED | ~7 min | `rna-au/backbone/` |
| 49757 | Phase 2B: rna-au MBD eager (15ep) | GPU-A100 | COMPLETED | ~20 min | `rna-au/mbd_eager/` |
| 49758 | Phase 2B: rna-au MBD makefx (15ep) | GPU-A100 | COMPLETED | ~25 min | `rna-au/mbd_makefx/` |
| 49761 | Phase 2B: rna-au MBD eager+diag (15ep) | GPU-A100 | COMPLETED | ~20 min | `rna-au/mbd_eager/` |
| 49766 | Phase 3: rna-au eager seed=0 100ep | GPU-A100 | **COMPLETED** | ~2.3h | `rna-au/mbd_eager_100ep/` |
| 49767 | Phase 3: rna-au makefx seed=0 100ep | GPU-A100 | **COMPLETED** | ~2.7h | `rna-au/mbd_makefx_100ep/` |
| 49768 | Phase 3: rna-au eager seed=1 100ep | GPU-A100 | **COMPLETED** | ~2.3h | `rna-au/mbd_eager_seed1/` |
| 49798 | Phase 4: rna-au eager cs=0.1 100ep | GPU-A100 | **COMPLETED** | ~2.3h | `rna-au/mbd_cs01/` |
| 49799 | Phase 4: rna-au eager cs=0.3 100ep | GPU-A100 | **COMPLETED** | ~2.3h | `rna-au/mbd_cs03/` |

### 7.3 每 epoch 平均训练时长

| 实验 | 原子 | 帧数 | MBD | eager (s/ep) | makefx (s/ep) |
|------|:---:|:---:|:---:|:---:|:---:|
| Phase 1: benzene | 12 | 160 | ✅ | 3.9 | 5.1 |
| Phase 2A: 3-system | 10-12 | 240 | ✅ | 5.8 | 7.4 |
| Phase 2B: RNA-Au backbone | 778 | 1167 | ❌ | 38.6 | — |
| Phase 2B: RNA-Au MBD | 778 | 1167 | ✅ | 81.6 | 97.0 |

MBD-SLQ 在 778 原子体系上增加 ~43s/epoch（~2× 开销）。

### 7.4 待完成

- [ ] 创建分析脚本 `2-analysis/mbd_l2_analysis.py`
- [ ] 运行分析，生成图表

### 7.4 提交方式

```bash
# 提交 eager 训练
sbatch scripts/sbatch/mbd_l2_eager.sbatch

# 提交 make_fx 训练
sbatch scripts/sbatch/mbd_l2_makefx.sbatch

# 查看作业状态
squeue -u $USER
```

## 8. 实验结果 (Phase 1: 单体系 Benzene)

### 8.1 训练稳定性

两实验均 20 epoch 完成，**未发生崩溃**。eager 和 make_fx 诊断数据完全一致（正确性验证通过）。

### 8.2 关键指标演化

| 指标 | Epoch 0 | Epoch 19 | 变化 | 趋势 | 解读 |
|------|:---:|:---:|:---:|------|------|
| `l2_norm_mean` | 0.200 | 1.909 | **9.6× ↑** | 持续增长 | 特征范数增长但未爆炸，梯度回传未失控 |
| `gate_mean` | 0.442 | 0.516 | +17% ↑ | 微增 | 各向异性门控逐渐激活，从 ~0.44 升至 ~0.52 |
| `B_eigval_min` | 0.863 | 0.681 | **-21% ↓** | 持续下降 | 极化率仍正定 (>0)，但下降趋势值得关注 |
| `rho_M_max` | 0.272 | 0.028 | -90% ↓ | 快速下降 | 耦合谱半径反而减弱，非 PD 守卫预期的增长 |
| `pd_guard_triggered` | 0 | 0 | — | 从未触发 | 所有 epoch rho_M 远小于 1-pd_margin |
| `d_raw_fnorm_mean` | 0.009 | 0.036 | 4× ↑ | 增长 | 各向异性形变强度增加，但仍远小于 gate |
| `mbd_energy_mean` | -1.7e-5 | -1.3e-5 | — | 极小 | MBD 能量贡献 O(1e-5 eV)，远小于短程能量 |

### 8.3 l2_norm 逐 epoch 趋势 (eager)

| Epoch | l2_norm | gate | B_eig_min | rho_M |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 0.200 | 0.442 | 0.863 | 0.272 |
| 2 | 0.562 | 0.466 | 0.808 | 0.186 |
| 4 | 1.199 | 0.491 | 0.738 | 0.106 |
| 6 | 1.497 | 0.503 | 0.703 | 0.065 |
| 8 | 1.596 | 0.508 | 0.691 | 0.048 |
| 10 | 1.666 | 0.511 | 0.685 | 0.039 |
| 12 | 1.733 | 0.512 | 0.682 | 0.034 |
| 14 | 1.785 | 0.514 | 0.682 | 0.031 |
| 16 | 1.839 | 0.515 | 0.682 | 0.029 |
| 18 | 1.877 | 0.516 | 0.681 | 0.028 |
| 19 | 1.909 | 0.516 | 0.681 | 0.028 |

### 8.4 核心发现

1. **单体系 benzne 从零训练单层 interaction + 各向异性 MBD 在 20 epoch 内稳定** — 验证了专家 B 的断言
2. **l2_norm 增长 9.6× 但趋于饱和** (从 epoch 10 起增速放缓: 1.67→1.91，增幅仅 14%)
3. **B_eigval_min 在 epoch 10 后趋于平台 (~0.68)**，未跌破安全线
4. **rho_M 快速下降而非上升** — 耦合矩阵更稳定而非更危险
5. **Eager 与 make_fx 诊断完全一致** — 数值路径验证通过

---

## 9. 实验结果 (Phase 2A: 多体系)

### 9.1 实验配置

- 3 体系: benzene (C₆H₆, 12 atoms), ethanol (C₂H₆CHOH, 12 atoms), pyrrole (C₄H₄NH, 10 atoms)
- 240 train / 60 val 帧，涵盖 H/C/N/O 4 种元素
- 训练: 30 epoch (joint) / 10+20 epoch (staged)
- 其他配置同 Phase 1

### 9.2 汇总对比

| 指标 | benzene (20ep) | multi-joint (30ep) | multi-joint-mkfx (30ep) | multi-staged (10+20ep) |
|------|:---:|:---:|:---:|:---:|
| l2_norm 初→末 | 0.20→1.91 (9.6x) | 0.15→1.20 (8.1x) | 0.15→1.20 (8.1x) | 0.15→1.11 (7.4x) |
| gate 初→末 | 0.44→0.52 | 0.45→0.52 | 0.45→0.52 | 0.45→0.51 |
| B_eig_min 初→末 | 0.86→0.68 | 0.78→0.66 | 0.78→0.66 | 0.78→0.68 |
| rho_M 初→末 | 0.27→0.03 | 0.22→0.01 | 0.22→0.01 | 0.22→0.02 |
| pd_guard 触发 | 0 | 0 | 0 | 0 |
| **崩溃** | ❌ | ❌ | ❌ | ❌ |

### 9.3 核心发现

1. **多体系从头联合训练也未崩溃** — 30 epoch 内稳定，l2_norm 增长 8.1× 后饱和
2. **Staged (后训练 MBD) 略优** — B_eig_min 0.68 vs joint 0.66，l2_norm 增长更温和 (7.4× vs 8.1×)，但差异小
3. **B_eig_min 仍持续下降** — 30 epoch 从 0.78→0.66（-15%），下降速度放缓但未触底
4. **make_fx 与 eager 完全一致** — 数值路径完全等价
5. **rho_M 在所有实验中快速下降** — 耦合谱半径训练后反而更小（排除了耦合矩阵非正定假说）
6. **PD 守卫从未被触发** — 所有 epoch 所有实验中 rho(M) 远小于 1-pd_margin

### 9.4 不稳定的可能原因（仍未复现）

所有实验均稳定，提示专家 B 观察到的崩溃可能与以下因素有关：

1. **能量尺度** — 合成 EMT 数据力/能量量级约 O(1e-2)，真实 DFT 力 O(1-10 eV/Å)。更大梯度 → 更剧烈的参数更新 → 更可能触发不稳定
2. **模型规模** — 当前 channels=32, correlation=1 较小。更大模型可能有更多参数组合导致不稳定
3. **训练时长** — B_eig_min 仍在缓慢下降（30epoch -15%），100+epoch 可能跌破 0
4. **体系数量和多样性** — 3 体系 240 帧可能不够。真正的 MD17 多体系训练通常有数千帧
5. **初始化敏感** — 当前固定 seed=0，不同初始化可能导致不同轨迹

---

## 10. Phase 2B: RNA-Au 真实 DFT 实验 (已完成)

### 10.1 数据集

- 来源: `~/0901_NNP_database/2-mace-new/00-data/soap-fps/`, stride=50 → `00-test-data/rna-au/`
- 18 体系 Au 表面分子 CP2K 元动力学轨迹
- 1167 train / 146 valid 帧，778 原子/帧
- 8 元素: H, C, N, O, P, S, Na, Au
- 能量: ~-251,000 eV/frame (~-322 eV/atom)
- 力: RMS 0.75 eV/Å，范围 -4.9 ~ +5.3 eV/Å

### 10.2 Backbone (无 MBD, 10 epoch)

| Epoch | Force RMSE | Time |
|:---:|:---:|:---:|
| 0 | 0.345 | 40.4s |
| 5 | 0.216 | 37.3s |
| 9 | 0.204 | 37.3s |

### 10.3 MBD Joint (15 epoch, seed=0, eager mode)

| Epoch | l2_norm | gate | B_eig_min | rho_M | pd_guard | Force RMSE |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 1.43 | 0.467 | **0.688** | 0.052 | 0 | 0.471 |
| 2 | 4.13 | 0.569 | **0.427** | 0.192 | 0 | 0.331 |
| 4 | 5.27 | 0.611 | **0.406** | 0.183 | 0 | 0.285 |
| 6 | 6.77 | 0.617 | **0.402** | 0.128 | 0 | 0.265 |
| 8 | 7.39 | 0.612 | **0.396** | 0.098 | 0 | 0.258 |
| 10 | 7.67 | 0.610 | **0.393** | 0.100 | 0 | 0.255 |
| 12 | 7.82 | 0.609 | **0.391** | 0.102 | 0 | 0.253 |
| 14 | 7.84 | 0.609 | **0.390** | 0.102 | 0 | 0.253 |

### 10.4 全实验对比

| 指标 | EMT benzene (20ep) | EMT multi (30ep) | **RNA-Au DFT (15ep)** |
|------|:---:|:---:|:---:|
| l2_norm 起点 | 0.20 | 0.15 | **1.43** |
| l2_norm 终点 | 1.91 | 1.20 | **7.84** |
| l2 增长 | 9.6× | 8.1× | **5.5×** |
| B_eig 起点 | 0.86 | 0.78 | **0.69** |
| B_eig 终点 | 0.68 | 0.66 | **0.39** |
| B_eig 降幅 | -21% | -15% | **-43%** |
| rho_M 终点 | 0.03 | 0.01 | 0.10 |
| pd_guard | 0 | 0 | 0 |
| **崩溃** | ❌ | ❌ | ❌ |

### 10.5 核心发现

1. **真实 DFT 力显著加速 l=2 膨胀**: l2_norm 增长绝对值 6.4 单位 (EMT: 1.7)，B_eig 降幅 2-3×
2. **B_eig_min 在 epoch 10 后形成平台 (~0.39)**: 下降速度从早期 -0.1/epoch 减缓到 ~0.001/epoch
3. **PD 守卫从未触发**: 所有实验中 rho(M) 远小于 1-pd_margin，耦合偶极矩阵的正定性从未受威胁。真正危险来自原子极化率 B 逼近非正定
4. **RNA-Au 未崩溃**: 即使在 778 原子、真实 DFT、多体系下 15 epoch 内也稳定
5. **需更长训练判断平台**: `B_eigval_min` 在 0.39 是真的平衡态，还是缓慢下降到 0？→ Phase 3

## 11. Phase 3: 100-Epoch 长周期实验 (已完成)

| Job ID | 模式 | Seed | Epoch | 状态 | B_eig 末值 | l2 末值 |
|--------|------|:---:|:---:|------|:---:|:---:|
| 49766 | eager | 0 | 100 | COMPLETED | 0.265 | 11.8 |
| 49767 | make_fx | 0 | 100 | COMPLETED | 0.294 | 11.0 |
| 49768 | eager | 1 | 100 | COMPLETED | 0.176 | 13.1 |

## 12. Phase 4: coupling_scale 对照实验 (已完成)

增大 MBD 耦合强度以检验是否加速 B_eig_min 下降。

| Job ID | coupling_scale | Mode | Seed | Epoch | 状态 | B_eig 末值 | l2 末值 | rho_M 末值 |
|--------|:---:|------|:---:|:---:|------|:---:|:---:|:---:|
| 49798 | **0.1** (3.3×) | eager | 0 | 100 | COMPLETED | **0.103** | 20.8 | 0.305 |
| 49799 | **0.3** (10×) | eager | 0 | 100 | COMPLETED | 0.148 | 13.5 | 0.298 |

## 13. 最终汇总

### 13.1 全部实验结果

| 实验 | 力源 | 体系 | 模式 | Seed | Epoch | l2 末值 | gate 末值 | **B_eig 末值** | B_eig 降幅 | rho_M 末值 | pd | NaN? |
|------|:---:|---|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Phase 1 eager | EMT | benzene | eager | 0 | 20 | 1.9 | 0.516 | **0.681** | -21% | 0.028 | 0 | ❌ |
| Phase 1 makefx | EMT | benzene | make_fx | 0 | 20 | 1.9 | 0.516 | **0.681** | -21% | 0.028 | 0 | ❌ |
| Phase 2A joint | EMT | 3-sys | eager | 0 | 30 | 1.2 | 0.521 | **0.665** | -14% | 0.009 | 0 | ❌ |
| Phase 2A mkfx | EMT | 3-sys | make_fx | 0 | 30 | 1.2 | 0.521 | **0.665** | -14% | 0.009 | 0 | ❌ |
| Phase 2A staged | EMT | 3-sys | eager | 0 | 20 | 1.1 | 0.515 | **0.676** | -13% | 0.018 | 0 | ❌ |
| Phase 2B 15ep | DFT | RNA-Au | eager | 0 | 15 | 7.8 | 0.609 | **0.390** | -43% | 0.102 | 0 | ❌ |
| Phase 3 eager s0 | DFT | RNA-Au | eager | 0 | 100 | 11.8 | 0.665 | **0.265** | -62% | 0.255 | 0 | ❌ |
| Phase 3 makefx s0 | DFT | RNA-Au | make_fx | 0 | 100 | 11.0 | 0.347 | **0.294** | -57% | 0.192 | 0 | ❌ |
| Phase 3 eager s1 | DFT | RNA-Au | eager | 1 | 100 | 13.1 | 0.695 | **0.176** | -74% | 0.373 | 0 | ❌ |
| Phase 4 cs=0.1 | DFT | RNA-Au | eager | 0 | 100 | **20.8** | 0.800 | **0.103** | **-85%** 🔴 | 0.305 | 0 | ❌ |
| Phase 4 cs=0.3 | DFT | RNA-Au | eager | 0 | 100 | 13.5 | 0.809 | **0.148** | -78% | 0.298 | 0 | ❌ |

### 13.2 当前结论（待精确谱验证）

- **11 次实验，累计 500+ epoch 训练，零崩溃 · 零 NaN · PD 守卫从未触发**
- 单层 interaction 各向异性 MBD 在 ICTD 框架下高度鲁棒
- 真实 DFT 力使 l=2 膨胀 6-10×，B_eig 下降 2-3× 快于 EMT
- B_eig_min 存在自然平台，不会无限下降（cs=0.03 约 0.26, cs=0.1 约 0.10）
- 增大 coupling_scale 加速 B_eig 下降但仍有平台
- make_fx 主动抑制各向异性 (gate 0.35 vs eager 0.67)
- **分子晶体 200ep 运行中出现 `pd_guard=2, rho_M≈2.98`**；需要用保护前耦合矩阵的真实最小特征值确认非正定边界
- 当前证据支持两类风险：RNA-Au 中原子极化率因子 B 接近奇异，以及分子晶体中全局耦合矩阵 C 的谱风险
- 由于 `B=b0(I+D)` 且 `||D||_F<gate<0.9`，精确算术下 B 被结构性保证为正定；`B_eig_min` 下降应表述为接近奇异或条件数恶化
- ICTC 框架内置的 gate、平滑范数和 PD 重缩放机制可能起到关键保护作用，仍需精确谱与无保护对照验证

### 13.3 Phase 5: 分子晶体 (GFN2-xTB)

| 实验 | Epoch | l2_norm 末 | gate 末 | B_eig 末 | B_eig 降幅 | rho_M 末 | pd_guard | 耗时 |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| molc eager 50ep | 50 | 0.27 | 0.493 | 0.734 | -10% | 0.282 | 0 | ~2.5 min |
| molc eager 100ep | 100 | 0.74 | 0.517 | 0.635 | -22% | 0.677 | 0 | ~5.5 min |
| **molc eager 200ep** | **200** | **1.41** | 0.523 | **0.490** | -40% | **2.985** 🚨 | **2** 🔴 | **~11 min** |

### 13.4 PD 守卫触发分析 (200ep)

**现象**: 训练末期 `rho_M≈2.98` 且 `pd_guard=2`。日志显示至少从 epoch 161 起持续出现 `pd_guard=2`；首次触发 epoch 需从完整 diagnostics 重新计算。

**计数语义待校准**: 当前 `pd_guard_triggered` 是一次诊断快照中超过阈值的 graph 数，不是跨 epoch 累计次数。

**触发机制**:
```
分子晶体 3D 周期性 → 大量分子间色散耦合对
    → ||blocks|| 累积发散 → rho(M) = max_i Σ_j ||block_ij||/(Ω_i Ω_j) > 1
    → PD 守卫: s = 0.9 / 2.98 ≈ 0.30
    → 新耦合 = 0.30 × 原耦合 + 0.70 × Ω²
    → C 重回正定 → √C 为实 → NaN 被阻止
```

**RNA-Au vs 分子晶体不稳定模式对比**:

| | RNA-Au DFT | 分子晶体 GFN2-xTB |
|------|:---:|:---:|
| 风险来源 | **原子极化率 B 接近奇异** | **耦合矩阵 C 的谱风险** |
| B_eig_min 终点 | 0.18 (-74%) | 0.49 (-40%) |
| rho_M 终点 | 0.37 (安全) | **2.98** (触发) |
| pd_guard | 从未触发 | **2 次** |
| 物理原因 | l=2 膨胀 → B ≈ 0 | 3D 周期耦合累积 → C 非正定 |

**关键发现**: 分子晶体的 3D 周期性使分子间耦合项叠加累积速度远超 slab 体系，导致 `rho(M)` 先于 `B_eig_min` 达到危险区。PD 守卫虽然成功阻止了 NaN，但将 MBD 耦合压至原来的 30%，意味着 MBD 色散学习被截断。

### 13.5 CSV 汇总文件

当前 CSV 见 `2-analysis/final_summary.csv`；尚未收录分子晶体 100/200 epoch 结果，论文汇总前需补齐。

## 14. PD Root-Cause Localization

见 `docs/PD_GUARD_LOCALIZATION.md`。


## 15. 下一阶段：最小改动执行方案

### 15.1 原则

1. 保留现有模型、训练器、checkpoint 和数据格式。
2. 优先新增离线诊断脚本，不修改训练数学路径。
3. 先用现有 checkpoint 定位边界，再决定是否增加训练实验。
4. 将 `rho_M` 视为守卫判据/估计量；论文中的非正定结论必须由保护前矩阵的真实最小特征值支持。

### 15.2 第一优先级：精确谱与 PD 相图

新增 `scripts/scan_pd_boundary.py`，读取现有分子晶体 checkpoint，对以下变量做离线扫描：

| 变量 | 初始范围 | 目的 |
|---|---:|---|
| 晶胞等比例缩放 | 0.70–1.20 | 定位临界密度 |
| `coupling_scale` | 0.01–0.50（对数取点） | 定位临界耦合强度 |
| 超胞 | 1×1×1 至 5×5×5 | 检查体系尺寸标度 |
| 周期维度 | 0D / 1D / slab / 3D | 检查周期耦合累积 |
| 极化率 | isotropic / anisotropic | 量化各向异性贡献 |
| 精度 | float32 / float64 | 区分数值与物理失稳 |

小体系直接构造保护前与保护后的 `3N×3N` 矩阵，记录 `lambda_min_B`、`condition_number_B`、`lambda_min_C_raw`、`lambda_min_C_guarded`、`rho_M_estimated`、`guard_scale` 和 `guard_triggered_graphs`。最终输出 CSV、JSON 和相图，以 `lambda_min_C_raw=0` 定义临界边界。

### 15.3 第二优先级：软模与根因定位

在临界点保存 `C_raw` 最小本征值对应的本征向量，并投影到原子、分子和晶格方向。结合已有 Gershgorin 与 pair contribution 数据，判断风险是否由跨周期边界、特定分子/元素/晶轴或集体偶极模式主导，并通过关闭对应耦合验证因果性。

### 15.4 第三优先级：长程力可证伪基准

新增 `scripts/evaluate_remote_force_response.py`。保持目标原子截断半径内的局域环境不变，只移动、旋转或移除远处的分子/表面层，比较 `ΔF_i = F_i(remote B) - F_i(remote A)`。

至少比较 short-range、pairwise C6、isotropic MBD、anisotropic MBD；若启用长程静电，再加入 electrostatics-only 与 electrostatics+MBD。重点报告远程力响应，而不是只报告被局域成键力主导的总体 Force RMSE。

### 15.5 建议实施顺序

1. 校准 `pd_guard_triggered` 语义和首次触发 epoch。
2. 完成离线精确谱扫描与 PD 相图。
3. 完成临界软模定位。
4. 完成长程扰动力测试。
5. 再运行必要的多 seed、超胞和 guard 开关训练对照。

详细定义见 `docs/PD_GUARD_LOCALIZATION.md` 和 `docs/LONG_RANGE_FORCE_STUDY.md`。

## 16. 论文主线

1. **方法**：ICTC 等变特征中的端到端各向异性 MBD/长程通道，长程力由能量导数产生并保持守恒。
2. **物理**：区分原子极化率条件数恶化与三维周期集体耦合谱失稳，给出临界相图及软模解释。
3. **验证**：用“局域环境不变、远程环境改变”的反事实测试直接证明非局域力响应。
4. **工程**：量化 PD 稳定化对稳定性、精度、吞吐和 ASE/AOTI/LAMMPS 部署一致性的影响。

核心论点不应仅是“加入 MBD 后总体 RMSE 降低”，而应是：局域模型无法响应截断半径外的环境变化，本方法恢复了方向相关、能量守恒的非局域力，同时识别并控制了周期 MBD 的谱稳定边界。

## 17. 参考文献


- 论文: `paper_mace_ictd.pdf` (ICTD 框架理论)
- 项目 README: `MACE-ICTC/README.md`
- 用户手册: `MACE-ICTC/docs/USER_MANUAL.md`
- MACE-ICTC DOI: 10.5281/zenodo.20690950
