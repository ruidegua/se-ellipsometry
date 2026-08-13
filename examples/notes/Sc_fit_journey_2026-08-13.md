# Sc Experimental Data Fit — 2026-08-13 对话备份

## 任务
- 数据: `D:\xiaorui_macOS\scripts\refellips\data\experimental\Sc.dat`(1224 点, 4 列: wl_nm / AOI / psi / delta)
- AOI = 70°, E 范围 0.73-5.07 eV
- 模型: 1 Drude + N Lorentz(后引入 TaucLorentz)
- 工具: se-ellipsometry `fit` / `invert_single` / `forward_psi_delta`
- 关注区: E ≥ 1.5 eV
- 终止标准: Drude.einf=0; 一个 Lorentz 的 Einf vary (bounds 0-20), 其余 Lorentz Einf 固定 0
- 起点: `D:\xiaorui_macOS\scripts\refellips\data\experimental\oscillators_sc_testFIT_0808.csv`

## 关键代码改动(本日)
- `batched_residuals.py`:
  - **重新加回 TaucLorentz 到 `FAST_SUPPORTED_KINDS`**(之前因 4-layer mixed bug 移除)
  - 在 `can_use_batched_stack` 加 guard: 4+ 层 mixed TL+other 退到 refellips fallback
  - 3-layer TL 仍走 fast path (2.49e-14 精度)
  - inline self-test 加 TaucLorentz fallback 验证
- `core/layer.py` 等: 工厂函数支持 TaucLorentz(原本就支持)

## 各 iteration 配置与结果

### Iter 1: 起点 (CSV 原值)
- 1 Drude + 4 Lorentz (L2 En=1.31 fixed, L3 En=3.76, L4 En=1.88 fixed+Einf=0.47 vary, L5 En=5.14)
- RMSE ψ / Δ = 0.287 / 0.236
- E≥1.5 eV ε1 RMSE = 0.151, ε2 RMSE = 0.091

### Iter 2: L4 Einf lb 0.5→0 + 加 L6 at En=2.5
- L4 Einf=0.47 不再撞下界
- RMSE ψ / Δ = 0.278 / 0.204
- L6 Am 撞下界 0.003 (degenerate)

### Iter 3: 移动 L6→En=4.0 + 加 L7 at En=3.0
- 撞 max_nfev (300) 收敛失败, status 0
- L6/L7 都发散 (Am→0.001)

### Iter 4: 回退到 iter 2 + 加 L7 at En=2.0
- RMSE ψ / Δ = 0.279 / 0.205 (基本同 iter 2)
- L6 (En=2.32) Am 仍撞下界

### Iter 5: 释放 L2/L4 En, 拆 L4 为 L4a + L4b ⭐
- 1 Drude + 5 Lorentz (L4 拆 a/b, L4b 保留 Einf vary)
- **L2 En: 1.31 fixed → 1.29 vary**
- **L4a**: Am=0.12, Br=0.42, En=1.64, Einf=0
- **L4b**: Am=1.80, Br=0.91, En=2.03, Einf=0.41
- L3: Am=1.24, Br=0.88, En=3.77
- L5: Am=2.37, Br=0.52, En=5.43
- RMSE ψ / Δ = 0.270 / 0.190
- 存为 `oscillators_sc_iter5_0808.csv`

### Iter 6: 移除 L4a (误判为 dead 振子)
- **退步**: RMSE ψ / Δ = 0.276 / 0.231
- 教训: 小 Am 振子 ≠ degenerate

### Iter 7: 回退到 iter 5 + 收紧 L3 Br bounds (0.44-1.32 → 0.7-1.0)
- bounds 收紧后 fit 结果与 iter 5 **完全一致**
- 5-振子最小是稳定的

### Iter 8: 用 TaucLorentz 替换 L3 ⭐ (当前最佳)
- 1 Drude + 5 振子 (L3 = TaucLorentz, L4a/L4b 保留)
- **关键**: 重新加 TaucLorentz 进 FAST_SUPPORTED_KINDS + 4-layer mixed guard
- **TaucLorentz**: Am=4.34, C=0.93, En=3.65, **Eg=2.61**, Einf=0
- L2: Am=2.64, Br=0.74, En=1.30
- L4a: Am=0.24, Br=0.56, En=1.68
- L4b: Am=1.85, Br=1.06, En=2.07, Einf=0.41
- L5: Am=1.22, Br=0.28, En=5.33
- **最佳**: RMSE ψ / Δ = 0.268 / 0.160
- E≥1.5 eV ε1 = 0.143, **ε2 = 0.042** (大幅改善)
- 存为 `oscillators_sc_iter8_0808.csv` ⭐ 当前最佳快照

## Iter 9: 3.2-4.0 eV dip 探索 (4 个方案均失败,iter 8 仍最优)

### Iter 9b: TaucLorentz En 3.65→3.40 (下移单峰)
- RMSE ψ / Δ = 0.268 / 0.166
- chi2_red = 0.050
- TaucLorentz En 撞**上界 3.6**(优化器不愿下移)
- Am=7.0(被推高)、C=0.99、Eg=2.72
- 结论: En 下移约束无效,fit 自动走回 En~3.6

### Iter 9a: 加 Lorentz at En=3.4 (新振子填 dip)
- RMSE ψ / Δ = 0.268 / 0.158 (Δ 略好,best Δ)
- chi2_red = 0.049
- L6 Am=0.3 **撞下界**(forced bound),L6 En 漂到 3.57
- TaucLorentz En=3.87(被推高让位给 L6)
- 结论: 优化器不认为 L6 是必要的,加进去就萎缩到 bound

### Iter 9c: 联合(b+a) (TL 下移 + 加 L6)
- RMSE ψ / Δ = 0.269 / 0.172 (**最差 Δ**)
- chi2_red = 0.051
- TL En=3.6 撞上界, Eg=3.0 撞上界, L6 Am/Br/En 全撞 bounds

### Iter 9d: L4b (Lorentz) → TaucLorentz
- RMSE ψ / Δ = **1.538 / 1.227** (5.7× / 7.7× 严重退步)
- chi2_red = **1.95** (40× worse)
- Verdict: GOOD → OK
- 全参数撞 bounds: TL L4b Am=4.0 撞上界, Eg=0.77 撞下界
- 根因: 两个 TaucLorentz 形状太相似互相"打架",且 TaucLorentz 缺 Lorentz 的 Einf offset
- 结论: 改 L4b→TL **不是好方案**

### Iter 9 总结
- **4 个方案全部无改进**,iter 8 仍是最佳
- 模型已达上限,"dip"是 TaucLorentz 不对称线形的固有副产物
- 优化器反复走回 En~3.65 附近,说明 fit landscape 在 3.6-3.9 eV 区域是浅的局部极小

### Iter 9e: 释放所有 En bounds 全局重搜
- 释放 L2/L4a/L4b 的 En bounds(目前 L4a/L4b 是 vary 但 bounds 较紧)
- 让 fit 探索更大参数空间

## Iter 9 方案汇总对比

| 方案 | RMSE ψ | RMSE Δ | chi2_red | E≥1.5 eV ε2 | 状态 |
|---|---|---|---|---|---|
| Iter 8 (baseline) | **0.268** | 0.160 | **0.049** | **0.042** | ✓ 最佳 |
| 9b (TL En下移) | 0.268 | 0.166 | 0.050 | 0.044 | 无改善 |
| 9a (加L6) | 0.268 | **0.158** | 0.049 | 0.045 | Δ 略好, ε2 略退 |
| 9c (b+a) | 0.269 | 0.172 | 0.051 | 0.049 | Δ 退 |
| 9d (L4b→TL) | 1.538 | 1.227 | 1.95 | 0.516 | ❌ 严重退步 |

## 文件清单 (本日产出)
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\fit_sc_experimental.py` — 迭代 fit 脚本 (支持 --iteration 1-9, --iter_sub a/b/c/d, --max_nfev)
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\plot_sc_fit_results.py` — plot 脚本 (iter 5/8 模型)
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\save_sc_oscillators.py` — 快照保存 (--iter 2/5/8)
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\_dbg_psi_dip_3p2_4.py` — 3.2-4.0 eV dip diagnostic
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\_dbg_stack_vs_refellips.py` — 4-layer mixed stack bug diagnostic
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\data\oscillators_sc_iter4_0808.csv` — iter 1 快照
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\data\oscillators_sc_iter5_0808.csv` — iter 5 快照
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\data\oscillators_sc_iter8_0808.csv` — iter 8 快照 ⭐
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\sc_fit_results.png` — 当前 fit 4 联图
- `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\notes\Sc_fit_journey_2026-08-13.md` — 本备份文件
- `D:\xiaorui_macOS\scripts\se-ellipsometry\src\se_ellipsometry\fitting\batched_residuals.py` — 修改: 重新加 TaucLorentz 到 FAST_SUPPORTED_KINDS + 4-layer mixed guard

## 当前最佳 (iter 8)
- 全谱 RMSE: ψ 0.268°, Δ 0.160° (1224 点)
- E≥1.5 eV RMSE: ψ 0.195°, Δ 0.158°, ε1 0.143, ε2 0.042 (768 点)
- 下一目标: 优化 3.2-4.0 eV 区 dip (iter 9b/a/c/d) → 全部失败,iter 8 仍最优
- 备选方案: iter 9e 全局重搜(释放 En bounds)→ 进行中
