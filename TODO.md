# GasLab 待办与技术债清单

更新日期：2026-12-25  
分支：`chore/docs-tests`（基于 `fix/p2-cleanup`）；P0/P1/P2 与文档/测试基础设施已完成；本地里程碑 tag `M0`–`M4`、`baseline-2026-12-24`。  
验证基线：本轮本地 `cargo test --release` **150/150 通过**（19.99s）；P0-01–09 后 **173 lib + 1 bench**；P1-01–06 后 **185 lib + 1 bench**；P1-11–17 后 **199 lib + 1 bench**；P1-08、P1-18、P1-20–24 后 **210 lib + 1 bench**；P1-19 后 **210 lib + 2 bench**；P2 后 **218 lib + 2 bench**；文档/测试基础设施完成后 `cargo test` 当前 **212 lib + 14 ignored + 2 bench 通过**（重型 `cargo test --lib --bins -- --ignored --test-threads=1` 14/14 通过，11.73s；`validate --cases aero,fsi` 复核与 P2 后一致；像素基线 `tests/golden/*.ppm` 32 张）。四份只读子代理审查（求解器物理 / 应用交互 / 渲染性能 / 测试验证文档）均为静态审查；未做实时交互视觉验收。

## 当前方针

1. **先修 P0 信任债**：会让物理结果错误、读数误导、控件静默失效或状态损坏的问题。
2. **结构债遇到顺手拆**：拆超长文件、补文档等碰到再做，不做全面卫生检查。
3. **新功能开发推迟**：本阶段只修 bug 和收口，不新增玩法/物理/渲染功能。
4. **暂缓项保留原因**：明确搁置的内容见最后一节，不混进本轮。

分档：
- **P0**：信任债，优先集中处理；
- **P1**：重要正确性 / UX，清完 P0 后下一批或顺手修；
- **P2**：清理、小读数偏差、低优先项；
- **结构 / 文档 / 流程**：机会式处理；
- **暂缓 / 已搁置**：本轮不做。

---

## 一、P0 · 信任债（最优先）

### [x] P0-01 可压缩 CFL 上界与状态夹断仍是静默非守恒（原 BUG-18 本体）

- **位置**：`src/fluid/shaders/compressible.wgsl:62-65, 74-90, 468-470, 534-538, 543, 574, 689, 856`；`src/fluid/compressible.rs:46-51, 55-65`
- **现状**：
  - 夹断盒为 `RHO_MIN=0.03 / RHO_MAX=12 / P_MIN=0.015 / P_MAX=32 / |u|<=8`，`cons_to_prim` / `prim_to_cons` 无条件夹断，每步静默破坏质量与能量守恒；
  - `dt_sub = 0.068*dx`、substeps 固定 4/6/8/10，注释称最大波速 ≤6.2 时 CFL≤0.42；按夹断盒允许范围 `|u|+c` 可达约 46.6，实际 CFL 可到 ~3.17；
  - **没有任何运行时夹断计数或告警**；`reduce.wgsl` 只统计末帧原始值饱和格，看不到子步内夹断；
  - `compressible.wgsl:593-600` 的辐射冷却每帧从内能扣能量，是第二个未记录的静默能量汇。
- **修复方向**：按实际允许状态收紧上界并重算 `dt_sub/substeps`（或按实测波速减子步）；越界时显式失效/告警并累加夹断计数进 `SimStats`，而不是每步静默夹回；将辐射冷却等非守恒源项具名并在 UI/说明中标注。
- **备注**：`P_MAX` 单一来源随本条一起做（见 P0-02）。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：
  - 状态上界收敛到 `src/fluid/bounds.rs`：`RHO∈[0.04,12]`、`p∈[0.015,16]`、温度比 `θ≤24`（耦合 `p≤ρ·P_AMB·θ_max`）、`|u|≤4`；最大声速 `√24`，最大波速 `|u|+c≤4+√24≈8.90`。
  - `euler_cfl_schedule` 按 `CFL≤0.40` 重算 `dt_sub=0.40·dx/MAX_WAVE_SPEED`，substeps 改为偶数 `6/10/12/16`；所有允许状态都满足 CFL 上界。
  - `compressible.wgsl` 在守恒写入/源项/发射器及边界 ghost（含高节流 plenum 密度上界、固壁 ghost）做显式盒约束并 atomic 计数，`reduce.wgsl` 归约进 `SimStats.euler_{rho,pressure,velocity}_clamps`；`1e-5/1e-4` 舍入容差避免边界态与速度修复的跨类/重复计数；通量重构的 MUSCL/正性限幅为内部通量保护不计入。UI 状态栏/Physics 卡显示 clamps 警告与边界说明；辐射冷却（θ>1.85）、sponge/outflow 吸收和夹断作为具名非守恒项在 UI 与 `docs/design.md` 标注。
  - 回归测试：`src/fluid/tests_bounds.rs`（CFL 上界、压力/密度夹断计数且场仍满足盒约束、速度夹断计数、精确边界态零误计、仅速度越界不虚增压力计数、高节流 plenum 密度夹断计数）。

### [x] P0-02 `P_MAX` 三处真源不一致（32 vs 25）

- **位置**：`src/fluid/shaders/compressible.wgsl:65`（32）；`src/validation/cases_compressible.rs:18-22`、`src/bin/bench/metrics.rs:6-9`（25）；`src/bin/validate.rs:383-385`
- **现象**：validate/bench 按 25 夹断后再算波速/CFL/饱和格，会把 `25 < p <= 32` 的真实状态误报为饱和、低估 `max_wave_speed/max_cfl`（最高约 12%）；DMR 的 SKIPPED 文案仍打印 `P_MAX=25.0`。
- **修复方向**：把上界常量收敛到库层单一来源（如 `fluid::compressible` 导出，WGSL 用字符串拼接注入或用 const 注入），validate/bench/文案全部引用；DMR 结论仍成立（`p2≈62.38 > 32`，约 1.95×，且受方形域限制），只需更新数字。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：新增 `src/fluid/bounds.rs` 作为唯一常量源并通过 `// __EULER_BOUNDS__` 注入 `compressible.wgsl`；`validation/analytic.rs`、`cases_compressible.rs`、`bench/metrics.rs`、`validate.rs` DMR 文案全部引用同一来源；按新 `P_MAX=16`，DMR `p2≈62.38` 为 3.90×，阻塞结论仍在。

### [x] P0-03 bench 可压缩指标从带 pad 的守恒缓冲区按可见 n² 错位读取

- **位置**：`src/bin/bench/metrics.rs:311-319, 222-228, 336`；对照 `src/validation/fields.rs:123-133`、`src/fluid/mod.rs:241-251`
- **现象**：`compressible_conserved()` 实际布局是 `(n+2·pad)²`，bench 只读 `dims.vel_cells()`（n²），把左上角（含 pad 区）当可见场，又用可见 n×n 的 solid 掩码按同一 `idx` 过滤。`mass/total_energy/rho/p/max_wave_speed/max_cfl/saturated_cells` 全部错位，这是目前“夹断可观测性”的唯一入口。
- **修复方向**：改读 `compressible_total_cells()` + `unpack_compressible_visible`（或给 `GpuFluid` 加可见解包只读接口），solid 掩码用解包后的可见数组。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：bench 按 `compressible_total_cells()` 读回 padded 缓冲区后 `unpack_compressible_visible`，与可见 solid 掩码对齐；bench 输出加入 `SimStats` clamp 计数；新增 `src/bin/bench/metrics.rs` 回归测试验证 mass/energy/wave/CFL/saturation 与可见解包一致。

### [x] P0-04 Supersonic FSI 硬编码 `force_gain = 10`，与显示气动力差 10 倍

- **位置**：`src/fluid/rigid_body.rs:32-36, 44-45`；`src/scales.rs:284-313`、`src/fluid/forces.rs:27-39`
- **现象**：Supersonic 下刚体积分用 `inv_m = 10 / mass`、`inv_i = 10 / I`，而 UI 气动力天平和 Aero 读数展示的是未乘 10 的 `raw.fx/fy/torque` 换算值；同一组力/质量/惯量的加速度与读数不一致，用户无法复核 $F=ma$，且该增益不随网格或 `domain_m` 变化，是纯魔法数。
- **修复方向**：去掉该增益（必要时用正确质量/冲量尺度解决声学时间），或把它显式化为按模式配置的耦合系数并进入读数/说明；确保刚体实际受力与 UI 显示使用同一份有效力。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：删除 `force_gain` 与 `step_rigid_bodies` 的 `solver_mode` 参数；刚体在所有模式下直接用 `raw_force / mass`、`raw_torque / I` 积分（压缩态无量纲化下即声学时间 $F=ma$），UI `compute_aero_forces` 对同一份 raw 力只做 N/m 单位换算；新增 F=ma/角加速度回归测试，Supersonic 自由体爆轰测试按正确耦合幅度更新阈值（不再依赖 10× 魔法增益）。

### [x] P0-05 彩虹发射器每帧改写场景颜色，把 Undo 历史冲掉

- **位置**：`src/app/frame.rs:295, 326-328`；`src/scene.rs:263-271`；`src/history.rs:16-35`；对照 `src/project.rs:213-221`
- **触发**：加载 `Vortex Ring Cannon` 预设（带 `.with_rainbow(true)`），或在 Inspector 把任意 smoke emitter 切为 Rainbow，运行约 1 秒后 Ctrl+Z。
- **现象**：`tick_rainbow_emitters` 每帧改写 `color_rate[0..3]` → `sim_time` 推进 → `commit_if_changed` 每帧压入新快照，50 步栈不到 1 秒被冲满；Ctrl+Z 只回到上一帧的肉眼不可见颜色变化，之前的所有编辑不可撤销。
- **修复方向**：`SceneSnapshot::capture` 对 `is_rainbow()` 的 emitter 清零 `color_rate[0..3]`（与 `LiveBaseline::capture` 一致），或把 rainbow 颜色改为上传 uniform 时即时计算，不写入长期 `scene` 状态；补对应测试。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：新增 `EmitterGpu::stable_snapshot()` 清零 rainbow 的时间派生 RGB，`SceneSnapshot::capture`、`LiveBaseline::capture`、`ProjectRecipe::capture_from` 统一使用；实时 `tick_rainbow_emitters` 继续驱动显示；新增 30 帧 rainbow 动画不推 Undo 快照且真实编辑仍可撤销的回归测试。

### [x] P0-06 体制切换边界归一化单向，Reset / Undo 绕过

- **位置**：`src/actions.rs:340-362, 301-305`；`src/project.rs:132-173`；`src/fluid/boundary.rs:512-515`；`src/fluid/shaders/project.wgsl:98-103, 171-175`
- **触发**：
  1. 加载 `Supersonic Wedge / Scramjet Combustor / Transonic Airfoil`（`MachFreestream`）→ 顶栏切 Low-Mach → 按 `R`（Reset）；
  2. 同上切 Low-Mach 后 Ctrl+Z；
  3. 切 Low-Mach 再切回 Supersonic。
- **现象**：`MachFreestream` 编码为 `10 + speed`；切 Low-Mach 时只把模式改成 Plenum，不清 `speed`、不回写 `projects.active.boundary`；Reset/Undo 恢复为 Mach 后，Low-Mach 投影 shader 直接把 `12.02` 当入口速度用（滑块范围仅 0.10–2.50），产生极端射流；再切回 Supersonic 时端口变成 Plenum，`speed=2.02` 变成约 14× 压比入口。
- **修复方向**：把“按 `solver_mode` 归一化 boundary”下沉到唯一入口（载入校验 / `ProjectRecipe::apply`），Mach 与 Plenum 参数分开存或按模式换算；`SetSolverMode` 同步更新 `projects.active.boundary`；历史快照要么包含 `solver_mode`，要么 undo 后按当前模式重新归一化；补切换→Reset、切换→Undo、往返切换三条回归测试。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：`BoundaryConfig::normalize_for_mode` 为唯一归一化入口，并记录 `mach_saved` 以在切回 Supersonic 时恢复 MachFreestream（保留原 Plenum 来源）；`ProjectRecipe::apply`、`select_builtin/saved/blank`、`capture_from`、`SetSolverMode`、Undo/Redo 全部归一化；Undo/Redo 归一化后回写当前历史游标以免破坏 redo/重复提交；`paint_span`/`update_port_span`/`toggle_port_kind` 保留参与端口的 `inflow_mode` 与 `mach_saved`（合并冲突时 Mach 优先）；动作层在 Low-Mach 拒绝 Mach 入口模式；`SetSolverMode` 同步 `projects.active.boundary`；切换→Reset、切换→Undo/Redo（含 redo 保持与不重复提交）、Mach/Plenum 往返及 span/toggle 编辑后往返回归测试。

### [x] P0-07 切 Low-Mach 时未归一化 Acoustic 发射器与工具模式

- **位置**：`src/actions.rs:345-351`；`src/fluid/shaders/emitters.wgsl:62-65`；`src/ui/inspector.rs:818-835`；`src/tool.rs:346-356`
- **触发**：加载 `Acoustic Double-Slit / Phased Array` → 切 Low-Mach → 选中该发射器，或直接用 Emitter 工具新建。
- **现象**：发射器实际仍在做 ±热量正弦调制（`signed_heat` 被 sin 乘），但 Inspector 把 Acoustic 伪装成“Continuous”且按钮是空操作；Frequency/Phase 不显示；工具侧 `emitter_mod_mode` 残留 Acoustic，新建发射器继续继承。
- **修复方向**：`SetSolverMode(Incompressible)` 同时把已有 Acoustic 发射器和 `tool.emitter_mod_mode` 归一到 Continuous（或明确在 Low-Mach 下禁用并置灰，同时 `trig_active` 不掩盖真实 mode）；补回归测试。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：`SceneObjects::normalize_for_mode` / `EmitterGpu::normalize_for_solver_mode` 在模式切换、`ProjectRecipe::apply`、载入/Reset 队列、Undo/Redo、剪贴板粘贴/复制中把 Low-Mach Acoustic 发射器与工具模式归一到 Continuous；场景/工具动作层拒绝在 Low-Mach 重新设 Acoustic；`emitters.wgsl` 在 Low-Mach 对 mode 3 直接退化为连续输出；Inspector 移除把 Acoustic 伪装成 Continuous 的 `trig_active` 映射；补回归测试。

### [x] P0-08 M4-1 验证基线全部早于 HEAD 的物理改动，需重跑

- **位置**：`bench-results/m4-1-convergence.md:4`（基于 `6a4c610`）；`src/validation/tests.rs:99-110`；`src/bin/validate.rs:12-14`
- **现象**：其后 `fcfafda`（速度/示踪剂/温度改 MacCormack）、`1c3c8ec`（反应 Euler、非反射出流）、`6edfd6a`（sponge，`dt_sub` 改 0.068·dx）都会改变数值结果；TG 阶数、楔形 `+2.30/+1.52/+0.63°`、f32 地板等结论均过期。楔形断言 `beta_err_deg < 3.0` 对旧 256 网格实测 2.30° 余量仅 0.7°，且对测量窗口敏感（`m4-1-probe-tracer-wedge.log:14-16` 在 x=0.55 测得 `-7.47/-7.00/-6.34°`）。
- **修复方向**：在 HEAD 重跑 `validate --cases tg,tracer,thermal,wall,plume,sod,vortex,wedge`，更新 `m4-1-convergence.md` 与 TODO 引用；楔形输出多个测量窗口的 β，避免单窗口定论。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：在 HEAD 重跑 `validate --grids 256,512,1024` 全部 13 个 case 并更新本地 `bench-results/m4-1-convergence.md` / `.raw.log`（均 gitignored）；楔形新增 `near-apex/primary/downstream` 三窗口输出（256 主窗口误差 +2.294°，下游窗口 -7.247°，均报告）；`validate` 的 probe_x 改为引用 case 结果；楔形测试校验三窗口有限与主窗口阈值。

### [x] P0-09 `validate` 套件未覆盖任何 HEAD 新物理

- **位置**：`src/bin/validate.rs:12-14`（仍只有 9 个老算例）；`src/validation/mod.rs:1-32`
- **现象**：反应爆轰、RDE、脉冲/声波发射器、sponge 吸收、FSI 刚体、气动力都只有 64² 的定性 GPU 单测；部分对外宣称定量结论（“Ma 3.5+”“CJ detonation pressure”）缺少解析/收敛对照。
- **修复方向**：至少补四类定量验证：1D 含化学起爆速度/峰值压力 vs CJ 理论、sponge 入射激波反射系数、Pinned 叶片稳态转速或力矩平衡、气动力与动量通量守恒对照；纳入 `validate` 清单。
- **完成（2026-12-25，`fix/p0-trust-debt`）**：新增 `cases_detonation/sponge/fsi/aero` 四个 validation case 与对应单测并纳入 `validate`（13 case；P0 时固定验证网格 128/128/64/128，P1-01 取消刚体软化滞后后 FSI 升至 128/128/128/128）：
  - CJ 爆轰：`Ma_CJ=3.970`，实测阵面速度 3.812（-3.97%），峰值压力 8.191（1.193× CJ），剩余燃料 0.344，`sat=0`；
  - sponge 反射：相对刚性壁反射峰值比 0.0261（2.6%），wall 0.2967 / sponge 0.0078；
  - Pinned 转子（N=128，P1-01 后复测）：末帧 GPU 力矩 +3.880322e-3 与独立 CPU 读回压力场轮廓积分 +3.880322e-3 一致（相对误差 0.00001%），展开总转角 +813.08°，ω 均值 3.08 rad/s（末 30 帧 ω 范围 [-3.95, 13.94]，允许流致反转）；验证独立力积分对照与两向 FSI 驱动，不宣称稳态转速；
  - 气动力：Mach 2 楔形 `raw.fx=7.849e-2` vs 控制体动量+压力通量平衡 `7.519e-2`（4.21%），Fy 对称近 0，`sat=0`。
  - 报告与原始日志已更新；新物理 case 为固定网格定量/回归用例，非网格收敛研究。

---

## 二、P1 · 重要正确性与 UX

### FSI / 刚体

- [x] **P1-01 Supersonic 运动固体非守恒，且壁面位置滞后于刚体姿态**  
  位置：`compressible.wgsl:483-487, 181-186`；`solid.wgsl:24-36`；`tool.rs:326`（`tau_land` 默认 0.08）；`app/frame.rs:334-337`。  
  现象：非活动流体格每个 RK 子步写回静止环境（质量/能量被凭空产生/吸收且不记账）；`is_solid_cell` 用滞后的 `solid_fraction >= 0.98`，一阶滞后 τ=80ms，高速旋转时壁面与 SDF 力积分错位。  
  方向：至少在文档标注这是非守恒的 cut-cell-less 模型；中期让 `solid.dt` 按模式换算、壳体更新与刚体同频或对刚体运动关闭软化；长期做部分体积通量。  
  - **完成（2026-12-25，`fix/p1-rigid-solid`）**：`docs/design.md` 顶部明确标注 cut-cell-less 浸入边界非守恒（Supersonic 非活动格逐 RK 子步写回静止环境、不做部分体积通量）；`solid.wgsl` 对最近形状为运动刚体的格子直接跟踪当前 SDF（取消 `tau_land` 软化滞后），静止形状保留软落地；`write_solid_uniform` 内部统一按 `GpuFluid::step_dt()` 提供 `solid.dt`（Low-Mach `FIXED_DT`、Supersonic 外步声学时间），并更新所有调用点；新增运动刚体即时贴合 vs 静止形状软化的 GPU 回归测试。由于取消薄叶片软化滞后，FSI 验证固定网格由 64 升至 128（64 网格硬壳体欠分辨导致转子近失速）。长期部分体积通量仍暂缓（见暂缓节）。

- [x] **P1-02 刚体无扫掠接触（隧道）+ `dt.min(0.05)` 静默截断追帧时间**  
  位置：`rigid_body.rs:6-12, 26, 68-94, 86-88, 117-170, 172-267`；`solid.rs:326-328`。  
  现象：Free 体速度上限 3.5，Low-Mach 追帧 `rigid_dt` 可达 8/120≈0.0667，单帧位移可达 0.175，大于薄板厚度（可到 0.016）与墙余量；`dt.min(0.05)` 把 0.0667 截成 0.05，刚体时间比 `sim_time` 少 25% 且无提示。  
  方向：对 Free 体做子步/扫掠线段接触（按 `max_speed·dt` 细分子步）；不要截断 dt，改为按匀速切子步或把上限提高到 ≥ `FIXED_DT·MAX_SUBSTEPS`；补 `MAX_SUBSTEPS` 路径测试。  
  - **完成（2026-12-25，`fix/p1-rigid-solid`）**：删除 `dt.min(0.05)`；按当前线速度/角速度与最大加速度求每步位移上界，将本帧积分/接触自适应切子步使单子步位移 ≤ `SWEEP_MAX_TRAVEL=0.008`（最小固体厚度 0.016 的一半），接触迭代在每个子步执行；新增 `FIXED_DT·MAX_SUBSTEPS` 全 dt 位移不减（0.1989 vs 截断 ~0.149）与自由体高速撞 0.016 薄墙不穿透/反弹回归测试。

- [x] **P1-03 Undo/Redo 丢弃刚体 ω 与线速度；拖拽/改角度被 `sync_dynamic_poses` 吞进基线**  
  位置：`history.rs:20-28, 37-42, 90-105`；`app/frame.rs:312, 326-328`；`input.rs:180-194`；`actions.rs:147-149`。  
  现象：快照清零 `meta[2]`（ω）与 `xform[2..4]`（速度），Undo/Redo 后所有刚体停转/停速；`sync_dynamic_poses` 在拖拽/改角度时先把新位姿写进当前游标快照，导致编辑不可撤销。  
  方向：明确 ω/速度是否属于 undo（属于则同步进快照，不属于则改成非 undo 运行时字段）；拖拽/存在非动态差异时跳过 `sync_dynamic_poses`；统一 `ProjectRecipe::capture_from`、`copy_selected`、历史快照三处 ω 语义。  
  - **完成（2026-12-25，`fix/p1-rigid-solid`）**：明确 ω/线速度属于 Undo 状态：`SceneSnapshot` 保留速度/ω，`sync_dynamic_poses` 同步动态体位姿+速度+ω 进当前游标，但先比对 `configuration_key`/边界/发射器，存在非动态差异时跳过；应用层在 UI 动作后先提交编辑快照，拖拽实体期间跳过同步；Undo/Redo 恢复速度与 ω。项目保存 `ProjectRecipe::capture_from`、剪贴板 `copy_selected`/粘贴统一经 `ShapeGpu::rest_state()` 清零速度与 ω（新保存/粘贴从静止开始）。新增 Undo/Redo 保留刚体速度/角速度、角度编辑在同步前提交且可撤销、非动态差异跳过同步等测试。

- [x] **P1-04 带 Pinned/Free 刚体的预设/存档高亮立刻被清掉**  
  位置：`src/project.rs:199-209, 233-251, 423-427`。  
  现象：`LiveBaseline::capture` 只清速度与选中位，没归一化动态体的位姿、角度与 ω；一帧后 `matches_live` 不匹配，`active_preset=None`、`active_saved_idx` 清空（影响存档行高亮与删除/另存分支）。  
  方向：`LiveBaseline::capture`/`matches_live` 对 `is_dynamic()` 的形状忽略位姿、角度与 ω。  
  - **完成（2026-12-25，`fix/p1-rigid-solid`）**：`ShapeGpu::configuration_key()` 统一归一选中位与动态体位姿/角度/速度/ω，`LiveBaseline::capture` 使用该 key；新增动态转子移动/旋转/改速度/改 ω 后高亮保持、改半径后失效的回归测试。

- [x] **P1-05 `ForceBalance` 回读无 NaN/Inf 检查、无单测、旧力可重复施加**  
  位置：`src/fluid/forces.rs:167-173, 191-218, 220-222`；`src/fluid/mod.rs:339-346`。  
  现象：`poll` 直接 `copy_from_slice` 不做 `is_finite`，一次 NaN 进入 `step_rigid_bodies` 后 `clamp` 仍返回 NaN，刚体 pose 永久 NaN；mapping 慢于 1 帧时同一份旧力重复积分；删除刚体后 `cached` 尾部仍有旧值。  
  方向：`poll` 检查有限性并记可见失效标志（不静默）；标记 stale；shape_count 变化清零尾部；搬一份与 `StatsReadback` 同风格的状态机测试。  
  - **完成（2026-12-25，`fix/p1-rigid-solid`）**：`ForceBalance` 增加 `fresh/error/cached_count/copy_count/published_count`；`schedule_copy` 置 stale，`take()` 每次新回读仅消费一次（否则返回零力），mapping 重叠调度忽略；回读校验 fx/fy/torque/ref_len 有限性，非有限则清空缓存并记录错误，应用层在帧首弹 toast 并写 stderr；`shape_count` 缩减时清零缓存尾部；新增 GPU 状态机测试覆盖 fresh/stale、重叠调度、尾部清零与 NaN 拒绝；`step_rigid_bodies` 改为直接索引 forces 去掉 `unwrap_or_default`。

- [x] **P1-06 拖拽刚体分支无测试，拖拽期间 Free 体 ω 未冻结**  
  位置：`rigid_body.rs:40, 43, 64`；`app/frame.rs:310`。  
  现象：`dragged_idx` 全仓库只有一处调用、零测试；被拖 Free 体仍保留拖拽前残留转速，松手瞬间飞出；`forces.get(i).unwrap_or_default()` 为死防御。  
  方向：拖拽期间冻结/清零 ω 或按指针速度给角速度；补拖拽-松手测试；`forces` 直接用索引。  
  - **完成（2026-12-25，`fix/p1-rigid-solid`）**：`update_solid_drag_velocities` 对 MoveSolid/RotateSolid 冻结 ω（旋转手柄同时清零线速度，暂停拖拽清零指针速度），`step_rigid_bodies` 对被拖体强制 `ω=0` 且跳过受力/接触；新增自由体拖拽-松手（保留指针线速度、零残余角速度、松手后不旋转）与旋转手柄冻结测试，并覆盖 `dragged_idx` 分支。

### 边界 / 发射器 / 双模式

- [x] **P1-07 `BoundaryConfig::paint_span` 静默重置 `InflowMode`**  
  位置：`boundary.rs:466-477, 385-395, 366-383`；`scene.rs:98`。  
  现象：改 Inflow port 的 Center/Width、切换 kind 再切回、或边界刷同位置再涂一下，`inflow_mode` 被重置为 `TotalPressurePlenum`；Ma 2.0 风洞入口变成约 13.8× 总压入口，无提示。  
  方向：`paint_span` 合并/重建时继承参与合并 port 的 `inflow_mode`（明确冲突规则）；`update_port_span`/`toggle_port_kind` 传入原 mode；补保留 `MachFreestream` 回归测试。  
  - **已确认解决（P0-05/06/07，2026-12-25）**：`paint_span_with_mode` 合并同 kind 端口时继承参与端口 `inflow_mode`/`mach_saved`（冲突规则 Mach 优先，`mach_saved` OR），`update_port_span`/`toggle_port_kind` 传入原 mode；`span_edit_and_toggle_preserve_inflow_mode_and_mach_saved_across_modes` 覆盖 span 编辑/kind 切换/切回 Supersonic 恢复 Mach。

- [x] **P1-08 One-Shot 发射器窗口写死且过期后永久静默无效**  
  位置：`compressible.wgsl:718`（0.13）、`emitters.wgsl:55`（0.25）、`emitter.rs:17`（`ONE_SHOT_IGNITE_WINDOW=0.13` 无引用）；UI `inspector.rs:520` 附近。  
  现象：运行超过窗口后新建或改为 1-Shot 的发射器两个 shader 都直接跳过，UI 仍显示 active；`sim_time` 加发射器不归零；同一“1-Shot”双模式窗口与物理语义不同（Low-Mach 恒强度发射 vs Supersonic 定向爆燃+尾部吹扫）。  
  方向：窗口做成每发射器字段或记录起始 `sim_time`（或注入 uniform 共享常量），双模式统一；超窗后在 UI 标灰/提示。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`EmitterGpu.mod_extra` 记录运行时 one-shot 起始模拟时间（不序列化、不参与配置相等比较），`ONE_SHOT_IGNITE_WINDOW=0.13` 经 `EmitterUniform.one_shot_window` 共享给两个 shader，窗口按 `sim_time - start` 双模式统一判定；放置/切换为 1-Shot/粘贴/复制时按当前 `sim_time` 装订，模拟重置归零重新装订。Inspector 超窗显示 `Fired` 与重新装订提示，overlay 过期标记变灰；补 helper、action、scene、Low-Mach 与 Supersonic GPU 超窗/晚放置回归测试。

- [x] **P1-09 Low-Mach 下 Acoustic 发射器是半成品语义**  
  位置：`emitters.wgsl:49-67, 105, 156, 230`；`inspector.rs:818-835`。  
  现象：mode 3 直接返回有符号 sin；tracer 只取正半周；`alpha = 1 - exp(-rate·gain·w·dt)` 在 gain<0 时 `alpha<0`，`mix` 反向且幅度更大，温度通道产生净降温漂移；与 Supersonic 等熵单极子不是同一物理；没有 Low-Mach Acoustic 测试。  
  方向：Low-Mach 下禁用 Acoustic 并注明仅 Supersonic 可用，或改为对称小量源项（`alpha≈rate·gain·w·dt`、tracer 用 `abs(gain)`）并补测试。  
  - **已确认解决（P0-05/06/07，2026-12-25）**：采用“Low-Mach 禁用 Acoustic”方案：`EmitterGpu::normalize_for_solver_mode`、`actions` 的模式切换/工具/模板/粘贴/复制与 Undo/Redo 均归一到 Continuous；`emitters.wgsl` mode 3 在 `params.solver_mode != 1u`（Low-Mach）退化为恒 1 连续输出；`low_mach_normalizes_acoustic_emitters_and_tool_mode`、`low_mach_paste_and_duplicate_normalize_acoustic_emitter` 覆盖。

- [x] **P1-10 高节流 plenum 入口密度被静默夹到 `RHO_MAX=12`**  
  位置：`compressible.wgsl:329-334`；`boundary.rs:156, 346, 472`。  
  现象：port speed 允许到 2.50，`speed ≳ 2.38` 时 `rho_in > 12` 被夹，节流上限突然不再增长。  
  方向：下调 port speed 上限并在 UI 提示，或标记为夹断（随 P0-01 计数）。**现状（2026-12-25）**：plenum 入口密度上界夹断已纳入 `euler_rho_clamps` 并在 UI 显示。  
  - **已确认解决（P0-01，2026-12-25）**：`boundary_ghost` plenum 分支的 `gr = rho_in` 经 `enforce_prim_bounds` 夹断并 `count_clamp_mask(CLAMP_RHO)` 计入 `SimStats.euler_rho_clamps`，状态栏/Tune 显示总夹断与分项。

### 状态与交互

- [x] **P1-11 拖动 Inspector/Tune 滑块逐帧提交 Undo 快照**  
  位置：`app/frame.rs:326-328`；`input.rs:97-99`；`app.rs:186-188`；`ui/inspector.rs:42-55`。  
  现象：`commit_if_changed` 只看画布 `is_dragging`，拖任意滑条约 1 秒就压满 50 步历史，Ctrl+Z 只退一格。  
  方向：滑条手势期间不提交（egui `is_using_pointer` / pointer release 判定），或对连续同字段编辑做合并。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`UiOutput` 暴露 `ctx.egui_is_using_pointer()`，`AppSession::ui_pointer_active` 在 UI 手势期间阻止 `commit_scene_if_idle()` 提交（含物理步后第二次提交），指针释放后一次提交最终值；`scene_edit_pending` 防止滑条编辑动态刚体角度时被 `sync_dynamic_poses` 吞掉。新增 session 合并提交/动态角度 sliver 测试与 headless egui 指针按下/保持/释放状态测试。

- [x] **P1-12 跨工具保留异类选择，滚轮/Delete/Inspector 作用到上一个工具的对象**  
  位置：`actions.rs:42-50, 569-572`；`scene.rs:206-218`；`input.rs:276-288`；`ui/panels.rs:259-285`。  
  现象：工具 4 选中圆 → 按 5 进 Vent（或按 6 进 Emitter）→ 滚轮改的是圆大小、Delete 删的是圆、左面板显示圆的 Inspector，Vent/Emitter 创建卡被隐藏。  
  方向：`retain_selection_for_tool` 按工具类型过滤（Select 全保留；Solid/Boundary/Emitter 只留同类型），滚轮/删除/面板共用同一匹配规则。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：新增 `SceneObjects::selection_matches_tool`/`selection_for_tool` 作为唯一匹配规则；`retain_selection_for_tool`、`delete_selected_for_tool`、滚轮命中、左面板 Inspector/头部/提示、输入拾取均共用该规则（Select 全类型，Solid/Boundary/Emitter 仅同类型；专用工具不再拾取异类对象）。新增 scene/actions/input 回归测试。

- [x] **P1-13 保存框每帧抢占焦点，Esc 关不掉**  
  位置：`ui/presets_ui.rs:110-112`；`app.rs:223-231`。  
  现象：`if !resp.has_focus() { request_focus() }` 每帧抢回焦点，egui 的 Esc 放焦后下一帧又被抢回，`handle_key_code` 收不到 Esc；只能点 Cancel/Check，且抢焦点期间点其它 UI 也被夺走。  
  方向：只在打开 prompt 的那一帧 `request_focus()`；在保存框内处理 Esc/Enter。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`UiState::save_prompt_focus_pending` 仅在 `OpenSavePrompt` 置位，保存框绘制首帧请求一次焦点后清除；保存框内直接处理 Esc（`CloseSavePrompt`）与 Enter（`SaveProjectAs`）并限制不抢后续焦点。新增 headless egui 保存框焦点/Enter/Escape 动作测试与 actions 状态清理测试。

- [x] **P1-14 连续 Ctrl+V 全叠在同一点；复制 Boundary 完全静默**  
  位置：`actions.rs:452-458, 459-476`；`scene.rs:162-174`。  
  现象：光标在画布内时 `pointer_uv` 恒为 Some，偏移 cascade 永不生效，连按 3 次粘贴完全重叠；Boundary 不可复制但无 toast。  
  方向：相对上次粘贴位置递增偏移或对相同 target 微调；Boundary 复制给出明确提示。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：新增 `AppSession` 上次粘贴指针/级联计数；同一指针位置连续粘贴每次递增 0.04 偏移（换位置重置，复制克隆/载入复位）；无指针路径仍沿 clipboard 位置偏移。`CopySelection`/`DuplicateSelection` 遇 Boundary 选择给出明确 toast。新增连续三击粘贴坐标与 Boundary toast 回归测试。

- [x] **P1-15 Clean View 隐藏对象仍可命中，着色器残留选中 rim/画笔环**  
  位置：`ui/overlays.rs:239, 347-350`；`ui/mod.rs:73-110`；`input.rs:325-359, 178-205`；`display.wgsl:578-587, 303-307, 564-576`。  
  现象：按 O 进 Clean View 后，点击空白处仍会选中/拖走不可见发射器，原始旋转手柄位置优先抢命中；shader 的选中轮廓与画笔环也未受 clean_view 门控。  
  方向：clean_view 下禁用发射器/手柄命中，或保留必要手柄可见；把 clean_view 传入 shader 两处。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`CanvasInputState::clean_view` 与 UI 同步，Clean View 下禁用隐藏发射器/旋转与瞄准手柄/边界端口命中与右键操作（可见固体仍可拾取/拖动），emit hover 也关闭；display shader 将 `clean_view` 传入 `overlay_solids` 门控选中 rim，并门控画笔环与边界叠层。新增输入 Clean View 命中测试与 toggle 同步断言。

- [x] **P1-16 `delete_saved` 未修正 `active_saved_idx` 位移**  
  位置：`src/project.rs:332-342`。  
  现象：3 个存档加载第 3 个后删第 1 个，`refresh_saved` 重排导致高亮指向错误行或消失。  
  方向：刷新后按路径重新定位 `active_saved_idx`。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`refresh_saved` 重排前记录 active 路径、重排后按路径恢复索引；删除前面存档时高亮随列表移位，删除 active 存档时清空。新增 3 存档删首项/删 active 回归测试。

- [x] **P1-17 `.gaslab` 损坏/旧版静默丢弃，`schema_version` 从不校验**  
  位置：`src/project.rs:13, 293-311, 467-490`；`boundary.rs:66-74`。  
  现象：`refresh_saved` 对解析失败直接 `if let Ok` 跳过；`PROJECT_SCHEMA_VERSION` 只写不读；旧 schema 缺 `inflow_mode` 等字段会整文件消失且无提示；round-trip 用例只断言 title/solver_mode/数量/ports，未覆盖 `mod_ctrl`、`SolidMotion`、density、ω 等新字段。  
  方向：记录解析失败文件并 toast/报错，校验 `schema_version`；补覆盖 `RotatingDetonation`/`AutorotatingRotor`/`AcousticPhasedArray` 全字段往返测试。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`load_project_file` 读取并校验 `schema_version == PROJECT_SCHEMA_VERSION`，解析/读文件/字段/schema 错误写入 `ProjectStore::load_errors`（文件名+原因）；Projects 弹层显示不可读文件清单，打开/刷新的动作给出 toast 提示；不兼容旧版本不静默加载。往返测试改为整份 JSON 等值对比，覆盖 3 个预设以及 `SolidMotion`、density、ω、`mod_ctrl`、边界 `inflow_mode`/`mach_saved`；新增损坏/旧 schema 记录、活跃索引重定位与动作 toast 测试。

### 渲染 / 性能 / 读数

- [x] **P1-18 GI 默认开启且固定 7 个 compute pass，没有 Tracer 消费点时照样全跑**  
  位置：`config.rs:295`；`app/frame.rs:436-437, 100`；`render/radiance.rs:620-673`；`radiance.wgsl:162-163, 170-199, 234-241`；`display.wgsl:210, 431, 531`；`layout.rs:110`。  
  现象：主视图切到 Velocity/Pressure/Vorticity/Temperature 或右栏不可见/不在 Lenses 页时，没有任何像素消费 GI，仍每帧执行 bake+4 级 cascade+resolve+smooth（约 2700 万次采样上限）；这些 pass 无 profiler 槽位、不进 bench。  
  方向：`GiFrameConfig.enabled = sim.gi_enabled && (main==Tracer || (右栏可见且 Lenses 且有 Tracer 诊断卡))`；GI/PIV 纳入 profiler 或提供质量档。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`gi_has_consumer` 仅在 `sim.gi_enabled` 且主视图为 Tracer，或可见 Lenses 诊断卡含 Tracer 时置 `GiFrameConfig.enabled`；无消费者时 `RadianceRenderer::encode_update` 关闭 GI display uniform 并跳过 bake/4 级 cascade/resolve/smooth，测试覆盖主视图/诊断卡/非 Lenses/关闭四类组合。profiler/bench 槽位归 P1-19，未动。

- [x] **P1-19 bench 对 Supersonic 显示路径与新渲染 pass 失明**  
  位置：`src/bin/bench/runner.rs:256-270, 351-368`；`src/gpu/profiler.rs:5-7, 213-226`；`bench-results/` 全部停在 12-24/25 凌晨。  
  现象：bench 的 panel flags 不带 `bit7=compressible` 和 tone 位，Supersonic case 实际走 Low-Mach 显示分支；调 `encode_frame_profiled(..., None, None, ..)`，GI/PIV 不执行、LIC 关闭，默认 app 每帧执行的 GI 未计入 `frame_total`；场景矩阵缺 FSI/力读数/反应/RDE/sponge；TODO 旧“默认性能已达成”数字不再代表 HEAD。  
  方向：bench 补 compressible/tone flags、gi/piv/lic 开关与 FSI/反应 case；profiler 加 GI/PIV 槽位；在 HEAD 重跑 baseline 并记录命令/HEAD/日志路径。  
  - **完成（2026-12-25，`fix/p1-state-ui` @ `e17fb76`）**：bench panel flags 改由 `CanvasInputState::panel_flags` 生成并合并 f16/half-res 位；接入 `GiFrameConfig`/`PivFrameConfig` 与 LIC/optics/flags 配置，GI/PIV 计入 `frame_total`；新增 `RenderTsWriter::compute_writes` 与 GI（7 pass）/PIV（2 pass）时间戳槽位，`FrameTimingsMs` 增加 `render_gi`/`render_piv` 与 `RenderPassActivity`；新增 C8 FSI pinned rotor + 每帧力回读/刚体积分、C9 Scramjet 反应、C10 RDE、C11 sponge、C12/C13 GI+PIV+LIC、C14 Publication+Filmic+f16+PIV/LIC、C15 Darkroom+Filmic+f16+half-res HDR+PIV/LIC（每轮重置 PIV 粒子/trail）；默认每帧 schedule/begin stats 回读，固定矩阵拆到 `src/bin/bench/cases.rs`。在 HEAD 跑完两次完整基准并写入本地 `bench-results/p1-19-baseline-head.md`、`p1-19-baseline-head.raw.log`、`p1-19-baseline-head.run2.raw.log`；默认 C1 GPU frame median 3.748 / 3.510 ms（含 GI），C12/C13/C14/C15 PIV 约 0.10–0.11 ms；C9 Scramjet 256/512 命中已知 P0 预置热点 p-clamp（报告已注明）。

- [x] **P1-20 PIV 时间步用 `substeps.max(1)`，与流场脱节**  
  位置：`app/frame.rs:422-426, 286-294`；`particles.wgsl:146`。  
  现象：>120Hz（144/165/240）或 0 子步帧物理未推进，PIV 仍按一个完整步推进；144Hz 下粒子比流场快约 20%，轨迹与烟不一致。  
  方向：传入实际消费的模拟时间 `frame_step_dt * substeps`，substeps=0 时 dt=0。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`piv_timing` 返回本帧实际消费的模拟时间 `frame_step_dt * substeps` 作为平流 `dt`（暂停或 0 子步为 0），`substeps.max(1)` 移除；`piv_timing` 单元测试覆盖 0 子步、2 子步与暂停。

- [x] **P1-21 Supersonic PIV 寿命/拖尾按声学时间，LIC 动画也慢约 6 倍**  
  位置：`app/frame.rs:293, 422-426`；`compressible.rs:55-65, 417-419`；`particles.wgsl:95-96, 146`；`particles.rs:427-428`；`display.wgsl:175-176`；`ui/mod.rs:66`。  
  现象：n=512 每帧仅约 2.7e-3 声学秒，PIV 寿命 1.6–4.8 变成 10–30 真实秒，trail 纹理长时间累积覆盖全屏；`sim_time` 驱动 LIC 波动和顶部 τ 显示也只有 Low-Mach 的 ~1/6。  
  方向：PIV age/life 与 LIC 动画改用墙钟时间，或单独换算；至少在 UI/文档明确 Supersonic 时间语义。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`ParticleParams.age_dt` 独立驱动 PIV 年龄/寿命（墙钟帧 dt，暂停为 0；0 子步帧仍按墙钟老化），平流仍用实际消费模拟时间；`RuntimeState.anim_time` 墙钟驱动 LIC 动画（暂停冻结、重置归零），顶部 Supersonic 时钟明确标为 `τ_ac`；`docs/design.md` 补充时间语义。

- [x] **P1-22 Supersonic Schlieren 色标与着色映射相反/不符**  
  位置：`display_optics.wgsl:235-244`；`colorbar.rs:115-117, 306-313`。  
  现象：着色器里 ∇ρ=0 最亮（Publication 0.925 / 其余 0.68），大 |∇ρ| 两端变暗；色标却把 0 画在中间色、亮端标成 +∇ρ，按色标会读反。  
  方向：Schlieren 改定性灰度图例（|∇ρ| 越大越暗、刀口方向略不对称），或改着色器与色标一致；补 CPU 色标表 ↔ WGSL 归一化一致性测试。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：着色器统一走 `colormap_schlieren`（Publication 0.925 / 暗色 0.68 基底，大 |∇ρ| 变暗，刀口方向保留轻微不对称），`eval_schlieren_classic` 调用它；CPU `schlieren_knife` 与色标改为同一映射的定性灰度图例，标签 `low / |∇ρ| / high`。新增 CPU 色标表 ↔ WGSL 公式/增益/端点一致性测试。

- [x] **P1-23 Supersonic PIV/LIC 速度归一化错把 Mach 当速度**  
  位置：`display.wgsl:160`；`particles.wgsl:220`；`compressible.wgsl:74-94`；`reduce.wgsl:98`。  
  现象：`stats.max_speed` 在可压缩下是 Mach，而 `sample_vel` 返回以 c0 归一的速度 u；高温区 `|u|=M·sqrt(T/T0)` 可达 2.4×，速度着色/遮罩饱和或错位。  
  方向：Supersonic 时单独归约 `max|u|` 传给 PIV/LIC，或还原 `Ma·c`。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`VelPartialBlock`/`SimStats` 增加独立 `max_velocity`（格子速度幅值最大值，与 Mach 的 `max_speed` 分离），PIV `max_speed` 与 LIC 速度遮罩改用 `max_velocity`；GPU 统计回归验证 `max_velocity` 匹配场速度且不同于 Mach。

- [x] **P1-24 可压缩 Pressure 诊断卡 “peak” 可能是镜像压力**  
  位置：`ui/diag.rs:26-29`；`reduce.wgsl:280-284`。  
  现象：`max_pressure = max(|max_p|, |min_p|)`，膨胀/吸力主导时卡片显示场里不存在的正高压（如真实 142/30 kPa 显示成 172 kPa）。  
  方向：stats 保留有符号 max/min 分别显示，或把 key 改成 `peak |Δp|` 并给换算后的绝对值。  
  - **完成（2026-12-25，`fix/p1-state-ui`）**：`SimStats` 增加有符号 `pressure_min`/`pressure_max`（Supersonic 相对环境、Low-Mach 相对均值），`max_pressure` 继续作为 `max(|min|,|max|)` 供着色/色标；Pressure 诊断卡改为显示实际压力范围（Supersonic `p lo…hi kPa`、Low-Mach `Δp lo…hi Pa`），不再镜像负压；补 reduce GPU 统计与诊断卡格式测试。

---

## 三、P2 · 清理与小问题（顺手修）

- [x] **P2-01 色标与着色器归一化下限不一致**：可压温度 shader `max(...,0.5)`（`display.wgsl:634`）vs 色标 `0.25`（`colorbar.rs:119`）；Low-Mach 速度/压力色标钳到 `0.25/0.05`（`colorbar.rs:128,137`），`diag.rs:39-43` 用未钳制值。统一共用 norm 函数。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `c36ad38`）**：新增 `src/render/norm.rs` 作为唯一下限来源，经 `// __DISPLAY_NORMS__` 注入 `display_colormaps.wgsl`：可压温度下限统一为 0.5，Low-Mach 速度 0.25 / 压力 0.05 / 涡量 1.0 / 温度 0.5，Mach 上限 2.6；`colorbar_ticks` 与 `display.wgsl` / `display_optics.wgsl` 共用同一函数/常量。诊断卡保留实测物理极值（Pressure 仍按 P1-24 显示有符号范围），不走色标下限；补 norm 单测与 shader 字符串一致性测试。
- [x] **P2-02 滑块/Prompt 焦点小问题**：`Focused(false)` 不清 `ModifiersState`（`app.rs:171-173, 222`）；`PendingClears::reset_all` 全仓无位置 true（`actions.rs:607, 617-624`）；`actions.rs:647-655` boundaries/emitters 分支不置 `any`。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `976ca44`）**：`WindowEvent::Focused(false)` 改走 `AppSession::on_focus_lost()`，清空 `ModifiersState` 并取消指针/拖拽状态；删除无调用方的 `PendingClears::reset_all`；boundaries/emitters 清理分支设置 `any = true`，确保随后触发 reduce/stats 回读。补焦点丢失回归测试。
- [x] **P2-03 profiler `paused_reduce` 未跳过子步循环**：`profiler.rs:157-164, 205-211` 会把陈旧槽位累加进 `sim_total`。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `976ca44`）**：时间码解析拆为纯函数 `decode_frame_timings`，`paused_reduce` 为真时只读取 step 0 的 cleanup/stats 槽位并跳过子步循环；补陈旧子步槽位不累加与活动帧槽位求和单测。
- [x] **P2-04 静默上限/硬编码**：`MEDIA_DIM=256`（`radiance.rs:5`，薄壁 <1/256 在 GI 里消失）、`TRAIL_RES=1024`（`particles.rs:8`）、bloom 2048 只 stdout 一次（`bloom.rs:253-264`）；`MAX_LIN_ACCEL 240 / MAX_ANG_ACCEL 480 / CONTACT_RESTITUTION 0.58 / 阻尼 / WALL_MARGIN 0.012 / CONTOUR_SAMPLES 24 / CONTACT_ITERS 3` 都没有 UI/说明（`force_gain` 已随 P0-04 删除）。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `2842ec6`）**：数值不改，只做具名、说明与告警：`MEDIA_DIM` / `TRAIL_RES` / `MAX_HDR_DIM` 改为公开文档常量，Display 面板分别标注 GI 256² 网格、PIV 1024² trail、HDR/Bloom 2048 px 上限；`BloomPipeline` 新增 `cap_warning()`，超限时经 `Renderer::bloom_cap_warning()` 在应用内弹 toast（stdout 仍只打印一次）；刚体加速度/接触/阻尼/边界余量常量公开加文档注释，并在 Motion 卡显示限制行；`docs/design.md` 补上限表。
- [x] **P2-05 死字段/注释与实现不符**：`PanelUniform.flags` bit8 `chamber_light` 未读（`input.rs:94`、`display.wgsl:11-13`）；`GiFrameConfig.is_light` 只打包未消费（`radiance.rs:17, 600`、`radiance_bake.wgsl:86`）；`emitters.wgsl`/`compressible.wgsl` 默认频率 0.15/duty 与 Rust `mod_freq=2.0/mod_duty=0.30` 分叉（`emitter.rs:315-334`、`emitters.wgsl:58-59`、`compressible.wgsl:722-723`）；`euler_apply_sources` 对非改动格也回写夹断（`compressible.wgsl:689-690`）；One-Shot 延迟注释与实现不符（`compressible.wgsl:770-771`）。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `2842ec6`）**：删除 `panel_flags` 未读 bit8/`chamber_light` 参数与 `GiFrameConfig.is_light` 打包字段；发射器调制频率/占空比默认值与上下界收敛到 `emitter.rs` 常量并经 `// __EMITTER_MOD_CONSTS__` 注入 `emitters.wgsl` 与 `compressible.wgsl`，Rust `mod_freq`/`mod_duty` 共用同一归一化函数；鼠标源 `euler_apply_sources` 仅在状态实际变化时夹断回写；One-Shot 注释改为按已装订起始时间的窗口语义。补 emitter 单源回归测试。
- [x] **P2-06 静默采样丢弃/夹断**：`forces.wgsl:219-224` 轮廓采样落域外/墙抗锯齿带直接 return 0 不归一，贴墙/尖前缘会缺一段积分产生净伪力；`emitter.rs:197, 242` 的 `signed_heat` / `cold_fuel_jet` 下限 0.1、`set_mod_freq` 下限 0.15 静默抬高；`presets.rs:476, 503, 515, 533, 561` 的 `PresetScene::incomp` 命名与 Supersonic 预设混用。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `2842ec6`）**：`integrate_sample` 返回带有效样本权重的 `vec4`，被跳过样本权重为 0，`compute_solid_forces` 以 `128/valid_count` 重新归一化剩余轮廓（全有效时系数为 1，既有 `validate --cases aero,fsi` 读数不变）；移除 `cold_fuel_jet` / `one_shot_igniter` / `pulsed_igniter` / `acoustic_source` 与工具 `emitter_signed_heat` 的隐藏下限抬高；`MOD_FREQ_MIN`/`MOD_DUTY_MIN`/`MOD_DUTY_MAX` 统一供 shader 与 Inspector 滑杆使用；`PresetScene::incomp` 更名为 `new`。
- [x] **P2-07 Publication 风格下 Bloom 滑杆无效但仍可拖**：`ui/mod.rs:171`、`display.wgsl:506-538` 早退，`display_tab.rs:229-239` 滑杆未禁用/说明。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `c36ad38`）**：新增 `CanvasStyle::supports_bloom()` 单源，render/bloom 门控、bench 活动标记与 Display 面板共用；Publication 下 Bloom 滑杆禁用并标注原因。
- [x] **P2-08 读数/字段语义重载**：`reduce.wgsl:98, 113, 179, 280-307` 的 `max_speed←Mach`、`max_vort←|∇ρ|` 等按模式变；`scales.rs:141, 170` 的 `FlowDiagnostics` 仍把 `max_speed` 当速度算 Re/Ri（当前 UI 在 Supersonic 隐藏）；`diag.rs` 的 smoke / |∇ρ| 无量纲卡片缺 `(sim)` 标注。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `c36ad38`）**：`SimStats` 字段补模式语义注释；`FlowDiagnostics` 改用 `max_velocity`（物理速度）计算特征速度与 Re/Ri，补混合字段回归测试；诊断卡 smoke 与 `|∇ρ|` 补 `(sim)` 标注。
- [x] **P2-10 验证工具小项**：`validate --cases dmr`（`validate.rs`）是退出码 0 的纯打印 no-op，应在输出/help 标明“未运行阻塞项”（`validate.rs` 与 `cases_wedge.rs` 的 `probe_x` 双真源已在 P0-08 修复）；`.gitignore` 只有 `/target`、`/bench-results/`、`*.log`，`projects/*.gaslab` 未忽略；仓库无 `README.md`。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `d99b841`）**：`validate --help` 与 `--cases dmr` 输出明确标 `BLOCKED (not run)`；`.gitignore` 增 `/projects/*.gaslab`；新增 `README.md` 入口（运行/测试/验证/基准命令与文档入口）。
- [x] **P2-11 f16 测试静默跳过**：`render/tests.rs:400-402` 在无 `SHADER_F16` 适配器上直接 `return` 记为通过，没有 skip 报告。
  - **完成（2026-12-25，`fix/p2-cleanup` @ `d99b841` + 复核修复）**：新增 `test_support::report_skip`，直接写 stderr（绕过 libtest 输出捕获，默认 `cargo test` 可见）；`render/tests.rs`、`fluid/tests_compressible.rs`、`fluid/tests_m2.rs` 三个 f16 测试在无 `SHADER_F16` 时统一打印 `[skip] <test>: adapter does not expose SHADER_F16` 后再返回。

---

## 四、结构 / 文档 / 测试 / 流程（机会式，不做全面卫生检查）

### 文件拆分（超过 500 行的共 30 个，按 HEAD 实测；碰到对应文件时顺手拆）

- `src/fluid/tests_compressible.rs` 1074、`src/ui/inspector.rs` 961、`src/fluid/shaders/compressible.wgsl` 916、`src/fluid/solid.rs` 813、`src/fluid/emitter.rs` 792、`src/presets.rs` 787、`src/actions/tests.rs` 763、`src/fluid/tests_extra.rs` 749、`src/render/shaders/display.wgsl` 714、`src/render/radiance.rs` 675、`src/fluid/pipelines.rs` 664、`src/actions.rs` 664、`src/ui/panels.rs` 655、`src/ui/overlays.rs` 630、`src/render/tests.rs` 625、`src/fluid/boundary.rs` 620、`src/render/panels.rs` 619、`src/ui/mod.rs` 613、`src/app/frame.rs` 609、`src/fluid/rigid_body.rs` 599、`src/bin/bench/main.rs` 599、`src/fluid/compressible.rs` 552、`src/project.rs` 545、`src/scales.rs` 543、`src/input/tests.rs` 534、`src/render/particles.rs` 519、`src/tool.rs` 511、`src/ui/display_tab.rs` 508、`src/fluid/incompressible.rs` 502、`src/fluid/tests_mg.rs` 501

### 文档

- [x] **DOC-01 `docs/design.md` 按 HEAD 重写**
  - **完成（2026-12-25，`chore/docs-tests` @ `eb42c10`）**：按当前 HEAD 重写 `docs/design.md`（定位/范围、技术栈、实际模块树、7 工具与全快捷键表、状态/持久化/Undo/剪贴板、Low-Mach 与 Supersonic 求解器、刚体/FSI/力读数、发射器调制/One-Shot、渲染/UI/共享 norm/上限表、validate/bench/测试基础设施、里程碑与暂缓），清除旧草稿中的过期描述与不存在文件引用。
- [x] **DOC-02 `UI_UX_PLAN.md` 归档或并入设计文档**
  - **完成（2026-12-25，`chore/docs-tests` @ `eb42c10`）**：`UI_UX_PLAN.md` 迁移到 `docs/archive/UI_UX_PLAN.md` 并加归档/过期标头；U4 缺口补为 `fluid::tests_u4::implicit_viscosity_sine_shear_wave_decays_at_analytic_rate`（直接驱动隐式粘性扩散 pass，核对 $e^{-\nu k^2 t}$ 解析衰减，容差 3%）；为直接测试将 `IncompressibleSolver::encode_viscous_diffusion` 抽为复用方法。
- [x] **DOC-03 测试/验证文档**
  - **完成（2026-12-25，`chore/docs-tests`）**：`docs/ui-demo.html` 保持历史原型；README 已有运行/测试/验证/基准/CI/提交规范入口；本地新增 `bench-results/INDEX.md`（gitignored）逐项记录报告日期、分支/HEAD、原始日志与有效性（最新 HEAD 基准 `e17fb76` / `p1-19-baseline-head.md`）。
- [x] **DOC-04 提交规范与里程碑 tag**
  - **完成（2026-12-25，`chore/docs-tests`）**：README 写明单一能力提交与 body 要求；创建本地 annotated tag `M0`=`0c81415`、`M1`=`32c09c5`、`M2`=`0ffe5ab`、`M3`=`1c5a566`、`M4`=`5803e6b`（`baseline-2026-12-24`=`ba636d9` 保留）；TODO 顶部基线/分支状态已更新。

### 测试与验证基础设施

- [x] **TEST-01 测试覆盖缺口（对应上面 P1）**
  - **完成（2026-12-25，`chore/docs-tests`）**：逐项核对并补齐缺口：P1/P2 阶段已有 `dragged_idx`、`dt>0.05`/扫掠、ForceBalance 状态机/NaN/stale、Low-Mach Acoustic/OneShot、`paint_span`/InflowMode、`euler_cfl_schedule` 网格 CFL、Slider 手势合并/跨工具选择/Clean View、GI 零消费者与非 Tracer、PIV 时间语义、`colorbar`↔WGSL 单测；本轮 `4d934b1` 增补 Pinned-Pinned/Pinned-Free 接触与 Supersonic 运动刚体 SDF 即时贴合测试，`eb42c10` 增补正弦剪切波解析粘性衰减测试，`tests_visual` 增补 GI+f16 测试；`e3422c0` 金基准覆盖 Supersonic+Darkroom/HDR/Bloom 组合。
- [x] **TEST-02 验证/bench 适配 fallback**
  - **完成（2026-12-25，`chore/docs-tests` @ `4d934b1`）**：新增 `gpu::adapter::create_headless_device`，统一读取 `GASLAB_TEST_ADAPTER=fallback|software|cpu`；`test_support`、`validate`、`bench` 全部复用；`bench` 缺少 `TIMESTAMP_QUERY` 时明确报错；无 `SHADER_F16` 的 f16 测试输出 `[skip]` 报告（P2-11）。
- [x] **TEST-03 CI 与重型 GPU 测试治理**
  - **完成（2026-12-25，`chore/docs-tests` @ `9d1f7be`）**：新增 `.github/workflows/ci.yml`（fmt/clippy/release 构建 + Ubuntu Mesa lavapipe 下串行默认 GPU 测试 + 独立重型 GPU 测试 job）；RDE 360 步、260 步长时喷管、19 预设全跑、combustion 180 步、10 个固定网格 validation 测试共 14 项加 `#[ignore]`，本地 `cargo test --lib -- --ignored --test-threads=1` 14/14 通过（11.73s）；README 说明重型运行命令。CI 实际运行环境未在本地验证（静态配置）。
- [x] **TEST-04 像素/基线回归**
  - **完成（2026-12-25，`chore/docs-tests` @ `e3422c0`）**：新增 `render::golden_tests` 与 `tests/golden/*.ppm` 32 张 64×64 基线：5 个 CanvasStyle 低 Mach Tracer、4 个 Low-Mach 诊断视图、Supersonic 5 视图与 Darkroom half-res HDR/Bloom/Publication 组合、四近似开关全部 16 组合（f16 8 组在无 `SHADER_F16` 时显式 skip）；容差比较（mean≤2/255 且 >32 通道变化≤1%），`GASLAB_UPDATE_GOLDENS=1` 重建；本地连续两次运行零差异。

---

## 五、暂缓 / 已搁置（本轮不做，保留原因）

- **LIC 性能档位 / 半分辨率与 profiler 槽位（原 P2-09）**：LIC 默认关闭，每像素 9×2 次 `sample_vel`；补齐 profiler 槽位与半分辨率档属于新的渲染档位工作，用户确认本轮暂缓。
- **新功能开发整体推迟**：引导式实验/任务卡、测量与导出（CSV/FFT/GIF/录屏）、新物理（真实湍流/多相/自由表面等）、时间轴/参数扫描、新渲染特性等，本轮不立项；先恢复可信基线。
- **其余 M3 求解器优化**：MG faces 缓存、divergence/rhs 融合、标量 BFECC 回溯复用/归约融合、HLLC 瓦片化。原因：复杂度高、回归风险大；P1-19 已按 HEAD 当前实现重测默认档（C1 GPU frame median 3.75/3.51 ms，含 GI；C12/C15 含 GI+PIV+LIC 约 3.74/3.55 ms），是否继续优化需重新授权。
- **自适应 CFL 调度 / 分帧 / 稳帧器 / Max FPS / Quality 档位 / 慢放调度 / 速度倍率控制**：原因：产品决策暂缓，当前单一实时模式、不提供速度倍率；注意：为消除 P0-01 静默夹断所需的子步/上界收口不在暂缓范围内。
- **标准双 Mach 反射（Mach 10，60°）**：当前 `p2≈62.38` 超过 `P_MAX=16`（约 3.90×，结论仍是阻塞），且只有正方形 `[0,1]^2` 域，与经典 `[0,4]×[0,1]` 不匹配；`validate --cases dmr` 仍跳过。阻塞于域宽高比与更高状态上界支持。
- **喷管准一维激波位置解析对照**：现有 De Laval 预设是胶囊形固体通道，非标准面积律喷管；需要新建几何与算例，工作量中等偏大；楔形已覆盖斜激波几何验证。
- **楔形尖点部分固体格边界处理 / 运动固体守恒**：可压缩求解器只把 `s≥0.98` 的格子当固体，尖点阶梯误差是主因，运动刚体还因非活动格写回静止环境而质量/能量非守恒；需改 ghost/部分体积通量边界模型，影响面大，暂缓（P1-01 已做文档标注、去刚体软化滞后与 `solid.dt` 单源）。
- **f32 精度地板**：热扩散显式累加舍入、墙面投影 f32 压力经 `dt/dx` 与 `1/dx` 放大、等熵涡在 512→1024 落到舍入平台；需隐式扩散/双精度守恒量，属精度模型级改动，绝对误差满足实时可视化需求。
- **真实粘度模型与 Kármán 等预设标定**：已有可选粘性扩散，但缺收敛隐式粘性、固体无滑移/free-slip 明确语义与真实非零粘度标定；属新物理功能，工作量大且需求未明确。
- **Supersonic 下剩余未实现物理控件**：Fuel/Ignite、Fuel 发射器、反应源项已实现；剩余 Buoyancy / Vorticity / Temperature relax 等滑条当前只做禁用/提示，不实现对应真实物理模型；需化学/热力学或可压源项设计，工作量大且无实现需求。
- **AMR、局部时间步、双 2048 高分辨率默认档/实时指标**：高分辨率研究需求未重新提出，实现复杂度大；2048 仅作为可选诊断（`validate --grids 2048`）。
- **Sandbox/Scientific 双模式、异步 CFD 求解/渲染、CPU 回退、旧项目/旧字段兼容代码**：产品与架构明确不做；`EmitterGpu.mod_ctrl` 的 `#[serde(default)]` 等旧字段兼容与项目约定有冲突，待重写持久化时统一清理。
- **旧设计文档/UI Demo 中的速度控制等过期承诺**：不实现；随 DOC-01 重写 `docs/design.md` 清理，`ui-demo.html` 保持历史原型定位。

---

## 附：本次审查已确认无问题 / 基线记录

- 本地 `cargo test --release`：150 passed / 0 failed / 0 ignored，19.99s（早期基线）；当前 `cargo test`：212 lib + 2 bench passed，14 lib ignored；`--ignored`：14 passed。
- 应用 UI 已不直接写领域状态：`ui::build_ui` 只读 `sim/views/tool/scene/projects/sim_time`，编辑统一发 `UiAction` 并在帧边界 apply；只有 `UiState` 的文本输入可写。
- 渲染无阻断问题：探针 `reduce.wgsl` 打包与 `SimStats`/`format_live_probe` 逐位对齐；Radiance cascade 乒乓/索引/越界检查、f16 门控、Uniform ABI 偏移、Bloom/HDR mip 索引、`clean_view` 的 UI 层隐藏、NaN/除零防护、力矢量量纲与正交基均核对无误。
- 求解器结构无阻断：RK2/HLLC/MUSCL 绑定与交换、有限体积守恒形式、ghost 边界、sponge pad、声学源等熵性、WGSL↔Rust 布局、5 种 Solid SDF 与 CPU 实现一致。
- 无头适配器统一在 `src/gpu/adapter.rs`，支持 `GASLAB_TEST_ADAPTER=fallback|software|cpu`；`validate`/`bench`/测试均复用。
- 新功能已有带断言的单测：刚体/FSI、气动力、剪贴板/Select、Clean View、19 预设步进、可压 14 项、5 种 CanvasStyle/LIC/PIV/GI 区分度、f16、32 张像素基线等；重型 GPU 用例按 TEST-03 以 `#[ignore]` 分组并在 CI/本地 `--ignored` 运行。
