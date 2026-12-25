# GasLab 设计文档

> 状态日期：2026-12-25（分支 `chore/docs-tests`，基线在 `fix/p2-cleanup` 之后）。
> 本文档以当前 HEAD 实现为准；历史原型 [`ui-demo.html`](./ui-demo.html) 仅保留作视觉记录，历史计划已归档到 [`docs/archive/UI_UX_PLAN.md`](./archive/UI_UX_PLAN.md)。待办与暂缓项见根目录 [`TODO.md`](../TODO.md)，本地基准报告索引见 `bench-results/INDEX.md`（已 gitignore）。
>
> **固体浸入边界近似（非守恒）**：当前固体是 cut-cell-less 的软分数/ghost 浸入边界，不做部分体积通量。Supersonic 下非活动流体格（固体内部）在每个 RK 子步写回静止环境态，运动/变形固体附近的质量与能量不守恒、不计入守恒账本；刚体形状（`is_dynamic()`，按运动模式位判定而非速度/角速度是否为零）的 `solid_fraction` 直接跟踪当前 SDF、不再经过 `tau_land` 软化滞后，静止形状仍使用软落地；`solid.dt` 由当前体制的 `GpuFluid::step_dt()` 统一提供（Low-Mach 为 `FIXED_DT`，Supersonic 为外步声学时间）。部分体积守恒通量仍暂缓，见 `TODO.md`。

## 1. 项目定位与范围

GasLab 是 2D GPU 实时气体模拟器（Rust + wgpu）：单一实时模式，不提供速度倍率、Sandbox/Scientific 双模式、异步 CFD 或 CPU 回退。同一应用内提供两套物理体制，由项目（`ProjectRecipe`）与顶栏体制切换控制：

- **Low-Mach（`SolverMode::Incompressible`）**：MAC 交错网格不可压流，Boussinesq 浮力、可选隐式粘性扩散、软固体/刚体、燃料/燃烧、边界端口与发射器。
- **Supersonic（`SolverMode::Compressible`）**：可压缩/反应 Euler（HLLC + SSP-RK2），带显式状态盒、CFL 安全子步、非反射出流/远场 sponge、辐射冷却、FSI 两向耦合与气动力读数。

共同能力：主视图 + 4 个诊断视图、5 套 `CanvasStyle`、3 种色调映射、2D Radiance Cascades GI、PIV 粒子、LIC、项目保存/载入、Undo/Redo、剪贴板、19 个内置预设、GPU 归约统计与异步力/统计回读。

## 2. 技术栈与构建

- Rust edition 2024（当前工具链 rustc/cargo 1.99 系列）
- `wgpu 30.0.2` + WGSL compute/render；`winit 0.30.13`；`egui/egui-wgpu/egui-winit 0.38.1`
- `bytemuck`（`#[repr(C)]` GPU 结构体）、`serde`/`serde_json`（项目 JSON）、`resvg`（图标）
- 入口命令：
  - 运行：`cargo run --release`
  - 测试：`cargo test`；无 GPU/软件适配器：`GASLAB_TEST_ADAPTER=fallback cargo test`
  - 验证：`cargo run --release --bin validate -- [--grids 256,512,1024] [--cases ...]`
  - 基准：`cargo build --release --bin bench && ./target/release/bench.exe`

渲染/计算启动打印 adapter 名称、后端与设备类型；能力不足时显式报错或禁用对应选项（如 f16、时间戳）。

## 3. 模块结构（当前文件）

```text
src/
  main.rs                 桌面应用入口
  lib.rs                  库入口（测试/validate/bench 复用）
  config.rs               SimConfig、ViewLayoutState、CanvasStyle/ToneMapKind/PivStyle 等枚举
  session.rs              AppSession：非 GPU 会话状态与单帧动作应用
  actions.rs / actions/   UiAction/SimAction/ToolAction/SceneAction reducer、快捷键、PendingClears
  input.rs / input/       CanvasInputState 指针/拖拽/拾取、source uniform 构建
  tool.rs                 ToolState、ToolKind、色板、 emitter 模板
  scene.rs                SceneObjects：形状/边界端口/发射器/选择/剪贴板
  history.rs              UndoHistory：场景快照、动态刚体同步、Redo
  project.rs              ProjectRecipe（schema v2）、ProjectStore、projects/*.gaslab 读写与错误
  presets.rs              19 个内置预设与 PresetScene 构造
  scales.rs               物理单位换算、FlowDiagnostics、气动力展示换算
  layout.rs               WorkspaceLayout（三栏/顶栏/视图/诊断卡/模拟域映射）
  gpu/
    mod.rs                窗口 surface/device/queue（GpuContext）
    adapter.rs            无头适配器/设备创建与 GASLAB_TEST_ADAPTER=fallback|software|cpu
    buffers.rs            PingPongBuffer
    profiler.rs           GPU timestamp 槽位与帧时解码（含 paused_reduce 跳过）
  fluid/
    mod.rs                GpuFluid 对外接口、clear/reset/readback
    fields.rs             GridDims、FluidBuffers、SimStats、SourceUniform
    bounds.rs             Supersonic 状态盒/CFL 常量唯一来源 + WGSL 注入
    step.rs               单步调度（固体推进→体制步→示踪剂→清固体→reduce）
    incompressible.rs     Low-Mach MAC 求解器与隐式粘性扩散
    compressible.rs       可压缩/反应 Euler 求解器、状态边界/CFL 调度、反应与 sponge 出流
    pipelines.rs          WGSL 模块/管线/bind group 公共构建工具
    multigrid.rs          多层多重网格压力求解
    thermal.rs            温度/浮力/燃烧相关 GPU pass
    emitter.rs            EmitterGpu/EmitterUniform、发射器调制默认值与 WGSL 注入
    solid.rs              ShapeGpu、Solid SDF 与固体 uniform
    forces.rs             气动力轮廓积分、ForceBalance 异步回读
    rigid_body.rs         刚体积分、扫掠子步、接触、FSI 步进与常量
    diagnostics.rs        统计/探针归约、诊断管线
    tracer_f16.rs         可选 f16 视觉示踪剂转换与 shader 组装
    uniforms.rs           uniform 写入（step/boundary/solid/emitter）
    shaders/*.wgsl        求解器/固体/发射器/诊断 WGSL
  render/
    mod.rs                 Renderer 帧编码：panel/GI/PIV/Bloom/UI
    panels.rs / panels/    PanelUniform、显示与 HDR/日间光学渲染管线
    bloom.rs              HDR/Bloom（上限 MAX_HDR_DIM=2048）
    radiance.rs           2D Radiance Cascades GI（MEDIA_DIM=256）
    particles.rs          PIV 粒子平流/拖尾（TRAIL_RES=1024）
    norm.rs               色标/着色器共享显示归一化下限 + WGSL 注入
    shaders/*.wgsl        display/display_colormaps/display_optics/bloom/particles/radiance*
  ui/
    mod.rs                egui 总装（顶栏/左右栏/画布叠加/提示）
    state.rs              UiState、RightTab、UiAction/SimAction/ToolAction/SceneAction
    panels.rs / inspector.rs / display_tab.rs / tune.rs / diag.rs / canvas_hud.rs
    dock.rs / overlays.rs / colorbar.rs / color_picker.rs / presets_ui.rs / widgets.rs / theme.rs / icons.rs
  validation/             13 个解析/收敛/新物理验证 case 与 GPU 测试
  bin/validate.rs         验证 CLI
  bin/bench/              基准 CLI（cases/metrics/report/runner）
  test_support.rs         无头 GPU 设备、读回、skip 报告（测试用）
```

依赖方向：`ui/` 只读状态并产出 `UiAction`；`actions` 修改 `AppSession` 字段；`render/` 只读流体 buffer；`fluid/` 不依赖 egui。

## 4. 交互与状态模型

### 4.1 工具（当前 7 个）

| 键 | 工具 | 左键 | 右键 | 滚轮/其他 |
|---|---|---|---|---|
| `S` | Select | 选择/拖动任意对象 | 删除对象 | 滚轮调整选中对象尺寸 |
| `1` | Matter（示踪剂） | 释放烟雾/燃料（Low-Mach 燃料可点燃） | 擦除示踪剂 / Supersonic 点火 | 笔刷半径 |
| `2` | Stir | 注入动量 | 局部阻尼 | 笔刷半径 |
| `3` | Thermal | 加热 / Supersonic 压力爆轰 | 制冷 / Supersonic 稀疏 | 笔刷半径 |
| `4` | Obstacle | 创建/拖动/旋转固体 | 删除固体 | 滚轮调整尺寸 |
| `5` | Vent（边界） | 选择或涂刷边界端口 | 擦除端口 | 滚轮调整 span |
| `6` | Emitter | 点击放置 / 拖动喷射方向 | 删除发射器 | 滚轮调整半径 |

对象选择按工具类型过滤（`selection_matches_tool` / `selection_for_tool`）：Select 保留任意类型，其他工具仅同类型对象；复制/粘贴/复制选中（`Ctrl+C/V/D`）、删除（`Delete/Backspace`）与 Inspector 共用该规则。Clean View（`O`）隐藏并禁用 emitter/手柄/边界端口命中，仍允许拖动可见固体。

### 4.2 全局快捷键

- `Space` 暂停/继续；`0` 恢复 Tracer 为主视图；`1–6` / `S` 切换工具
- `C` 清除示踪剂；`V` 清零流场；`H` 重置流场与环境（可压）/清温度（Low-Mach）；`X` 清固体；`B` 重置边界端口；`E` 清发射器；`F` 清示踪剂+流场+温度（保留固体/边界）
- `R` 重置当前场景（重新排队当前项目）；`Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y` Undo/Redo
- `Ctrl+S` 保存框；`Ctrl+C/V/D` 复制/粘贴/复制一份
- `M` 或 `[` 收放左栏；`Tab` 收放右栏；`T` 在 Physics 与 Lenses 之间切换（不直接切到 Display）；`P` 项目弹层；`O` Clean View；`Esc` 关弹层/取消交互/清选择

### 4.3 状态与持久化约束

- `UiState` 为唯一 UI 状态；界面所有领域修改发 `UiAction`，帧边界统一 `apply_ui_action`；只有文本输入缓冲直接写 `UiState`。
- 指针拖拽/滑条/输入控件操作期间不提交 Undo 快照（`AppSession::commit_scene_if_idle` / `ui_pointer_active`）；松手提交一次最终值。
- Undo/Redo 快照保留动态刚体的位姿、线速度与角速度（`SceneSnapshot`），连续刚体同步只更新当前游标；保存项目与剪贴板粘贴经 `rest_state()` 清零速度/ω。
- `ProjectRecipe` 以 `PROJECT_SCHEMA_VERSION = 2` 写入 `projects/<title>.gaslab`；读文件校验 schema，损坏/旧版文件记录到 `ProjectStore::load_errors` 并在 Projects 弹层与 toast 显式提示；加载后活跃预设/存档高亮用 `configuration_key` 归一动态体运行态。
- 体制切换与项目应用统一经 `BoundaryConfig::normalize_for_mode`：Low-Mach 下 Mach-freestream 入口转 Plenum 并保留 `mach_saved`，切回 Supersonic 恢复；Acoustic 发射器与工具模式在 Low-Mach 归一到 Continuous；`paint_span`/`update_port_span`/`toggle_port_kind` 保留参与端口的 `inflow_mode`/`mach_saved`。
- 连续三次粘贴在指针不动时按 0.04 级联偏移；Boundary 不可复制/重复时 toast 提示。

## 5. 物理求解

### 5.1 网格与时间

- 计算域归一化 `[0,1]²`，$y$ 向下。`vel_n` 默认 512（可选 256/512/1024），`tracer_n` 默认 1024（可选 512/1024/2048）；物理域长度 `domain_length_m` 仅用于单位换算与无量纲数。
- `FIXED_DT = 1/120 s`，单帧 accumulator 最多 `MAX_SUBSTEPS = 8`；暂停时不推进模拟。
- 每步调度（`step.rs`）：固体分数推进 → 体制步（源项/发射器、速度平流、粘性/力/压力、标量→示踪剂 BFECC）→ 全固体清理 → 归约/统计。

### 5.2 Low-Mach 求解器

- MAC 交错网格：`u` 竖直面 $(n+1)\times n$，`v` 水平面 $n\times(n+1)$，格心 `p/div/omega/temperature/solid_fraction`。速度自平流为对称 2 阶 MacCormack；准确无散投影。
- 压力投影：`PressureSolverKind::Multigrid`（默认 4 V-cycles，多层加权 Jacobi/对称粗解）或 `Rbgs`（默认 64 iters）；二者共用边界/固体 mask，封闭域减均值；显式选择不静默降级。
- 可选粘性：`viscosity > 0` 时在平流后做镜像对称隐式扩散 $(I-\nu\Delta t\nabla^2)u^{n+1}=u^*$，Weighted-Jacobi 4 pairs（8 sweeps）/步；`FlowDiagnostics` 计算 Re/Ri，超出网格分辨率标 `grid-limited`。
- 力：Boussinesq 浮力 $-\beta T$、涡量约束、固体隐式阻力。温度平流并弛豫；燃料/氧化剂/燃尽率驱动 Low-Mach 燃烧与 HDR 火焰。
- 固体：`ShapeGpu` 取 SDF 生成 `solid_fraction s`；静止形状按 `solid_soft_landing_ms`（默认 80ms）软落地；`is_dynamic()`（Pinned/Free）刚体直接跟踪当前 SDF，无软化滞后。$s\ge 0.98$ 排除压力域并清残场。
- 边界端口：`BoundaryKind = Wall | Inflow | Outflow`，`InflowMode = TotalPressurePlenum | MachFreestream`；端口为边上的 `[b0,b1)` bin（64 bins），可叠加/覆盖；Outflow 吸收出流，Inflow 支持 Plenum 总压入口与 Mach-freestream（仅 Supersonic 物理有效；Low-Mach 归一为 Plenum）。

### 5.3 Supersonic / 反应 Euler

- 守恒量 $\rho, \rho u, \rho v, E$ + 燃料/燃尽反应项，理想气体 $\gamma=1.4$；HLLC 通量，SSP-RK2 两阶段，MUSCL/正性限幅。
- 状态盒单一来源 `src/fluid/bounds.rs`：$\rho\in[0.04,12]$、$p\in[0.015,16]$、$\theta=T/T_\infty\le 24$（耦合 $p\le\rho P_\infty\theta_{\max}$）、$|u|\le4$；最大声速 $\sqrt{24}$，最大波速 $|u|+c\le4+\sqrt{24}$。
- CFL 调度：`euler_cfl_schedule(vel_n)` 取 `dt_sub = 0.40·dx/max_wave_speed`，子步取偶数 `6/10/12/16`（保证任何允许状态 CFL ≤ 0.40；验证对齐需要偶数）。`outer_dt = substeps·dt_sub` 与 Low-Mach 时间目录不同，Supersonic 的 `sim_time` 为声学时间（UI 标 `τ_ac`）。
- 边界：壁面 ghost、入口（Plenum 密度上界计入 ρ clamp；MachFreestream）、非反射出流、`open_all/open_muzzle` 等；边界 ghost 与写入经 `enforce_prim_bounds` 显式盒约束并累计 `SimStats.euler_{rho,pressure,velocity}_clamps`（带 `1e-5/1e-4` 容差避免重复计数）；辐射冷却（$\theta>1.85$）、sponge/出流吸收和夹断作为具名非守恒项在 UI/文档标注。
- 反应：燃料 $Y_f$、燃尽率与点火阈值；放热 $Q_{\rm chem}=7.2$；`euler_apply_emitters` 在原场变化时（`touched`）写回并夹断。远场 sponge 为 `s_pad` 立方衰减。
- 源项：鼠标 LMB 热/爆轰、RMB 稀疏、Fuel 涂抹、点火等；`euler_apply_sources` 只在状态实际变化时夹断写回。

### 5.4 刚体 / FSI 与力读数

- `SolidMotion = Fixed | Pinned | Free`；Pinned 绕质心转动，Free 平动+转动，质量/惯量由面积与 `density_ratio` 计算。所有体制下积分使用同一份 GPU 原始力/力矩：`F/m`、`τ/I`（无模式增益）。
- `step_rigid_bodies` 删除 `dt.min(0.05)` 截断；按线/角速度与最大加速度自适应切子步，单子步位移 ≤ `SWEEP_MAX_TRAVEL=0.008`；每个子步解墙/刚体接触。常量：`CONTOUR_SAMPLES=24`、`WALL_MARGIN=0.012`、`CONTACT_RESTITUTION=0.58`、`LINEAR_DAMP_RATE=0.16`、`ANGULAR_DAMP_RATE=0.30`、`MAX_LIN_ACCEL=240`、`MAX_ANG_ACCEL=480`、`CONTACT_ITERS=3`。
- 拖拽期间冻结被拖体 ω（旋转手柄同时冻结线速度）；`ForceBalance` 异步回读带 fresh/stale 状态机，每次新回读 `take()` 只消费一次，UI `cached_force()` 保留显示；非有限回读清缓存并 toast/stderr；shape 数减少清尾部。
- 气动力积分 `forces.wgsl`：128 个轮廓采样，探针位于表面外 `1.75·dx`；落域外/落入相邻固体的采样记 0 权重，剩余轮廓按 `128/valid_count` 归一化，避免缺段偏置；输出 fx/fy/torque/ref_len。`compute_aero_forces` 只换算为 N/m、N·m/m 并计算 L/D、C_L/C_D；`UPDATE` 时保持同一份原始力。

### 5.5 发射器 / 调制 / One-Shot

- `EmitterGpu` 正交组合 Matter（Smoke/Fuel/None）× Thermal（Off/Heat/Cool）× Jet × ModMode（Continuous/OneShot/Pulse/Acoustic）。最多 `MAX_EMITTERS=32`。
- 调制默认/边界单源在 `emitter.rs` 并经 `// __EMITTER_MOD_CONSTS__` 注入 `emitters.wgsl` 与 `compressible.wgsl`：`MOD_FREQ_MIN=0.15`、`MOD_FREQ_MAX=12`、`MOD_FREQ_DEFAULT=2.0`、`MOD_DUTY_MIN=0.05`、`MOD_DUTY_MAX=0.95`、`MOD_DUTY_DEFAULT=0.30`；Acoustic 默认 6.0Hz。Rust `mod_freq()/mod_duty()` 与 shader `emitter_mod_freq/duty` 同一归一化。
- One-Shot：窗口 `ONE_SHOT_IGNITE_WINDOW=0.13` 模拟秒，从每发射器 `mod_extra[0]` 装订时间起算；放置/切换/粘贴按当前 `sim_time` 装订，重置归零重新装订；超窗 UI 显示 `Fired` 并变灰。Acoustic 为 Supersonic 等熵单极子（零加热）；Low-Mach 禁用并归一为 Continuous；Pulse/OneShot 双模式共享同一调制逻辑。
- 发射器构造器（`cold_fuel_jet`、`one_shot_igniter`、`pulsed_igniter`、`acoustic_source`）不再静默抬高下限，仅夹断物理上限。

## 6. 渲染、UI 与显示口径

### 6.1 视图与布局

- `WorkspaceLayout`：顶部细栏；左栏（项目/对象 Inspector 与工具参数）；中央 1:1 模拟舞台 + 底部悬浮 Tool Dock；右栏三标签 `Lenses | Physics | Display`（`Tab` 收放）。
- 5 个共享场视图：`Tracer/Velocity/Pressure/Vorticity/Temperature`；点击诊断卡与主视图交换；`0` 恢复 Tracer。诊断卡（Lenses）显示卡片名、实测指标与可点击交换；Colorbar 显示当前视图刻度。
- Supersonic 视图语义：Tracer 叠加 schlieren（`low / |∇ρ| / high` 定性灰度图例，高梯度变暗、刀口略不对称）；Velocity 用 `Ma` 色图（上限 2.6，M=1 等值线）；Pressure 用有符号相对压力；Vorticity 卡显示 `|∇ρ|` 并标 `(sim)`；Temperature 用相对温度 `θ`。Low-Mach 诊断卡 smoke 标 `(sim)`，Pressure 显示有符号 Δp 范围。
- `CanvasStyle = Darkroom | Publication | WindTunnel | SoapFilm | Thermal`；`ToneMapKind = AgX | Filmic | Linear`。Publication 为浅纸光学并按设计跳过 HDR/Bloom（`CanvasStyle::supports_bloom()`），其 Bloom 滑杆禁用并说明。样式通过 `PanelUniform.optics_mode` 低 3 位与 `CanvasStyle::gpu_id/from_gpu_id` 传递。

### 6.2 着色与显示归一化

- 显示管线：`display.wgsl` + 编译期拼接 `display_colormaps.wgsl`、`display_optics.wgsl`、`SOLID_SDF_WGSL`；`PanelUniform.flags` 位：bit0/1 鼠标键，bit2 is_main，bits3..4 tone，bit5 bc_tool，bit6 hide_brush，bit7 compressible，bit9 hdr_half，bit10 tracer_f16，bit11 clean_view；bit8 保留未用。
- 共享显示下限 `render/norm.rs` 经 `// __DISPLAY_NORMS__` 注入：压力 0.05、可压温度 0.5、Low-Mach 速度 0.25、涡量 1.0、Low-Mach 温度 0.5、Mach 上限 2.6；`colorbar` 与 `display.wgsl/display_optics.wgsl` 共用；诊断卡（`diag.rs`）显示实测极值，Pressure 仍按 P1-24 显示有符号范围，不套显示下限。
- Tracer：OKLab 感知混色 + Beer-Lambert/日间纸墨水光学 + 2.5D 伪折射；AgX/Filmic/Linear 色调映射；可选 f16 视觉 tracer 存储（`SHADER_F16` 设备支持时开关可用，否则禁用，不静默降级）。
- 2D Radiance Cascades GI：`MEDIA_DIM=256`，4 级 cascade + resolve + smooth；仅当 `gi_enabled` 且主视图为 Tracer 或可见 Lenses 诊断卡包含 Tracer 时有消费点并依次执行；`GiFrameConfig` 不含未使用字段；无消费者时只写关闭 uniform 跳过全部 radiance pass。Display 面板标注 GI 网格与薄特征限制。
- PIV：`MAX_PIV_PARTICLES=131072`、`TRAIL_RES=1024` 拖尾纹理；平流使用实际消费模拟时间 `frame_step_dt * substeps`（暂停/0 子步为 0），年龄/寿命与 LIC 动画用墙钟（暂停冻结），Supersonic 速度归一化用 `SimStats.max_velocity = max|u|`（与 Mach 的 `max_speed` 分离）。PIV 在 bench/测试中每轮通过 `Renderer::reset_particles` 重置。
- HDR/Bloom：仅主视图 Tracer 且非 Publication、`bloom` 阈值生效；目标边长上限 `MAX_HDR_DIM=2048`，超限控制台打印一次且 UI 弹 toast；Display 面板常驻标注。
- LIC：`display.wgsl` 每像素 9×2 次 `sample_vel`，用墙钟动画；默认关闭；暂不提供半分辨率/档位（见 TODO 暂缓）。
- 颜色/指标：`colorbar.rs` CPU 映射与 WGSL 公式一致性测试；`scales.rs` 负责物理单位换算（Low-Mach `m/s, Pa, °C, s⁻¹, cm²/s, Re/Ri`；Supersonic `Ma, kPa, K, γ=1.40`）；`FlowDiagnostics` 的特征速度用 `max_velocity`，不把可压缩 Mach 当速度。

## 7. 保存/项目/预设

- 内置 19 个预设：FreeChamber、KarmanVortex、ThermalPlume、BunsenBurner、Afterburner、VenturiJet、TwinJets、TubeBank、AutorotatingRotor、VortexRingCannon、DeLavalNozzle、RocketEngine、PulseDetonation、RotatingDetonation、ScramjetCombustor、SupersonicWedge、SupersonicAirfoil、AcousticDoubleSlit、AcousticPhasedArray。
- `ProjectRecipe` 保存 schema、标题、实验便签、solver_mode、domain_length_m、默认视图、可压/不可压 Sim 字段、边界、形状（含运动模式/密度/角度/ω）、发射器（含调制与颜色）；`ProjectStore` 管理内置列表 + `projects/*.gaslab` 存档与加载错误。`.gitignore` 忽略 `/projects/*.gaslab`。
- 应用层操作后由 `ProjectStore::sync_active_highlight` 同步高亮；配方应用前跳过高亮同步；配方加载会重置 Undo 历史和 PIV 状态。

## 8. 验证、测试与基准基础设施

### 8.1 单元/GPU 测试与 code 约束

- 无头 GPU 测试统一经 `test_support::create_headless_device()`（支持 `GASLAB_TEST_ADAPTER=fallback|software|cpu`）；`create_headless_device_without_f16()` 覆盖无 f16 路径；f16 测试在无 `SHADER_F16` 时经 `report_skip` 输出 `[skip] ...`（直接写 stderr 以在默认 `cargo test` 可见）。
- 重型 GPU 测试与低配环境：14 项重型用例（RDE 360 步、260 步长时喷管、19 预设全跑、combustion 180 步、10 个固定网格 validation 测试）带 `#[ignore]`；默认 `cargo test` 只跑轻量集，重型用 `cargo test --lib --bins -- --ignored --test-threads=1`（CI 有独立 heavy job）。低配/CI 默认测试也建议 `--test-threads=1`。
- 像素回归：`src/render/golden_tests.rs` 对比 `tests/golden/*.ppm` 参考帧（容差比较），覆盖主要视图/Supersonic 显示路径与四个近似开关组合；更新基线使用 `GASLAB_UPDATE_GOLDENS=1`。其它渲染测试保持判别式差异断言。
- 数值/GPU 测试覆盖：无散与投影残差、浮力/温度/燃烧、示踪剂质量/OKLab、MacCormack 速度与三次示踪剂、隐式粘性正弦剪切波解析衰减、收敛与精确解（validation）、MG 空盒/障碍/窄缝/封闭空腔、边界端口与通量、软固体/刚体 SDF、FSI 双向驱动与 Supersonic 爆轰、13 个 validation case、状态盒/CFL/夹断计数、One-Shot/Pulse/Acoustic、ForceBalance 状态机、UI 交互/撤销/项目/剪贴板/焦点。

### 8.2 `validate` CLI

- 13 个 case：`tg, tracer, thermal, wall, plume, sod, vortex, wedge, dmr, detonation, sponge, fsi, aero`。
- 收敛 case 用 `--grids 256,512,1024`；新物理固定网格 `detonation/sponge/fsi/aero` 各 128。`dmr` 仅输出 `BLOCKED (not run)` 可行性说明（post-shock pressure 超过 `P_MAX` 且域宽高比不匹配），不是模拟执行项；help 中亦标明。
- 最近验证结果：`validate --cases aero,fsi` 在 P2 后读数不变（Fx=7.84939e-2，FSI torque=3.880322e-3，rel_err≈0.00001%）；完整 M4-1 收敛报告保存在本地 `bench-results/m4-1-convergence.md`（gitignored）。

### 8.3 `bench` CLI

- 固定矩阵 22 个 case（`src/bin/bench/cases.rs`：C0–C15 及 C1b/C1r/C1f/C3f/C5s/C5sf）：256/512/1024/2048 不可压、MG/RBGS、固体+发射器、可压爆破/喷管/Scramjet/RDE/sponge、FSI pinned rotor + 力读数、GI/PIV/LIC、C14 Publication 与 C15 Darkroom+half-res HDR 分开。
- 每帧调度 stats/force copy 与回读；FSI 每帧 `step_rigid_bodies`；每轮 `round > 0` 重置流体与 `Renderer::reset_particles()`。Profiler 槽位含模拟/固体/压力/Euler、HDR/Bloom 10 槽、main/diag/UI、GI 7 pass、PIV 2 pass；`paused_reduce` 只读 cleanup slot 0 并跳过子步防陈旧累加。
- 最近 HEAD 基准（`e17fb76`，本地 `bench-results/p1-19-baseline-head.md`）：默认 C1 GPU frame median 3.748/3.510 ms（含 GI）；C12/C13/C14/C15 PIV 约 0.10–0.11 ms；未锁频，22 case 中 18 个两次运行偏差 >±3%（最大 22.1%），不能直接把单次差值归因于代码。最新 `bench-results/INDEX.md` 记录本地报告与 HEAD。
- 版本控制：`bench-results/`、`*.log`、`/projects/*.gaslab` 均 gitignore；基准/验证原始报告不入库。

### 8.4 上限与硬编码（P2 已具名）

| 常量 | 值 | 位置/可见性 |
|---|---:|---|
| `MEDIA_DIM` | 256² | `render/radiance.rs`；Display GI 标注，薄于 1/256 的特征不解析 |
| `TRAIL_RES` | 1024² | `render/particles.rs`；Display PIV 标注 |
| `MAX_HDR_DIM` | 2048 px | `render/bloom.rs`；Display 标注 + 超限 toast |
| `MAX_EMITTERS` / `MAX_MOD_FREQ` | 32 / 12 Hz | `fluid/emitter.rs`；UI 滑条限制 |
| `MOD_FREQ_MIN/DEFAULT`、`MOD_DUTY_MIN/MAX/DEFAULT` | 0.15/2.0、0.05/0.95/0.30 | `fluid/emitter.rs` + `__EMITTER_MOD_CONSTS__` 注入 |
| `ONE_SHOT_IGNITE_WINDOW` | 0.13 s | `fluid/emitter.rs` → `EmitterUniform.one_shot_window` |
| rigid constants | 24 / 0.012 / 0.58 / 0.16 / 0.30 / 240 / 480 / 3 | `fluid/rigid_body.rs`；Motion 卡限制行 |
| 显示 norm 下限 | 0.05 / 0.5 / 0.25 / 1.0 / 0.5 / 2.6 | `render/norm.rs` → `__DISPLAY_NORMS__` + colorbar |

## 9. 里程碑、归档与暂缓

- 历史里程碑提交：M0 `0c81415`、M1 `32c09c5`、M2 `0ffe5ab`、M3 `1c5a566`、M4 `5803e6b`（对应 git tag `M0`–`M4`；M0 基线 `ba636d9` tag `baseline-2026-12-24`）。后续按单一能力拆分提交并写 body，提交规范见 `README.md`。
- 历史 UI 计划 `UI_UX_PLAN.md` 已归档到 [`docs/archive/UI_UX_PLAN.md`](./archive/UI_UX_PLAN.md)：U1–U4 已落地，原文中的验收数字/行数红线已过期，以本设计文档与 `TODO.md` 为准。
- 当前暂缓项：原 P2-09 LIC 档位/profiler 槽位、新功能开发、其余 M3 优化、自适应 CFL/分帧/速度倍率、标准 DMR（域宽高比与压力上界）、喷管准一维解析对照、部分体积固体通量、f32 精度地板、真实粘度标定、Supersonic 未实现物理滑条（Buoyancy/Vorticity/Temperature relax）、AMR/2048 默认档、Sandbox/Scientific 双模式/异步/CPU 回退/旧字段兼容等；详见 `TODO.md` 暂缓节。
- `bench-results/` 旧 M0 baseline 数字已不代表 HEAD，不能与当前数字直接相减归因；以本地索引与最新 P1-19 报告为准。
