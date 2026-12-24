# GasLab BUG 清单

> 初始基线：`c544f2d`（2026-12-24；条目的历史位置保留原记录，当前分支为 `feat/realtime-accuracy`）  
> 说明：状态按当前分支持续更新；`[~]` 表示部分落地或缺少完整回归覆盖。  
> 状态标记：`[ ]` 待修，`[~]` 修复中，`[x]` 已修并验证。

## 本次已实际验证的基线

- `cargo check`、`cargo build --release`、`cargo fmt --check`、`cargo clippy --all-targets -- -D warnings` 通过；
- `cargo test` / `cargo test --release`：52/52 通过；
- `cargo run --release --bin bench` 可复现：
  - 默认 512/1024 MG、2 substeps：GPU 总帧时 Median **3.372 ms** / Mean 3.586 ms，渲染 Median 0.290 ms，投影后散度 `max=0.00122 / rms=0.00005`；
  - 文档 M4 表为 3.111 ms，存在约 8% 差异且测于后续 `d17eab2` 重构之前；
- 工作区干净；全部 `.rs/.wgsl` 文件 <500 行（最大 `display.wgsl` 496、`app.rs` 495、`multigrid.rs` 491）。

---

## P0：正确性与可验证性（建议优先修）

### [x] BUG-01 可压缩模式 Euler 时间步与共享示踪剂/源项时间步不一致

- **位置**：`src/fluid/compressible.rs:44-56, 376`；`src/fluid/mod.rs:221-247, 322-337`；`src/app.rs:226, 239`
- **现象**：可压缩 Euler 每外层步固定跑 `4–10` 个 `dt_sub = 0.08*dx` 子步，但共享 tracer 平流和 `SourceUniform.dt` 仍使用 `FIXED_DT = 1/120`。
- **数值证据**：每外层步 Euler 时间分别约为
  - `n=64`: 0.005s（outer/dt = 1.67×）
  - `n=256`: 0.0025s（3.33×）
  - `n=512`: 0.0015625s（5.33×）
  - `n=1024`: 0.00078125s（10.67×）
- **后果**：Supersonic 模式下烟比流场快约 3–10 倍，且随分辨率变化；源项强度相对 Euler 时间也被放大/缩小。
- **修复方向**：让 Euler 单外层步推进的总时间等于 `FIXED_DT`（按 CFL 计算子步数与 `dt_sub = FIXED_DT / n_sub`），并让 tracer/source 使用同一物理时间；若有意慢放，显式提供独立倍率并同步传给 tracer 和 UI 时间显示。

### [x] BUG-02 可压缩模式的 Mach 被共享示踪剂 shader 当作燃烧率，凭空产生炭黑

- **位置**：`src/fluid/shaders/compressible.wgsl:454`；`src/fluid/shaders/dye_bfecc.wgsl:222-234`；`src/fluid/shaders/thermal.wgsl:282`
- **现象**：不可压缩下 `temp_field.z` 是 `burn_rate`；可压缩 `euler_sync_fields` 写入 `temp_out = (t_rel, rho-1, mach, 0)`，而 `maccormack_combine` 无条件读取 `temp_field.z` 当燃烧率，在 `burn_rate > 0.02` 且 `smoke < 0.60` 时加 soot。
- **后果**：Supersonic 模式下任何 Mach > 0.02 的区域持续生成最多 0.60 的炭黑烟，污染 `max_smoke`、诊断读数与视觉。
- **修复方向**：给 soot 加显式 `solver_mode` 门控（如 `SimParams` 增加 mode 位），或把燃烧率与 Mach 拆到不同通道，禁止共享 shader 盲读复用语义的通道。

### [x] BUG-03 MG 障碍物/窄缝/封闭空腔测试实际没有固体，是假覆盖

- **位置**：`src/fluid/tests_mg.rs:34-47, 186, 236, 299`；`src/fluid/solid.rs:349`；`src/fluid/shaders/solid.wgsl:34`
- **现象**：夹具想用 `tau_land = 1e-4` 一步落地，但 `SolidUniform::from_shapes` 把 `tau_land` 夹到最小 `0.02`；单步 `max_step = (1/120)/0.02 ≈ 0.4167`。夹具总共只跑 2 步，`s` 最大约 `0.833`，达不到 `FULL_SOLID = 0.98`。
- **后果**：`multigrid_with_circle_obstacle_matches_rbsor`、`multigrid_preserves_flow_through_narrow_slit`、`multigrid_handles_enclosed_cavity_nullspace_cleanly` 三个测试中的 MG/RBGS 都看不到固体；MG 固体面权重、`mg_coarsen_faces` 封缝、`mg_prolongate_add` 掩码没有真值对照。
- **修复方向**：夹具至少跑 3 个 full-dt 步（或放开测试专用 tau 下限），落地后先断言固体格 `s >= 0.98` 再进入投影比较；另补“删固体后无散”和细缝真实可见的断言。

### [x] BUG-04 Supersonic 模式下 Fuel/Ignite 鼠标笔、Fuel 发射器和多项物理滑条静默无效

- **位置**：`src/input.rs:409-414`；`src/fluid/shaders/compressible.wgsl:330, 373-419`；`src/fluid/shaders/sources.wgsl:82`；`src/fluid/shaders/emitters.wgsl:109`；`src/ui/panels.rs:122-157, 352-358, 395`；`src/ui/tune.rs:80-109`
- **现象**：
  - Fuel/Ignite 鼠标笔产生 mode 7/8，但 `euler_apply_sources` 在 `mode < 3 || mode > 6` 直接返回，`apply_tracer_sources` 只处理 1/2；
  - Fuel 发射器在 `emitters.wgsl` 只对 `matter_kind == 1`（Smoke）发 tracer，`euler_apply_emitters` 不读 matter 类型；
  - Buoyancy / Temperature relax / Vorticity 仍可调，但可压缩路径不读取这些 uniform。
- **后果**：界面有反馈、流场无变化，违反“失败要响，不静默降级”。
- **修复方向**：Supersonic 下禁用/隐藏这些选项并在 UI 说明；或在可压缩路径实现明确行为（如 Fuel/Ignite 映射为示踪烟 + 能量注入，物理滑条灰显）。

### [x] BUG-05 Supersonic 下 `H`（Clear temperature）实际清空整套流动状态

- **位置**：`src/actions.rs:96, 174-178`；`src/fluid/mod.rs:165-178`；`src/ui/mod.rs:369-372`
- **现象**：`H` → `pending.temperature` → `fluid.clear_temperature()`；可压缩分支执行 `clear_flow()` + `clear_temperature()` + `encode_reset_ambient()`，把速度、压力、密度、能量、温度全部重置为静止环境。
- **后果**：按钮/提示仍写 “Clear temperature (H)”，实际行为是全流场重置，语义危险。
- **修复方向**：Supersonic 下改名并提示为全场重置，或基于温度相关通道实现局部清除；当前至少必须让 UI 行为和文案一致。

### [x] BUG-06 光标离开窗口或失焦时鼠标状态卡死

- **位置**：`src/app.rs:425-429`（`CursorLeft`）；`src/app.rs:402-487`（未处理 `Focused(false)`）
- **现象**：`CursorLeft` 只清 `pointer_pt/pointer_uv/prev_sim_uv`，不清 `lmb_down`、`rmb_down`、`lmb_just_pressed`、`drag`。
- **后果**：画布按下后拖出窗口并在窗口外松手，回到画布后仍处于按下状态，会持续喷烟 / 继续拖拽 / 继续绘制边界；Alt+Tab 失焦同理。
- **修复方向**：在 `CursorLeft` 和 `WindowEvent::Focused(false)` 调用 `canvas_input.cancel_interaction()`、清 `prev_sim_uv` 并结束当前 drag。

### [x] BUG-07 选中发射器时 Inspector 每帧把半径夹回 8–48 px，覆盖滚轮与预设

- **位置**：`src/ui/inspector.rs:234-236`；`src/input.rs:226-233`；`src/fluid/emitter.rs:314-316`
- **现象**：滚轮允许把半径调到 `0.008..0.16 UV`，但 Inspector 每帧计算 `r_px = (radius_uv * sim_side).clamp(8.0, 48.0)` 后无条件 `set_radius_uv(r_px / sim_side)`。
- **后果**：滚轮调大/调小会被下一帧改回去；大窗口（sim 边长 >1090）下预设半径超过 48px 会被静默缩小。
- **修复方向**：只在滑条值真正变化时写回（参考 `draw_selected_boundary` 的旧值比较），并统一滑条范围与滚轮/UV 范围。

---

## P1：状态一致性、布局与渲染问题

### [x] BUG-08 `ui/` 直接修改领域状态，与 `UiAction` 延迟一帧应用混用

- **位置**：`src/ui/mod.rs:241-253`（直接写 `sim.solver_mode`）；`src/ui/tune.rs:80-174`；`src/ui/inspector.rs:44-242`；对照 `src/actions.rs:25-63` 与 `src/app.rs:297-312`
- **现象**：Tune 滑条、求解器切换、Inspector 编辑在当前帧直接生效；`SelectTool`、`SwapDiagSlot`、`LoadPreset`、清场动作在 `present` 之后才应用，下一帧生效。
- **后果**：同一帧可能混用两个版本的状态；`active_preset` 无法准确失效；交互层难写单元测试；违反 `docs/design.md` 中“`ui/` 只发动作”的分层约定。
- **修复方向**：统一收敛为显式 Action / 帧边界 reducer；`ui/` 只读快照并发出动作，不回写 `&mut SimConfig` / `&mut SceneObjects`。
- **已修复**：`build_ui`/面板/Inspector/Tune 现只接收 `&SimConfig`/`&ToolState`/`&SceneObjects`/`&ProjectStore` 快照并发出 `UiAction::Sim/Tool/Scene`；控件（滑条、分段、颜色选择器）改为无副作用返回新值；动作统一在 `apply_ui_action` 的 `SimAction/ToolAction/SceneAction` reducer 中一次性应用，帧在动作后重新 `sync_active_highlight`。仅 `UiState` 本地输入缓冲（保存名称 TextEdit）仍为即时 UI 状态。测试覆盖 reducer、键盘/抽屉/清除映射与 headless egui 点击发动作。

### [x] BUG-09 `active_preset` 高亮与实际场景不同步

- **位置**：`src/actions.rs:42-48`；`src/app.rs:202-214`；`src/ui/presets_ui.rs:79-89`；`src/ui/panels.rs:258-323`；`src/ui/inspector.rs:44-242`
- **现象**：`active_preset` 只在 `LoadPreset` 设置、`R` 的 `reset_all` 清除；加载预设后使用 `X/B/E/C`、改形状/发射器/边界、切换求解器或改分辨率，Presets 抽屉仍高亮旧预设。
- **修复方向**：任何会修改场景/物理配置的动作统一清空 `active_preset`（集中 reducer 或 scene revision 机制）。

### [~] BUG-10 缺少设计文档/UI Demo 规定的速度控制与 sim Hz 读数

- **位置**：`src/app.rs:100-107`；`src/config.rs:139-172`；`src/ui/mod.rs:157-271`；`docs/design.md:70, 136`；`docs/ui-demo.html:958-969`
- **现象**：`SimConfig` 没有速度字段，accumulator 始终按 1× 累加；顶栏只有 Pause / Presets / Tune / 求解器模式与 FPS，没有 `0.5×/1×/2×/4×` 与 sim Hz。
- **后果**：`config.rs` 的 `MAX_SUBSTEPS` 容量测试不能代表存在 4× 速度能力；UI Demo/设计文档承诺的功能缺失。
- **修复方向**：确认是否要恢复；若要恢复，在 `SimConfig` 增加单一真源 `speed`，累加 `dt * speed`，顶栏加分段速度控件和 sim Hz，补测试；若确定移除，则同步删除文档/Demo 承诺。

### [x] BUG-11 表面获取失败早退会丢弃当前帧 UI actions / egui 纹理增量 / 输入边沿

- **位置**：`src/app.rs:178-189, 274-312`；`src/render/mod.rs:145-149`
- **现象**：`Timeout | Occluded | Outdated | Lost` 早退时，`build_ui` 已生成的 `pending_actions` 未应用，`full_output.textures_delta` 未提交；`build_source_uniform` 在此之前已推进 `prev_sim_uv` / 清 `lmb_just_pressed`。
- **后果**：丢动作、丢首帧字体/纹理增量、丢一次点击边沿。
- **修复方向**：surface 获取前先处理纹理 delta 或保留到下一帧重试；UI actions 在早退前应用；输入状态在确认提交帧后再推进。
- **已修复**：`app/frame.rs` 在 surface 获取前应用 UI actions 与纹理增量，输入状态仅在提交/呈现后提交；surface 结果状态机 `surface_acquire_decision` 覆盖 Retry / ReconfigureAndCancel / Validation，并有 `app::frame::tests` 回归断言（pending click、queued clears、指针取消互不误伤）。

### [x] BUG-12 非 Boundary 工具下边界选中态不可见，但 Delete 仍会删它

- **位置**：`src/render/shaders/display.wgsl:475-486`；`src/actions.rs:57-62, 101-104`；`src/input.rs:314-318`
- **现象**：选中边框/悬停描边只在 `bc_tool` 下绘制；`scene.selection` 是全局单一选择。切到 Tracer 等工具后端口高亮消失，但 `Delete/Backspace` 仍调用 `scene.delete_selected()` 删除不可见端口。
- **修复方向**：所有工具下都绘制选中态，或切换工具时清空不匹配 selection，或 Delete 只作用于当前工具类型的选中对象。

### [x] BUG-13 Supersonic 下诊断指标/控件语义与画面不一致

- **位置**：`src/ui/diag.rs:10-24`；`src/config.rs:19-42`；`src/fluid/shaders/compressible.wgsl:189-210`；`src/ui/inspector.rs:117-121`；`src/ui/panels.rs:297-313`
- **现象**：Supersonic 下 Vorticity 视图实际画 `eval_schlieren_view`（密度梯度），卡片名是 Schlieren，但指标仍显示 `ω` 与 `stats.max_vort`；Boundary 的 “Inflow speed” 在 Supersonic 下 `>1.15` 作为来流 Mach、`<=1.15` 作为总压比输入，仍复用 `0.10–2.50` 滑块和旧标签。
- **修复方向**：按 `solver_mode` 分别定义卡片名称/指标/单位；Supersonic 下把边界输入改名并显示明确单位或压力比。

### [x] BUG-14 最小窗口高度下左侧清除按钮溢出工具条，Inspector 越出主视图

- **位置**：`src/ui/mod.rs:299-352`；`src/layout.rs:74-89`；`src/ui/panels.rs:76-90, 121-475`
- **现象**：紧凑高度下工具块加清除块超过工具条内部高度约 20–30px；`640×520` / `1000×520` 时最后一排清除按钮贴出圆角边框甚至顶到窗口底边；Emitter 选中且 Smoke+Heat+Jet 同开时 Inspector 约 430–440pt，超过 520 高窗口的卡片可用高度。
- **修复方向**：修正 `remaining` 计算或让清除区可滚动/折叠；Inspector 设置最大高度并可滚动，或按可用高度收缩次要控件。

### [x] BUG-15 窄高窗口下诊断卡文字重叠

- **位置**：`src/layout.rs:98-100`；`src/ui/diag.rs:155-184`
- **现象**：宽度 >1050 但高度约 520 时，`card_side` 被高度压到约 78px，温度卡名称/编号和底部 `range −8.0 … +8.0` 文本宽度不足，产生重叠。
- **修复方向**：按卡片边长隐藏次要文本/缩小字号，或设置最小卡片尺寸并在不足时隐藏诊断栏。

### [x] BUG-16 Bloom HDR 目标在拖动窗口时每帧重建，且静默封顶 2048

- **位置**：`src/render/mod.rs:107-136`；`src/render/bloom.rs:232-360`
- **现象**：`ensure_targets` 只要 main viewport 像素尺寸变化就重建 HDR 纹理、5 级 mip、uniform buffer 和全部 bind group；窗口 resize 的每一帧都会创建/丢弃约 10 个纹理与 bind group；物理尺寸 >2048 时静默降低 bloom 分辨率。
- **修复方向**：resize 稳定后或按档位延迟重建；2048 上限改为显式策略/日志。

### [x] BUG-17 快速点击/帧边界下的输入细节

- **位置**：`src/input.rs:249, 377-432`；`src/app.rs:116-122, 157-162, 417-423`
- **现象**：`lmb_just_pressed` 只在 `substeps > 0` 且调用 `build_source_uniform` 时消费，高刷新率下短于一帧的点击可能先松开再进入下一次步进而被丢弃；`pointer_over_ui` 是上一帧结果，从 UI 移回画布并同帧点击可能被旧状态吞掉一次。
- **修复方向**：点击作为边沿事件在输入层立即记录并在下一次实际步进消费；按当前帧 pointer/UI 遮挡状态判断点击。

---

## P2：求解器与数值细节

### [~] BUG-18 可压缩 CFL 上界只是注释，超界时静默夹断破坏守恒

- **位置**：`src/fluid/compressible.rs:42-54`；`src/fluid/shaders/compressible.wgsl:33-36, 42-43, 264, 305-308, 397-418`
- **现象**：`dt_sub = 0.08*dx` 仅在最大波速 ≤5 时满足 CFL≤0.40；Stir 可把速度推到 5（波速≈6），`safe_prim/cons_to_prim` 允许 `|u|≤8`、`p≤25`、`rho≥0.03`（声速最高约 34）；先 RMB Cool 降低密度再加热发射器可使声速/CFL 超限。每步 `prim_to_cons(cons_to_prim(u_next))` 静默夹断，破坏质量/能量守恒且无告警。
- **修复方向**：按实际允许状态收紧 p/rho/vel 上界并重算 `dt_sub`/substeps；越界时失效/告警而不是每步无条件非守恒夹断。
- **M4-1 证据**：标准双 Mach 反射（Mach 10，60° 斜激波）理论波后 `p2=62.38`（`P_AMB=1/γ`），超过 `P_MAX=25` 2.5×；求解器只能静默夹断，DMR 验证被阻塞（另缺 `[0,4]×[0,1]` 长宽比域）。`validate --cases dmr` 输出理论越界值。

### [x] BUG-19 温度扩散使用 `temp_hat` 而非 MacCormack 修正后的场

- **位置**：`src/fluid/shaders/thermal.wgsl:246-262`
- **现象**：`advected` 由 `corr = temp_hat + 0.5*(temp_in - temp_back)` 经 limiter 得到，但 Laplacian 用的是未修正/未限幅的 `temp_hat` 与其邻格，再整体加到 `advected` 上。
- **后果**：两个算子作用在两种不同场上，不自洽；量小且现有积分测试看不出。
- **修复方向**：扩散改为以 `advected` 及邻格修正值为输入，或明确记录这是有意近似。

### [x] BUG-20 浮力系数多乘 2.0，与设计公式/参数语义不一致

- **位置**：`src/fluid/shaders/thermal.wgsl:166-168`；`docs/design.md:108-110`
- **现象**：`v -= 2.0 * buoyancy * t_face * dt`，其中 `t_face` 已是相邻格心温度面平均；按设计公式系数应为 1.0。当前 `buoyancy` 滑块语义实际是 `2β`。
- **修复方向**：确认是否刻意调参；不是则去掉 `2.0`，是则同步修改文档/参数名。

### [x] BUG-21 `SourceUniform.vel_n/tracer_n` 是冗余状态，宿主不覆盖

- **位置**：`src/fluid/fields.rs:67-68, 83-84`；`src/fluid/mod.rs:221-247`；`src/fluid/shaders/sources.wgsl:36, 85, 124`；`src/fluid/shaders/compressible.wgsl:329`
- **现象**：`write_step_uniforms` 填 `SimParamsUniform` 时用 dims，但把调用方 `source` 原样写入；`SourceUniform::default()` 是 256。若在 512 网格上以默认值 + `has_source=true` 调用，shader 按 256 索引 512 buffer，robustness 夹断会静默出错。当前 app 填对了，属于隐患。
- **修复方向**：`write_step_uniforms` 强制覆盖 `source.vel_n/tracer_n = dims.*`，或从 `SourceUniform` 删除这两个字段，让 shader 读 `SimParams`。

### [x] BUG-22 `StatsReadback` 映射失败后永久卡在 `Mapping`，统计静默停更

- **位置**：`src/fluid/diagnostics.rs:51-84`
- **现象**：`map_async` 回调只有 `res.is_ok()` 才置 `flag=true`；失败时 `done` 永远为 false、状态不回 `Idle`，之后 `schedule_copy` 一直跳过。
- **修复方向**：回调保存 `Result`；`poll` 收到 Err 时显式 panic/报错并复位，不能静默卡死。

### [x] BUG-23 性能 profiler 槽位只对不可压缩布局成立，可压缩漏写 6 个 slot

- **位置**：`src/gpu/profiler.rs:144-165`；`src/fluid/mod.rs:290-321`；`src/fluid/compressible.rs:347, 373, 392`
- **现象**：`read_frame_sync` 固定读取 slot 0..12 按不可压缩语义归类；可压缩路径只写 0/1/6/7/9/10/11，slot 2/3/4/5/8/12 为旧帧/未初始化时间戳，`saturating_sub` 后给出看似正常的假数据。
- **修复方向**：可压缩补写槽位，或 profiler 按 `SolverMode` 解析并把缺失项标 0/NaN 显式提示。
- **补充修复**：slot 1（sources+emitters 合并 pass）门控改走 `GpuFluid::sources_pass_active`，仅发射器/可压 emitter-only 也会统计耗时；`sources_pass_activity_includes_emitter_only_work` 覆盖。

### [x] BUG-24 `write_step_uniforms` 覆盖边界 uniform 的 hover/selected 元数据，且 boundary 有双份拷贝

- **位置**：`src/fluid/mod.rs:247`；`src/app.rs:218, 245-246, 258`
- **现象**：`write_step_uniforms` 无条件 `write_boundary_uniform(queue, None, None)`，当前靠 app 里“先写 step 再写 boundary”的调用顺序兜底；`boundary` 同时存在于 `scene.boundary` 与 `fluid.boundary`。
- **修复方向**：`write_step_uniforms` 不碰 boundary；或把 hover/selected 从 `BoundaryUniform` 拆到 display uniform；消除双份状态。

### [x] BUG-25 MG 光滑/残差早退会丢掉只连通 outflow 边界的流体单元

- **位置**：`src/fluid/shaders/multigrid.wgsl:155-158, 301-304, 395-398`
- **现象**：`interior_diag < DIAG_EPS` 时直接 `x=0 / res=0`，但 `open_diag_smooth` 的边界项在之后才加；只开放 outflow 边界的死胡同单元本应有 Dirichlet 解，却被当孤立格清零。
- **修复方向**：先算 `diag = interior_diag + extra` 再判断早退；prolongate 同理。

### [x] BUG-26 发射器/形状超过上限被静默截断

- **位置**：`src/fluid/emitter.rs:397`；`src/fluid/solid.rs:351`
- **现象**：`emitters.len().min(MAX_EMITTERS)`、`shapes.len().min(MAX_SOLID_SHAPES)` 无声丢弃第 33 个发射器/第 65 个形状。
- **修复方向**：入队处拒绝并在 UI 提示，或在 `to_uniform/from_*` 用 `debug_assert!`/panic 明确失败。

### [x] BUG-27 跨文件魔数重复与 `TEMP_MAX` 半迁移

- **位置**：2.6 膨胀系数在 `thermal.wgsl:264` 与 `project.wgsl:144`；`TEMP_MAX` 在 `fields.rs:37` 但 `sources.wgsl:143`、`emitters.wgsl:15` 仍硬编码 `8.0`；`FUEL_MAX`/`1.5` 在 `thermal.wgsl:26`、`sources.wgsl:146`、`emitters.wgsl:16`、`dye_bfecc.wgsl:227`；`FULL_SOLID=0.98` 分布在 9 个 shader。
- **风险**：改一处漏另一处会造成静默不一致；2.6 在投影和稀释两处必须相等。
- **修复方向**：必须同步的常数进 uniform 或共享 `constants.wgsl`；`FULL_SOLID` 等同样处理。

### [x] BUG-28 同一组对称采样/边界函数在 3 个 shader 整段复制

- **位置**：`src/fluid/shaders/advect_velocity.wgsl:35-116`；`dye_bfecc.wgsl:38-115`；`thermal.wgsl:40-132`（约 90 行 ×3）
- **风险**：改采样约定要同步改 3 处，漏一处破坏镜像对称/bit-exact 断言。
- **修复方向**：按 `SOLID_SDF_WGSL` 方式抽共享 `sym_sample.wgsl` 前置拼接。

---

## P3：测试、Benchmark 与规范清理

### [x] TEST-01 交互层与可压缩路径测试覆盖不足

- **位置**：`src/input.rs`、`src/actions.rs`、`src/ui/**`（无单测）；`src/fluid/tests_compressible.rs`；`src/fluid/solid.rs:476-478`
- **缺口**：
  - `input.rs` 的 drag/select/paint/aim/wheel/source 模式映射、`actions.rs` 键盘映射/drawer 互斥/`PendingClears`（尤其 Supersonic `H`）无断言；
  - 可压缩没有 source/emitter/tracer/soot/outflow 逆回流的用例；
  - 旋转 SDF 只有 Rect 有非零角度断言，Capsule/Wedge/Airfoil 缺 CPU/GPU 旋转对照；
  - 没有分辨率切换、`StatsReadback` 异步状态机、`clear_tracer`/`clear_temperature` 对 fuel 语义的测试。
- **修复方向**：补纯状态单元测试、egui headless 点击测试、shader 读回颜色/视图映射测试。
- **已补齐**：交互映射与 PendingClears（`input::tests`/`actions::tests`/headless egui 点击发动作）；Capsule/Wedge/Airfoil 非零旋转 CPU/GPU SDF 对照；分辨率切换经 `rebuild_fluid_if_dims_changed`（App 与测试共用）重建并验证新 buffer 渲染；`StatsReadback` 异步状态机与失败恢复；不可压/可压 `clear_tracer`/`clear_temperature` 对 fuel/smoke 语义；可压 emitter/source mode1/mode2 烟雾与 outflow 边界稳定性；5 种视图模式渲染读回互异；f16 可压/f16 bit10 路由/MG 阈值与镜面对称此前已补。仍保留的已知边界：MAP_ERR 路径按设计显式 panic（测试验证重置+报错），未做 UI 截图级像素回归。

### [x] TEST-02 测试 helper 重复且强依赖独显

- **位置**：`src/fluid/tests.rs:5-25`；`src/render/tests.rs:8-26`；`src/presets.rs:347-364`；`src/render/panels.rs:422-441`
- **现象**：4 处重复 adapter/device 创建代码，全部 `force_fallback_adapter: false` + HighPerformance + expect；无独显/CI/仅软件后端直接失败。
- **修复方向**：合并到统一 testing helper，允许显式环境变量选择 fallback adapter；对 bit-exact 对称断言注明依赖。

### [x] BENCH-01 Benchmark 未接 stats 回读，且未覆盖 Supersonic/边界/发射器

- **位置**：`src/bin/bench.rs:161-235, 389-429`；`docs/design.md:437-452`
- **现象**：bench 从未调用 `schedule_stats_copy/begin_stats_map/poll_stats`，传给 UI 的 `cached_stats()` 始终为默认零值；只覆盖 Incompressible 5 组；未测 Supersonic、Boundary/Emitter/Fuel、窗口缩放、真实表面/vsync；文档表无原始日志/复现脚本。
- **修复方向**：bench 接入 stats 回读或明确仅测 GPU pass；补 Supersonic/多场景 case；保存带设备/后端/参数的原始记录；更新 M4 表（当前实测 3.372 ms vs 文档 3.111 ms）。
- **补充**：bench 已加入 f16 case（C1f/C3f/C5s/C5sf）与末帧像素/质量对照，见本地 `bench-results/f16-acceptance.md`（不入库）。

### [x] CLEAN-01 少量死代码与重复实现

- **位置**：`src/tool.rs:81-87`（`SolidShapeKind::ALL` 无引用）；`src/fluid/boundary.rs:315-317`（`set_whole_edge` 无引用）；`src/actions.rs:57-62` vs `79-84`（`SelectTool` 与键盘 select 逻辑重复）；`src/ui/overlays.rs:5-39` 与 `src/tool.rs:277-318` 与 `display.wgsl` 重复 OKLab/调色板常量。
- **修复方向**：删未用 API，抽共享 `select_tool` 与颜色转换常量。
- **已清理**：删除未用 `SolidShapeKind::ALL` 与 `BoundaryConfig::set_whole_edge`；工具选择已统一走 `select_tool`；`ui/overlays.rs` 复用 `EmitterGpu::color_rgb_u8()`，发射器 overlay 调色板与 brush accent 分别收敛到 `tool::emitter_overlay_rgb_u8` / 内部 brush 映射（保留各自既有颜色语义，不改变笔刷显示）。WGSL 侧 OKLab 公式仍为独立实现（跨语言无法共享 Rust 常量）；未做 CPU/GPU 颜色数值对照，现有渲染测试仅覆盖 5 种视图非空且互异，数值对齐留待 M4 渲染回归。

### [ ] CLEAN-02 多个文件贴近 500 行上限

- **位置/行数**：`src/render/shaders/display.wgsl` 496、`src/app.rs` 495、`src/fluid/multigrid.rs` 491、`src/fluid/solid.rs` 489、`src/ui/panels.rs` 487、`src/render/panels.rs` 480、`src/fluid/emitter.rs` 477、`src/fluid/shaders/compressible.wgsl` 467。
- **建议**：下次加功能前先按职责拆（如 `app` 帧编码/事件处理、`ui/panels` 工具卡分模块、`display.wgsl` tonemap/overlay 分文件），避免突破 `<500` 约定。

---

## 文档与流程问题

### [~] DOC-01 `docs/design.md` 严重过期，与实现冲突

- **位置**：`docs/design.md:3, 29, 50-72, 78, 83, 119-145, 160-170, 243, 320-364, 437-452`
- **差异**：
  - 写“不做可压缩气体、声波、激波、爆炸”，实际已有完整 HLLC 求解器与 Supersonic 预设；
  - 工具表只列 1–4，实际 6 工具（Boundary/Emitter）；形状只写 Circle/Rect，实际 5 种带旋转 SDF；写障碍物拖动不在 MVP，实际已实现；
  - 快捷键缺 V/H/X/B/E/Delete/Backspace/P 等；模块树含不存在的文件，缺大量新文件；
  - 字段表没有 fuel、可压缩守恒量、边界 uniform、发射器数组；
  - 写温度默认不做显式扩散，实际固定加 `alpha_t/alpha_f`；
  - 步序写先 `subtract_gradient` 再单独 `enforce_boundaries`，实际已合并进 `subtract_gradient`（逻辑等价但文档滞后）；
  - benchmark 表是重构前数据，且 `3,100 倍` 统计口径需注明（mean 比约 3110，中位数比约 2332）。
- **修复方向**：按 HEAD 重写设计文档状态与模块/字段/交互表，或明确标注旧内容已被后续里程碑覆盖。

### [~] DOC-02 `docs/ui-demo.html` 过期，却仍被文档指定为 UI 真源

- **位置**：`docs/design.md:11, 121`；`docs/ui-demo.html:946-983, 988-1024, 1039-1054, 1360, 1548`
- **差异**：Demo 只有 4 工具、Circle 单行标签、无 Preset/Emitter/Boundary/Solver 模式/Fuel；整块主视图双击回 Tracer 与实现（仅徽标双击）不一致；缺少当前 6 工具/6 清除动作/5 形状/Presets/Supersonic 布局。
- **修复方向**：更新 Demo 或将其标为历史原型，另建与当前实现一致的新 UI 参考。

### [ ] DOC-03 M4 benchmark 表过期且缺原始记录

- **位置**：`docs/design.md:437-452`
- **说明**：Doro 在 HEAD `c544f2d` 实测默认 512/1024 MG 2 substeps = 3.372 ms（文档 3.111 ms），并非可复现的同一数据；后续提交增加功能后未重跑。
- **修复方向**：重跑 bench 并更新表，注明测量日期、HEAD、命令与原始日志路径。

### [ ] PROC-01 Git 提交粒度过粗、缺 tag 与提交说明

- **证据**：`c544f2d` 同时包含双模式求解器解耦 + 5 种旋转 SDF + 可压缩 HLLC；`5803e6b` 包含 MG + Bloom + bench + 默认分辨率；`9e5f8bb` 含边界喷口 + 发射器；`3133cef` 含燃烧 + 三通道发射器 + HDR 火焰；`1201711` 含 4 个不相关修复；`c544f2d` message 126 字符单行无 body；初始审计时仓库无 tag，后续已补 `baseline-2026-12-24`。
- **修复方向**：后续按单一能力拆分提交并写 body（动机/决策/验证）；补里程碑 tag；M0–M4 之后的核心改写后加独立修复/验收提交。

### [x] PROC-02 `.gitignore` 仅排除 `/target`

- **位置**：`.gitignore:1`
- **说明**：当前工作区干净，但日志/截图/临时脚本/bench 输出没有排除规则。
- **修复方向**：补充 `*.log`、临时目录等规则。

---

## M4-1 数值收敛与解析算例记录（2026-12-25）

- 工具：`src/bin/validate.rs` + `src/validation/`（headless，256/512/1024；原始日志与详细根因见本地 `bench-results/m4-1-convergence.raw.log` / `.md`，gitignored）。
- **已修复/通过**：
  - 无 `SHADER_F16` 设备上 `tracer_f16=false` 仍 eager `then_some(expect(...))` 导致 tracer/solid 路径 panic：改惰性 `then(|| ...)`，新增 `create_headless_device_without_f16` 回归测试。
  - 热扩散 Laplacian 改差值形式，1024 rel_L2 4.65e-5→1.96e-5（Linf 1.74e-4）、均值 0。
  - Wall-Neumann 压力投影：壁面法向=0，压力匹配 `φ/dt` 相对误差 1e-5~1e-4，shader 梯度公式与读回压力一致（gap 1.19e-7）。
  - Taylor-Green：CFL 缩放 dt 下 velocity 误差一阶（order 0.99），固定 dt=1/120 为时间分裂平台（order 0.03）——属时间步截断，非空间问题。
  - 均匀流示踪剂：质量漂移 1024 相对 1.2e-4，形状 order ~1.2；漂移来自 limiter 非守恒局部 clamp，量级可接受。
  - Sod：质量/能量漂移 ~1e-7，无 clamp；激波位置/到达时间误差一阶收敛；密度 L2 阶受间断 smear 限制（256→1024 综合 order≈0.41，u L2≈0.44；相邻档 order 0.29/0.52）。
  - 等熵涡：256→512 约二阶；512→1024 接近 f32 守恒量长期积分舍入平台（rho ~9e-6、vel ~6e-5，T=0.5/6400 子步）；初值远离边界后误差显著降低。
  - 楔形斜激波：β 误差 +2.30°/+1.52°/+0.63° 随 N 收敛，无 clamp；尖点处部分固体格（`FULL_SOLID=0.98`）造成钝前缘/局部强压缩，是位置误差主因。
  - 浮力热羽流质心到达时间：0.546899/0.546720/0.546654 s，单调收敛。
- **未收敛/阻塞项及后续**（详见本地报告）：
  - 热扩散显式 f32 累加舍入主导（`diff_substeps` 随 N 约 N² 增长）；若要空间二阶证明需隐式扩散或补偿精度。
  - 墙面投影 post-div 随 N 增大：压力幅度 ~`1/dt`，f32 压力量化经 `dt/dx` 梯度与 `1/dx` 散度放大（`O(eps·N²)`）；12 V-cycles 降低压力误差但速度残差不变，确认非 MG 残差；需 double-single/压力缩放或接受。
  - 等熵涡 1024 误差地板为 f32 舍入累积；高精度需混合/双精度守恒量。
  - 双 Mach 反射（Mach 10，60°）被 `P_MAX=25` 阻塞（理论 p2=62.38）且域宽高比不匹配，关联 BUG-18。
  - 喷管准一维激波位置未做（需标准面积律喷管算例；楔形斜激波已覆盖）。
  - 2048 诊断未跑（可选，`validate --grids 2048` 支持）；未做 1024/2048 双档验收。

---

## 已核对且未发现阻断问题的部分

- ping-pong buffer swap 不变量、bind group 索引、uniform 对齐（`SimParamsUniform` 48B、`SourceUniform` 64B、`SolidUniform`、`EmitterUniform`、`BoundaryUniform` 1056B）；
- 压力投影符号与边界条件（inflow 面 Neumann、outflow 面 Dirichlet `p=0`）在 `project.wgsl`、`multigrid.wgsl`、`pressure_rbgs.wgsl` 三处一致；
- HLLC/RK2 通量公式与星区公式推导正确；
- 5 视图交换唯一性、`restore_tracer`、`ViewKind` 徽标/卡片映射、1:1 布局与 pointer UV 映射正常；
- `PanelUniform`/`BoundaryUniform`/`SolidUniform`/`EmitterUniform` 的 Rust/WGSL 字段偏移一致；
- 指针圆环已加 `is_main` 保护；AgX 输出空间修正后自洽；
- 无 `unsafe`、无 `TODO/FIXME/unimplemented`；未发现不应提交的文件。
