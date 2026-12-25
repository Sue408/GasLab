> **已归档（2026-12-25）**：U1–U4 已全部落地，当前实现以 [`../design.md`](../design.md) 为准。原文中的“52 项单测 / 全仓 <500 行 / 11 预设”等验收数字已过期，仅保留作历史设计记录；U4 要求的正弦剪切波解析衰减精度测试已补入 `src/fluid/tests_u4.rs`。

# GasLab UI/UX 体验重塑与科学标度落地计划

> **产品定位**：面向初学者、鼓励动手探索、但不丢失科学严谨性的 2D 流体物理实验室。  
> **目标形态**：无卡片 1px 构造线三栏切分 + 唯一底部悬浮 Tool Dock + Light/Dark 双主题与独立腔体光学底色 + `Project` 统一数据模型 + 真实物理单位与无量纲数（$Re$ / $Ma$）。  
> **参考交互原型**：`gaslab_ux_prototype.html`（已确认 v2 方向）

---

## 1. 核心设计决议（锁定方向）

1. **去卡片化内容切分（Split-Pane + Single Floating Dock）**
   - 移除左侧窄柱、左下角遮挡画布的大浮卡、全屏黑幕 `SCRIM` 抽屉与“卡片套卡片”阴影。
   - 整个窗口按 1px 细构造线切分为三栏：**左参数/对象检查栏**（`[` 收放）| **中央 1:1 模拟舞台**（底部居中悬浮全场唯一一条 **Floating Tool Dock**）| **右诊断与调参双标签栏**（`Lenses (4) | Physics & Tune`，`Tab` 收放）。
   - 工具栏 6 个高频创作工具平铺在 Dock，6 个细分清空操作收敛进 Dock 末尾的 `Clear ▾` 弹出菜单，并补上场景对象编辑的 `Undo`（`Ctrl+Z`）。
2. **`Project` 统一数据模型 & 无感体制切换**
   - 内置 11 个实验预设与用户保存的 `.gaslab` 文件统一为同一轻量 JSON 配方（`ProjectRecipe`：元信息、实验引导便签、物理体制 `SolverMode`、腔体物理尺寸 $L$、默认光学底色、仿真参数、边界/固体/喷口对象）。
   - 同一时间 GPU 仅运行 1 个活跃 Project；切换项目时自动匹配对应求解器（`Low-Mach` ↔ `Supersonic`），彻底消除“孤立全局求解器开关”的割裂感。
   - 手动转换当前项目体制时，**保留障碍物与边界几何体**，仅温和重置流场、切换物理单位体系，并灰显/说明当前体制不生效的参数。
3. **方案 1 双主题：Light/Dark UI + 独立腔体光学模式**
   - **UI 主题**：`Light`（温润实验纸白 `#f8f7f4`）↔ `Dark`（暗室石墨 `#141619`）。
   - **腔体光学底色（画布右上角独立可切，默认跟随 UI 主题）**：
     - **白纸光学（Daylight）**：Beer-Lambert 墨水吸光染色 + 经典亮底风洞纹影 + 白纸零值发散科学色图（压力/温度/涡量 0 值为干净画纸白）。
     - **暗室光学（Darkroom）**：自发光散射烟雾 + HDR 黑体火焰辉光 + 暗底纹影（浅色 UI 外壳下也可单独锁定暗室窗赏火）。
4. **科学严谨性落地：真实物理单位 + 隐式物理粘度 + 实时探针 + 色标**
   - **双体制单位自洽**：低速体制使用 `m/s`、`Pa`、`°C`、`s⁻¹`、`cm`、`cm²/s` 与雷诺数 $Re$；高速可压缩体制使用 `Ma`、总静压比 `p₀/p∞`、`kPa`、`K`、`γ = 1.40`。
   - **物理粘度真实接通**：替换 `[RESERVED]` 占位，在不可压缩求解器中实装对称隐式粘性扩散，使 $Re = U D / \nu$ 成为真实可控的物理转捩旋钮（并在超出网格分辨上限时诚实提示 `grid-limited`）。
   - **画布即科学仪器**：鼠标悬停实时显示局部物理探针读数（Live Probe）+ 诊断视图右下角微型科学色标（Colorbar）+ 可折叠 1~2 行实验引导便签。

---

## 2. 工程约束与前置拆分（守住项目红线）

依据 `docs/design.md` 第 6 节：
- **单文件 `< 500` 行硬红线**：
  - `src/render/shaders/display.wgsl`（现 496 行）必须先拆出 `src/render/shaders/display_colormaps.wgsl`（编译期拼接，零运行时开销），再新增白纸光学着色。
  - `src/app.rs`（现 495 行）禁止继续膨胀；新增状态与调度拆分到 `src/project.rs`、`src/units.rs`、`src/history.rs`。
- **GPU Storage Buffer 上限（8 / stage）**：
  - 白纸/暗室光学模式仅使用 `PanelUniform.flags` 新增 bit 8（`256u`），**0 新增 storage buffer**。
  - 光标实时探针复用 `diagnostics.rs` 的 1 帧延迟 staging readback（32B → 64B），**0 全场 CPU 回读**。
- **不引入重型抽象**：平铺 `Pod` 结构 + 枚举分发，保持构建与帧率轻量。

---

## 3. 分阶段实施路线与验收清单

每个阶段独立可编译、测试全绿、可真机肉眼验收后再推进下一阶段。

### Phase U1 — 布局重构、双主题外壳、自绘游标控件与字体质感
**目标**：彻底告别“卡片浮层 + 全屏暗幕 + 默认 egui 滑块”，换上无卡片 1px 三栏切分、唯一底部悬浮 Dock、Light/Dark 双主题与清爽排版。

- **主要改动文件**：
  - `src/layout.rs`：重构 `WorkspaceLayout` 支持三栏切分矩形（`topbar`、`left_pane`、`center_stage`、`sim_viewport`、`right_pane`、`diag_cards`）及左右栏折叠状态（`left_open` / `right_open` / `right_tab`）。
  - `src/ui/theme.rs`：实现 `UiTheme { Light, Dark }` + `ChamberOpticalMode { Daylight, Darkroom }` 全套语义色板；优先加载系统清晰无衬线/等宽字体（Windows `Segoe UI` + `Cascadia Mono`，带安全 fallback）取代默认粗拙字体。
  - `src/ui/widgets.rs`：新增自绘单行 **Scrub Bar（游标填充滑条）**，替换所有两行胖滑块；精简圆角为统一 `4px / 8px / 12px` 三档。
  - `src/ui/mod.rs`、`src/ui/dock.rs`（新建）：顶栏精简为 42px 扁平条；删除左侧 12 按钮窄柱，改建底部居中 **Floating Tool Dock** + `Clear ▾` 弹出菜单 + `Undo` 按钮。
  - `src/ui/panels.rs`、`src/ui/inspector.rs`：左参数/对象检查器迁入贴左切分栏（画布零遮挡），清除赛博装饰角标（`TOOL 03`、`00/01/02` 等）。
  - `src/ui/diag.rs`、`src/ui/tune.rs`：合并进右侧同一切分栏，顶部 `Lenses (4) | Physics & Tune` 双标签无痛切换；**彻底删除 `SCRIM` 全屏暗幕**，调参时画布保持 100% 明亮可交互。
  - `src/render/panels.rs`：面板圆角和背景清屏色跟随 `UiTheme`（Light 纸灰 / Dark 石墨）。
- **验收标准**：
  - 窗口任意缩放（1240×880、1600×900、900×700）下，画布 1:1 居中且左右参数/诊断栏零遮挡；按 `[` 与 `Tab` 可独立收放左右栏，画布自动呼吸放大。
  - Light / Dark UI 一键实时切换，无文字发糊、无低对比度区域。
  - 打开 `Physics & Tune` 拖滑块时，流场不发暗且可同时在画布绘制。
  - 现有 52 项单元测试 + 布局新测试全通过，所有源码文件 `< 500` 行。

---

### Phase U2 — 白纸光学渲染（Daylight Chamber）+ 科学色标（Colorbar）
**目标**：落地“方案 1”最独特的视觉签名——独立切换腔体光学底色，实现白纸水槽墨水、经典亮底风洞纹影与白底发散科学色图。

- **主要改动文件**：
  - `src/render/shaders/display_colormaps.wgsl`（新建）+ `src/render/shaders/display.wgsl`：先拆分色图与着色函数降行数，再引入 `CHAMBER_LIGHT` 标志位（`flags & 256u`）：
    - **Tracer（白纸）**：Beer-Lambert 吸光着色模型（白纸底 `#faf9f5` 上彩色墨水自然叠吸收，火焰以高饱和炽热琥珀/深烟轮廓清晰表达）；
    - **Schlieren（白纸）**：经典航空风洞亮银灰底 + 深炭黑激波/密度梯度纹理；
    - **Pressure / Temperature / Vorticity（白纸）**：零值严格归于干净画纸白，正负分别向高可读科学色带发散；
    - **Mach（白纸/暗室）**：保留 $M = 1.0$ 音速等值线高对比标记，障碍物轮廓自动适配浅/深底色。
  - `src/ui/overlays.rs`（或新建 `src/ui/canvas_hud.rs`）：
    - 画布右上角独立 `☀ 白纸光学 / ☾ 暗室光学` 切换胶囊（如切到 `Bunsen Burner` 时默认暗室腔体，同时保持 Light UI 外壳！）。
    - 诊断视图右下角渲染微型科学色标 **Colorbar**（带对应体制的真实刻度与单位）。
- **验收标准**：
  - 浅色外壳 + 暗室光学（玩火焰）、浅色外壳 + 白纸光学（玩卡门涡街墨水与楔块风洞纹影）、深色外壳 + 暗室光学三种组合均观感通透、细节锐利。
  - `display.wgsl` 存储缓冲保持 `<= 8`，编译与渲染测试零回归。

---

### Phase U3 — `Project` 统一数据模型、保存/加载、Undo 与无感体制切换
**目标**：将内置预设与用户项目统一抽象为 `ProjectRecipe`，实现保存/加载、一键 Reset、基础 Undo、实验引导便签，以及随 Project 无感切换物理体制。

- **主要改动文件**：
  - `Cargo.toml`：引入轻量 `serde`（`derive`）与 `serde_json` 用于 `.gaslab` 配方序列化（文件列表优先读写本地 `projects/` 目录，零重型平台耦合；如需系统文件对话框再按需评估 `rfd`）。
  - `src/project.rs`（新建）：定义 `ProjectRecipe`（`schema_version`、`title`、`subtitle`、`experiment_note`、`solver_mode`、`domain_length_m`、`default_view`、`default_chamber_mode`、`sim` 参数、`boundary`、`shapes`、`emitters`）与 `ProjectStore`（统一托管内置 11 个实验 + 用户保存项目，支持 Save / Load / Delete / Reset）。
  - `src/presets.rs`：将现有 11 个预设升级为内置 `ProjectRecipe` 构造器，为每个预设补齐 1~2 句启发式**实验引导便签（Experiment Note）**与合适的默认视图/腔体光学模式。
  - `src/history.rs`（新建）：轻量场景编辑撤销栈（记录 `SceneObjects` 的固体/边界/喷口增删改快照，支持 `Ctrl+Z` / `Ctrl+Y`，上限 50 步，几乎零内存占用）。
  - `src/ui/presets_ui.rs` → 重构为轻量非模态 `Project` 下拉/浮层 + 体制胶囊转换说明（切换体制保留固体与边界、仅温和重置流场并弹出 2.5 秒轻提示 Toast）。
- **验收标准**：
  - 切换 `Kármán Vortex` ↔ `de Laval Nozzle` 时，求解器、默认视图、单位制、实验便签自动无缝联动；点 `Reset` 一键复原当前实验初始态。
  - 编辑场景后点击 `Save` 可保存为 `.gaslab` JSON，重启软件后可重新加载并 100% 复现障碍物、边界、喷口与求解器配置。
  - 障碍物/喷口/边界编辑后按 `Ctrl+Z` 可准确撤销；单元测试覆盖 JSON 往返序列化与 Undo/Redo 栈。

---

### Phase U4 — 隐式物理粘度、真实单位体系、雷诺数 $Re$ 与实时科学探针
**目标**：把“科学严谨性”真正落到每一个可读数字与底层方程，让初学者用鼠标就能发现物理规律。

- **主要改动文件**：
  - **真物理粘度（GPU）**：
    - `src/fluid/shaders/diffuse_vel.wgsl`（新建）+ `src/fluid/incompressible.rs`：实装镜像对称的隐式粘性扩散 Pass（Weighted-Jacobi 解 $(I - \nu \Delta t \nabla^2)\mathbf{u}^{n+1} = \mathbf{u}^*$，复用现有 ping-pong 速度缓冲，零额外显存、无条件稳定、严格维持对称性测试 `0.0` 镜像误差）。
  - **统一物理标度与无量纲数**：
    - `src/units.rs`（新建）：集中管理域宽 $L$（默认 `1.0 m`）下的单位换算与格式化：
      - Low-Mach：`m/s`、`Pa`（$\rho_0 = 1.225\text{ kg/m}^3$）、`°C` / `K/s`、`s⁻¹`、`cm`、`cm²/s`；实算特征雷诺数 $Re = U D / \nu$（带网格雷诺数上限检测，超限诚实标注 `grid-limited`）与理查森数 $Ri$。
      - Supersonic：`Ma`、滞止压比 `p₀/p∞`、`kPa`（$p_\infty = 101.3\text{ kPa}$）、等熵/激波静温 `K`（$T_\infty = 293\text{ K}$）、`γ = 1.40`。
    - 顶栏中央展示精炼的无量纲数条；`Physics & Tune` 内支持直调 `Target Re` 或 `Viscosity ν`（双向联动）。
  - **画布实时物理探针（Live Probe）**：
    - `src/fluid/shaders/reduce.wgsl` + `src/fluid/diagnostics.rs`：将现有 1 帧延迟 32B `SimStats` 扩展为 64B（后 32B 存放当前 `pointer_uv` 单像元采样结果：速度/马赫、压强、温度、涡量/密度），**零额外 pass、零整场回读**。
    - `src/ui/canvas_hud.rs`：鼠标在画布内移动时，左下角轻柔浮出带真实物理单位的局部读数（移出画布自动隐藏）。
  - **直接操纵增强（Direct Manipulation）**：
    - 选中非圆形障碍物时，在画布上叠加轻量旋转手柄（鼠标直接拖转迎角 $\alpha$），所见即所得观察激波/尾流实时偏转。
- **验收标准**：
  - GPU 物理测试新增：**粘性扩散衰减精度测试**（检验正弦剪切波按 $e^{-\nu k^2 t}$ 指数衰减）+ **高粘度仍保持镜像对称测试** + **Live Probe 局部采样读数测试**。
  - 在 `Kármán Vortex` 场景实测：调高粘度至 $Re \approx 30$ 尾流变为稳态层流双尾涡，降至 $Re \approx 140$ 出现清晰周期卡门涡街。
  - 鼠标滑过 `de Laval Nozzle` 喉道前后，左下角探针准确报出 $Ma$ 跨越 `1.00` 且静温/静压同步骤降。

---

## 4. 验收与质量门槛（每阶段通用）

1. `cargo fmt --check` 与 `cargo clippy --all-targets -- -D warnings` 零警告。
2. `cargo test` 全部单测与 GPU 物理测试通过。
3. `cargo build --release` 成功。
4. 全仓行数审查：`src/` 下所有源码文件严格 `< 500` 行。
5. 真机交互验收（由主人实际体验每一阶段的手感与视觉效果，确认后再进入下一阶段）。

---

## 5. 待主人验收确认的 3 个小细节

在启动 Phase U1 之前，请主人顺手拍板以下三处偏好：
1. **默认启动外观**：首次打开软件时，默认用 **Light（纸面实验本）** 还是跟随系统？默认打开的初始项目是否设为 **`Kármán Vortex`**（一进软件就有活着的流体现象，零上手门槛）还是继续用空白 **`Free Chamber`**？
2. **项目保存方式（Phase U3）**：先做内置 `projects/` 目录一键保存/管理（零重型依赖、打开即选），还是希望顺手引入系统原生文件保存/打开弹窗（`rfd`）？
3. **推进节奏**：按 `U1 → U2 → U3 → U4` 逐阶段推进、每阶段真机验收一次，这个切分粒度是否合适？
