# GasLab 设计文档（草稿）

> **状态（持续更新中）**：M0 固定基线、M1 正确性/尺度修复、M2 交互与低风险性能部分、M3 压力求解器第一批优化、M4-1 数值收敛与解析验证已完成；M4 其余显示/科学表达/文档收口尚未闭环。以当前 HEAD 实现为准，待完成与暂缓项见根目录 `TODO.md`；原始报告仅保存在本地 `bench-results/`（已 gitignore），不作为项目交付文档。本文档正文仍有早期设计描述未全部重写。
>
> **Supersonic Euler 当前边界（2026-12-25）**：状态盒 `ρ∈[0.04,12]`、`p∈[0.015,16]`、温度比 `θ=T/T∞≤24`、`|u|≤4`，最大波速 `|u|+c≤4+√24`，`CFL≤0.40`；常量单源在 `src/fluid/bounds.rs`。守恒态写入、源项/发射器以及边界 ghost（含高节流 plenum 入口密度上界与固壁 ghost）越界时由显式夹断修正并计入 `SimStats`（ρ / p·T / u 分项），带 `1e-5/1e-4` 舍入容差以避免边界态重复计数；通量重构的 MUSCL/正性限幅属于内部通量保护，不计入状态夹断。UI 状态栏与 Physics 卡显示 clamp 计数和边界；辐射冷却（`θ>1.85`）、sponge/outflow 吸收与源项是具名非守恒项。
>
> **FSI 力耦合**：刚体在两种体制下都直接使用 GPU 原始气动力/力矩按 `F / m`、`τ / I` 积分，无模式增益；UI Aerodynamics 读数对同一份原始力只做物理单位换算（N/m、N·m/m）。

> **固体浸入边界近似（非守恒）**：当前固体是 cut-cell-less 的软分数/ghost 浸入边界，不做部分体积通量。Supersonic 下非活动流体格（固体内部）在每个 RK 子步写回静止环境态，运动/变形固体附近的质量与能量不守恒、不计入守恒账本；刚体形状（`is_dynamic()`，按运动模式位判定而不是速度/角速度是否为零）的 `solid_fraction` 直接跟踪当前 SDF、不再经过 `tau_land` 软化滞后，静止形状仍使用软落地；`solid.dt` 由当前体制的 `GpuFluid::step_dt()` 统一提供（Low-Mach 为 `FIXED_DT`，Supersonic 为外步声学时间）。部分体积守恒通量仍是长期项，见 `TODO.md`。
>
> **刚体状态与力回读**：Undo/Redo 快照保留动态刚体位姿、线速度与角速度；连续刚体运动只同步当前游标不产生历史步，拖拽实体或存在非动态差异时跳过同步；保存项目与剪贴板复制/粘贴统一经 `rest_state()` 清零速度/角速度。`ForceBalance` 异步回读每次仅消费一次（消费后标记 stale，不重复施加旧力），非有限回读拒绝并显示 toast/stderr，shape 数量减少时清零缓存尾部。拖拽期间冻结刚体角速度（旋转手柄同时冻结线速度）。

> **发射器、时间与诊断口径（2026-12-25）**：One-Shot 发射器窗口（`ONE_SHOT_IGNITE_WINDOW = 0.13` 模拟秒）从该发射器的装订时间起算；放置、切换为 1-Shot、粘贴/复制时按当前 `sim_time` 装订，模拟重置归零重新装订，超窗后 UI 标记 `Fired`/变灰并提示重新装订。Supersonic 的 `sim_time` 为声学时间（顶部显示 `τ_ac`）；PIV 粒子平流使用本帧实际消费的模拟时间（`frame_step_dt * substeps`，暂停/0 子步为 0），寿命/拖尾老化与 LIC 动画使用墙钟时间（暂停冻结），其中 LIC 动画时间在重置时归零。Supersonic 速度着色使用 Mach，PIV/LIC 速度归一化使用独立的 `max_velocity = max|u|`（`SimStats` 与 `max_speed` 分离）。Pressure 诊断卡显示有符号压力范围（Supersonic 绝对 kPa、Low-Mach 相对均值的 Δp）；Schlieren 色标为定性灰度图例（|∇ρ| 越大越暗，刀口方向略不对称）；GI 仅在主视图或可见 Lenses 诊断卡中存在 Tracer 面板时计算，无消费者时跳过全部 radiance pass。

> **体制切换归一化**：`BoundaryConfig::normalize_for_mode` 统一处理边界：Low-Mach 将 Mach-freestream 入口归一化为 Plenum（保留 `mach_saved` 以便切回 Supersonic 恢复 Mach），Plenum 来源保持不变；`ProjectRecipe::apply`、项目载入、`SetSolverMode`、Reset 与 Undo/Redo 均走该入口，`SetSolverMode` 同步 `projects.active.boundary`。`paint_span`/`update_port_span`/`toggle_port_kind` 保留端口 `inflow_mode`/`mach_saved`（合并冲突时 Mach 优先）。Low-Mach 下 Acoustic 发射器与工具调制模式归一到 Continuous（含剪贴板粘贴/复制；`emitters.wgsl` 亦在 Low-Mach 退化 mode 3）。Rainbow 发射器的时间派生 RGB 从 Undo/项目基线快照中剥离，实时颜色仍由 `tick_rainbow_emitters` 驱动。
>
> [`ui-demo.html`](./ui-demo.html) 已标记为历史原型，不是当前实现真源；当前 UI 以 `src/ui/` 为准。
>
> 项目目录：`F:\Projects\GasLab`

## 1. 项目定位

GasLab 是一个基于 GPU 的二维纯气体流体力学玩具：默认重力环境，用鼠标释放示踪剂、搅动气体、加热/制冷、实时放置和删除障碍物，观察烟、热对流和涡旋。界面采用一个主视图加四个诊断视图，所有视图只切换同一套场的渲染方式（示踪剂 / 速度 / 压力 / 涡量 / 温度）。

> **UI 参考**：[`docs/ui-demo.html`](./ui-demo.html) 仅作历史视觉原型；布局、配色与交互以 `src/ui/` 当前实现为准。

它首先是一个好玩的玩具，其次是一个容易读、容易改的 Rust / wgpu 练习项目。

### 1.1 本阶段要做的

- 2D 纯气体模拟，不可压缩、无粘近似、Boussinesq 浮力；
- MAC 交错网格上的 GPU 求解器；
- 温度场：热源/冷源驱动浮力，温度会平流并缓慢回到环境温度；
- 被动示踪剂：烟量 + 颜色，随速度平流，释放量和局部浓度可控；
- 软固体分数 `s`：障碍物实时放置/删除，不暂停模拟，通过阻力平滑过渡；
- 交互工具：示踪剂、搅动、加热/制冷、障碍物；
- 视图：5 视图布局——主视图 + 右侧 4 个 1:1 小视图（速度、压力、涡量、温度）；点击小视图与主视图交换，Tracer 默认占主视图；
- 固定时间步、暂停、重置、清除示踪剂、HUD/调参入口。

### 1.2 本阶段不做的

- 液体、自由表面、气液两相、表面张力、液体体积分数 `alpha`；
- 可压缩气体、声波、激波、爆炸；
- 真实粘性 Navier-Stokes：第一版不实现，仅在配置和单步流程中预留 `viscosity` 位置（默认 `0.0`，隐式扩散 pass 后接）；数值耗散/人工阻尼不能冒充物理粘度；
- 三维模拟；
- 离线路径追踪、焦散、电影级体积渲染；
- 多场景编辑、存档、撤销栈（先保留一个内存内重置）；
- 通用物理引擎、ECS、插件系统、多后端抽象。

## 2. 技术栈

- 语言：Rust，edition 2024（当前工具链 rustc / cargo 1.99.0）；
- 窗口与输入：`winit 0.30.13`；
- GPU：`wgpu 30.0.2`，WGSL compute + render；
- GPU 数据：`bytemuck 1.25.2`，storage buffer，不用可写纹理；
- UI：`egui / egui-wgpu / egui-winit 0.38.1`（`default_fonts`）；
- 启动桥接：`pollster 1.0.3`；
- 实际试玩必须 `cargo run --release`；调试用 `cargo check` / `cargo test`。

依赖版本以流体原型已验证的组合为起点；实施时用 `cargo check` 和一次真实启动确认 wgpu 版本、后端和设备能力。显式打印 adapter 名称和后端，不满足目标设备能力时直接报错，不静默降级。

## 3. 用户侧需求与功能模块

### 3.1 交互工具（1–4 键切换，左侧浮动工具栏高亮当前工具）

| 工具 | 左键 | 右键/副操作 | 上下文卡片控件 | 说明 |
|---|---|---|---|---|
| 1 示踪剂 | 按住按固定流量喷洒；点一下释放小烟团 | 擦除局部示踪剂 | Color 色板、Release、Brush radius | 可带少量动量；默认中性烟，不带温度，需要热烟时用温度工具另行加热 |
| 2 搅动 | 按住拖动，沿鼠标方向给局部气体加速度 | 无 | Strength、Brush radius | 只加动量，不产生示踪剂和温度；通过已有示踪剂观察效果 |
| 3 温度 | 左键加热（$T>0$） | 右键制冷（$T<0$） | Mode（Heat · LMB / Cool · RMB）、Power、Brush radius | 只改温度场；温度驱动浮力 |
| 4 障碍物 | 左键拖动放置圆形/矩形，松手提交；实时进行 | 右键删除已有形状 | Shape（Circle / Rect）、Soft landing（默认 80 ms） | 不暂停模拟；物理上通过 `s: 0 -> 1` 平滑变成固体 |

全局操作（与 UI Demo 一致）：

- `Space`：暂停/继续；
- `1–4`：切换工具；
- `滚轮`：调节当前工具的笔刷半径（Tracer / Stir / Temperature）；
- `C` 或工具栏底部清除按钮：仅清除示踪剂（`smoke`/`tint`），保留温度场、速度场和障碍物；
- `M`：收起/展开左下工具调节卡；
- `T`：显示/隐藏 Tune 抽屉；
- `Esc`：关闭 Tune 抽屉，或取消当前放置/拖拽；
- 点击右侧任意诊断视图：与主视图交换位置（详见 3.5）；
- `0` 键或双击主视图左上视图徽标：快捷把 Tracer 换回主视图（不绑定整个画布双击，避免与画布左键连点放烟冲突）；
- 顶部栏：Pause/Resume、FPS 读数、Projects 与物理体制入口；不提供模拟速度倍率控制；
- 点击 egui 面板时不得穿透到流体画布；
- `R` 重置整个场景（清空速度、温度、示踪剂和障碍物）作为实现保留快捷键（Demo 未单独画按钮，可放在后续 HUD/Tune 中）。

鼠标输入只产生动作/源项，不直接写场；当前工具、拖拽状态、悬停形状、工具卡是否收起由 `App` 管理。切换工具时保持工具卡的收起/展开状态。

### 3.2 障碍物规则

- 第一版只做圆形和矩形（对应 UI Demo 的 Shape 选项）；胶囊/直线墙留到后续。
- 放置/删除时物理不暂停：形状 SDF 生成目标固体 `target_s`，物理场 `s` 以约 60–100 ms 的时间常数逼近目标（Demo 默认 Soft landing 80 ms）。
- 部分固体格子只施加平滑阻力，`s` 接近 1 时才从压力求解域排除并清掉残余场量。
- 删除时 `s -> 0`，格子重新变成流体，压力投影让周围气体自然流进去。
- 形状列表是几何来源，`s` 是物理状态；硬 `solid` 掩码由 `s` 派生，不另存第二份状态。
- 第一版只支持放置和右键删除；已有障碍物的实时拖动不在 MVP，放到 M5：通过移动 `target_s` 做软过渡或给边界加速度 $\mathbf{U}_s$ 做运动边界。

### 3.3 示踪剂规则

- 被动标量，默认物理扩散系数 $D=0$，只被速度场平流；不被温度/浮力直接驱动。
- 释放按“质量流量 × 时间”计算，不能按住鼠标就每帧无上限叠加：
  - 点击：一个有限大小的小烟团；
  - 按住：固定流量，局部浓度饱和后只保留动量，不再加烟；
  - 第一版不做自动衰减参数：用右键局部擦除和 `C` 清除，避免画面永久堆积；后续需要再增加衰减项。
- 内部拆成：
  - `smoke`：标量浓度，控制不透明度和体积感；
  - `tint`：颜色，采用 **OKLab 感知混色**（按烟浓度加权混合，避免 RGB 相加发灰/冲白）；
  - 显示端按 **Beer-Lambert 形式的厚度映射** 把 `smoke` 转为不透明度/光学厚度，再做 OKLab→显示色转换和 AgX/Filmic 色调映射；两者分工见 4.5。
- 速度网格和示踪剂网格可以不同分辨率：默认速度 512、示踪剂 1024；高分辨率示踪剂从速度场采样。

### 3.4 温度与重力

- 默认重力方向向下；先看没有温度时的常密度不可压缩气体：整个流体的 $\rho=\rho_0$ 相同，重力 $-\rho_0 g\hat{\mathbf{y}}$ 只是常数力，被压力梯度完全吸收，流场不会因为重力产生可见运动。
- 温度场不是装饰，它就是用来让重力“显形”的：引入 $T$ 后，采用 **Boussinesq 近似**：
  - 惯性项和不可压条件里仍然使用常数密度 $\rho_0$；
  - 只在重力项里把密度线性化：
    $$
    \rho \approx \rho_0(1-\alpha_T T)
    $$
  - 减去参考静压对应的常数项后，剩余浮力为：
    $$
    f_y = -\rho_0 g\alpha_T T = -\beta T
    $$
  屏幕坐标 $y$ 向下，$T>0$ 表示比环境热、密度略小、向上浮；$T<0$ 表示冷、向下沉。这里不是真的在算变密度流，而是“除浮力外都把密度当常数”的受控近似；要求 $|\alpha_T T|\ll 1$，所以温度需要 clamp。
- 温度满足：
  $$
  \partial_t T + \mathbf{u}\cdot\nabla T = \kappa_T \nabla^2 T - \lambda_T T + S_T
  $$
  $S_T$ 来自热/冷笔，$-\lambda_T T$ 是缓慢回到环境温度的弛豫项，防止总热量/冷量无限累积。
- 温度有局部上限/下限（例如 $|T|\le T_{\max}$）；温度场固定作为右侧第 4 个诊断视图，点击即可与主视图交换，不需要额外的底部温度控件。

### 3.5 视图与 UI（以 `docs/ui-demo.html` 为准）

UI 样式和交互的参考实现：[`ui-demo.html`](./ui-demo.html)。浏览器直接打开；实际程序按这份 Demo 的布局、配色层级和交互逻辑用 wgpu + egui 实现。

**5 个视图：主视图 + 右侧 4 个 1:1 方形小视图**

- 主视图默认显示 Tracer（示踪剂真实视角，2.5D 风格化折射）；
- 右侧诊断栏竖排 4 个等宽等高方形卡片：`Velocity`、`Pressure`、`Vorticity`、`Temperature`，全部保持 1:1，不拉成长条；
- 五个视图共用同一套模拟场，只是渲染模式不同，不运行独立模拟；
- 点击任意右侧小视图：**与主视图交换位置**。主屏切到被点视图，原来的主视图（例如 Tracer）进入被点击的卡片槽位；五个视图始终各占一个位置，不重复；
- `0` 键或双击主视图左上视图徽标：快捷把 Tracer 换回主视图（避免与画布左键点击操作冲突）；
- **模拟域比例与自适应**：模拟域固定为 **1:1 正方形**（与 `256 / 512 / 1024` 网格和右侧 1:1 诊断卡天然一致，无变形、无裁切）。窗口可自由缩放（默认推荐约 `1240 × 880`，扣除顶栏与左右栏后主视图区域接近 1:1）；主视图容器内对 1:1 模拟域做等比居中自适应（`contain`），尽可能填满可用空间且完整保留四面边界，鼠标交互按有效流体矩形反算到归一化域 $[0,1]^2$；
- 主视图顶部左侧显示 `TRACER VIEW / VELOCITY VIEW / ...` 徽标（右上角不叠加额外状态条，保持画面干净）；
- 右侧诊断栏不再提供 `ON/OFF` 开关；温度不是底部滑条，而是第 4 个方形视图卡片。

**布局**

- **顶部细栏**：左侧品牌 `GasLab`；中间项目与物理体制胶囊；右侧 FPS 读数与 `Pause / Resume` 主按钮、面板开关；不提供速度倍率组。
- **左侧浮动工具栏**：图标 + 数字快捷键 `1–4` 对应 Tracer / Stir / Temperature / Solid，当前工具高亮；底部单独的清除按钮（`C`）；
- **主视图**：大圆角观察窗，带玻璃高光、细颗粒、暗角和轻微背景网格；底部居中 hint 胶囊显示当前工具的鼠标操作提示；
- **左下工具上下文卡**：只显示当前工具相关的少量控件（见 3.1）；宽 242px，位于主视图左下角；右上角有折叠按钮，收起后变成 32px 高的紧凑小胶囊，`left: 20px; bottom: 18px`，与底部 hint 胶囊同底线对齐；`M` 切换收起/展开，切换工具保持收起状态；
- **右侧诊断栏**：窄栏（约 192px），顶部 `Diagnostics / Live fields`，下面 4 张 1:1 卡片，底部一行提示 “Click any view to swap it with the main screen”；
- **Tune 抽屉**：固定右侧滑出，带遮罩，宽度约 330px；分组：
  - `Physics`：Buoyancy、Temperature relax、Vorticity、Viscosity（显示 `Reserved`，禁用，默认 0）；
  - `Solver`：Velocity grid `256 / 512 / 1024`、Tracer grid `512 / 1024 / 2048`、Pressure solve `RBGS / MG`；
  - `Appearance`：2.5D refraction、Bloom、Tone mapping `AgX / Filmic / Linear`；
  - Demo 默认选中：VEL 512、TRACER 1024、MG、AgX。

**视觉语言**

- 深色现代实验台 / 玻璃仪表盘：背景 `#070A0F` 系，卡片半透明深灰蓝 + 细描边 + 大圆角，青色 `#62EAD3` 为主强调，琥珀 `#F6BD4F`、玫红 `#FB7185` 为辅助；数字用等宽字体；第一版 egui 浮层采用半透明深色底 + 细描边，不做实时背景模糊（CSS `backdrop-filter`）；
- 不使用默认 egui/Windows 灰色控件、立体边框或传统菜单栏；按钮、滑条、分段控件统一圆角扁平风格；
- 流体面板由 wgpu shader 绘制，egui 只负责浮层卡片、工具条、抽屉和提示；圆角可在 panel shader 中用 SDF 裁切；点击 egui 控件不得穿透到流体画布；
- 诊断小图的配色：速度黑→红→黄、压力负蓝正红、涡量负紫正黄、温度负蓝正红；颜色常量集中在渲染/主题模块；
- 响应式：窗口变窄时隐藏右侧诊断栏；更窄时压缩顶栏隐藏次要标签、调整上下文卡宽度；高 DPI 与自由缩放窗口可用；
- 不引入完整 docking 框架或多套布局系统，统一由 `Layout` 计算主视图/侧栏/浮层矩形。

## 4. 核心算法与关键设计

### 4.1 网格与字段

| 字段 | 位置/分辨率 | 说明 |
|---|---|---|
| `u` | 竖直面，$(w+1)\times h$，速度网格 | MAC 水平速度 |
| `v` | 水平面，$w\times(h+1)$，速度网格 | MAC 垂直速度 |
| `p` / `div` | 格心，$w\times h$，速度网格 | 压力与散度 |
| `omega` | 格心，$w\times h$，速度网格 | 诊断/可选涡量约束 |
| `temperature` | 格心，速度网格 | 相对环境温度 $T$，可正可负 |
| `solid_fraction` | 格心，速度网格 | $s\in[0,1]$，软固体 |
| `tracer` | 格心，示踪剂网格 | 打包为单个 `vec4<f32>`：`(smoke·L, smoke·a, smoke·b, smoke)`，逻辑上对应 OKLab 混色 `tint` + 烟浓度 `smoke`，避免 WGSL `vec3` 16 字节对齐浪费并减半访存带宽 |

> **可选 f16 视觉 tracer 存储（默认关闭）**：Display → Approximation 中的 f16 开关在设备支持 `SHADER_F16` 时启用，把被动视觉 tracer 的 ping-pong/临时缓冲切换为 `vec4<f16>`（物理场仍为 f32）；切换时通过转换 pass 迁移当前场，`PanelUniform.flags` bit10 通知渲染器走 f16 显示管线。设备不支持时开关显式禁用，不静默降级。
| `solid_dye` | 格心，示踪剂网格 | 由形状/SDF 派生的固体清除掩码 |
| `stats` | GPU 归约结果 | `max_speed`、`max_pressure`、`mean_p`、`max_vort`、`min_temp`、`max_temp`、`max_smoke` |

坐标与尺度约定：$y$ 向下为正，屏幕坐标与网格坐标方向一致；物理域固定为归一化正方形 $[0,1]^2$，速度网格步长 $\Delta x = 1/N$（参考密度 $\rho_0 = 1$），散度、压力投影、平流、浮力和笔刷半径均按物理尺度计算，切换 `256 / 512 / 1024` 分辨率时保持物理速度与手感一致。所有 uniform/storage 结构体用 `#[repr(C)]` + `bytemuck`，CPU/GPU 布局有静态测试或明确字段排列检查。

### 4.2 连续方程与假设

纯气体、不可压缩、无粘近似：

$$
\nabla\cdot\mathbf{u}=0
$$

$$
\frac{\partial\mathbf{u}}{\partial t}
+(\mathbf{u}\cdot\nabla)\mathbf{u}
=-\frac{1}{\rho}\nabla p
-\beta T\,\hat{\mathbf{y}}
+\mathbf{f}_{\text{vort}}
+\mathbf{f}_{\text{drag}}
+\mathbf{f}_{\text{input}}
$$

- 常密度 $\rho$，不做变密度；Boussinesq 近似只在重力项里保留线性密度变化，其余项一律用 $\rho_0$；
- 参考静压/常数重力项并入压力；真正驱动流场的是温度浮力 $-\beta T$；
- 粘性：第一版不实现，保留参数位置和流程位置；未来若启用，在平流/外力之后、压力投影之前求解隐式扩散 $(I-\nu\Delta t\nabla^2)\mathbf{u}^{**}=\mathbf{u}^*$，并同步启用壁面/障碍物无滑移条件；第一版不提供会误导手感的假粘度；
- 涡量约束为可选视觉项，不作为物理必需项；
- 固体阻力是浸入边界/软固体的近似，不是显式两相流，也不是粘性扩散。

### 4.3 单个固定时间步

固定物理步长 `FIXED_DT = 1/120 s`，用 accumulator 累积，单帧最多执行 `MAX_SUBSTEPS = 8` 个子步。不提供 `0.5× / 1× / 2× / 4×` 速度倍率；当前求解参数不随帧率自动变化；`Quality`、`Max FPS` 与分帧/稳帧按计划暂缓接入，渲染帧率不改变固定步长与物理配置。所有鼠标源项按“每秒速率 × `FIXED_DT`”注入。

伪代码：

```text
step(dt):
  1. advance_solid_fraction(target_s, dt)   # s 向目标靠近
  2. apply_sources(dt)                      # 示踪剂/温度/搅动，按 dt 缩放
  3. advect_velocity(dt)                    # MAC 面速度，半拉格朗日/BFECC
  4. apply_forces(dt)                       # 浮力、涡量约束、固体阻力
  [预留] diffuse_velocity(dt)               # 第一版不执行；viscosity=0
  5. enforce_boundaries()                   # 外壁与全固体面
  6. compute_divergence()
  7. solve_pressure()                       # 多重网格或红黑 GS，Neumann
  8. subtract_pressure_gradient()
  9. enforce_boundaries()
 10. advect_temperature(dt)                 # 投影后无散速度
 11. advect_tracer(dt)                      # BFECC + limiter + clamp
 12. cleanup_inside_solid()
 13. update_diagnostics()                   # GPU 归约，不上传整场
```

各步要点：

1. **固体分数**：线性定速逼近 `s = clamp(s + clamp(target_s - s, -dt / tau, dt / tau), 0, 1)`，严格单调、不会因 `dt > tau` 过冲，且 `tau = 80 ms` 直接对应从 0 到 1 的完整落地时间；目标来自形状 SDF。部分固体不排除压力域，只加阻力；`s >= 1 - eps` 才算全固体。
2. **源项**：示踪剂注入遵守流量上限与局部饱和；热/冷源只改 `temperature`；搅动只加面速度冲量。
3. **速度自平流**：格心速度由相邻面平均得到，回溯采样面速度（按 $\Delta x$ 换算网格坐标）；边界处 clamp；使用半拉格朗日或 BFECC；不跨越全固体。
4. **力**：
   - 浮力：$v$ 面上叠加 $-\beta T$，或先算格心浮力再分配给相邻面；
   - 涡量约束：从面速度算格心 $\omega$，沿 $\nabla|\omega|$ 方向加力；默认小系数（与 Demo 一致默认 `0.60`，Tune 中可调至 `0.0` 关闭）；
   - 固体阻力：面上按相邻格 `s` 插值/取平均，隐式阻尼
     $$
     \mathbf{u}_f \leftarrow \frac{\mathbf{u}_f}{1+\bar{s}_f\,\Delta t/\tau_s}
     $$
     其中阻尼时间常数 $\tau_s \ll \tau$，保证格点跨过 `1 - eps` 退出压力求解域前局部速度已充分衰减，避免单帧压力尖峰。
5. **边界**：外壁法向面速度为 0；全固体相邻面法向速度为 0；无粘气体不强制切向速度为 0。若以后接入运动障碍物，这里使用固体速度 $\mathbf{U}_s\cdot\mathbf{n}$。
6. **散度**：格心 $d=((u_r-u_l)+(v_d-v_u))/\Delta x$；全固体格 `div=0`。
7. **压力**：在流体格求解
   $$
   \nabla^2 p=\frac{\rho_0}{\Delta t}\nabla\cdot\mathbf{u}^*
   $$
   （离散拉普拉斯带 $1/\Delta x^2$，取 $\rho_0=1$）。封闭壁面和固体邻居按 Neumann（压力取自身/跳过邻居），全固体格不参与；封闭盒子最后减压力均值。优先实现多层多重网格（粗层固体边界按面通透度/加权方式粗化，避免简单二值粗化堵死窄缝，并兼顾用户围出封闭空腔时的零空间处理）；红黑 Gauss-Seidel 作为正确性基线与回退研究工具（不静默降级；由配置显式选择）。
8. **修正速度**：面上减去 $\frac{\Delta t}{\rho_0}\nabla p$（带 $1/\Delta x$），随后再次清壁面/固体法向速度。
9. **温度/示踪剂平流**：使用修正后的无散速度；格心速度由面平均得到；BFECC/MacCormack + 局部 min/max limiter + clamp；温度默认不显式扩散（$\kappa_T=0$ 或极小），加入环境弛豫；示踪剂 $D=0$。
10. **固体清理**：全固体格清掉残余 `temperature`、`tracer`（`smoke`/`tint`）、`omega`；删除固体后新流体格不凭空生成示踪剂，让周围气体流进；`solid_dye` 与示踪剂同分辨率派生。
11. **诊断**：GPU 内归约 `max_speed`、`max_pressure`、`mean_p`、`max_vort`、`min_temp`、`max_temp`、`max_smoke`；显示 shader 直接读取 GPU 上的 `stats` buffer 做归一化，不把整场回读 CPU；仅异步回读几十字节的 `stats` 结构体（延迟 1 帧）供 egui 诊断卡片显示数值。

### 4.4 平流格式与数值扩散

- 速度：半拉格朗日起步，BFECC 作为质量选项；保证无条件稳定、实现简单。
- 示踪剂：单个 `vec4<f32>` 打包 `(smoke·L, smoke·a, smoke·b, smoke)` 同步做 BFECC 正反向 + 局部 min/max 限制器；**仅对 `smoke` 和 `L` 做非负 clamp，有符号通道 `a, b` 保留正负号并按局部 min/max 限制**，避免截断冷色系；反除 `tint / max(smoke, eps)` 时将恢复出的 `(L, a, b)` clamp 到合法 OKLab 色域，防止薄烟边缘产生荧光彩边；双分辨率（速度 512、示踪剂 1024）提升细丝清晰度。
- 温度：同样 BFECC + clamp，限制在 $[-T_{\max}, T_{\max}]$。
- 不额外加物理扩散；静止空气中的轻微变糊属于数值扩散，若明显先检查格式，不要用 art diffusion 掩盖问题。
- 压力求解优先多重网格（GPU 上已有原型经验）；若时间不足，红黑 Gauss-Seidel 作为第一版可运行基线，但性能数据按实际实现记录。

### 4.5 示踪剂颜色设计

问题：旧的 RGB 加色混合在大量释放时会趋白/发灰，稀释了少量释放时的鲜艳感。

**已定方案：OKLab 混色 + Beer-Lambert 厚度/不透明度映射（混合方案）。**

两件事分开：

- **混色（`tint`）走 OKLab**：
  - 注入时把界面颜色从 sRGB 转到 OKLab；
  - `tint` 按烟浓度加权，与 `smoke` 一起打包进单个 `vec4<f32>` storage buffer 存 premultiplied 的 `(smoke·L, smoke·a, smoke·b, smoke)`；
  - 平流后重叠的不同颜色在感知空间里混合，亮度和饱和度更可控，少量烟也能保持鲜艳；注意 `a, b` 为有符号分量不可 clamp 非负，反除回 `(L, a, b)` 时对低浓度边缘做色域保护；
  - 显示时再 OKLab → linear RGB → 显示色。
- **厚度/不透明度（`smoke`）走 Beer-Lambert 形式**：
  $$
  \alpha = 1 - \exp(-k\,c)
  $$
  $c$ 是 `smoke` 浓度，$k$ 是显示强度；薄烟自然透、厚烟自然饱和变实，避免线性叠 alpha 一路糊到过曝。
- 最后统一 AgX/Filmic 色调映射；薄烟高饱和，厚烟浓而不冲白。

为什么不用纯 Beer-Lambert 吸收来混色：

| 方案 | 混色空间 | 优点 | 代价 / 风险 |
|---|---|---|---|
| Beer-Lambert 吸收 | 光学厚度的线性通道（近似线性光） | 物理直觉好；厚区域自动变深、同色叠加不会变白；适合背光墨水/玻璃 | 暗背景上没有背景光可吸，彩色烟需要另加散射/自发光才鲜艳；RGB 吸收向量的混色不直观（某些互补色会直接变暗/发黑）；颜色选择器反推吸收系数麻烦 |
| OKLab 艺术混色 | OKLab（感知均匀） | 颜色鲜艳、可预测；混色不发灰；直接对应 UI 色板；实现简单 | 不是严格辐射传输；不同颜色的亮度/透明度需要额外权重控制；体积积分时要按浓度加权 |
| **混合方案（采用）** | OKLab 混色，Beer-Lambert 只做厚度 | 保持鲜艳混色 + 自然的体积不透明度；适配暗色主视图和 2.5D 伪折射 | 不是物理严格模型；参数需要在原型中调，文档明确它是风格化显色 |

后续如果做背光玻璃水缸/墨水风格，可以再在材质层加真正的光谱吸收，但不替换第一版的 OKLab 混色路径。

### 4.6 渲染与诊断

- 模拟场全部常驻显存（storage buffers），每帧不整场回读（仅异步回读几十字节的 `stats` 结构体供 egui 卡片读数）；
- 5 个视图（主视图 + 右侧 4 个）由共享的全屏三角形 render pipeline 驱动，只切换 panel uniform（模式、尺寸、屏幕矩形、tone/温度标记）；其中 Tracer 视图在开启 Bloom 时先绘制到离屏 HDR 纹理，经 Bloom 降采样/升采样后再做 AgX/Filmic 色调映射合成到主画布，4 个诊断 field map 直接输出到对应屏幕矩形；
- 视图角色由 `App` 维护的映射决定（主视图当前是哪个字段、右侧四个槽位分别是哪个字段）；点击右侧卡片只交换映射，不复制或重建场数据；
- 主视图为 Tracer 时走 2.5D 风格化渲染；主视图为速度/压力/涡量/温度时走对应 field map；
- **2.5D 第一档：屏幕空间伪折射（已定）**：
  - `smoke` 浓度作为光学厚度/不透明度；
  - 用 `smoke` 或温度梯度构造伪法线，扰动背景采样坐标做折射；温度梯度附带轻微热浪折射；
  - 叠加 Fresnel 边缘反射、方向光高光、柔和阴影/环境遮蔽感、Bloom 与 AgX 色调映射；
  - 只用 fragment shader，无额外几何；明确是风格化 2.5D，不是严格光学；
- **浅层体积 ray march 作为后续可选优化**：把 2D 场沿 z 方向挤成薄板、沿射线采样 8～24 步，换取视差和体积深度；不进入第一版，先保证屏幕空间路线可读、可调、帧率达标；
- 右侧 4 个诊断视图总是 1:1 方形矩形，内部 field map 线性映射；
- 诊断图配色：
  - 速度：$|\mathbf{u}|$，黑→红→黄；
  - 压力：平均压力归一化的发散色图；
  - 涡量：负紫、正黄；
  - 温度：负蓝、正红；
- 障碍物叠层和拖拽预览用形状 SDF 在 fragment shader 中画，抗锯齿边缘由距离场控制；
- HUD/按钮/卡片由 egui 绘制，点击区域不穿透到流体画布；
- 统计值由 GPU reduction 产生，显示 shader 直接读取 GPU 上的 `stats` buffer，egui 卡片数值来自 1 帧延迟的轻量 `stats` 异步回读。

### 4.7 性能策略

- 压力投影预期为主要耗时，先 profiling 再优化；目标设备以实际测试为准（参考旧项目 RTX 4070 Laptop / Vulkan 级别）；
- GPU timestamp query 分段记录：速度平流、力、投影、标量平流、清固体、渲染、UI；所有性能结论必须带设备、后端、分辨率、压力迭代/多重网格层数、`FIXED_DT`、平均采样帧数；
- 不在每帧重建 buffer、bind group、pipelines；不每帧从 CPU 整场读回；
- 每个子步尽量合并进一个 command encoder，不每 pass 创建独立 encoder/submit；
- 网格分辨率预设：速度 256/512/1024，示踪剂 512/1024/2048；先保证 512/1024 在目标机器上稳定 60fps，再测更高；
- 允许将来做半分辨率/自适应分辨率渲染，但不在第一版引入。

## 5. 预期代码模块拆分

目标是“按职责一行行读得下去”，不是一上来拆很多空文件。单文件超过约 500 行就是信号，按真实职责拆；shader 每个 pass 一个文件。

```text
GasLab/
  Cargo.toml
  docs/
    design.md                 # 本设计文档
  src/
    main.rs                   # 入口：日志/窗口/事件循环启动，尽量 <100 行
    app.rs                    # winit ApplicationHandler、窗口、输入状态、帧调度
    config.rs                 # 分辨率预设、物理常数、默认参数、Tune 字段
    fluid/
      mod.rs                  # FluidState / GpuFluid 对外接口、单步调度
      fields.rs               # 网格尺寸、字段布局/索引、buffer 规格
      solid.rs                # 形状目标 SDF、solid_fraction 更新、派生固体掩码
      sources.rs              # 示踪剂/温度/搅动注入规则（按 dt）
      pressure.rs             # 压力求解调度（多重网格 / RBGS 选择）
      advect.rs               # 速度、温度、示踪剂平流调度
      forces.rs               # 浮力、涡量约束、固体阻力
      diagnostics.rs          # GPU 归约统计与解析
      shaders/
        advect_velocity.wgsl
        forces.wgsl
        project.wgsl
        pressure_rbgs.wgsl
        multigrid_*.wgsl
        dye_bfecc.wgsl
        sources.wgsl
        solid.wgsl
        reduce.wgsl
    gpu/
      mod.rs                  # wgpu device/queue/surface、adapter 信息
      buffers.rs              # storage buffer 创建与 ping-pong 管理
      pipelines.rs            # bind group layout / pipeline 创建
    render/
      mod.rs                  # 渲染调度、egui 合成
      panels.rs               # 主视图 + 4 诊断视图 display pipeline 与视图交换
      overlays.rs             # 障碍物/预览 SDF 叠层（可与 panels 合并）
      shaders/
        display.wgsl
        overlay.wgsl
    ui/
      mod.rs                  # egui Dock、Tune、HUD、错误/提示文案
    tool.rs                   # Tool 枚举、Shape 定义、拖拽/放置状态机
  tests/ 或 src 内测试：
    fixtures.rs / 各模块 #[cfg(test)]  # 可复现夹具与数值断言
```

说明：

- 不造 `Backend` trait，不做 CPU/GPU 双实现抽象；CPU 小参考只存在于测试里用于验证公式；
- `app.rs` 只协调输入与帧；`fluid/` 不依赖 egui；`render/` 只读场；`ui/` 只发动作；
- `tool.rs` 只描述工具与形状/手势，不直接写 GPU buffer；
- 第一版如果 `force`/`solid` 很小，可以合并进相邻文件，等职责真的变多再拆；
- 不复用旧 Fluid 的大文件；只把已验证的 shader 数学、布局经验有选择地搬过来。

## 6. 开发注意事项

### 6.1 代码原则

1. **状态只有一处真源**：`s` 是固体物理状态，形状是几何来源，硬掩码由 `s` 派生；`smoke`/`tint` 分离，不要互相反推。
2. **不过度抽象**：只有一种 GPU 实现就不造 trait；不引入 ECS/插件系统/通用配置框架；重复到第三次再抽公共函数。
3. **不做防御性编程**：初始化失败、设备能力不足、shader 校验失败、读回长度不符直接 `expect`/报错退出；用户输入只在边界处 clamp；内部调用不默默兜底。
4. **注释只写这段在干什么**：不写历史、不写“为什么之前炸过”；复杂公式可在单行说明符号约定。
5. **界面文案中性、产品向**：不口语、不解释内部实现、不出现“可能/大概”之类模糊词。
6. **每个文件 <500 行**：超过就按职责拆；shader 不塞无关 pass；不为了行数制造空壳模块。
7. **失败要响**：不静默降级到 CPU/线性采样/不同压力求解器；配置中显式选择。

### 6.2 夹具、测试与可复现性

- 所有测试夹具必须是确定性函数：固定网格尺寸、固定初始速度/温度/示踪剂/形状、固定 `dt`、固定迭代次数；不使用未播种随机数；
- 至少覆盖：
  1. 静止气体 + 无外力：投影后速度保持无散且不产生运动；
  2. 热烟上升/冷烟下沉：浮力符号、温度弛豫、无 NaN；
  3. 被动示踪剂：静止场中不凭空扩散，已知均匀流场中总质量守恒（容差按离散格式记录）；
  4. 软固体放置/删除：`s` 从 0→1 和 1→0 单调过渡，全固体速度为零，删除后压力投影无散；
  5. 压力求解残差/散度：固定夹具下散度范数低于设定阈值；
  6. 双分辨率示踪剂：速度场到示踪剂采样一致性；
- GPU 测试读回仅用于测试；生产运行帧循环不整场读回；
- 测试失败要给出实际数值（max/mean 误差、散度残差、能量/质量总量），不只打印“passed”。

### 6.3 性能数据的依据

- 不写“应该很快”“预计 60fps”作为结论；记录实测：
  - adapter 名称 + 后端（例如 `NVIDIA GeForce RTX 4070 Laptop GPU (Vulkan)`）；
  - 速度/示踪剂分辨率、压力迭代数/多重网格层数、子步数、`FIXED_DT`；
  - warmup 帧数、采样帧数、每段 GPU timestamp 的中位数/平均值；
  - 模拟耗时、渲染耗时、UI/合成耗时、总帧时间；
- benchmark 使用 release 构建；基准代码可重复运行并有固定参数；
- 先优化压力求解与 pass 数量，再考虑局部 shader 微调；不靠减少物理步骤伪造性能。

### 6.4 运行与调试

- `cargo fmt`、`cargo check`、`cargo clippy --all-targets`、`cargo test`、`cargo build --release` 通过后再交付；
- 实际试玩必须 `cargo run --release`；
- 启动日志打印 adapter/backend、分辨率、网格尺寸、压力求解配置；
- 调试时可用固定场景/暂停/单步，但不要把调试快捷键和临时代码带进默认路径；
- 每个里程碑完成后更新本文档的状态和“待确认”项。

## 7. 里程碑（建议）

- **M0 最小闭环**：依赖与 GPU 初始化（打印 adapter/backend）、按 UI Demo 搭建顶部栏/工具栏/主视图/右侧 4 个 1:1 诊断视图/上下文卡/Tune 抽屉框架、1:1 模拟域等比自适应 `contain` 布局，用极简占位 shader 验通 GPU 渲染 → egui 合成 → 点击防穿透 → 鼠标归一化坐标反算 → 视图交换；
- **M1 可玩单相基线（256 网格起步）**：MAC 速度、半拉格朗日 → BFECC 示踪剂（从第一天起按 `vel_size / tracer_size` 分离及 `vec4<f32>` OKLab 布局编写）、RBGS 压力投影、最简喷烟/搅动输入、4 诊断视图、GPU 归约（`mean_p` 与极值）、暂停/重置，以及第一批无头 GPU 夹具测试（静止零散度 + 压力残差断言）；
- **M2 温度与显色体验**：温度平流/弛豫/浮力，热/冷笔，示踪剂流量上限与局部饱和，OKLab + Beer-Lambert + AgX 色调映射 + 基础 2.5D 屏幕空间伪折射，补充浮力/温度弛豫夹具测试；
- **M3 软固体与完整交互**：`s` 线性平滑放置/删除，障碍物 SDF 叠层，完整搅动/局部擦除/滚轮调笔刷/上下文卡与 Tune 参数联动，实时编辑不暂停，补充软固体单调性与删除后无散夹具测试；
- **M4 多重网格、Bloom 与硬化**：空盒 → 带障碍物（单圆/细缝/封闭空腔）渐进式多重网格（以 RBGS 为真值对照）、切换默认 `VEL 512 / TRACER 1024` 双分辨率、离屏 HDR Bloom、GPU timestamp 基准实测、全量夹具测试与代码拆分审查（单文件 `<500` 行）；
- **M5 可选**：已有障碍物实时拖动的运动边界、更多形状、场景预设、浅层体积 ray march 与视觉 polish。

## 8. 待确认与已定决策

GUI 与交互已按 [`ui-demo.html`](./ui-demo.html) 确定：5 视图（主视图 + 4 个 1:1 小视图）、点击交换、`0` 键或双击主视图徽标恢复 Tracer、模拟域固定 1:1 并在主视图内等比自适应填满、工具上下文卡可收起、去掉诊断 ON/OFF、温度固定为第 4 个小视图、默认 `VEL 512 / TRACER 1024`、障碍物第一版为 Circle/Rect 的放置/删除、示踪剂默认中性且第一版不做自动衰减（`C` 仅清除示踪剂，不影响温度与速度场）。原来的相关待确认项关闭。

后续两项也已定：

1. **示踪剂显色**：OKLab 感知混色 + Beer-Lambert 厚度/不透明度映射（混合方案，见 4.5）；
2. **2.5D 渲染**：第一档屏幕空间伪折射；浅层体积 ray march 作为后续可选优化，不进入第一版（见 4.6）。

当前无阻塞待确认项。实现过程中若 OKLab 混色观感不佳，再按 4.5 的备选路径做小原型对比，而不是直接换回 RGB 相加。

## 9. 历史 GPU Timestamp 性能实测记录（已过期，勿作为当前基线）

> **M0 说明**：下表是早期里程碑的历史记录，已与当前实现/测试设备状态不一致；不再作为当前基线。新的多轮基线测量由 `cargo run --release --bin bench` 生成，报告与原始日志仅保存在本地 `bench-results/`（已 gitignore）。
> **P1-19 HEAD 基准（2026-12-25，`fix/p1-state-ui` @ `e17fb76`）**：bench 现通过 `CanvasInputState::panel_flags` 携带 compressible/tone/style/f16 位，执行 GI/PIV/LIC 并按 pass 计时（GI 7 + PIV 2 槽位，计入 `frame_total`），矩阵含 FSI/力读数、Scramjet 反应、RDE、sponge、GI+PIV+LIC 组合与 half-res HDR（C15，与 Publication C14 分开）；每轮重置 PIV 粒子/trail。默认 C1（512/1024 MG 2 substeps，Bloom on，GI on）GPU frame median 3.748 / 3.510 ms（两次运行），C12/C13/C14/C15 的 PIV median 约 0.10–0.11 ms。详细命令、HEAD、逐 case 表与原始日志路径见本地 `bench-results/p1-19-baseline-head.md`（raw `.raw.log` / `.run2.raw.log`）。

- **基准命令**：`cargo run --release --bin bench`（历史记录；当前 bench 已扩展为多轮、stats 回读、分数槽位与帧时分布输出）
- **硬件与后端**：`NVIDIA GeForce RTX 4070 Laptop GPU (Vulkan, DiscreteGpu)`
- **离屏渲染目标**：`1240x880 Bgra8Unorm`，`FIXED_DT = 1/120 s (0.00833s)`
- **采样设置**：`Warmup = 30` 帧，`Samples = 120` 帧（GPU `TIMESTAMP_QUERY` 分段计数）

| 档位配置 | 压力求解 | 子步/帧 | 模拟总耗时 Median / Mean (ms) | 其中压力投影 Median (ms) | 渲染 (HDR+Bloom+5V) Median (ms) | UI 合成 Median (ms) | GPU 总帧时 Median / Mean (ms) | 投影后散度 `max / rms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **默认 `512 / 1024`**（60fps @ 1x） | MG (`8 lvls x 4 V`) | 2 | **2.888 / 2.817** | 2.189 | 0.197 | 0.009 | **3.111 / 3.031** | `0.00106 / 0.00004` |
| 默认 `512 / 1024`（单步） | MG (`8 lvls x 4 V`) | 1 | 1.274 / 1.328 | 0.965 | 0.196 | 0.008 | 1.479 / 1.532 | `0.00089 / 0.00003` |
| 对照 `512 / 1024`（单步） | RB-SOR (`64 iters`) | 1 | 1.311 / 1.400 | 1.000 | 0.195 | 0.008 | 1.514 / 1.604 | `0.53334 / 0.09330` |
| 轻载 `256 / 512`（60fps @ 1x） | MG (`7 lvls x 4 V`) | 2 | 1.563 / 1.723 | 1.305 | 0.141 | 0.009 | 1.713 / 1.876 | `0.00013 / 0.00001` |
| 高清 `1024 / 2048`（单步） | MG (`9 lvls x 4 V`) | 1 | 3.952 / 4.007 | 2.822 | 0.317 | 0.009 | 4.281 / 4.342 | `0.00308 / 0.00011` |

> 关键优化验证：首次实测发现 `4x4` 最粗层的 48 次红黑 dispatch barrier 造成明显小网格启动开销；将其合并为单 workgroup 共享内存求解（`mg_solve_coarsest`，数学等价）后，默认 `512 / 1024`（2 substeps）GPU 总帧时由 `3.891 ms` 降至 `3.111 ms`，且单步 MG (`0.965 ms`) 已快于 64 轮 RB-SOR (`1.000 ms`)，同时将 RMS 散度残差降低了约 **3,100 倍**。


## 10. P2 清理与硬编码上限（2026-12-25，`fix/p2-cleanup`）

- **显示归一化**：`src/render/norm.rs` 是色标与面板着色器共享的下限来源，经 `// __DISPLAY_NORMS__` 注入 `display_colormaps.wgsl`。下限：可压温度 0.5、Low-Mach 速度 0.25、压力 0.05、涡量 1.0、温度 0.5；可压速度色标上限 Mach 2.6。诊断卡（Lenses）显示场实测极值，Pressure 仍按 P1-24 显示有符号范围，不套用显示下限。
- **渲染上限**：GI media 网格 `MEDIA_DIM = 256²`（薄于 1/256 的特征不在 GI 中解析）；PIV trail 纹理 `TRAIL_RES = 1024²`；HDR/Bloom 目标边长上限 `MAX_HDR_DIM = 2048`（超限时控制台打印一次并在应用内 toast 提示，Display 面板常驻标注）。Publication 风格按设计跳过 HDR/Bloom，`CanvasStyle::supports_bloom()` 为单一判据，其 Bloom 滑杆禁用并说明。
- **刚体常量**（`src/fluid/rigid_body.rs`，仅在 solver 归一化单位下）：`CONTOUR_SAMPLES=24`、`WALL_MARGIN=0.012`、`CONTACT_RESTITUTION=0.58`、`LINEAR_DAMP_RATE=0.16`、`ANGULAR_DAMP_RATE=0.30`、`MAX_LIN_ACCEL=240`、`MAX_ANG_ACCEL=480`、`CONTACT_ITERS=3`；其中加速度/接触/阻尼常量在 Motion 卡与代码注释中可见。
- **发射器调制**：Rust 与两个发射器 shader 共用 `MOD_FREQ_MIN=0.15`、`MOD_FREQ_MAX=12`、`MOD_FREQ_DEFAULT=2.0`、`MOD_DUTY_MIN=0.05`、`MOD_DUTY_MAX=0.95`、`MOD_DUTY_DEFAULT=0.30`（声学默认 6.0 Hz）；常量与归一化函数经 `// __EMITTER_MOD_CONSTS__` 注入 `emitters.wgsl` 与 `compressible.wgsl`。
- **气动力轮廓积分**：`forces.wgsl` 对落域外/落入相邻固体的跳过采样记 0 权重，按 `128 / valid_count` 归一化剩余轮廓；全有效时与原值一致（`validate --cases aero,fsi` 复测不变）。
- **其他**：`FlowDiagnostics` 用 `max_velocity` 计算特征速度（不再把可压 Mach 当速度）；窗口失焦清空 `ModifiersState`；profiler `paused_reduce` 不再累加陈旧子步槽位；`validate --cases dmr` 明确标为未运行阻塞项。
