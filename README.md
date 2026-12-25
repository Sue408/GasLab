# GasLab

2D GPU 实时气体模拟器（Rust + wgpu）：Low-Mach 不可压与可压缩/反应 Euler 单一实时模式，包含浸入固体、FSI、发射器、PIV/LIC 与 2D GI。

## 运行

```bash
cargo run --release
```

## 测试

```bash
cargo test
```

无 GPU 或需要软件适配器时：

```bash
GASLAB_TEST_ADAPTER=fallback cargo test
```

重型 GPU 用例（RDE 360 步、260 步长时喷管、19 预设全跑、combustion 长时间积分、validation 固定网格）默认带 `#[ignore]`，低配机器或 CI 可单独运行：

```bash
cargo test --lib --bins -- --test-threads=1
cargo test --lib --bins -- --ignored --test-threads=1
```

`validate` 与 `bench` 同样读取 `GASLAB_TEST_ADAPTER=fallback|software|cpu`；`bench` 要求适配器支持 `TIMESTAMP_QUERY`，不支持时会明确报错。无 `SHADER_F16` 适配器上 f16 测试会输出 `[skip]` 报告并返回。

CI 在 `.github/workflows/ci.yml` 中执行 fmt、clippy、release 构建、默认 GPU 测试与重型 GPU 测试（Ubuntu + Mesa lavapipe 软件 Vulkan）。

## 验证

```bash
cargo run --release --bin validate
cargo run --release --bin validate -- --grids 256,512,1024 --cases tg,tracer,thermal,wall,plume,sod,vortex,wedge,detonation,sponge,fsi,aero
```

`--cases dmr` 只输出阻塞可行性说明，不执行模拟。

## 基准

```bash
cargo build --release --bin bench
./target/release/bench.exe
```

基准结果与原始日志保存在本地 `bench-results/`（已 gitignore）。

## 文档

- 设计与数值口径：`docs/design.md`
- 待办与技术债：`TODO.md`
- 本地基准/验证报告索引：`bench-results/INDEX.md`（`bench-results/` 已 gitignore）
- 归档的历史 UI 计划：`docs/archive/UI_UX_PLAN.md`

## 提交与里程碑

- 一个提交只做一个能力/修复：`type(scope): summary`，正文写明改动内容与验证方式；不混入无关文档或重构。
- 里程碑 tag：`M0`–`M4` 对应早期里程碑；`baseline-2026-12-24` 为 M0 性能基线。
- 像素回归基线位于 `tests/golden/*.ppm`；有意变更画面时用 `GASLAB_UPDATE_GOLDENS=1 cargo test --lib golden` 重新生成并随修改一起提交。
