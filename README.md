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
