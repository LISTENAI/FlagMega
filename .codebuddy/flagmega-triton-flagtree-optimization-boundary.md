# FlagMega 与 Triton/FlagTree 的优化边界

## 结论

本文档只讨论以 Triton（FlagTree）作为唯一 codegen 后端的部署路径。

**FlagMega 负责模型级的语义、结构和全局计划；Triton/FlagTree 负责 kernel 级的机器映射、调度和代码生成。**

两层之间通过带约束的 candidate、TIR、buffer plan、call ABI 和 event schedule 交接，不能把所有优化都塞进其中一层。

## FlagMega 层应承接的优化

FlagMega 的目标是把模型变成更适合 Triton 后端的、低冗余且约束明确的执行计划。

| 类别 | FlagMega 应负责 | 不应在此层写死 |
| --- | --- | --- |
| 语义与图结构 | canonicalization、CSE/DCE、常量折叠、复杂算子分解、冗余 reshape/cast/transpose 消除、call-invariant 提升 | Triton intrinsic 或具体 PTX/ISA |
| 高层融合 | producer-consumer 合法性分析，以及 QKV、attention、add+norm、gate/activation、quant/dequant 等语义融合 | 依赖 warp/register/shared memory 的最终融合形态 |
| shape 与 layout | shape bucket、动态维度约束、layout/quantization contract、函数边界 layout 传播、对齐约束传播 | 某个芯片上最快的 tile、swizzle 或 pack factor |
| 分布式与全局依赖 | tensor/sequence/expert parallel、reshard 消除、通信与计算依赖、KV cache 分布、全局 buffer lifetime | 具体 collective kernel、DMA 指令和通信算法实现 |
| 候选生成 | vectorization、packing、distribution、TIR variant、microkernel、memory placement、pipeline 的候选及合法性约束 | 在没有测量或 machine model 时强行选唯一方案 |
| 内存与调度抽象 | liveness、alias、buffer reuse、intermediate materialization 消除、transfer/compute 依赖、抽象 pipeline contract | shared/register 的最终分配、stage 数量、异步指令选择 |
| 验证与可编辑性 | 在 `propose-*` / `select-*` 边界保留候选、记录 provenance、验证数值和资源约束 | 以编译通过替代真实性能证明 |

FlagMega 可以使用抽象 capability 和 resource limit 做合法性过滤，例如是否支持某种 dtype、是否允许 async pipeline、最大 workspace 或所需 alignment；但性能排序应交给 target policy、Triton implementation model 或实际 autotune 结果。

## Triton/FlagTree 层应承接的优化

Triton/FlagTree 接收 FlagMega 的 TIR 和 package descriptor 后，负责把计划映射为实际 kernel：

| 类别 | Triton/FlagTree 应负责 |
| --- | --- |
| kernel 映射 | `BLOCK_M/N/K`、grid mapping、launch geometry、`num_warps`、`num_stages`、persistent/non-persistent 选择、split-K |
| 访存与布局 | coalescing、vectorized load/store、alignment 利用、shared/register staging、swizzle、bank conflict 避免、KV page 访问 |
| 指令与 microkernel | matmul/attention/norm/reduction/quantized GEMM 等 kernel variant，tensor-core 或其他硬件指令路径，具体 microkernel 选择 |
| 融合 lowering | 将 epilogue、bias、activation、dequant、局部 reduction 等融合到 kernel 的具体实现 |
| 异步执行 | async copy、DMA/TMA 类路径、double/multi buffering、producer-consumer warp specialization、barrier 和 pipeline lowering |
| 资源平衡 | register/shared memory/occupancy 之间的权衡，超限 candidate 的拒绝，以及目标机器相关的 launch 限制 |
| 调优反馈 | 对固定 shape、dtype、layout、target 记录 runtime、资源使用和正确性，把测量结果反馈给 implementation model 和 microkernel selection |

Triton 后端不应重新解释模型语义，也不应偷偷改变 FlagMega 已验证的 shape、layout、分布式或数值 contract；如果需要改变这些 contract，应回到对应的 FlagMega stage 重新生成 TIR。

## 推荐的交接协议

```text
FlagMega IR
  -> target-independent analysis and rewrites
  -> candidate generation and selection
  -> TIR + buffer plan + call ABI + event schedule
  -> Triton/FlagTree kernel lowering
  -> target-specific launch and package
```

candidate 至少应携带 `legality constraints`、`required capabilities`、`resource usage`、`estimated cost` 和 `provenance`。没有硬件测量时，FlagMega 输出合法候选和保守默认值；有具体机器时，Triton/FlagTree 用 implementation model 或 autotune 选择最终 variant。

## 能否达到 IREE 一样的极致效率

**可以在特定模型、特定 shape、特定芯片和固定 FlagTree revision 上逼近，不能仅凭当前分层设计保证“像 IREE 一样极致”。**

IREE 的优势不是某一个 pass，而是完整的端到端闭环：稳定的硬件 dialect/lowering、成熟的 layout/tiling/vectorization/async pipeline、目标特定 codegen、资源约束和持续 autotuning。Triton/FlagTree 路径若要达到同等级别，需要至少满足：

1. FlagMega 输出的语义和 memory contract 足够稳定，避免后端反复猜测高层意图。
2. Triton/FlagTree 对目标机器具备等价的 tile、layout、async、microkernel 和 launch 控制能力。
3. 每个关键 kernel 有可验证的 candidate 集合、资源估计和 shape-aware autotune，而不是固定经验参数。
4. 融合、拆分、persistent、pipeline 和 workspace 决策在同一 measurement boundary 下联合评估。
5. 对 full-model workload 做数值 gate、端到端 benchmark 和回归记录；单个 Triton kernel 的峰值不能替代整图结果。
6. 对每个 target/FlagTree revision 固化 capability、compiler version、generated source 和 benchmark provenance。

更准确的工程目标可以分三档：

| 目标 | 含义 |
| --- | --- |
| 可用 | 正确生成 Triton kernel，artifact 可验证并能运行 |
| 接近 | 关键 kernel 的实现和调度接近该芯片上的高质量实现，端到端差距可测量、可解释 |
| 极致 | 在固定 target、shape、模型和 revision 上，通过 profiling/autotune 持续逼近硬件上限，并维护完整回归闭环 |

FlagMega 可以覆盖模型级优化和全局计划，Triton/FlagTree 可以覆盖 kernel 级优化；但“极致效率”最终取决于后端对硬件的表达能力、调优闭环和 full-model 测量，而不是是否采用了 Triton 这个名字。
