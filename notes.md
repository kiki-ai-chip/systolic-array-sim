# AISystem 笔记 · TPU v1 与脉动阵列

> 阶段：P1 脉动阵列模拟器 · 优先理解「数据怎么流动」，再看数字。

---

## 1. TPU 是什么

- **TPU**：Tensor Processing Unit（张量处理单元），Google 为神经网络设计的加速芯片。
- **主要用途**：**推理**（inference），不是训练。
- **核心部件**：**脉动阵列（Systolic Array）**，专门做**矩阵乘法 / 卷积**。
- **三大特点**：低精度（INT8）、高并行、片上大缓存。

---

## 2. 矩阵乘（MM）基础

- **维度规则**：A（`m × k`）× B（`k × n`）= C（`m × n`）——只要求**内维 k 相等**，不要求方阵。
- **公式**：`C[i][j] = Σ_k A[i][k] × B[k][j]`（A 的第 i 行 × B 的第 j 列，逐项相乘再相加）。
- **MM** = Matrix Multiplication。

### 例（2×3 乘 3×2 得 2×2）

```text
A = [[1, 2, 3],
     [4, 5, 6]]

B = [[7, 8],
     [9, 10],
     [11, 12]]

C = [[58, 64],
     [139, 154]]
```

- `C00 = 1×7 + 2×9 + 3×11 = 58`
- `C01 = 1×8 + 2×10 + 3×12 = 64`
- `C10 = 4×7 + 5×9 + 6×11 = 139`
- `C11 = 4×8 + 5×10 + 6×12 = 154`

### 每拍发生了什么

```text
每一拍：A 出一个元素、B 出一个元素 → 相乘
        → 加到「对应 C 元素」的累加器里（部分和）
所有 k 做完 → 累加器的值就是 C[i][j]
```

- 算 `C00` 的过程：先 `A00×B00`，再 `A01×B10`，再 `A02×B20`；每拍把新乘积加到**同一个累加器**上。
- 注意：不是「下一步加 C00」，是「累加器 += 新乘积」，C00 是最后算完的结果。
- 视频里把元素画成**斜对角**，只是**输入错开时间（skew）**，不是矩阵本身是斜的。

![矩阵乘示意](images/matrix_multiplication.png)

---

## 3. 脉动阵列 Systolic Array

### 3.1 是什么

- 一堆 **PE（Processing Element，乘加单元）** 排成二维阵列，每个 PE 固定存一个权重 `w`。
- **每一拍**每个 PE 做：`acc = acc + w × x`（MAC：乘加）。
- 数据「一拍走一格」：`x` 从上方斜着错峰进入、向下传给下一行；**部分和**沿行向右传给下一列。
- 权重固定不动（**weight-stationary**），结果从每行右端出来。

### 3.2 数据流

```text
权重固定在 PE（例：2 行 × 3 列）

拍1：x11 进第 1 列        → PE(1,1) 算 w11·x11 → 向右传
拍2：x21 进第1列、x12 进第2列 → 部分和 + w12·x12
拍3：x31→第1列、x22→第2列、x13→第3列 → 行右端出 y11 = w11x11 + w12x12 + w13x13
拍4：x32→第2列、x23→第3列 → 出 y21 和 y12
拍5：x33→第3列 → 出 y31 和 y22
拍6：出 y32
```

**斜着进（skew）的目的**：让「乘出来的结果」和「从左边传来的部分和」**同一拍到同一个 PE**，时序刚好对上。

### 3.3 为什么是 2N−1 个周期（N×N 阵列，理想流水）

- 前 **N−1** 拍：输入斜着流入，把阵列**灌满**；
- 接着 **N** 拍：每个 PE 每拍做一次乘加，共累加 N 次；
- 结果就地留在 PE（不需要额外搬出）；
- 合计：`(N−1) + N = 2N−1` 拍。

> 这是理想全流水口径，不含从 DRAM/UB 加载、写回的开销。

### 3.4 为什么快（会问「为什么不用寄存器堆」）

- **数据复用**：一个输入/权重经过多个 PE 被复用 N 次，不用每拍都去读寄存器堆；
- **局部互连**：PE 只连相邻邻居，连线短 → 省线、省功耗、频率高；
- **高度规律**：每拍都是同样的乘加，硬件简单；
- 对比 CPU/GPU：每次运算要从多个寄存器读取、走总线；TPU 把多个 ALU 串成阵列，数据在邻居间传递。

![TPU v1 脉动阵列](images/tpu_systolic.jpg)

---

## 4. TPU v1 芯片架构

### 4.1 五大模块

| 模块 | 规格 | 干什么 |
|---|---|---|
| **Control** | 4 级流水、12 条 CISC 指令、CPI 10~20 | 接收 CPU 经 PCIe 发来的指令并调度 |
| **UB**（Unified Buffer） | 24 MB | 片上统一缓存，放输入和中间结果（激活） |
| **MXU**（Matrix Multiply Unit） | 256×256 个 INT8 乘加单元，每拍 65536 次乘加 | 脉动阵列，算矩阵乘/卷积；每拍产出 256 个 16-bit 部分和 |
| **Weight FIFO / Weight Tile** | 64 KB Weight Tile + 双缓冲；FIFO 4 MB | 从 DRAM 读权重喂给 MXU；一边算当前块、一边预取下一块 |
| **Accumulators** | 4096 × 256 × 32 bit = 4 MB | 收集乘法（16 bit）产生的部分和并累加 |
| **AU**（Activation Unit） | — | 做 ReLU、Sigmoid 等激活 |
| **Weight DRAM** | 8 GB DDR3（约 34 GB/s） | 存放模型权重（板载内存） |

### 4.2 Accumulators 数字怎么来的

- **256**：一行 256 个累加器 ↔ MXU 一拍正好输出 256 个部分和；
- **32 bit**：每个累加器 32 位宽——16 位部分和不够，累加多次会溢出；
- **4096**：峰值下一次矩阵乘（MM）大约需要 1350 个累加器工作区 → 向上取 2 的幂 = 2048 行；再加双缓冲（一边算、一边写回上一批）×2 = **4096** 行。

### 4.3 控制指令与数据流

```text
CPU host ──PCIe──▶ Control（4 级流水）──▶ 各模块
```

| 指令 | 作用 |
|---|---|
| `Read_Host_Memory` | CPU host → UB（读输入） |
| `Read_Weights` | Weight DRAM → Weight FIFO（读权重） |
| `MatrixMultiply/Convolve` | MXU 做矩阵乘 / 卷积 |
| `Activate` | AU 做 ReLU、Sigmoid 等激活 |
| `Write_Host_Memory` | UB → CPU host（写回结果） |

一次推理的循环流程：

```text
CPU host ─① Read_Host_Memory─▶ UB
DRAM ─② Read_Weights─▶ Weight FIFO ─▶ MXU
UB + 权重 ─③ MatrixMultiply/Convolve─▶ MXU ─▶ 结果回 UB
UB ─④ Activate─▶ AU ─▶ 回 UB
UB ─⑤ Write_Host_Memory─▶ CPU host
```

- 指令由 **CPU 通过 PCIe** 下发；TPU 自己不知道要干什么。
- 采用 **CISC**（复杂指令集，不是 RISC）：指令条数少（12 条），但每条干大活，平均 10~20 拍。

---

## 5. TPU v1 关键数字（背）

```text
MXU 256×256 INT8，每拍 65536 次乘加 → 峰值 92 TOPS（700 MHz）
UB 24 MB；Accumulators 4 MB；Weight FIFO 4 MB + 双缓冲；DRAM 8 GB DDR3
12 条 CISC 指令、CPI 10~20、4 级流水；28 nm、40 W、只做推理
```

---

## 6. TPU v1 做对了什么 / 没做什么（面试题）

### 做对了（超越时代的设计）

- **脉动阵列**：256×256 阵列每拍 65536 次乘加，数据在 PE 间流动复用 → 省线、省功耗、高吞吐；
- **INT8 量化**：8-bit 权重/激活，比 FP32 省 4 倍存储与带宽，精度损失可接受；
- **存储层次**：24 MB UB + 64 KB Weight Tile + 双缓冲，大幅减少访问 DRAM；
- **高层 CISC 指令 + 编译器**：只有 12 条指令（矩阵乘、卷积、激活、读写内存），由 CPU 下发、4 级流水执行；
- **专为推理、能效高**：40 W，能效远高于同期 CPU/GPU。

### 没做什么（针对今天的大模型 / AI）

- **不做训练**（没有反向传播、梯度、优化器）；
- **只有 INT8**，没有 FP16 / BF16 / TF32；
- **只支持固定网络层算子**，不灵活（没有 Attention 专门优化；Transformer 还没出现）；
- **没有稀疏加速**（结构化稀疏是后来的事）；
- **单芯片，没有片间互联**（不能 Scale-out 拼成大集群）；
- **内存小、带宽低**：8 GB DDR3、~34 GB/s、24 MB UB；没有 HBM；
- **没有动态形状**，也没有 KV Cache、PagedAttention 等大模型特性；
- 没有通用软件生态（早期只有 TensorFlow / XLA 路径）。

> 后来有 TPU v2–v5：为训练和 Transformer / 大模型补上 FP16/BF16、高带宽内存、片间高速互联、稀疏与更强可编程性。

---

## 7. 缩写表

| 缩写 | 全称 | 中文 / 含义 |
|---|---|---|
| TPU | Tensor Processing Unit | 张量处理单元 |
| MXU | Matrix Multiply Unit | 矩阵乘法单元 |
| MM | Matrix Multiplication | 矩阵乘法 |
| PE | Processing Element | 乘加单元（阵列里的一格） |
| MAC | Multiply-Accumulate | 乘加：`acc += a×b` |
| UB | Unified Buffer | 片上统一缓存 |
| AU | Activation Unit | 激活单元 |
| FIFO | First In First Out | 先入先出队列 |
| CPI | Clock cycles Per Instruction | 每条指令平均耗时（拍数） |
| CISC / RISC | Complex / Reduced Instruction Set Computer | 复杂 / 精简指令集 |
| PCIe | Peripheral Component Interconnect Express | CPU 与 TPU 间的高速总线 |
| TOPS | Tera Operations Per Second | 每秒万亿次运算 |
| im2col | image to column | 把卷积滑窗展开成矩阵（卷积 → GEMM） |
| GEMM | GEneral Matrix Multiplication | 通用矩阵乘法 |

---

## 8. 不懂的地方 / 待学

- **img2col**：把卷积里一格格滑过的小窗口抄成矩阵的行，把卷积变成矩阵乘法（im2col + GEMM），让芯片能高效计算。**P1 用不到，了解即可。**
- （后续遇到再补）

---

## 9. 下一步（P1 项目）

- `step1_naive.py`：用 numpy 直接 `A @ B` 做基准；
- `step2_systolic.py`：自己写脉动阵列模拟（一拍一拍，记录周期数 / 利用率）。
