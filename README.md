# Adding a matrix to its transpose on the GPU

This project computes `Out = T + Tᵀ` for a square matrix, written three ways: in PyTorch, in Triton and in CUDA. The three versions give increasing control over the hardware, and the project compares how fast they run.

```mermaid
flowchart LR
    P["<b>PyTorch</b><br/>T + T.t()<br/>1 line, no tuning"] --> R["<b>Triton</b><br/>You choose the tile size,<br/>the compiler does the rest"] --> C["<b>CUDA</b><br/>You write what<br/>every thread does"]
    classDef default fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
```

| File | Contents |
|---|---|
| [transpose_add_torch.py](transpose_add_torch.py) | PyTorch on the CPU, on the GPU (eager), and compiled with Inductor |
| [transpose_add_triton.py](transpose_add_triton.py) | Triton kernel with autotuning |
| [transpose_add.cu](transpose_add.cu) | CUDA kernel |

## The problem

Each output element adds two elements of the same matrix, mirrored across the diagonal:

```
Out[i][j] = T[i][j] + T[j][i]
```

```
    T             Tᵀ            Out
1  2  3       1  4  7       2   6  10
4  5  6   +   2  5  8   =   6  10  14
7  8  9       3  6  9      10  14  18
```

The arithmetic is trivial, so speed depends almost entirely on **memory access**. The matrix is stored row by row. Reading along a row touches neighbouring addresses, which is fast. Reading down a column jumps a whole row each time, which is slow. `T + Tᵀ` needs both.

## Working in tiles

The Triton and CUDA kernels split the output into tiles, and each tile is computed independently. The tile at (row 0, column 2) needs only two pieces of `T`: the same tile, and its mirror image at (row 2, column 0).

```mermaid
block-beta
    columns 4
    a00["0,0"] a01["0,1"] a02["0,2<br/>read as is"] a03["0,3"]
    a10["1,0"] a11["1,1"] a12["1,2"] a13["1,3"]
    a20["2,0<br/>read transposed"] a21["2,1"] a22["2,2"] a23["2,3"]
    a30["3,0"] a31["3,1"] a32["3,2"] a33["3,3"]
    classDef plain fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef direct fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef mirror fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    class a00,a01,a03,a10,a11,a12,a13,a21,a22,a23,a30,a31,a32,a33 plain
    class a02 direct
    class a20 mirror
```

In the diagrams, **green** is the direct read of `T` and **red** is the transposed read.

## PyTorch

The whole computation is `T + T.t()`. `T.t()` copies nothing: it only changes how the matrix is indexed. The same function is run in three ways:

- **CPU eager:** the correctness baseline.
- **GPU eager:** PyTorch runs its built-in GPU addition.
- **Inductor:** `torch.compile` generates a kernel for this function.

## Triton

One program instance handles one `BLOCK × BLOCK` tile. The kernel describes the tile as a whole, and the compiler decides how threads share the work.

```mermaid
flowchart TD
    S["Program (r, c)"] --> A["Load tile (r, c)"]:::direct
    S --> B["Load tile (c, r)"]:::mirror
    B --> T["tl.trans: flip the tile"]:::mirror
    A --> P["Add"]
    T --> P
    P --> O["Store tile (r, c) of Out"]
    classDef default fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef direct fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef mirror fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
```

The mirrored tile is loaded in its natural layout and flipped afterwards, so the kernel never asks for scattered columns.

The first call for each `N` tries seven configurations and keeps the fastest. They cover tile sizes from 16 to 256, 4 or 8 warps, and 4 or 5 pipeline stages. This happens during warmup, so it is not part of the timed runs.

## CUDA

One thread block has 32 × 32 threads. Each thread produces **four** neighbouring outputs, so a block covers 32 rows × 128 columns.

```mermaid
flowchart TD
    S["Thread (x, y)<br/>one row, four columns"] --> A["1 load of 4 floats<br/>T[row][col .. col+3]"]:::direct
    S --> B["4 separate loads<br/>T[col .. col+3][row]"]:::mirror
    A --> SA["shared_A"]:::direct
    B --> SB["shared_A_Trans"]:::mirror
    SA --> Y["__syncthreads()"]
    SB --> Y
    Y --> P["Add the four pairs"]
    P --> O["1 store of 4 floats<br/>Out[row][col .. col+3]"]
    classDef default fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef direct fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef mirror fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
```

### What the memory sees

Threads run in groups of 32, called warps. All 32 threads of a warp work on the same output row, so their two reads look very different:

```mermaid
flowchart LR
    W["One warp<br/>32 threads × 4 values"]
    W --> D["<b>Direct read</b><br/>128 neighbouring floats<br/>in one row"]:::direct
    W --> M["<b>Transposed read</b><br/>1 float from each<br/>of 128 different rows"]:::mirror
    D --> D2["One continuous<br/>512-byte stretch"]:::direct
    M --> M2["128 separate places<br/>in memory"]:::mirror
    classDef default fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef direct fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef mirror fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
```

- **What helps:** the four-float loads and stores. The direct read and the write are as compact as they can be.
- **What does not help yet:** shared memory. Each thread reads back only the values it stored itself, so nothing is exchanged between threads. The two shared arrays and the `__syncthreads()` could be removed without changing the result.
- **How it could help:** load the mirrored tile row by row into shared memory, wait for all threads, then have each thread pick up its values in transposed order. The scattered reads would then hit shared memory, which handles them well, instead of global memory.

## Results

Measured on an **NVIDIA GeForce RTX 4080**. Times are in milliseconds, lower is better, and the fastest in each row is in bold.

| N × N | CPU eager | GPU eager | Inductor | Triton | CUDA |
|---|---|---|---|---|---|
| 256 | 1.011 | 0.0129 | 0.0336 | 0.0188 | **0.0053** |
| 512 | 9.566 | 0.1238 | 0.0352 | 0.0171 | **0.0054** |
| 1024 | 25.832 | 0.0609 | 0.2750 | 0.0167 | **0.0089** |
| 2048 | 35.159 | 0.1222 | 0.3738 | **0.0195** | 0.0272 |
| 4096 | 100.454 | 0.3162 | 0.4254 | **0.1787** | 0.1802 |
| 8192 | 278.569 | 1.5096 | 0.8640 | **0.8500** | 0.9816 |

The charts show the GPU versions at three sizes. Each chart has its own scale.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2A78D6"}}}}%%
xychart-beta
    title "1024 x 1024: CUDA is fastest"
    x-axis ["GPU eager 0.061", "Inductor 0.275", "Triton 0.017", "CUDA 0.009"]
    y-axis "Time (ms)" 0 --> 0.3
    bar [0.060899, 0.275, 0.016737, 0.008906]
```

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2A78D6"}}}}%%
xychart-beta
    title "2048 x 2048: Triton takes the lead"
    x-axis ["GPU eager 0.122", "Inductor 0.374", "Triton 0.019", "CUDA 0.027"]
    y-axis "Time (ms)" 0 --> 0.4
    bar [0.122175, 0.3738, 0.019475, 0.027247]
```

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2A78D6"}}}}%%
xychart-beta
    title "8192 x 8192: Triton and Inductor are nearly equal"
    x-axis ["GPU eager 1.510", "Inductor 0.864", "Triton 0.850", "CUDA 0.982"]
    y-axis "Time (ms)" 0 --> 1.6
    bar [1.5096, 0.864, 0.85, 0.9816]
```

### Reading the results

- **CUDA wins up to 1024.** Its time barely changes from 256 to 512 although there is four times as much work, so at these sizes most of the time is the fixed cost of starting a kernel.
- **Triton wins from 2048 up,** although at 4096 the two are within 1%. A likely reason is CUDA's scattered transposed reads, which matter more as the matrix grows. This has not been confirmed with a profiler.
- **Both slow down sharply after 2048.** From 2048 to 4096 there is 4 times as much data, but Triton takes 9 times as long and CUDA 7 times. At 2048 both matrices together take 34 MB, which fits in the GPU's 64 MB cache. At 4096 they take 134 MB and do not.
- **More control does not always mean more speed.** At 8192, Inductor is faster than the CUDA kernel, from one line of Python.

### How far to trust the numbers

- GPU times come from 5 runs after 2 warmup runs. The CPU time is a single run with no warmup.
- Some values are irregular. For example, GPU eager took longer at 512 than at 1024. Treat small differences as noise.
- At 8192, the Triton, Inductor and CUDA times imply 820 to 950 GB/s of memory traffic (two reads and one write per element). The RTX 4080 is rated at about 717 GB/s, and the cache is unlikely to make up the difference at that size. The largest sizes are worth measuring again.

## Running it

You need an NVIDIA GPU. The Python versions need `torch`, `triton` and `numpy`, and the CUDA version needs the CUDA Toolkit.

**1. Create an input.** The Python versions read `.npz` files and the CUDA version reads text. This writes the same matrix in both formats:

```python
import numpy as np

N = 1024
A = np.random.rand(N, N).astype(np.float32)
np.savez(f"input_{N}.npz", A=A)
with open(f"input_{N}.dat", "w") as f:
    f.write(f"# Input matrix\n{N} {N}\n")
    np.savetxt(f, A, fmt="%.8f")
```

**2. Run each version.** Use `<` for the input. The Python versions cannot read it through a pipe (`|`).

```bash
python transpose_add_torch.py -N 1024 < input_1024.npz > out_torch.npy
python transpose_add_triton.py -N 1024 < input_1024.npz > out_triton.npy

nvcc -O3 transpose_add.cu -o transpose_add
./transpose_add -N 1024 < input_1024.dat > out_cuda.dat
```

**3. Check the results.**

```python
import numpy as np

A = np.load("input_1024.npz")["A"]
expected = A + A.T
print("PyTorch", np.allclose(np.load("out_torch.npy"), expected))
print("Triton ", np.allclose(np.load("out_triton.npy"), expected))
print("CUDA   ", np.allclose(np.loadtxt("out_cuda.dat", skiprows=2), expected, atol=1e-6))
```

**4. Measure the time.** The programs do not print GPU times. They mark the timed section with an NVTX range, which NVIDIA Nsight Systems can report:

```bash
nsys profile -t cuda,nvtx -o cuda_1024 ./transpose_add -N 1024 < input_1024.dat > out_cuda.dat
nsys stats --report nvtx_sum cuda_1024.nsys-rep
```

Each range covers 5 runs, so divide its time by 5.

## Limitations

**Use a matrix size that is a multiple of 256.** All the sizes in the results are. Other sizes can give wrong output without any error:

| Version | Works when N is | Otherwise |
|---|---|---|
| PyTorch | any size | |
| Triton | a multiple of 256, the largest tile tried | Tiles at the edge read and write outside the matrix. At N = 300 with 256-wide tiles, 70% of the output is wrong |
| CUDA | a multiple of 128 | The last rows and columns are never written. At N = 1000, that is 11% of the output |

These percentages come from emulating the two kernels on a CPU.

- **`-N` must match the input.** The CUDA program ignores the size written in the file.
- **The CUDA program does not check for errors.** If the GPU is unavailable or the input is too short, it can still print a matrix and exit normally.
