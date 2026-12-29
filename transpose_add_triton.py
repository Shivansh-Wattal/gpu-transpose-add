import torch
import triton
import triton.language as tl
import numpy as np
import sys
import argparse
import torch.cuda.nvtx as nvtx


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 16}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK": 32}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK": 256}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK": 128}, num_warps=8, num_stages=5),
        triton.Config({"BLOCK": 256}, num_warps=8, num_stages=5),
    ],
    key=["N"],
)
@triton.jit
def transpose_add_kernel(
    T_ptr,
    Out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    row_offset = pid_r * BLOCK + tl.arange(0, BLOCK)
    col_offset = pid_c * BLOCK + tl.arange(0, BLOCK)

    t_ptr = T_ptr + row_offset[:, None] * N + col_offset[None, :]
    t_transpose_ptr = T_ptr + col_offset[:, None] * N + row_offset[None, :]

    t_val = tl.load(t_ptr)
    t_transpose_val = tl.trans(tl.load(t_transpose_ptr))

    out_ptr = Out_ptr + row_offset[:, None] * N + col_offset[None, :]
    tl.store(out_ptr, t_val + t_transpose_val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-N", type=int, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(device)}", file=sys.stderr)

    data = np.load(sys.stdin.buffer)
    T_ip = data["A"].astype(np.float32)
    assert T_ip.shape == (args.N, args.N)

    T = torch.from_numpy(T_ip).to(device)
    N = T.shape[0]
    print(f"Matrix size: {N} x {N}\n", file=sys.stderr)

    Out = torch.empty_like(T)

    def grid(best_size):
        return (triton.cdiv(N, best_size["BLOCK"]), triton.cdiv(N, best_size["BLOCK"]))

    # warmup
    for _ in range(2):
        transpose_add_kernel[grid](T, Out, N)
    torch.cuda.synchronize()

    nvtx.range_push("benchmark")
    for _ in range(5):
        transpose_add_kernel[grid](T, Out, N)
    torch.cuda.synchronize()
    nvtx.range_pop()

    np.save(sys.stdout.buffer, Out.cpu().numpy())
    # if benchmarking, need to use the below for saving the outputs
    # np.save(f"profile_output_triton_N{N}.npy", Out.cpu().numpy())


if __name__ == "__main__":
    main()
