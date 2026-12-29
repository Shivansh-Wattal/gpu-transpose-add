#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <nvtx3/nvToolsExt.h>

// 32*32 tile size gives 1024 elements which is a full thread block
#define TILE 32

__global__ void transpose_add_kernel(
    const float *__restrict__ T,
    float *__restrict__ Out,
    int N)
{
    // shared_A: stores T[i, j..j+3] — 4 floats per thread
    // shared_A_Trans: stores T[j..j+3, i] — transposed, +1 padding per row to avoid bank conflicts
    __shared__ float shared_A[TILE][TILE * 4];
    __shared__ float shared_A_Trans[TILE * 4][TILE + 1];

    // each block covers TILE row and TILE*4 columns
    int row = blockIdx.y * TILE + threadIdx.y;
    int col4 = blockIdx.x * TILE * 4 + threadIdx.x * 4;

    // Load T[row, col4..col4+3] into shared_A
    float4 a = *reinterpret_cast<const float4 *>(&T[row * N + col4]);
    shared_A[threadIdx.y][threadIdx.x * 4 + 0] = a.x;
    shared_A[threadIdx.y][threadIdx.x * 4 + 1] = a.y;
    shared_A[threadIdx.y][threadIdx.x * 4 + 2] = a.z;
    shared_A[threadIdx.y][threadIdx.x * 4 + 3] = a.w;

    // Load T[col4..col4+3, row] into shared_A_Trans (transposed tile)
    // Each of the 4 c is a separate scalar load
    shared_A_Trans[threadIdx.x * 4 + 0][threadIdx.y] = T[(col4 + 0) * N + row];
    shared_A_Trans[threadIdx.x * 4 + 1][threadIdx.y] = T[(col4 + 1) * N + row];
    shared_A_Trans[threadIdx.x * 4 + 2][threadIdx.y] = T[(col4 + 2) * N + row];
    shared_A_Trans[threadIdx.x * 4 + 3][threadIdx.y] = T[(col4 + 3) * N + row];

    // synchronization to ensure all loads performed
    __syncthreads();

    // Out = shared_A + shared_A_Trans
    float4 out;
    out.x = shared_A[threadIdx.y][threadIdx.x * 4 + 0] + shared_A_Trans[threadIdx.x * 4 + 0][threadIdx.y];
    out.y = shared_A[threadIdx.y][threadIdx.x * 4 + 1] + shared_A_Trans[threadIdx.x * 4 + 1][threadIdx.y];
    out.z = shared_A[threadIdx.y][threadIdx.x * 4 + 2] + shared_A_Trans[threadIdx.x * 4 + 2][threadIdx.y];
    out.w = shared_A[threadIdx.y][threadIdx.x * 4 + 3] + shared_A_Trans[threadIdx.x * 4 + 3][threadIdx.y];
    *reinterpret_cast<float4 *>(&Out[row * N + col4]) = out;
}

static void skip_comments(FILE *f)
{
    int c;
    while ((c = fgetc(f)) != EOF)
    {
        if (c == '#')
        {
            while ((c = fgetc(f)) != EOF && c != '\n')
                ;
        }
        else if (c != '\n' && c != '\r' && c != ' ')
        {
            ungetc(c, f);
            break;
        }
    }
}

int main(int argc, char **argv)
{
    // handling input and getting the matrix fro the .dat file
    int N = 1024;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-N") == 0 && i + 1 < argc)
            N = atoi(argv[++i]);
    }
    fprintf(stderr, "N = %d\n", N);

    skip_comments(stdin);
    int r, c;
    fscanf(stdin, "%d %d", &r, &c);

    size_t bytes = (size_t)N * N * sizeof(float);
    float *h_T = (float *)malloc(bytes);
    for (int i = 0; i < N * N; i++)
    {
        fscanf(stdin, "%f", &h_T[i]);
    }

    // allocating memory on GPU
    float *d_T, *d_Result;
    cudaMalloc(&d_T, bytes);
    cudaMalloc(&d_Result, bytes);
    // copying matrix to GPU
    cudaMemcpy(d_T, h_T, bytes, cudaMemcpyHostToDevice);

    // block: 32x32 threads, each thread does 4 c → block covers 32 rows x 128 cols
    dim3 block(TILE, TILE);
    dim3 grid(N / (TILE * 4), N / TILE);

    //  warmup runs
    for (int i = 0; i < 2; i++)
        transpose_add_kernel<<<grid, block>>>(d_T, d_Result, N);
    cudaDeviceSynchronize();

    // actual benchmarked runs , taking average over 5 runs using nvtx range
    nvtxRangePushA("benchmark");
    for (int i = 0; i < 5; i++)
        transpose_add_kernel<<<grid, block>>>(d_T, d_Result, N);
    cudaDeviceSynchronize();
    nvtxRangePop();

    // getting results back from the GPU
    float *h_Result = (float *)malloc(bytes);
    cudaMemcpy(h_Result, d_Result, bytes, cudaMemcpyDeviceToHost);

    // writing into standard output so it can be redirected into the output .dat file
    fprintf(stdout, "# Result matrix (T + T^T)\n%d %d\n", N, N);
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            fprintf(stdout, "%.8f", h_Result[i * N + j]);
            if (j < N - 1)
                fprintf(stdout, " ");
        }
        fprintf(stdout, "\n");
    }

    // free the memory
    free(h_T);
    free(h_Result);
    cudaFree(d_T);
    cudaFree(d_Result);
    return 0;
}