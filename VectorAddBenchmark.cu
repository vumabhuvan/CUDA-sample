#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

void checkCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << " failed: " << cudaGetErrorString(error) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

// Each GPU thread adds one pair of elements. Its index comes from its block
// number and its position within that block.
__global__ void vectorAdd(const float* a, const float* b, float* result, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        result[index] = a[index] + b[index];
    }
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main() {
    int deviceCount = 0;
    const cudaError_t deviceQuery = cudaGetDeviceCount(&deviceCount);
    if (deviceQuery != cudaSuccess) {
        std::cerr << "CUDA device check failed: " << cudaGetErrorString(deviceQuery) << '\n'
                  << "Check that an NVIDIA GPU is available and that its driver supports "
                     "the installed CUDA Toolkit.\n";
        return EXIT_FAILURE;
    }
    if (deviceCount == 0) {
        std::cerr << "No CUDA-capable NVIDIA GPU was found.\n";
        return EXIT_FAILURE;
    }

    // Large enough to make CPU and GPU work measurable.
    constexpr int count = 1 << 24; // About 16.8 million values per array.
    constexpr int threadsPerBlock = 256;
    constexpr int kernelRuns = 20;
    const int blocks = (count + threadsPerBlock - 1) / threadsPerBlock;
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);

    cudaDeviceProp deviceProperties{};
    checkCuda(cudaGetDeviceProperties(&deviceProperties, 0), "get GPU information");

    std::vector<float> a(count);
    std::vector<float> b(count);
    std::vector<float> cpuResult(count);
    std::vector<float> gpuResult(count);

    for (int i = 0; i < count; ++i) {
        a[i] = static_cast<float>(i % 1000);
        b[i] = static_cast<float>((i * 2) % 1000);
    }

    // CPU reference: one loop on the host.
    const auto cpuStart = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i) {
        cpuResult[i] = a[i] + b[i];
    }
    const double cpuMilliseconds = millisecondsSince(cpuStart);

    float* deviceA = nullptr;
    float* deviceB = nullptr;
    float* deviceResult = nullptr;
    checkCuda(cudaMalloc(&deviceA, bytes), "allocate A on GPU");
    checkCuda(cudaMalloc(&deviceB, bytes), "allocate B on GPU");
    checkCuda(cudaMalloc(&deviceResult, bytes), "allocate result on GPU");

    // Measure transfers separately from kernel execution.
    auto transferStart = std::chrono::steady_clock::now();
    checkCuda(cudaMemcpy(deviceA, a.data(), bytes, cudaMemcpyHostToDevice), "copy A to GPU");
    checkCuda(cudaMemcpy(deviceB, b.data(), bytes, cudaMemcpyHostToDevice), "copy B to GPU");
    const double copyToGpuMilliseconds = millisecondsSince(transferStart);

    // Warm up once so first-use setup does not skew the timing.
    vectorAdd<<<blocks, threadsPerBlock>>>(deviceA, deviceB, deviceResult, count);
    checkCuda(cudaGetLastError(), "launch warm-up kernel");
    checkCuda(cudaDeviceSynchronize(), "finish warm-up kernel");

    cudaEvent_t startEvent{};
    cudaEvent_t stopEvent{};
    checkCuda(cudaEventCreate(&startEvent), "create start event");
    checkCuda(cudaEventCreate(&stopEvent), "create stop event");
    checkCuda(cudaEventRecord(startEvent), "record start event");
    for (int run = 0; run < kernelRuns; ++run) {
        vectorAdd<<<blocks, threadsPerBlock>>>(deviceA, deviceB, deviceResult, count);
    }
    checkCuda(cudaGetLastError(), "launch timed kernels");
    checkCuda(cudaEventRecord(stopEvent), "record stop event");
    checkCuda(cudaEventSynchronize(stopEvent), "wait for timed kernels");

    float allKernelRunsMilliseconds = 0.0f;
    checkCuda(cudaEventElapsedTime(&allKernelRunsMilliseconds, startEvent, stopEvent),
              "measure kernel time");
    const double kernelMilliseconds = allKernelRunsMilliseconds / kernelRuns;

    checkCuda(cudaEventDestroy(startEvent), "destroy start event");
    checkCuda(cudaEventDestroy(stopEvent), "destroy stop event");

    transferStart = std::chrono::steady_clock::now();
    checkCuda(cudaMemcpy(gpuResult.data(), deviceResult, bytes, cudaMemcpyDeviceToHost),
              "copy result to CPU");
    const double copyToCpuMilliseconds = millisecondsSince(transferStart);

    bool resultsMatch = true;
    for (int i = 0; i < count; ++i) {
        if (cpuResult[i] != gpuResult[i]) {
            resultsMatch = false;
            std::cerr << "Results differ at index " << i << ": CPU=" << cpuResult[i]
                      << ", GPU=" << gpuResult[i] << '\n';
            break;
        }
    }

    const double gpuTotalMilliseconds =
        copyToGpuMilliseconds + kernelMilliseconds + copyToCpuMilliseconds;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "GPU: " << deviceProperties.name << '\n'
              << "Elements: " << count << '\n'
              << "CUDA grid: " << blocks << " blocks x " << threadsPerBlock
              << " threads = " << (blocks * threadsPerBlock) << " thread slots\n\n"
              << "CPU vector-add time:          " << cpuMilliseconds << " ms\n"
              << "GPU kernel time (average):    " << kernelMilliseconds << " ms\n"
              << "Copy inputs to GPU:           " << copyToGpuMilliseconds << " ms\n"
              << "Copy result back to CPU:      " << copyToCpuMilliseconds << " ms\n"
              << "GPU total incl. copies:       " << gpuTotalMilliseconds << " ms\n"
              << "Results match: " << (resultsMatch ? "yes" : "NO") << "\n\n"
              << "First five results:\n";

    for (int i = 0; i < 5; ++i) {
        std::cout << a[i] << " + " << b[i] << " = " << gpuResult[i] << '\n';
    }

    checkCuda(cudaFree(deviceA), "free GPU array A");
    checkCuda(cudaFree(deviceB), "free GPU array B");
    checkCuda(cudaFree(deviceResult), "free GPU result");
    return resultsMatch ? EXIT_SUCCESS : EXIT_FAILURE;
}
