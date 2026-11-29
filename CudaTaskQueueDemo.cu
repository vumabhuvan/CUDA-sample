#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <process.h>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

void checkCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

// A basic bounded CPU task queue. Each task returns a future for its result.
class ThreadPool {
public:
    ThreadPool(std::size_t workerCount, std::size_t queueCapacity)
        : queueCapacity_(queueCapacity) {
        if (workerCount == 0 || queueCapacity == 0) {
            throw std::invalid_argument("Worker count and queue capacity must be positive.");
        }

        workers_.reserve(workerCount);
        for (std::size_t i = 0; i < workerCount; ++i) {
            workers_.emplace_back([this] { workerLoop(); });
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        taskAvailable_.notify_all();
        queueSpaceAvailable_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    template <typename Function>
    auto submit(Function&& function)
        -> std::future<typename std::result_of<Function()>::type> {
        using Result = typename std::result_of<Function()>::type;
        auto task = std::make_shared<std::packaged_task<Result()>>(
            std::forward<Function>(function));
        std::future<Result> result = task->get_future();

        {
            std::unique_lock<std::mutex> lock(mutex_);
            queueSpaceAvailable_.wait(lock, [this] {
                return stopping_ || tasks_.size() < queueCapacity_;
            });
            if (stopping_) {
                throw std::runtime_error("Cannot submit work to a stopped task queue.");
            }
            tasks_.emplace([task] { (*task)(); });
        }
        taskAvailable_.notify_one();
        return result;
    }

private:
    void workerLoop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                taskAvailable_.wait(lock, [this] {
                    return stopping_ || !tasks_.empty();
                });
                if (stopping_ && tasks_.empty()) {
                    return;
                }
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            queueSpaceAvailable_.notify_one();
            task(); // packaged_task stores any exception for future::get().
        }
    }

    const std::size_t queueCapacity_;
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable taskAvailable_;
    std::condition_variable queueSpaceAvailable_;
    bool stopping_ = false;
};

class CudaStream {
public:
    CudaStream() { checkCuda(cudaStreamCreate(&value_), "create CUDA stream"); }
    ~CudaStream() {
        if (value_) {
            cudaStreamSynchronize(value_);
            cudaStreamDestroy(value_);
        }
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const { return value_; }

private:
    cudaStream_t value_ = nullptr;
};

class DeviceFloats {
public:
    explicit DeviceFloats(std::size_t count) {
        checkCuda(cudaMalloc(&data_, count * sizeof(float)), "allocate GPU array");
    }
    ~DeviceFloats() { if (data_) cudaFree(data_); }
    DeviceFloats(const DeviceFloats&) = delete;
    DeviceFloats& operator=(const DeviceFloats&) = delete;
    float* get() const { return data_; }

private:
    float* data_ = nullptr;
};

class PinnedFloats {
public:
    explicit PinnedFloats(std::size_t count) {
        checkCuda(cudaHostAlloc(reinterpret_cast<void**>(&data_), count * sizeof(float),
                                cudaHostAllocDefault),
                  "allocate pinned CPU array");
    }
    ~PinnedFloats() { if (data_) cudaFreeHost(data_); }
    PinnedFloats(const PinnedFloats&) = delete;
    PinnedFloats& operator=(const PinnedFloats&) = delete;
    float* get() const { return data_; }

private:
    float* data_ = nullptr;
};

class DeviceBytes {
public:
    explicit DeviceBytes(std::size_t count) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&data_), count), "allocate GPU image buffer");
    }
    ~DeviceBytes() { if (data_) cudaFree(data_); }
    DeviceBytes(const DeviceBytes&) = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;
    unsigned char* get() const { return data_; }

private:
    unsigned char* data_ = nullptr;
};

class PinnedBytes {
public:
    explicit PinnedBytes(std::size_t count) {
        checkCuda(cudaHostAlloc(reinterpret_cast<void**>(&data_), count, cudaHostAllocDefault),
                  "allocate pinned image buffer");
    }
    ~PinnedBytes() { if (data_) cudaFreeHost(data_); }
    PinnedBytes(const PinnedBytes&) = delete;
    PinnedBytes& operator=(const PinnedBytes&) = delete;
    unsigned char* get() const { return data_; }

private:
    unsigned char* data_ = nullptr;
};

__global__ void addVectors(const float* a, const float* b, float* output, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = a[index] + b[index];
    }
}

// Convert packed RGB camera pixels to grayscale, one GPU thread per pixel.
__global__ void rgbToGrayscale(const unsigned char* rgb, unsigned char* gray,
                               int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const int pixel = y * width + x;
        const int input = pixel * 3;
        const unsigned int r = rgb[input];
        const unsigned int g = rgb[input + 1];
        const unsigned int b = rgb[input + 2];
        // Integer approximation of Rec. 601 luminance weights.
        gray[pixel] = static_cast<unsigned char>((77 * r + 150 * g + 29 * b) >> 8);
    }
}

struct CameraFrame {
    int id;
    std::chrono::steady_clock::time_point capturedAt;
    std::vector<unsigned char> rgb;
};

// Live pipelines usually prefer recent frames to a growing backlog. When full,
// this queue discards its oldest waiting frame and keeps the newest one.
class LatestFrameQueue {
public:
    explicit LatestFrameQueue(std::size_t capacity) : capacity_(capacity) {}

    bool push(CameraFrame frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) return false;
        if (frames_.size() == capacity_) {
            frames_.pop_front();
            ++dropped_;
        }
        frames_.push_back(std::move(frame));
        ready_.notify_one();
        return true;
    }

    bool pop(CameraFrame& frame) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return closed_ || !frames_.empty(); });
        if (frames_.empty()) return false;
        frame = std::move(frames_.front());
        frames_.pop_front();
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

    std::size_t dropped() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return dropped_;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<CameraFrame> frames_;
    std::size_t dropped_ = 0;
    bool closed_ = false;
};

class GpuFrameProcessor {
public:
    GpuFrameProcessor(int width, int height)
        : width_(width), height_(height), pixelCount_(static_cast<std::size_t>(width) * height),
          rgbBytes_(pixelCount_ * 3), hostRgb_(rgbBytes_), hostGray_(pixelCount_),
          deviceRgb_(rgbBytes_), deviceGray_(pixelCount_) {}

    unsigned char process(const CameraFrame& frame) {
        std::copy(frame.rgb.begin(), frame.rgb.end(), hostRgb_.get());
        checkCuda(cudaMemcpyAsync(deviceRgb_.get(), hostRgb_.get(), rgbBytes_,
                                  cudaMemcpyHostToDevice, stream_.get()), "copy frame to GPU");

        const dim3 threads(16, 16);
        const dim3 blocks((width_ + threads.x - 1) / threads.x,
                          (height_ + threads.y - 1) / threads.y);
        rgbToGrayscale<<<blocks, threads, 0, stream_.get()>>>(
            deviceRgb_.get(), deviceGray_.get(), width_, height_);
        checkCuda(cudaGetLastError(), "launch grayscale kernel");
        checkCuda(cudaMemcpyAsync(hostGray_.get(), deviceGray_.get(), pixelCount_,
                                  cudaMemcpyDeviceToHost, stream_.get()), "copy grayscale frame to CPU");
        checkCuda(cudaStreamSynchronize(stream_.get()), "wait for grayscale frame");

        // A tiny checksum confirms that the returned frame was consumed without
        // printing every pixel or slowing the real-time loop with console I/O.
        unsigned int checksum = 0;
        for (std::size_t i = 0; i < pixelCount_; i += 97) checksum += hostGray_.get()[i];
        return static_cast<unsigned char>(checksum & 0xffu);
    }

private:
    int width_;
    int height_;
    std::size_t pixelCount_;
    std::size_t rgbBytes_;
    PinnedBytes hostRgb_;
    PinnedBytes hostGray_;
    DeviceBytes deviceRgb_;
    DeviceBytes deviceGray_;
    CudaStream stream_;
};

struct RealtimeStats {
    std::size_t processed = 0;
    double totalLatencyMs = 0.0;
    double maxLatencyMs = 0.0;
    unsigned int lastChecksum = 0;
};

CameraFrame makeSyntheticFrame(int id, int width, int height) {
    CameraFrame frame;
    frame.id = id;
    frame.capturedAt = std::chrono::steady_clock::now();
    frame.rgb.resize(static_cast<std::size_t>(width) * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset = (static_cast<std::size_t>(y) * width + x) * 3;
            frame.rgb[offset] = static_cast<unsigned char>((x + id * 5) & 0xff);
            frame.rgb[offset + 1] = static_cast<unsigned char>((y * 2 + id * 3) & 0xff);
            const bool movingBar = ((x + id * 11) % width) < 40;
            frame.rgb[offset + 2] = movingBar ? 255 : static_cast<unsigned char>((x / 4 + y / 4) & 0xff);
        }
    }
    return frame;
}

int runRealtimeCameraDemo() {
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "find CUDA GPU");
    if (deviceCount == 0) {
        std::cerr << "No CUDA-capable NVIDIA GPU was found.\n";
        return EXIT_FAILURE;
    }
    cudaDeviceProp device{};
    checkCuda(cudaGetDeviceProperties(&device, 0), "read CUDA GPU properties");

    constexpr int width = 640;
    constexpr int height = 360;
    constexpr int frameRate = 30;
    constexpr int durationSeconds = 5;
    constexpr std::size_t workerCount = 2;
    constexpr std::size_t queueCapacity = 3;
    const int frameCount = frameRate * durationSeconds;

    std::cout << "Realtime camera-style CUDA demo on " << device.name << "\n"
              << "Synthetic RGB stream: " << width << 'x' << height << " at " << frameRate
              << " FPS for " << durationSeconds << " seconds\n"
              << "Pipeline: bounded queue (" << queueCapacity << " frames), " << workerCount
              << " GPU worker streams, RGB-to-grayscale kernel\n";

    LatestFrameQueue frames(queueCapacity);
    RealtimeStats stats;
    std::mutex statsMutex;
    std::exception_ptr workerError;
    std::mutex errorMutex;
    const auto start = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    workers.reserve(workerCount);
    try {
        for (std::size_t worker = 0; worker < workerCount; ++worker) {
            workers.emplace_back([&] {
                try {
                    GpuFrameProcessor processor(width, height);
                    CameraFrame frame;
                    while (frames.pop(frame)) {
                        const unsigned char checksum = processor.process(frame);
                        const double latencyMs = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - frame.capturedAt).count();
                        std::lock_guard<std::mutex> lock(statsMutex);
                        ++stats.processed;
                        stats.totalLatencyMs += latencyMs;
                        if (latencyMs > stats.maxLatencyMs) stats.maxLatencyMs = latencyMs;
                        stats.lastChecksum = checksum;
                    }
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lock(errorMutex);
                        if (!workerError) workerError = std::current_exception();
                    }
                    frames.close();
                }
            });
        }
    } catch (...) {
        frames.close();
        for (std::thread& worker : workers) if (worker.joinable()) worker.join();
        throw;
    }

    std::size_t produced = 0;
    const auto framePeriod = std::chrono::microseconds(1000000 / frameRate);
    auto nextFrameTime = std::chrono::steady_clock::now();
    try {
        for (int id = 0; id < frameCount; ++id) {
            CameraFrame frame = makeSyntheticFrame(id, width, height);
            frame.capturedAt = std::chrono::steady_clock::now();
            if (!frames.push(std::move(frame))) break;
            ++produced;
            nextFrameTime += framePeriod;
            std::this_thread::sleep_until(nextFrameTime);
        }
    } catch (...) {
        frames.close();
        for (std::thread& worker : workers) if (worker.joinable()) worker.join();
        throw;
    }
    frames.close();
    for (std::thread& worker : workers) if (worker.joinable()) worker.join();

    {
        std::lock_guard<std::mutex> lock(errorMutex);
        if (workerError) std::rethrow_exception(workerError);
    }

    const double elapsedSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    const double throughput = elapsedSeconds > 0.0 ? stats.processed / elapsedSeconds : 0.0;
    const double averageLatency = stats.processed > 0
        ? stats.totalLatencyMs / stats.processed : 0.0;
    std::cout << "\nFrames produced: " << produced
              << "\nFrames processed: " << stats.processed
              << "\nFrames dropped to keep the stream current: " << frames.dropped()
              << "\nProcessing throughput: " << throughput << " frames/second"
              << "\nAverage capture-to-result latency: " << averageLatency << " ms"
              << "\nMaximum capture-to-result latency: " << stats.maxLatencyMs << " ms"
              << "\nLast sampled output checksum: " << stats.lastChecksum << '\n';
    return EXIT_SUCCESS;
}

struct BatchResult {
    int batchId;
    float first;
    float last;
};

constexpr int batchCount = 4;
constexpr int elementsPerBatch = 1 << 20;

// A CPU worker owns a stream and buffers for one batch. Its copies and kernel
// are queued in that stream, so different workers can submit independent work.
BatchResult runGpuBatch(int batchId, int count) {
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
    PinnedFloats hostA(count);
    PinnedFloats hostB(count);
    PinnedFloats hostOutput(count);
    DeviceFloats deviceA(count);
    DeviceFloats deviceB(count);
    DeviceFloats deviceOutput(count);
    CudaStream stream;

    for (int i = 0; i < count; ++i) {
        hostA.get()[i] = static_cast<float>(i % 1000) + batchId;
        hostB.get()[i] = static_cast<float>((i * 3) % 1000);
    }

    checkCuda(cudaMemcpyAsync(deviceA.get(), hostA.get(), bytes,
                              cudaMemcpyHostToDevice, stream.get()), "copy A to GPU");
    checkCuda(cudaMemcpyAsync(deviceB.get(), hostB.get(), bytes,
                              cudaMemcpyHostToDevice, stream.get()), "copy B to GPU");

    constexpr int threadsPerBlock = 256;
    const int blocks = (count + threadsPerBlock - 1) / threadsPerBlock;
    addVectors<<<blocks, threadsPerBlock, 0, stream.get()>>>(
        deviceA.get(), deviceB.get(), deviceOutput.get(), count);
    checkCuda(cudaGetLastError(), "launch vector-add kernel");

    checkCuda(cudaMemcpyAsync(hostOutput.get(), deviceOutput.get(), bytes,
                              cudaMemcpyDeviceToHost, stream.get()), "copy result to CPU");
    checkCuda(cudaStreamSynchronize(stream.get()), "wait for GPU batch");

    return BatchResult{batchId, hostOutput.get()[0], hostOutput.get()[count - 1]};
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--realtime") {
            return runRealtimeCameraDemo();
        }

        // Child-process mode: one process owns one CUDA context and one batch.
        if (argc == 3 && std::string(argv[1]) == "--worker") {
            const int batchId = std::atoi(argv[2]);
            const BatchResult result = runGpuBatch(batchId, elementsPerBatch);
            std::cout << "Process " << _getpid() << " completed batch " << result.batchId
                      << ": first=" << result.first << ", last=" << result.last << '\n';
            return EXIT_SUCCESS;
        }

        // Separate-process mode is optional. Each child gets its own CUDA
        // context; data is not shared between these processes.
        if (argc == 2 && std::string(argv[1]) == "--processes") {
            std::vector<intptr_t> children;
            bool launchFailed = false;
            for (int batch = 0; batch < batchCount; ++batch) {
                const std::string batchArgument = std::to_string(batch);
                const intptr_t process = _spawnl(
                    _P_NOWAIT, argv[0], argv[0], "--worker", batchArgument.c_str(),
                    static_cast<char*>(nullptr));
                if (process == -1) {
                    std::cerr << "Could not start worker process for batch " << batch << '\n';
                    launchFailed = true;
                } else {
                    children.push_back(process);
                }
            }

            bool childFailed = false;
            for (const intptr_t process : children) {
                int exitCode = 0;
                if (_cwait(&exitCode, process, 0) == -1 || exitCode != 0) {
                    childFailed = true;
                }
            }
            return launchFailed || childFailed ? EXIT_FAILURE : EXIT_SUCCESS;
        }

        if (argc != 1) {
            std::cerr << "Usage: CudaTaskQueueDemo.exe [--processes | --realtime]\n";
            return EXIT_FAILURE;
        }

        int deviceCount = 0;
        checkCuda(cudaGetDeviceCount(&deviceCount), "find CUDA GPU");
        if (deviceCount == 0) {
            std::cerr << "No CUDA-capable NVIDIA GPU was found.\n";
            return EXIT_FAILURE;
        }

        const unsigned int hardwareThreads = std::thread::hardware_concurrency();
        const std::size_t workerCount = hardwareThreads == 0
            ? 2
            : (hardwareThreads < batchCount ? hardwareThreads : batchCount);

        std::cout << "Starting " << batchCount << " GPU batches with " << workerCount
                  << " CPU worker threads.\n";

        ThreadPool pool(workerCount, 2);
        std::vector<std::future<BatchResult>> results;
        results.reserve(batchCount);

        for (int batch = 0; batch < batchCount; ++batch) {
            // This lambda captures the batch number and size, then becomes a
            // packaged task when submitted. The future carries back the result.
            results.emplace_back(pool.submit([batch] {
                return runGpuBatch(batch, elementsPerBatch);
            }));
        }

        for (std::future<BatchResult>& future : results) {
            const BatchResult result = future.get();
            std::cout << "Batch " << result.batchId << ": first=" << result.first
                      << ", last=" << result.last << '\n';
        }

        std::cout << "All queued GPU batches completed.\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
