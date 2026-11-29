#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void checkCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << " failed: " << cudaGetErrorString(error) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

double elapsedMilliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

#pragma pack(push, 1)
struct BmpFileHeader {
    std::uint16_t signature;
    std::uint32_t fileSize;
    std::uint16_t reserved1;
    std::uint16_t reserved2;
    std::uint32_t pixelOffset;
};

struct BmpInfoHeader {
    std::uint32_t headerSize;
    std::int32_t width;
    std::int32_t height;
    std::uint16_t planes;
    std::uint16_t bitsPerPixel;
    std::uint32_t compression;
    std::uint32_t imageSize;
    std::int32_t xPixelsPerMeter;
    std::int32_t yPixelsPerMeter;
    std::uint32_t colorsUsed;
    std::uint32_t importantColors;
};
#pragma pack(pop)

struct Image {
    int width = 0;
    int height = 0;
    // Pixels are stored top-to-bottom, three bytes per pixel in BGR order.
    std::vector<unsigned char> pixels;
};

__host__ __device__ int clampCoordinate(int value, int limit) {
    return value < 0 ? 0 : (value >= limit ? limit - 1 : value);
}

Image loadBmp(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not open input image: " + path);
    }

    BmpFileHeader fileHeader{};
    BmpInfoHeader infoHeader{};
    input.read(reinterpret_cast<char*>(&fileHeader), sizeof(fileHeader));
    input.read(reinterpret_cast<char*>(&infoHeader), sizeof(infoHeader));
    if (!input || fileHeader.signature != 0x4D42 || infoHeader.headerSize < sizeof(BmpInfoHeader)) {
        throw std::runtime_error("Input is not a supported Windows BMP file.");
    }
    if (infoHeader.width <= 0 || infoHeader.height == 0 || infoHeader.height == INT32_MIN ||
        infoHeader.planes != 1 || infoHeader.bitsPerPixel != 24 || infoHeader.compression != 0) {
        throw std::runtime_error("Use an uncompressed 24-bit BMP image.");
    }

    Image image;
    image.width = infoHeader.width;
    image.height = infoHeader.height > 0 ? infoHeader.height : -infoHeader.height;
    const std::size_t rowBytes = static_cast<std::size_t>(image.width) * 3;
    const std::size_t rowStride = (rowBytes + 3) & ~std::size_t(3);
    image.pixels.resize(rowBytes * static_cast<std::size_t>(image.height));

    input.seekg(fileHeader.pixelOffset, std::ios::beg);
    std::vector<unsigned char> row(rowStride);
    for (int fileRow = 0; fileRow < image.height; ++fileRow) {
        input.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(rowStride));
        if (!input) {
            throw std::runtime_error("Image ended before all BMP pixels were read.");
        }
        const int imageRow = infoHeader.height > 0 ? image.height - 1 - fileRow : fileRow;
        std::copy_n(row.data(), rowBytes,
                    image.pixels.data() + static_cast<std::size_t>(imageRow) * rowBytes);
    }
    return image;
}

void saveBmp(const std::string& path, const Image& image) {
    const std::size_t rowBytes = static_cast<std::size_t>(image.width) * 3;
    const std::size_t rowStride = (rowBytes + 3) & ~std::size_t(3);
    const std::size_t pixelBytes = rowStride * static_cast<std::size_t>(image.height);
    if (pixelBytes > UINT32_MAX - sizeof(BmpFileHeader) - sizeof(BmpInfoHeader)) {
        throw std::runtime_error("Image is too large to save as a BMP.");
    }

    BmpFileHeader fileHeader{};
    fileHeader.signature = 0x4D42;
    fileHeader.fileSize = static_cast<std::uint32_t>(
        sizeof(BmpFileHeader) + sizeof(BmpInfoHeader) + pixelBytes);
    fileHeader.pixelOffset = sizeof(BmpFileHeader) + sizeof(BmpInfoHeader);

    BmpInfoHeader infoHeader{};
    infoHeader.headerSize = sizeof(BmpInfoHeader);
    infoHeader.width = image.width;
    infoHeader.height = image.height; // Positive means bottom-up BMP rows.
    infoHeader.planes = 1;
    infoHeader.bitsPerPixel = 24;
    infoHeader.imageSize = static_cast<std::uint32_t>(pixelBytes);

    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Could not create output image: " + path);
    }
    output.write(reinterpret_cast<const char*>(&fileHeader), sizeof(fileHeader));
    output.write(reinterpret_cast<const char*>(&infoHeader), sizeof(infoHeader));

    std::vector<unsigned char> row(rowStride, 0);
    for (int fileRow = 0; fileRow < image.height; ++fileRow) {
        const int imageRow = image.height - 1 - fileRow;
        std::copy_n(image.pixels.data() + static_cast<std::size_t>(imageRow) * rowBytes,
                    rowBytes, row.data());
        output.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(rowStride));
    }
    if (!output) {
        throw std::runtime_error("Failed while writing output image: " + path);
    }
}

Image makeDemoImage() {
    Image image;
    image.width = 1920;
    image.height = 1080;
    image.pixels.resize(static_cast<std::size_t>(image.width) * image.height * 3);

    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            const std::size_t pixel =
                (static_cast<std::size_t>(y) * image.width + x) * 3;
            const bool checker = ((x / 80) + (y / 80)) % 2 == 0;
            image.pixels[pixel + 0] = static_cast<unsigned char>(checker ? 35 : 220); // B
            image.pixels[pixel + 1] = static_cast<unsigned char>((x * 255) / image.width); // G
            image.pixels[pixel + 2] = static_cast<unsigned char>((y * 255) / image.height); // R
        }
    }
    return image;
}

// CPU reference: each output pixel is the average of its 5x5 neighborhood.
void blurCpu(const Image& input, Image& output) {
    output.width = input.width;
    output.height = input.height;
    output.pixels.resize(input.pixels.size());

    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {
            for (int channel = 0; channel < 3; ++channel) {
                int sum = 0;
                for (int dy = -2; dy <= 2; ++dy) {
                    const int sampleY = clampCoordinate(y + dy, input.height);
                    for (int dx = -2; dx <= 2; ++dx) {
                        const int sampleX = clampCoordinate(x + dx, input.width);
                        const std::size_t sample =
                            (static_cast<std::size_t>(sampleY) * input.width + sampleX) * 3 + channel;
                        sum += input.pixels[sample];
                    }
                }
                const std::size_t destination =
                    (static_cast<std::size_t>(y) * input.width + x) * 3 + channel;
                output.pixels[destination] = static_cast<unsigned char>(sum / 25);
            }
        }
    }
}

// One CUDA thread computes one output pixel's three BGR channel averages.
__global__ void blurImage(const unsigned char* input, unsigned char* output,
                          int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t destination =
        (static_cast<std::size_t>(y) * width + x) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        int sum = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            const int sampleY = clampCoordinate(y + dy, height);
            for (int dx = -2; dx <= 2; ++dx) {
                const int sampleX = clampCoordinate(x + dx, width);
                const std::size_t sample =
                    (static_cast<std::size_t>(sampleY) * width + sampleX) * 3 + channel;
                sum += input[sample];
            }
        }
        output[destination + channel] = static_cast<unsigned char>(sum / 25);
    }
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc > 3) {
            std::cerr << "Usage: ConsoleApplication1.exe [input.bmp] [output.bmp]\n";
            return EXIT_FAILURE;
        }

        Image inputImage = argc >= 2 ? loadBmp(argv[1]) : makeDemoImage();
        const std::string outputPath = argc >= 3
            ? argv[2]
            : (argc >= 2 ? "blurred_output.bmp" : "blurred_demo.bmp");

        int deviceCount = 0;
        checkCuda(cudaGetDeviceCount(&deviceCount), "find CUDA GPU");
        if (deviceCount == 0) {
            std::cerr << "No CUDA-capable NVIDIA GPU was found.\n";
            return EXIT_FAILURE;
        }

        const std::size_t bytes = inputImage.pixels.size();
        Image cpuOutput;
        Image gpuOutput;

        const auto cpuStart = std::chrono::steady_clock::now();
        blurCpu(inputImage, cpuOutput);
        const double cpuMilliseconds = elapsedMilliseconds(cpuStart);

        unsigned char* deviceInput = nullptr;
        unsigned char* deviceOutput = nullptr;
        checkCuda(cudaMalloc(&deviceInput, bytes), "allocate input image on GPU");
        checkCuda(cudaMalloc(&deviceOutput, bytes), "allocate output image on GPU");

        auto copyStart = std::chrono::steady_clock::now();
        checkCuda(cudaMemcpy(deviceInput, inputImage.pixels.data(), bytes, cudaMemcpyHostToDevice),
                  "copy image to GPU");
        const double copyToGpuMilliseconds = elapsedMilliseconds(copyStart);

        constexpr int tileWidth = 16;
        constexpr int tileHeight = 16;
        const dim3 threads(tileWidth, tileHeight);
        const dim3 blocks((inputImage.width + tileWidth - 1) / tileWidth,
                          (inputImage.height + tileHeight - 1) / tileHeight);

        // Warm up once before measuring the actual kernel.
        blurImage<<<blocks, threads>>>(deviceInput, deviceOutput,
                                       inputImage.width, inputImage.height);
        checkCuda(cudaGetLastError(), "launch warm-up blur kernel");
        checkCuda(cudaDeviceSynchronize(), "finish warm-up blur kernel");

        cudaEvent_t startEvent{};
        cudaEvent_t stopEvent{};
        checkCuda(cudaEventCreate(&startEvent), "create start event");
        checkCuda(cudaEventCreate(&stopEvent), "create stop event");
        checkCuda(cudaEventRecord(startEvent), "record start event");
        blurImage<<<blocks, threads>>>(deviceInput, deviceOutput,
                                       inputImage.width, inputImage.height);
        checkCuda(cudaGetLastError(), "launch image blur kernel");
        checkCuda(cudaEventRecord(stopEvent), "record stop event");
        checkCuda(cudaEventSynchronize(stopEvent), "wait for image blur kernel");
        float kernelMilliseconds = 0.0f;
        checkCuda(cudaEventElapsedTime(&kernelMilliseconds, startEvent, stopEvent),
                  "measure image blur kernel");
        checkCuda(cudaEventDestroy(startEvent), "destroy start event");
        checkCuda(cudaEventDestroy(stopEvent), "destroy stop event");

        gpuOutput.width = inputImage.width;
        gpuOutput.height = inputImage.height;
        gpuOutput.pixels.resize(bytes);
        copyStart = std::chrono::steady_clock::now();
        checkCuda(cudaMemcpy(gpuOutput.pixels.data(), deviceOutput, bytes, cudaMemcpyDeviceToHost),
                  "copy blurred image to CPU");
        const double copyToCpuMilliseconds = elapsedMilliseconds(copyStart);

        const bool resultsMatch = cpuOutput.pixels == gpuOutput.pixels;
        saveBmp(outputPath, gpuOutput);

        cudaDeviceProp properties{};
        checkCuda(cudaGetDeviceProperties(&properties, 0), "get GPU information");
        std::cout << "GPU: " << properties.name << '\n'
                  << "Image: " << inputImage.width << " x " << inputImage.height << '\n'
                  << "CUDA grid: " << blocks.x << " x " << blocks.y
                  << " blocks, each " << tileWidth << " x " << tileHeight << " threads\n"
                  << "CPU blur: " << cpuMilliseconds << " ms\n"
                  << "GPU blur kernel: " << kernelMilliseconds << " ms\n"
                  << "Copy image to GPU: " << copyToGpuMilliseconds << " ms\n"
                  << "Copy result to CPU: " << copyToCpuMilliseconds << " ms\n"
                  << "CPU/GPU pixels match: " << (resultsMatch ? "yes" : "NO") << '\n'
                  << "Saved blurred image: " << outputPath << '\n';

        checkCuda(cudaFree(deviceInput), "free GPU input image");
        checkCuda(cudaFree(deviceOutput), "free GPU output image");
        return resultsMatch ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
