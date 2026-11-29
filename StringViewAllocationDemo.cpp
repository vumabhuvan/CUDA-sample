#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>
#include <string_view>

namespace {
std::atomic<std::size_t> allocationCount{0};

void* allocateAndCount(std::size_t size) {
    allocationCount.fetch_add(1, std::memory_order_relaxed);

    // malloc(0) is allowed to return nullptr, so request at least one byte.
    if (void* memory = std::malloc(size == 0 ? 1 : size)) {
        return memory;
    }
    throw std::bad_alloc{};
}
} // namespace

// Count ordinary scalar and array allocations. Keep logging out of these
// functions: writing to iostreams can allocate and call operator new again.
void* operator new(std::size_t size) {
    return allocateAndCount(size);
}

void* operator new[](std::size_t size) {
    return allocateAndCount(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

int main() {
    std::string text{"Hello !!, This is CppNuts"};

    // string_view does not own its characters. Build it from the live string,
    // rather than from text.substr(), which would create a temporary string.
    const std::string_view firstFive = std::string_view{text}.substr(0, 5);
    const std::string_view anotherView = firstFive;

    // Capture before printing, because iostreams themselves may allocate.
    const std::size_t allocationsAfterStrings =
        allocationCount.load(std::memory_order_relaxed);

    std::cout << "Original: " << text << '\n'
              << "First five: " << firstFive << '\n'
              << "Copied view: " << anotherView << '\n'
              << "Allocations while constructing these strings/views: "
              << allocationsAfterStrings << '\n';

    return 0;
}
