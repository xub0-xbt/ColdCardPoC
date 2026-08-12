#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_set>
#include <fstream>
#include <iostream>
#include <chrono>
#include <thread>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <sstream>
#include <cstring>
#include "cc_search_kernel.cuh"
#include "include/bip39_wordlist.h"

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

struct Checkpoint {
    uint32_t skip;
    uint32_t ssr;
    uint32_t systick;
    uint64_t total_checked;
    bool valid;
    
    Checkpoint() : skip(0), ssr(0), systick(0), total_checked(0), valid(false) {}
};

std::unordered_set<std::string> load_targets(const std::string& filename) {
    std::unordered_set<std::string> targets;
    std::ifstream f(filename);
    if (!f) {
        std::cerr << "Cannot open " << filename << std::endl;
        exit(1);
    }
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
            line.pop_back();
        if (!line.empty())
            targets.insert(line);
    }
    std::cout << "Loaded " << targets.size() << " target addresses\n";
    return targets;
}

Checkpoint load_checkpoint(const std::string& filename) {
    Checkpoint cp;
    std::ifstream f(filename);
    if (!f) {
        std::cout << "No checkpoint file found. Starting from beginning.\n";
        return cp;
    }
    
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        std::string key, value;
        if (std::getline(iss, key, '=') && std::getline(iss, value)) {
            if (key == "skip") cp.skip = std::stoul(value);
            else if (key == "ssr") cp.ssr = std::stoul(value);
            else if (key == "systick") cp.systick = std::stoul(value);
            else if (key == "total_checked") cp.total_checked = std::stoull(value);
        }
    }
    
    cp.valid = true;
    std::cout << "Loaded checkpoint: skip=" << cp.skip << " ssr=" << cp.ssr 
              << " systick=" << cp.systick << " total_checked=" << cp.total_checked << "\n";
    return cp;
}

void save_checkpoint(const std::string& filename, uint32_t skip, uint32_t ssr, 
                     uint32_t systick, uint64_t total_checked) {
    std::ofstream f(filename);
    if (!f) {
        std::cerr << "Warning: Could not save checkpoint to " << filename << std::endl;
        return;
    }
    f << "skip=" << skip << "\n";
    f << "ssr=" << ssr << "\n";
    f << "systick=" << systick << "\n";
    f << "total_checked=" << total_checked << "\n";
    f.flush();
}

int main(int argc, char** argv) {
    std::cout << "\n╔══════════════════════════════════════════════════╗\n";
    std::cout << "║     ColdCard Recovery - GPU Accelerated v2.0     ║\n";
    std::cout << "║         Full GPU Crypto Pipeline                 ║\n";
    std::cout << "╚══════════════════════════════════════════════════╝\n\n";

    std::string targets_file = "recover.txt";
    std::string checkpoint_file = "checkpoint.txt";
    int checkpoint_interval = 100;
    unsigned num_threads = 4;  // Fewer CPU threads now (GPU does heavy work)
    
    if (argc > 1) targets_file = argv[1];
    if (argc > 2) checkpoint_interval = std::stoi(argv[2]);
    if (argc > 3) num_threads = std::stoul(argv[3]);

    auto targets = load_targets(targets_file);

    const uint32_t uid_low32 = 0x4B12E3C0;
    const uint32_t rtc_tr    = 0x142345;
    const int BATCH_SIZE    = 1 << 18;   // 262144
    const int MAX_SKIP      = 8;

    // Load checkpoint if exists
    Checkpoint cp = load_checkpoint(checkpoint_file);
    
    // Limit threads to available hardware
    unsigned hardware_threads = std::thread::hardware_concurrency();
    if (num_threads > hardware_threads) {
        std::cout << "Warning: Requested " << num_threads << " threads but only " 
                  << hardware_threads << " hardware threads available. Using " 
                  << hardware_threads << " threads.\n";
        num_threads = hardware_threads;
    }
    
    // Get GPU info
    cudaDeviceProp prop;
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
    
    std::cout << "🎮 GPU: " << prop.name << "\n";
    std::cout << "   SM Count: " << prop.multiProcessorCount << "\n";
    std::cout << "   Max threads/block: " << prop.maxThreadsPerBlock << "\n";
    std::cout << "   Shared mem/block: " << prop.sharedMemPerBlock / 1024 << " KB\n\n";

    // Quick verification test: generate one address on the GPU and copy it back
    printf("\n🔍 Running quick verification test...\n");
    char test_addr[43] = {0};
    char test_mnemonic[256] = {0};
    uint32_t test_ssr = 0x123;
    uint32_t test_systick = 0x4567;
    uint32_t test_skip = 1;
    char* d_test_addr = nullptr;
    char* d_test_mnemonic = nullptr;
    CHECK_CUDA(cudaMalloc(&d_test_addr, 43));
    CHECK_CUDA(cudaMalloc(&d_test_mnemonic, 256));
    test_single_address_gpu<<<1, 1>>>(uid_low32, rtc_tr, test_ssr, test_systick, test_skip, d_test_addr, d_test_mnemonic);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(test_addr, d_test_addr, 43, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(test_mnemonic, d_test_mnemonic, 256, cudaMemcpyDeviceToHost));
    test_addr[42] = '\0';
    printf("   Test address with ssr=0x%X, systick=0x%X, skip=%u: %s\n",
           test_ssr, test_systick, test_skip, test_addr);
    printf("   Test mnemonic: %s\n", test_mnemonic);
    printf("   (This should be a valid bc1q address)\n\n");
    cudaFree(d_test_addr);
    cudaFree(d_test_mnemonic);

    std::cout << "⚙️  Configuration:\n";
    std::cout << "   CPU threads: " << num_threads << " (only for string comparison)\n";
    std::cout << "   Batch size: " << BATCH_SIZE << "\n";
    std::cout << "   Checkpoint interval: every " << checkpoint_interval << " batches\n";
    std::cout << "   Max skip: " << MAX_SKIP << "\n";
    std::cout << "   SSR range: 0x000 - 0x3FF\n";
    std::cout << "   SYSTICK range: 0x0000 - 0xFFFF\n\n";
    
    if (cp.valid) {
        std::cout << "📂 Resuming from checkpoint...\n\n";
    } else {
        std::cout << "🚀 Starting fresh search...\n\n";
    }

    // GPU Memory - Now we output addresses directly
    uint32_t *d_ssr, *d_systick, *d_skip;
    char *d_addresses;  // Direct bech32 addresses

    CHECK_CUDA(cudaMalloc(&d_ssr,      BATCH_SIZE * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_systick,  BATCH_SIZE * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_skip,     BATCH_SIZE * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_addresses, BATCH_SIZE * 43));  // 42 chars + null

    std::vector<uint32_t> h_ssr(BATCH_SIZE);
    std::vector<uint32_t> h_systick(BATCH_SIZE);
    std::vector<uint32_t> h_skip(BATCH_SIZE);
    std::vector<char> h_addresses(BATCH_SIZE * 43);

    std::mutex hits_mutex;
    std::ofstream hits("hits.csv", std::ios::app);
    if (hits.tellp() == 0)
        hits << "address,skip,ssr,systick\n";

    std::atomic<uint64_t> total{cp.total_checked};
    auto t0 = std::chrono::steady_clock::now();
    
    int batch_counter = 0;

    // Start from checkpoint position
    for (uint32_t skip = cp.skip; skip < MAX_SKIP; ++skip) {
        for (uint32_t ssr = cp.ssr; ssr < 0x400; ++ssr) {
            // For the first iteration of each ssr, start from checkpoint systick
            uint32_t st_start = (skip == cp.skip && ssr == cp.ssr) ? cp.systick : 0;
            
            for (uint32_t st_base = st_start; st_base < 0x10000; st_base += BATCH_SIZE) {
                int real_batch = std::min(BATCH_SIZE, (int)(0x10000 - st_base));

                // Fill host buffers
                for (int i = 0; i < real_batch; ++i) {
                    h_ssr[i]     = ssr;
                    h_systick[i] = st_base + i;
                    h_skip[i]    = skip;
                }

                // Copy to GPU
                CHECK_CUDA(cudaMemcpy(d_ssr, h_ssr.data(), real_batch * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_systick, h_systick.data(), real_batch * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_skip, h_skip.data(), real_batch * sizeof(uint32_t), cudaMemcpyHostToDevice));

                // 🔥 GPU does EVERYTHING: entropy → PBKDF2 → BIP32 → secp256k1 → bech32
                int threads = 128;  // Optimized for this kernel
                int blocks = (real_batch + threads - 1) / threads;

                // CHECK_CUDA(cudaDeviceSetLimit(cudaLimitStackSize, 32768));
                
                coldcard_search_kernel<<<blocks, threads>>>(
                    uid_low32, rtc_tr, d_ssr, d_systick, d_skip, d_addresses, real_batch);
                CHECK_CUDA(cudaDeviceSynchronize());
                
                // Copy addresses back to CPU
                CHECK_CUDA(cudaMemcpy(h_addresses.data(), d_addresses, 
                                     real_batch * 43, cudaMemcpyDeviceToHost));

                // CPU just compares strings (fast)
                std::vector<std::thread> threads_vec;
                int chunk = (real_batch + num_threads - 1) / num_threads;

                for (unsigned t = 0; t < num_threads; ++t) {
                    int start = t * chunk;
                    int end   = std::min(start + chunk, real_batch);
                    if (start >= end) break;

                    threads_vec.emplace_back([&, start, end]() {
                        for (int i = start; i < end; ++i) {
                            char* addr = &h_addresses[i * 43];
                            
                            if (targets.count(std::string(addr))) {
                                std::lock_guard<std::mutex> lock(hits_mutex);
                                std::cout << "\n\n*** HIT ***\n";
                                std::cout << "Address : " << addr << "\n";
                                std::cout << "skip=" << skip << " ssr=" << ssr
                                          << " systick=" << (st_base + i) << "\n";

                                hits << addr << ","
                                     << skip << "," << ssr << "," << (st_base + i) << "\n";
                                hits.flush();
                            }
                        }
                    });
                }

                for (auto& th : threads_vec) th.join();

                total += real_batch;
                batch_counter++;

                // Save checkpoint every N batches
                if (batch_counter % checkpoint_interval == 0) {
                    uint32_t current_systick = st_base + real_batch;
                    if (current_systick >= 0x10000) {
                        uint32_t next_ssr = ssr + 1;
                        uint32_t next_skip = skip;
                        if (next_ssr >= 0x400) {
                            next_ssr = 0;
                            next_skip = skip + 1;
                        }
                        save_checkpoint(checkpoint_file, next_skip, next_ssr, 0, total.load());
                    } else {
                        save_checkpoint(checkpoint_file, skip, ssr, current_systick, total.load());
                    }
                }

                auto now = std::chrono::steady_clock::now();
                double elapsed = std::chrono::duration<double>(now - t0).count();
                double rate = total / elapsed;
                printf("\rChecked: %llu  |  %.0f/s  |  skip=%u ssr=%u systick=%u  ",
                       (unsigned long long)total.load(), rate, skip, ssr, st_base);
                fflush(stdout);
            }
        }
        // Reset ssr for next skip if we started from checkpoint
        cp.ssr = 0;
    }

    // Save final checkpoint
    save_checkpoint(checkpoint_file, MAX_SKIP, 0, 0, total.load());
    
    std::cout << "\n\nDone. Final checkpoint saved.\n";
    
    // Cleanup
    cudaFree(d_ssr);
    cudaFree(d_systick);
    cudaFree(d_skip);
    cudaFree(d_addresses);
    
    return 0;
}