// SPDX-License-Identifier: AGPL-3.0-only
// Zero-dependency cuBLAS BF16 GEMM & bandwidth stress/burst validator for DGX Spark (GB10).
//
// Build:
//   nvcc -O3 -arch=native scripts/gb10_stress.cu -lcublas -o gb10_stress
//
// Usage:
//   ./gb10_stress --mode matmul --duration 600 --guard-tz 98
//   ./gb10_stress --mode burst  --duration 90  --guard-tz 98

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dirent.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

static void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
    std::exit(1);
  }
}

static void check_cublas(cublasStatus_t st, const char* msg) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "cuBLAS error (%s): %d\n", msg, static_cast<int>(st));
    std::exit(1);
  }
}

static double read_tz_max_c(std::string& max_label) {
  double best = 0.0;
  max_label = "none";
  DIR* d = opendir("/sys/class/thermal");
  if (!d) return best;
  struct dirent* ent;
  while ((ent = readdir(d)) != nullptr) {
    if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
    std::string base = std::string("/sys/class/thermal/") + ent->d_name;
    std::ifstream tf(base + "/temp");
    long long milli = 0;
    if (!(tf >> milli) || milli <= 0 || milli > 200000) continue;
    double c = static_cast<double>(milli) / 1000.0;
    if (c > best) {
      best = c;
      std::ifstream pf(base + "/device/path");
      std::string p;
      if (pf >> p) {
        auto dot = p.rfind('.');
        max_label = (dot != std::string::npos) ? p.substr(dot + 1) : p;
      } else {
        max_label = ent->d_name;
      }
    }
  }
  closedir(d);
  return best;
}

__global__ void init_bf16(__nv_bfloat16* p, size_t n, uint64_t seed) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    // SplitMix64 high-entropy PRNG so every mantissa & exponent bit toggles randomly
    // (maximizing real transistor switching power just like torch.randn).
    uint64_t z = (i + seed) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    // Box-Muller-like sum of 4 uniforms in [-1, 1] -> N(0, ~1) distribution
    float u0 = static_cast<float>((z >> 0) & 0xFFFF) / 32768.0f - 1.0f;
    float u1 = static_cast<float>((z >> 16) & 0xFFFF) / 32768.0f - 1.0f;
    float u2 = static_cast<float>((z >> 32) & 0xFFFF) / 32768.0f - 1.0f;
    float u3 = static_cast<float>((z >> 48) & 0xFFFF) / 32768.0f - 1.0f;
    p[i] = __float2bfloat16((u0 + u1 + u2 + u3) * 0.5f);
  }
}

int main(int argc, char** argv) {
  std::string mode = "matmul";
  double duration_s = 60.0;
  double guard_tz_c = 98.0;
  int dim = 8192;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (std::strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
      duration_s = std::atof(argv[++i]);
    } else if (std::strcmp(argv[i], "--guard-tz") == 0 && i + 1 < argc) {
      guard_tz_c = std::atof(argv[++i]);
    } else if (std::strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
      dim = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Usage: %s [--mode matmul|burst] [--duration S] [--guard-tz C] [--dim N]\n", argv[0]);
      return 1;
    }
  }

  size_t elems = static_cast<size_t>(dim) * static_cast<size_t>(dim);
  size_t bytes = elems * sizeof(__nv_bfloat16);
  // 256 MiB bandwidth buffers for burst-mode decode-like troughs.
  size_t bw_bytes = 256ULL * 1024ULL * 1024ULL;

  __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
  void *dSrc = nullptr, *dDst = nullptr;
  check_cuda(cudaMalloc(&dA, bytes), "malloc A");
  check_cuda(cudaMalloc(&dB, bytes), "malloc B");
  check_cuda(cudaMalloc(&dC, bytes), "malloc C");
  check_cuda(cudaMalloc(&dSrc, bw_bytes), "malloc bw src");
  check_cuda(cudaMalloc(&dDst, bw_bytes), "malloc bw dst");

  int threads = 256;
  int blocks = static_cast<int>((elems + threads - 1) / threads);
  init_bf16<<<blocks, threads>>>(dA, elems, 0x123456789abcdef0ULL);
  init_bf16<<<blocks, threads>>>(dB, elems, 0xfedcba9876543210ULL);
  check_cuda(cudaMemset(dC, 0, bytes), "memset C");
  check_cuda(cudaMemset(dSrc, 0x5A, bw_bytes), "memset bw");
  check_cuda(cudaDeviceSynchronize(), "init sync");

  cublasHandle_t handle;
  check_cublas(cublasCreate(&handle), "cublasCreate");
  check_cublas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "setMathMode");

  float alpha = 1.0f, beta = 0.0f;
  // Warmup
  check_cublas(
      cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim, &alpha, dA, CUDA_R_16BF, dim,
                   dB, CUDA_R_16BF, dim, &beta, dC, CUDA_R_16BF, dim, CUBLAS_COMPUTE_32F,
                   CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "warmup gemm");
  check_cuda(cudaDeviceSynchronize(), "warmup sync");

  std::printf("gb10_stress: mode=%s duration=%.0fs dim=%d guard_tz=%.1fC\n",
              mode.c_str(), duration_s, dim, guard_tz_c);
  std::fflush(stdout);

  using Clock = std::chrono::steady_clock;
  auto t_start = Clock::now();
  auto t_last = t_start;
  long long win_iters = 0;
  long long total_iters = 0;
  double peak_tz = 0.0;
  int aborted = 0;

  while (true) {
    double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
    if (elapsed >= duration_s) break;

    if (mode == "matmul") {
      for (int k = 0; k < 8; ++k) {
        check_cublas(
            cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim, &alpha, dA, CUDA_R_16BF,
                         dim, dB, CUDA_R_16BF, dim, &beta, dC, CUDA_R_16BF, dim,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "gemm");
      }
      check_cuda(cudaDeviceSynchronize(), "gemm sync");
      win_iters += 8;
      total_iters += 8;
    } else {
      // 15 s cycle: 5 s full-power prefill-like GEMM burst, 10 s decode-like bandwidth trough.
      double phase = elapsed - 15.0 * static_cast<long long>(elapsed / 15.0);
      if (phase < 5.0) {
        for (int k = 0; k < 6; ++k) {
          check_cublas(
              cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim, &alpha, dA,
                           CUDA_R_16BF, dim, dB, CUDA_R_16BF, dim, &beta, dC, CUDA_R_16BF, dim,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
              "burst gemm");
        }
        check_cuda(cudaDeviceSynchronize(), "burst sync");
        win_iters += 6;
        total_iters += 6;
      } else {
        for (int k = 0; k < 10; ++k) {
          check_cuda(cudaMemcpy(dDst, dSrc, bw_bytes, cudaMemcpyDeviceToDevice), "bw copy");
        }
        check_cuda(cudaDeviceSynchronize(), "bw sync");
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    }

    auto now = Clock::now();
    double dt = std::chrono::duration<double>(now - t_last).count();
    if (dt >= 5.0) {
      double t_s = std::chrono::duration<double>(now - t_start).count();
      double tflops = static_cast<double>(win_iters) * 2.0 * dim * dim * dim / dt / 1e12;
      std::string lbl;
      double tz = read_tz_max_c(lbl);
      if (tz > peak_tz) peak_tz = tz;
      std::printf("  t=%6.1fs | %6.1f TFLOPS | tz_max=%5.1fC (%s)\n",
                  t_s, tflops, tz, lbl.c_str());
      std::fflush(stdout);
      win_iters = 0;
      t_last = now;
      if (tz >= guard_tz_c) {
        std::printf("GUARD_ABORT: tz_max=%.1fC >= %.1fC\n", tz, guard_tz_c);
        std::fflush(stdout);
        aborted = 2;
        break;
      }
    }
  }

  double total_s = std::chrono::duration<double>(Clock::now() - t_start).count();
  double avg_tflops = static_cast<double>(total_iters) * 2.0 * dim * dim * dim / total_s / 1e12;
  std::printf("DONE: mode=%s duration=%.1fs avg_tflops=%.2f peak_tz=%.1fC aborted=%d\n",
              mode.c_str(), total_s, avg_tflops, peak_tz, aborted);
  std::fflush(stdout);

  cublasDestroy(handle);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaFree(dSrc);
  cudaFree(dDst);
  return aborted;
}
