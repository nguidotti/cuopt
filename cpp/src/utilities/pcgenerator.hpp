/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <stdint.h>
#include <cassert>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

// Copied from raft/PCGenerator (rng_device.cuh). We cannot use raft implementation
// on the CPU (.cpp file) since the raft header includes CUDA code.
// The original code is from https://www.pcg-random.org/.
namespace cuopt {
class pcgenerator_t {
 public:
  static constexpr uint64_t default_seed   = 0x853c49e6748fea9bULL;
  static constexpr uint64_t default_stream = 0xda3e39cb94b95bdbULL;

  /**
   * @brief Initializes the PCG generator.
   * @param seed        Generator state seed.
   * @param subsequence Selects one of 2^64 independent subsequences. Use distinct values per
   *                    thread to guarantee non-overlapping streams in parallel contexts.
   * @param offset      Number of outputs to skip ahead before the first draw.
   */
  pcgenerator_t(const uint64_t seed        = default_seed,
                const uint64_t subsequence = default_stream,
                uint64_t offset            = 0)
  {
    set_seed(seed, subsequence, offset);
  }

  /**
   * @brief Re-seeds the generator.
   * @param seed        Generator state seed.
   * @param subsequence Selects one of 2^64 independent subsequences.
   * @param offset      Number of outputs to skip ahead before the first draw.
   */
  void set_seed(uint64_t seed, const uint64_t subsequence = default_stream, uint64_t offset = 0)
  {
    state  = uint64_t(0);
    stream = (subsequence << 1u) | 1u;
    uint32_t discard;
    next(discard);
    state += seed;
    next(discard);
    skipahead(offset);
  }

  /**
   * @brief Advances the generator state by @p offset steps in O(log offset) time.
   *
   * Uses the closed-form LCG jump described in "Random Number Generation with Arbitrary Strides"
   * (F. B. Brown, https://mcnp.lanl.gov/pdf_files/anl-rn-arb-stride.pdf).
   */
  void skipahead(uint64_t offset)
  {
    uint64_t G = 1;
    uint64_t h = 6364136223846793005ULL;
    uint64_t C = 0;
    uint64_t f = stream;
    while (offset) {
      if (offset & 1) {
        G = G * h;
        C = C * h + f;
      }
      f = f * (h + 1);
      h = h * h;
      offset >>= 1;
    }
    state = state * G + C;
  }

  /**
   * @returns the next uniformly distributed 32-bit unsigned integer.
   */
  uint32_t next_u32()
  {
    uint32_t ret;
    uint64_t oldstate   = state;
    state               = oldstate * 6364136223846793005ULL + stream;
    uint32_t xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    uint32_t rot        = oldstate >> 59u;
    ret                 = (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
    return ret;
  }

  /**
   * @returns the next uniformly distributed 64-bit unsigned integer.
   */
  uint64_t next_u64()
  {
    uint64_t ret;
    uint32_t a, b;
    a   = next_u32();
    b   = next_u32();
    ret = uint64_t(a) | (uint64_t(b) << 32);
    return ret;
  }

  /**
   * @returns the next uniformly distributed non-negative 32-bit signed integer in [0,
   * INT32_MAX].
   */
  int32_t next_i32()
  {
    int32_t ret;
    uint32_t val;
    val = next_u32();
    ret = int32_t(val & 0x7fffffff);
    return ret;
  }

  /**
   * @returns the next uniformly distributed non-negative 64-bit signed integer in [0,
   * INT64_MAX].
   */
  int64_t next_i64()
  {
    int64_t ret;
    uint64_t val;
    val = next_u64();
    ret = int64_t(val & 0x7fffffffffffffff);
    return ret;
  }

  /**
   * @returns a uniformly distributed float in [0, 1).
   */
  float next_float() { return (next_u32() >> 8) * 0x1.0p-24; }

  /**
   * @returns a uniformly distributed double in [0, 1).
   */
  double next_double() { return (next_u64() >> 11) * 0x1.0p-53; }

  /**
   * @returns the next random value of type @p T.
   */
  template <typename T>
  T next()
  {
    T val;
    next(val);
    return val;
  }

  void next(uint32_t& ret) { ret = next_u32(); }
  void next(uint64_t& ret) { ret = next_u64(); }
  void next(int32_t& ret) { ret = next_i32(); }
  void next(int64_t& ret) { ret = next_i64(); }
  void next(float& ret) { ret = next_float(); }
  void next(double& ret) { ret = next_double(); }

  /**
   * @brief Draws a sample from a uniform distribution over `[low, high)`.
   *
   * May have a slight bias toward some values due to floating-point scaling.
   */
  template <typename T>
  T uniform(T low, T high)
  {
    double val = next_double();
    T range    = high - low;
    return low + (val * range);
  }

  /**
   * @brief Shuffles @p seq in-place using the Fisher-Yates algorithm.
   */
  template <typename T>
  void shuffle(std::vector<T>& seq)
  {
    if (seq.empty()) { return; }
    for (size_t i = 0; i < seq.size() - 1; ++i) {
      size_t j = uniform(i, seq.size());
      if (j != i) std::swap(seq[i], seq[j]);
    }
  }

  /**
   * @brief Draw a random number from a normal distribution N(mu, sigma)
   * via Box-Muller.
   */
  template <typename T>
  T normal(T mu = T(0), T sigma = T(1))
  {
    T u1 = T{1} - next<T>();  // (0, 1], avoiding log(0).
    T u2 = next<T>();
    T x  = std::sqrt(-2 * std::log(u1)) * std::cos(2 * std::numbers::pi_v<T> * u2);
    return mu + sigma * x;
  }

  /**
   * @brief Draw a random number from a gamma distribution with shape @p alpha and rate @p beta
   * (mean alpha / beta) via Marsaglia-Tsang.
   */
  template <typename T>
  T gamma(T alpha, T beta)
  {
    assert(alpha > 0 && beta > 0 && "gamma: alpha and beta must be positive");
    if (alpha < 1) {
      // Gamma(alpha) = Gamma(alpha + 1) * U^(1 / alpha)
      T u = T{1} - next<T>();
      return gamma(alpha + 1, beta) * std::pow(u, 1 / alpha);
    }

    const T d = alpha - T{1} / 3;
    const T c = 1 / std::sqrt(9 * d);
    while (true) {
      const T z = normal<T>();
      const T t = 1 + c * z;
      if (t <= 0) { continue; }
      const T v = t * t * t;
      const T u = T{1} - next<T>();  // (0, 1], avoiding log(0).
      if (u < 1 - 0.0331 * z * z * z * z) { return d * v / beta; }
      if (std::log(u) < z * z / 2 + d * (1 - v + std::log(v))) { return d * v / beta; }
    }
  }

  /**
   * @brief Draw a random number from a beta distribution Beta(alpha, beta) as X / (X + Y) with
   * X ~ Gamma(alpha, 1) and Y ~ Gamma(beta, 1).
   */
  template <typename T>
  T beta(T alpha, T beta)
  {
    const T x = gamma(alpha, T{1});
    const T y = gamma(beta, T{1});
    if (x + y == 0) { return alpha / (alpha + beta); }  // both underflow when alpha, beta << 1
    return x / (x + y);
  }

  /**
   * @brief Draw the logarithm of a random number from a gamma distribution with shape @p alpha
   * and rate 1. Unlike log(gamma(alpha, 1)), it does not underflow when alpha << 1.
   */
  template <typename T>
  T log_gamma(T alpha)
  {
    if (alpha < 1) {
      // log Gamma(alpha) = log Gamma(alpha + 1) + log(U) / alpha
      T u = T{1} - next<T>();
      return std::log(gamma(alpha + 1, T{1})) + std::log(u) / alpha;
    }
    return std::log(gamma(alpha, T{1}));
  }

  /**
   * @brief Draw the logarithm of a random number from a beta distribution Beta(alpha, beta) as
   * log X - log(X + Y) with X ~ Gamma(alpha, 1) and Y ~ Gamma(beta, 1).
   */
  template <typename T>
  T log_beta(T alpha, T beta)
  {
    const T log_x   = log_gamma(alpha);
    const T log_y   = log_gamma(beta);
    const T log_max = log_x > log_y ? log_x : log_y;
    return log_x - log_max - std::log1p(std::exp(-std::abs(log_x - log_y)));
  }

 private:
  uint64_t state;
  uint64_t stream;
};
}  // namespace cuopt
