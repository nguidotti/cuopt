/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuda/stream>
#include <cuopt/mathematical_optimization/mip/solver_settings.hpp>
#include <cuopt/mathematical_optimization/mip/solver_solution.hpp>
#include <cuopt/mathematical_optimization/optimization_problem.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::mip {

/**
 * @brief Record of a semi-continuous reformulation, used to translate assignments between the
 * original space (as seen by the user and the callbacks) and the reformulated space (original
 * variables followed by the appended auxiliary binaries).
 */
template <typename i_t, typename f_t>
struct semi_continuous_t {
  // Appends the auxiliary binaries implied by an original-space assignment.
  void append_auxiliaries(std::vector<f_t>& assignment,
                          typename mip_solver_settings_t<i_t, f_t>::tolerances_t tolerances) const;

  // Drops the auxiliary binaries from a reformulated-space assignment.
  void strip_auxiliaries(std::vector<f_t>& assignment) const;

  // Drops the auxiliary binaries from sol. Returns an error solution when a feasible solution
  // has a semi-continuous variable at the fallback big-M upper bound.
  std::optional<mip_solution_t<i_t, f_t>> postprocess(
    mip_solution_t<i_t, f_t>& sol,
    const mip_solver_settings_t<i_t, f_t>& settings,
    cuda::stream_ref stream) const;

  i_t original_num_variables{0};
  std::vector<std::string> original_variable_names;
  // Entry i is 1 when original variable i uses settings.semi_continuous_big_m as its upper bound.
  std::vector<uint8_t> used_fallback_big_m;
  // Entry k is the semi-continuous variable that produced appended binary k.
  std::vector<i_t> binary_to_original;
};

/**
 * @brief Reformulate semi-continuous variables in-place inside the MIP solver.
 *
 * A semi-continuous variable x satisfies: x = 0  OR  L <= x <= U  (0 < L <= U).
 * Reformulation adds a binary variable b and two linking constraints when needed.
 * Added binaries are appended at the end of the variable arrays, and their linking
 * constraints are appended at the end of the CSR row arrays in the same order.
 *   x - L * b >= 0      (forces x >= L when b=1; allows x=0 when b=0)
 *   x - U * b <= 0      (forces x <= U when b=1; forces x=0 when b=0)
 *   b in {0, 1},  x in [0, U]
 *
 * Deterministic CPU bounds strengthening is seeded only from SC variables to derive tight upper
 * bounds for SC variables that have infinite original upper bounds. If strengthening cannot
 * derive a finite bound, settings.semi_continuous_big_m is used as a fallback.
 *
 * The initial solutions in settings are expanded with the auxiliary binaries, and the returned
 * record is stored in settings for the solution callbacks.
 *
 * This must be called before problem_t construction and Papilo presolve.
 *
 * @returns the reformulation record, or nullptr if there were no semi-continuous variables.
 */
template <typename i_t, typename f_t>
std::shared_ptr<const semi_continuous_t<i_t, f_t>> reformulate_semi_continuous(
  optimization_problem_t<i_t, f_t>& op_problem, mip_solver_settings_t<i_t, f_t>& settings);

}  // namespace cuopt::mathematical_optimization::mip
