/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <branch_and_bound/diving_heuristics.hpp>
#include <branch_and_bound/heuristic_worker.hpp>

#include <cassert>
#include <vector>

namespace cuopt::mathematical_optimization::mip {

struct submip_stats_t {
  omp_atomic_t<int> total_success             = 0;
  omp_atomic_t<double> success_fixrate_sum    = 0;
  omp_atomic_t<int> total_infeasible          = 0;
  omp_atomic_t<double> infeasible_fixrate_sum = 0;
  omp_atomic_t<int> total_calls               = 0;
  omp_atomic_t<int> total_empty               = 0;

  void save_success(double fixrate)
  {
    ++total_success;
    success_fixrate_sum += fixrate;
  }

  void save_infeasible(double fixrate)
  {
    ++total_infeasible;
    infeasible_fixrate_sum += fixrate;
  }

  void save_empty() { ++total_empty; }
  double average_infeasible_fixrate() const { return infeasible_fixrate_sum / total_infeasible; }
  double average_success_fixrate() const { return success_fixrate_sum / total_success; }
};

template <typename i_t, typename f_t>
struct submip_manager_t {
  submip_stats_t rins_stats_;
  submip_stats_t rens_stats_;
  submip_stats_t mutation_stats_;

  // Sub-MIP solvers currently running, one slot per worker.
  std::vector<branch_and_bound_t<i_t, f_t>*> child_bnb_;
  omp_mutex_t child_bnb_mutex_;

  submip_stats_t& get_stats(search_strategy_t strategy)
  {
    if (strategy == search_strategy_t::RINS) { return rins_stats_; }
    if (strategy == search_strategy_t::RENS) { return rens_stats_; }
    assert(strategy == search_strategy_t::MUTATION && "Invalid sub-MIP heuristic");
    return mutation_stats_;
  }

  void resize_bnb_slots(i_t num_slots)
  {
    std::lock_guard lock(child_bnb_mutex_);
    child_bnb_.assign(num_slots, nullptr);
  }

  void halt_submip()
  {
    std::lock_guard lock(child_bnb_mutex_);
    for (branch_and_bound_t<i_t, f_t>* child_bnb : child_bnb_) {
      if (child_bnb) { child_bnb->halt_solver(); }
    }
  }
};

template <typename i_t, typename f_t>
heuristic_result_t<f_t> solve_submip(heuristic_worker_t<i_t, f_t>* worker,
                                     branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                                     branch_and_bound_stats_t<i_t, f_t>& heuristic_stats,
                                     const simplex::user_problem_t<i_t, f_t>& original_problem,
                                     submip_manager_t<i_t, f_t>& submip_manager,
                                     f_t fixrate,
                                     int64_t simplex_iter_used,
                                     double start_time,
                                     simplex::simplex_solver_settings_t<i_t, f_t> settings);

template <typename i_t, typename f_t>
heuristic_result_t<f_t> mutation(heuristic_worker_t<i_t, f_t>* worker,
                                 branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                                 branch_and_bound_stats_t<i_t, f_t>& heuristic_stats,
                                 const simplex::user_problem_t<i_t, f_t>& original_problem,
                                 submip_manager_t<i_t, f_t>& submip_manager,
                                 simplex::simplex_solver_settings_t<i_t, f_t> settings);

template <typename i_t, typename f_t>
heuristic_result_t<f_t> rins(heuristic_worker_t<i_t, f_t>* worker,
                             branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                             branch_and_bound_stats_t<i_t, f_t>& heuristic_stats,
                             const simplex::user_problem_t<i_t, f_t>& original_problem,
                             submip_manager_t<i_t, f_t>& submip_manager,
                             simplex::simplex_solver_settings_t<i_t, f_t> settings);

template <typename i_t, typename f_t>
heuristic_result_t<f_t> rens(heuristic_worker_t<i_t, f_t>* worker,
                             branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                             branch_and_bound_stats_t<i_t, f_t>& heuristic_stats,
                             const simplex::user_problem_t<i_t, f_t>& original_problem,
                             submip_manager_t<i_t, f_t>& submip_manager,
                             simplex::simplex_solver_settings_t<i_t, f_t> settings);

template <typename i_t, typename f_t>
heuristic_result_t<f_t> recursive_submip(heuristic_worker_t<i_t, f_t>* worker,
                                         branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                                         branch_and_bound_stats_t<i_t, f_t>& heuristic_stats,
                                         const simplex::user_problem_t<i_t, f_t>& original_problem,
                                         submip_manager_t<i_t, f_t>& submip_manager,
                                         simplex::simplex_solver_settings_t<i_t, f_t> settings)
{
  if (worker->search_strategy == search_strategy_t::RINS) {
    return rins(worker, bnb_stats, heuristic_stats, original_problem, submip_manager, settings);
  } else if (worker->search_strategy == search_strategy_t::RENS) {
    return rens(worker, bnb_stats, heuristic_stats, original_problem, submip_manager, settings);
  } else if (worker->search_strategy == search_strategy_t::MUTATION) {
    return mutation(worker, bnb_stats, heuristic_stats, original_problem, submip_manager, settings);
  }
  assert(false && "Incorrect submip type!");
  return {};
}

}  // namespace cuopt::mathematical_optimization::mip
