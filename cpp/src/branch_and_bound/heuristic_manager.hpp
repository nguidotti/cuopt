/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <branch_and_bound/diving_heuristics.hpp>
#include <branch_and_bound/heuristic_worker.hpp>
#include <branch_and_bound/lns.cuh>

#include <optional>

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
class heuristic_manager_t {
 public:
  explicit heuristic_manager_t(const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                               f_t min_abs_obj_coeff,
                               f_t max_abs_obj_coeff);

  void launch_heuristic_on_node(bfs_worker_t<i_t, f_t>* bfs_worker,
                                const simplex::user_problem_t<i_t, f_t>& original_problem,
                                const simplex::mip_solution_t<i_t, f_t>& incumbent,
                                omp_mutex_t& incumbent_mutex,
                                simplex::simplex_solver_settings_t<i_t, f_t> settings,
                                branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                                branch_and_bound_stats_t<i_t, f_t>& heuristic_stats);

  // Create the worker pool from the final root LP. Must be called after the root node is solved.
  void init(i_t num_workers, branch_and_bound_t<i_t, f_t>* bnb);

  submip_manager_t<i_t, f_t> submip_manager;

 private:
  heuristic_worker_pool_t<i_t, f_t> worker_pool_;

  omp_atomic_t<heuristic_phase_t> phase_ = HEURISTIC_FEASIBILITY_PHASE;
  omp_mutex_t stats_mutex_;
  std::vector<f_t> reward_sum_on_success_;
  std::vector<f_t> reward_sum_on_failure_;
  std::vector<f_t> heuristic_cost_;
  std::vector<f_t> heuristic_num_calls_;

  omp_atomic_t<i_t> total_calls_ = 0;

  // Enable farkas diving
  bool enable_farkas_diving_ = false;

  heuristic_result_t<f_t> run_heuristic(const simplex::user_problem_t<i_t, f_t>& original_problem,
                                        simplex::simplex_solver_settings_t<i_t, f_t> settings,
                                        heuristic_worker_t<i_t, f_t>* worker,
                                        branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                                        branch_and_bound_stats_t<i_t, f_t>& heuristic_stats);

  // Returns std::nullopt if no heuristic is enabled in this phase.
  std::optional<search_strategy_t> select_heuristic(
    const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
    heuristic_phase_t phase,
    pcgenerator_t& rng);
  void check_heuristic_phase(const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                             const simplex::mip_solution_t<i_t, f_t>& incumbent,
                             omp_mutex_t& incumbent_mutex);

  void update_stats(const heuristic_worker_t<i_t, f_t>* worker,
                    const heuristic_result_t<f_t>& result,
                    const simplex::simplex_solver_settings_t<i_t, f_t>& settings);
};

}  // namespace cuopt::mathematical_optimization::mip
