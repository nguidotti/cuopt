/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <branch_and_bound/pseudo_costs.hpp>
#include <branch_and_bound/worker.hpp>
#include <branch_and_bound/worker_pool.hpp>

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
struct heuristic_result_t {
  int64_t id            = 0;
  bool success          = false;
  f_t closed_gap        = 0;
  f_t pseudocost_update = 0;
  f_t cost              = 0;
  f_t elapsed_time      = 0;
  i_t explored_nodes    = 0;
};

template <typename i_t, typename f_t>
class heuristic_worker_t : public branch_and_bound_worker_t<i_t, f_t> {
 public:
  using Base = branch_and_bound_worker_t<i_t, f_t>;

  heuristic_worker_t(i_t worker_id,
                     const simplex::lp_problem_t<i_t, f_t>& original_lp,
                     const csr_matrix_t<i_t, f_t>& Arow,
                     const std::vector<simplex::variable_type_t>& var_type,
                     const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                     pseudo_costs_t<i_t, f_t>& pc,
                     const std::vector<f_t>& root_solution,
                     const std::vector<f_t>& root_edge_norm,
                     const std::vector<i_t>& new_slacks,
                     branch_and_bound_t<i_t, f_t>* branch_and_bound_ptr,
                     splitmix64_t& seed_gen)
    : Base(worker_id,
           original_lp,
           Arow,
           var_type,
           settings,
           pc,
           root_solution,
           root_edge_norm,
           new_slacks,
           branch_and_bound_ptr,
           seed_gen)
  {
    this->search_strategy = search_strategy_t::COEFFICIENT_DIVING;
  }

  // Set this node inactive
  void cleanup()
  {
    if (!this->is_active.load(std::memory_order::relaxed)) { return; }
    this->is_active = false;
    this->domain_propagation.clear();
  }

  // Reset the bounds and basis to the root LP, dropping any branching or fixing from a previous
  // run.
  void reset_to_root(f_t root_objective,
                     const std::vector<simplex::variable_status_t>& root_vstatus)
  {
    this->domain_propagation.clear();
    start_node               = mip_node_t<i_t, f_t>(root_objective, root_vstatus);
    this->leaf_vstatus       = root_vstatus;
    this->leaf_problem.lower = this->root_lp.lower;
    this->leaf_problem.upper = this->root_lp.upper;
  }

  heuristic_result_t<i_t, f_t> dive(const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                                    const branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                                    branch_and_bound_stats_t<i_t, f_t>& heuristic_stats);

  // Solve the LP relaxation of the start node. Returns true if the solution is fractional.
  bool solve_start_lp(const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                      const branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
                      branch_and_bound_stats_t<i_t, f_t>& heuristic_stats,
                      heuristic_result_t<i_t, f_t>& result);

  // Classify the node after solving its LP relaxation. HAS_CHILDREN means the node is fractional
  // and within the cutoff; the caller is responsible for branching.
  node_status_t classify_node(mip_node_t<i_t, f_t>* node_ptr,
                              simplex::dual_status_t lp_status,
                              f_t upper_bound,
                              const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                              std::vector<i_t>& fractional,
                              f_t& leaf_obj,
                              f_t& pseudocost_update_mean,
                              i_t& pseudocost_update_count);

  branch_variable_t<i_t> select_branch_variable(
    const std::vector<i_t>& fractional,
    const simplex::simplex_solver_settings_t<i_t, f_t>& settings);

  mip_node_t<i_t, f_t> start_node;

  // Gap (upper - lower bound) when the heuristic was launched. Denominator of the reward.
  f_t start_gap = std::numeric_limits<f_t>::infinity();
};

template <typename i_t, typename f_t>
using heuristic_worker_pool_t = worker_pool_t<heuristic_worker_t<i_t, f_t>>;

}  // namespace cuopt::mathematical_optimization::mip
