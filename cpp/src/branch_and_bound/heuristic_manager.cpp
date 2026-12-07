/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <branch_and_bound/branch_and_bound.hpp>
#include <branch_and_bound/heuristic_manager.hpp>
#include <mip_heuristics/mip_constants.hpp>

#define CONTROLLER_VERBOSE true
#if CONTROLLER_VERBOSE
#define DEBUG_CONTROLLER(...) settings.log.print_format(__VA_ARGS__);
#else
#define DEBUG_CONTROLLER(...)
#endif

namespace cuopt::mathematical_optimization::mip {

namespace {
template <typename i_t, typename f_t>
std::vector<search_strategy_t> get_heuristic_list(
  heuristic_phase_t phase,
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
  bool enable_farkas_diving)
{
  const mip_hyper_params_t<i_t, f_t>& params = settings.mip_hyper_params;

  std::vector<search_strategy_t> list;
  list.reserve(num_search_strategies);

  if (params.submip_rens != 0 && phase == HEURISTIC_FEASIBILITY_PHASE) {
    list.push_back(search_strategy_t::RENS);
  }

  if (params.submip_rins != 0 && phase == HEURISIC_IMPROVEMENT_PHASE) {
    list.push_back(search_strategy_t::RINS);
  }

  if (params.submip_mutation != 0 && phase == HEURISIC_IMPROVEMENT_PHASE &&
      !settings.inside_submip) {
    list.push_back(search_strategy_t::MUTATION);
  }

  if (params.diving_guided != 0 && phase == HEURISIC_IMPROVEMENT_PHASE) {
    list.push_back(search_strategy_t::GUIDED_DIVING);
  }

  if (params.diving_farkas != 0 && enable_farkas_diving) {
    list.push_back(search_strategy_t::FARKAS_DIVING);
  }

  if (params.diving_pseudocost != 0) { list.push_back(search_strategy_t::PSEUDOCOST_DIVING); }
  if (params.diving_line_search != 0) { list.push_back(search_strategy_t::LINE_SEARCH_DIVING); }
  if (params.diving_coefficient != 0) { list.push_back(search_strategy_t::COEFFICIENT_DIVING); }
  if (params.diving_vector_length != 0) { list.push_back(search_strategy_t::VECTOR_LENGTH_DIVING); }

  return list;
}
}  // namespace

template <typename i_t, typename f_t>
heuristic_manager_t<i_t, f_t>::heuristic_manager_t(
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
  f_t min_abs_obj_coeff,
  f_t max_abs_obj_coeff)
  : enable_farkas_diving_(settings.mip_hyper_params.diving_farkas != 0)
{
  reward_sum_on_success_.assign(num_search_strategies, 0);
  reward_sum_on_failure_.assign(num_search_strategies, 0);
  heuristic_cost_.assign(num_search_strategies, 0);
  heuristic_num_calls_.assign(num_search_strategies, 0);

  const mip_hyper_params_t<i_t, f_t>& params = settings.mip_hyper_params;
  if (params.diving_farkas != 0) {
    f_t obj_dyn;
    if (min_abs_obj_coeff < settings.zero_tol) {
      obj_dyn = max_abs_obj_coeff < settings.zero_tol ? 0 : std::numeric_limits<f_t>::infinity();
    } else {
      obj_dyn = std::log10(max_abs_obj_coeff / min_abs_obj_coeff);
    }

    if (obj_dyn < params.diving_farkas_obj_dynamism_tol) {
      enable_farkas_diving_ = false;
    } else {
      enable_farkas_diving_ = true;
    }
  }
}

template <typename i_t, typename f_t>
void heuristic_manager_t<i_t, f_t>::init(i_t num_workers, branch_and_bound_t<i_t, f_t>* bnb)
{
  worker_pool_.init(num_workers,
                    bnb->original_lp_,
                    bnb->Arow_,
                    bnb->var_types_,
                    bnb->symmetry_,
                    &bnb->probing_implied_bound_,
                    bnb->clique_table_.get(),
                    bnb->settings_,
                    bnb->pc_,
                    bnb->root_relax_soln_.x,
                    bnb->edge_norms_,
                    bnb->new_slacks_,
                    bnb->root_relax_work_estimate_,
                    bnb,
                    bnb->seed_generator_);

  submip_manager.resize_bnb_slots(num_workers);
}

template <typename i_t, typename f_t>
heuristic_result_t<f_t> heuristic_manager_t<i_t, f_t>::run_heuristic(
  const simplex::user_problem_t<i_t, f_t>& original_problem,
  simplex::simplex_solver_settings_t<i_t, f_t> settings,
  heuristic_worker_t<i_t, f_t>* worker,
  branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
  branch_and_bound_stats_t<i_t, f_t>& heuristic_stats)
{
  switch (worker->search_strategy) {
    // This will never happen since it is not present in the heuristic list,
    // keep the assert here just in case something goes wrong.
    case search_strategy_t::BEST_FIRST:
      assert(false && "best-first search is not an heuristic!");
      return {};

    // Diving heuristics
    case search_strategy_t::PSEUDOCOST_DIVING:
    case search_strategy_t::LINE_SEARCH_DIVING:
    case search_strategy_t::GUIDED_DIVING:
    case search_strategy_t::COEFFICIENT_DIVING:
    case search_strategy_t::FARKAS_DIVING:
    case search_strategy_t::VECTOR_LENGTH_DIVING:
      return worker->dive(settings, bnb_stats, heuristic_stats);

    // Sub-MIP heuristics. RINS/RENS start from the LP solution of the start node.
    case search_strategy_t::RINS:
    case search_strategy_t::RENS: {
      // Since we pick a node from the heap, it is still unsolved. RINS/RENS requires
      // the solution vector to create the neighborhood.
      heuristic_result_t<f_t> lp_result;
      if (!worker->solve_start_lp(settings, bnb_stats, heuristic_stats, lp_result)) {
        return lp_result;
      }

      // Reset the LP to the root, so it does not include the branching decisions and
      // bound propagations and implications.
      branch_and_bound_t<i_t, f_t>* bnb_ptr = worker->branch_and_bound_ptr;
      worker->reset_to_root(bnb_ptr->root_objective_, bnb_ptr->root_vstatus_);

      heuristic_result_t<f_t> result = recursive_submip(
        worker, bnb_stats, heuristic_stats, original_problem, submip_manager, settings);
      result.cost += lp_result.cost;
      result.elapsed_time += lp_result.elapsed_time;
      return result;
    }

    case search_strategy_t::MUTATION: {
      branch_and_bound_t<i_t, f_t>* bnb_ptr = worker->branch_and_bound_ptr;
      worker->reset_to_root(bnb_ptr->root_objective_, bnb_ptr->root_vstatus_);
      return recursive_submip(
        worker, bnb_stats, heuristic_stats, original_problem, submip_manager, settings);
    }
  }

  return {};
}

template <typename i_t, typename f_t>
std::optional<search_strategy_t> heuristic_manager_t<i_t, f_t>::select_heuristic(
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
  heuristic_phase_t phase,
  pcgenerator_t& rng)
{
  std::vector heuristic_list = get_heuristic_list(phase, settings, enable_farkas_diving_);
  if (heuristic_list.empty()) { return std::nullopt; }
  i_t total_calls = (total_calls_++);

  // Run each heuristic at least once
  if (total_calls < heuristic_list.size()) { return heuristic_list[total_calls]; }

  std::lock_guard lock(stats_mutex_);
  search_strategy_t best_strategy = search_strategy_t::COEFFICIENT_DIVING;
  f_t cost_prior                  = settings.mip_hyper_params.heuristic_cost_prior;
  f_t cost_count_prior            = settings.mip_hyper_params.heuristic_cost_count_prior;
  f_t reward_alpha_prior          = settings.mip_hyper_params.heuristic_reward_alpha_prior;
  f_t reward_beta_prior           = settings.mip_hyper_params.heuristic_reward_beta_prior;
  f_t best_score                  = -1;

  // Budgeted Thompson sampling
  for (search_strategy_t heuristic : heuristic_list) {
    i_t k         = static_cast<i_t>(heuristic);
    f_t cost_rate = rng.gamma(cost_count_prior + heuristic_num_calls_[k],
                              cost_count_prior * cost_prior + heuristic_cost_[k]);
    f_t reward    = rng.beta(reward_alpha_prior + reward_sum_on_success_[k],
                          reward_beta_prior + reward_sum_on_failure_[k]);
    f_t score     = reward * cost_rate;

    if (score > best_score) {
      best_score    = score;
      best_strategy = heuristic;
    }
  }

  DEBUG_CONTROLLER(
    "Selected {} with score {:.4e}\n", search_strategy_to_string(best_strategy), best_score);

  return best_strategy;
}

template <typename i_t, typename f_t>
void heuristic_manager_t<i_t, f_t>::check_heuristic_phase(
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
  const simplex::mip_solution_t<i_t, f_t>& incumbent,
  omp_mutex_t& incumbent_mutex)
{
  incumbent_mutex.lock();
  bool has_incumbent = incumbent.has_incumbent;
  incumbent_mutex.unlock();

  // Switch from the feasibility phase to the improvement phase. Reset the values from the
  // previous phase.
  if (has_incumbent && phase_ == HEURISTIC_FEASIBILITY_PHASE) {
    std::lock_guard lock(stats_mutex_);
    if (phase_ != HEURISTIC_FEASIBILITY_PHASE) { return; }

#if CONTROLLER_VERBOSE
    std::vector heuristic_list = get_heuristic_list(phase_, settings, enable_farkas_diving_);

    DEBUG_CONTROLLER("Switching from feasibility to improvement phase. calls={}\n",
                     total_calls_.load(std::memory_order::relaxed))
    DEBUG_CONTROLLER("{:<22} | {:>8} | {:>8} | {:>8} | {:>10} | {:>11} | {:>11}\n",
                     "Heuristic",
                     "Calls",
                     "Success",
                     "Failure",
                     "Cost",
                     "Mean reward",
                     "Reward/cost")
    DEBUG_CONTROLLER("{:-<22}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<10}-+-{:-<11}-+-{:-<11}\n",
                     "",
                     "",
                     "",
                     "",
                     "",
                     "",
                     "")
    for (search_strategy_t h : heuristic_list) {
      i_t k = static_cast<i_t>(h);
      DEBUG_CONTROLLER(
        "{:<22} | {:8.2f} | {:8.2f} | {:8.2f} | {:10.4e} | {:11.4f} | {:11.4e}\n",
        search_strategy_to_string(h),
        heuristic_num_calls_[k],
        reward_sum_on_success_[k],
        reward_sum_on_failure_[k],
        heuristic_cost_[k],
        heuristic_num_calls_[k] > 0 ? reward_sum_on_success_[k] / heuristic_num_calls_[k] : 0.0,
        heuristic_cost_[k] > 0 ? reward_sum_on_success_[k] / heuristic_cost_[k] : 0.0)
    }
#endif

    std::fill(heuristic_num_calls_.begin(), heuristic_num_calls_.end(), 0);
    std::fill(heuristic_cost_.begin(), heuristic_cost_.end(), 0);
    std::fill(reward_sum_on_success_.begin(), reward_sum_on_success_.end(), 0);
    std::fill(reward_sum_on_failure_.begin(), reward_sum_on_failure_.end(), 0);
    total_calls_ = 0;
    phase_       = HEURISIC_IMPROVEMENT_PHASE;
  }
}

template <typename i_t, typename f_t>
void heuristic_manager_t<i_t, f_t>::launch_heuristic_on_node(
  bfs_worker_t<i_t, f_t>* bfs_worker,
  const simplex::user_problem_t<i_t, f_t>& original_problem,
  const simplex::mip_solution_t<i_t, f_t>& incumbent,
  omp_mutex_t& incumbent_mutex,
  simplex::simplex_solver_settings_t<i_t, f_t> settings,
  branch_and_bound_stats_t<i_t, f_t>& bnb_stats,
  branch_and_bound_stats_t<i_t, f_t>& heuristic_stats)
{
  int64_t bnb_iters       = bnb_stats.total_simplex_iters;
  int64_t heuristic_iters = heuristic_stats.total_simplex_iters;
  f_t heuristic_ratio     = settings.mip_hyper_params.submip_heuristic_ratio;
  if (settings.inside_submip && heuristic_iters > heuristic_ratio * (bnb_iters + heuristic_iters)) {
    return;
  }

  if (bfs_worker->node_queue.diving_queue_size() == 0) { return; }

  heuristic_worker_t<i_t, f_t>* worker = worker_pool_.pop_idle_worker();
  if (!worker) return;

  branch_and_bound_t<i_t, f_t>* bnb_ptr = worker->branch_and_bound_ptr;
  if (bnb_ptr->has_solver_stopped()) {
    worker_pool_.return_worker_to_pool(worker);
    return;
  }

  check_heuristic_phase(settings, incumbent, incumbent_mutex);

  heuristic_phase_t phase                    = phase_;
  std::optional<search_strategy_t> heuristic = select_heuristic(settings, phase, worker->rng);
  if (!heuristic) {
    worker_pool_.return_worker_to_pool(worker);
    return;
  }
  worker->search_strategy = *heuristic;

  // Mutation starts from the root and does not need a node from the queue.
  if (worker->search_strategy != search_strategy_t::MUTATION) {
    bool success =
      bfs_worker->node_queue.diving_init(worker->start_node, worker->domain_propagation);
    if (!success) {
      worker_pool_.return_worker_to_pool(worker);
      return;
    }

    if (bnb_ptr->get_upper_bound() < worker->start_node.lower_bound) {
      worker_pool_.return_worker_to_pool(worker);
      return;
    }
  }

  worker->set_active();
  worker->start_gap = bnb_ptr->get_upper_bound() - bnb_ptr->get_lower_bound();
  if (!settings.concurrent_halt) settings.concurrent_halt = bnb_ptr->get_node_halt_flag();

  if (worker->search_strategy == search_strategy_t::GUIDED_DIVING ||
      worker->search_strategy == search_strategy_t::RINS ||
      worker->search_strategy == search_strategy_t::MUTATION) {
    incumbent_mutex.lock();
    worker->current_incumbent = incumbent.x;
    incumbent_mutex.unlock();
    assert(!incumbent.x.empty() && "RINS/MUTATION/GUIDED_DIVING needs a valid incumbent!");
  }

  if (settings.inside_submip) {
    heuristic_result_t<f_t> result =
      run_heuristic(original_problem, settings, worker, bnb_stats, heuristic_stats);
    result.phase = phase;
    update_stats(worker, result, settings);
    worker_pool_.return_worker_to_pool(worker);

  } else {
#pragma omp task affinity(*worker) priority(CUOPT_DEFAULT_TASK_PRIORITY) default(none) \
  firstprivate(worker, phase, settings) shared(original_problem, bnb_stats, heuristic_stats)
    {
      heuristic_result_t<f_t> result =
        run_heuristic(original_problem, settings, worker, bnb_stats, heuristic_stats);
      result.phase = phase;
      update_stats(worker, result, settings);
      worker_pool_.return_worker_to_pool(worker);
    }
  }
}

template <typename i_t, typename f_t>
void heuristic_manager_t<i_t, f_t>::update_stats(
  const heuristic_worker_t<i_t, f_t>* worker,
  const heuristic_result_t<f_t>& result,
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings)
{
  std::lock_guard lock(stats_mutex_);
  if (result.phase != phase_) return;

  DEBUG_CONTROLLER("{}: success={}, reward={:.4f}, cost={:.4e}, time={:.2f}s, phase={}\n",
                   search_strategy_to_string(worker->search_strategy),
                   result.success,
                   result.reward,
                   result.cost,
                   result.elapsed_time,
                   phase_ == HEURISTIC_FEASIBILITY_PHASE ? "feasibility" : "improvement")

  std::vector heuristic_list = get_heuristic_list(phase_, settings, enable_farkas_diving_);

  for (auto h : heuristic_list) {
    i_t k = static_cast<i_t>(h);
    reward_sum_on_success_[k] *= settings.mip_hyper_params.heuristic_observation_decay;
    reward_sum_on_failure_[k] *= settings.mip_hyper_params.heuristic_observation_decay;
    heuristic_cost_[k] *= settings.mip_hyper_params.heuristic_observation_decay;
    heuristic_num_calls_[k] *= settings.mip_hyper_params.heuristic_observation_decay;

    if (h == worker->search_strategy) {
      reward_sum_on_success_[k] += result.reward;
      reward_sum_on_failure_[k] += (1 - result.reward);
      heuristic_cost_[k] += result.cost;
      ++heuristic_num_calls_[k];
    }
  }
}

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE
template class heuristic_manager_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::mip
