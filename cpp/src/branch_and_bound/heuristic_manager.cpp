/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <branch_and_bound/branch_and_bound.hpp>
#include <branch_and_bound/heuristic_manager.hpp>
#include <mip_heuristics/mip_constants.hpp>

#include <cmath>

#define CONTROLLER_VERBOSE false
#if CONTROLLER_VERBOSE
#define DEBUG_CONTROLLER(...) settings.log.print_format("[Controller] " __VA_ARGS__);
#else
#define DEBUG_CONTROLLER(...)
#endif

namespace cuopt::mathematical_optimization::mip {

namespace {
template <typename i_t, typename f_t>
std::vector<search_strategy_t> get_heuristic_list(
  bool has_incumbent,
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
  bool enable_farkas_diving)
{
  const mip_hyper_params_t<i_t, f_t>& params = settings.mip_hyper_params;

  std::vector<search_strategy_t> list;
  list.reserve(num_search_strategies);

  if (params.submip_rens != 0 && !has_incumbent) { list.push_back(search_strategy_t::RENS); }
  if (params.submip_rins != 0 && has_incumbent) { list.push_back(search_strategy_t::RINS); }

  if (params.submip_mutation != 0 && has_incumbent && !settings.inside_submip) {
    list.push_back(search_strategy_t::MUTATION);
  }

  if (params.diving_guided != 0 && has_incumbent) {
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
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings)
{
  reward_sum_on_success_.assign(num_search_strategies, 0);
  reward_sum_on_failure_.assign(num_search_strategies, 0);
  heuristic_num_launched_.assign(num_search_strategies, 0);
  heuristic_total_cost_.assign(num_search_strategies, 0);
  heuristic_total_runs_.assign(num_search_strategies, 0);
}

template <typename i_t, typename f_t>
void heuristic_manager_t<i_t, f_t>::init(i_t num_workers, branch_and_bound_t<i_t, f_t>* bnb)
{
  // Same objective dynamism gate as the root heuristics.
  const simplex::lp_problem_t<i_t, f_t>& lp                    = bnb->original_lp_;
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings = bnb->settings_;
  enable_farkas_diving_                                        = false;
  if (settings.mip_hyper_params.diving_farkas != 0) {
    f_t obj_dyn;
    if (lp.min_abs_obj_coeff < settings.zero_tol) {
      obj_dyn = lp.max_abs_obj_coeff < settings.zero_tol ? 0 : std::numeric_limits<f_t>::infinity();
    } else {
      obj_dyn = std::log10(lp.max_abs_obj_coeff / lp.min_abs_obj_coeff);
    }
    enable_farkas_diving_ = obj_dyn >= settings.mip_hyper_params.diving_farkas_obj_dynamism_tol;
  }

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
heuristic_result_t<i_t, f_t> heuristic_manager_t<i_t, f_t>::run_heuristic(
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
      heuristic_result_t<i_t, f_t> lp_result;
      if (!worker->solve_start_lp(settings, bnb_stats, heuristic_stats, lp_result)) {
        return lp_result;
      }

      // Reset the LP to the root, so it does not include the branching decisions and
      // bound propagations and implications.
      branch_and_bound_t<i_t, f_t>* bnb_ptr = worker->branch_and_bound_ptr;
      worker->reset_to_root(bnb_ptr->root_objective_, bnb_ptr->root_vstatus_);

      heuristic_result_t<i_t, f_t> result = recursive_submip(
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
search_strategy_t heuristic_manager_t<i_t, f_t>::select_heuristic(
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
  bool has_incumbent,
  pcgenerator_t& rng)
{
  std::vector heuristic_list = get_heuristic_list(has_incumbent, settings, enable_farkas_diving_);
  assert(!heuristic_list.empty());

  std::lock_guard lock(stats_mutex_);

  search_strategy_t best_heuristic = heuristic_list.front();
  search_strategy_t least_launched = heuristic_list.front();
  f_t best_score                   = -std::numeric_limits<f_t>::infinity();

  // Budgeted Thompson sampling
  for (search_strategy_t heuristic : heuristic_list) {
    i_t k = static_cast<i_t>(heuristic);

    if (heuristic_num_launched_[k] == 0) {
      best_heuristic = heuristic;
      best_score     = std::numeric_limits<f_t>::infinity();
      break;
    }

    if (heuristic_total_runs_[k] == 0) {
      if (heuristic_num_launched_[k] < heuristic_num_launched_[static_cast<i_t>(least_launched)]) {
        least_launched = heuristic;
      }
      continue;
    }

    // The reward uses the Jeffreys prior Beta(1/2, 1/2).
    f_t avg_cost   = std::max<f_t>(heuristic_total_cost_[k] / heuristic_total_runs_[k], 1);
    f_t alpha      = 0.5 + reward_sum_on_success_[k];
    f_t beta       = 0.5 + reward_sum_on_failure_[k];
    f_t log_reward = rng.log_beta(alpha, beta);
    f_t score      = log_reward - std::log(avg_cost);

    if (score > best_score) {
      best_score     = score;
      best_heuristic = heuristic;
    }
  }

  if (best_score == -std::numeric_limits<f_t>::infinity()) { best_heuristic = least_launched; }
  ++heuristic_num_launched_[static_cast<i_t>(best_heuristic)];
  return best_heuristic;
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

  incumbent_mutex.lock();
  bool has_incumbent = incumbent.has_incumbent;
  incumbent_mutex.unlock();

  search_strategy_t heuristic = select_heuristic(settings, has_incumbent, worker->rng);
  worker->search_strategy     = heuristic;
  i_t id                      = (++total_calls_);

  DEBUG_CONTROLLER("{}: Selected heuristic {} for worker {}\n",
                   id,
                   search_strategy_to_string(heuristic),
                   worker->worker_id);

  // Mutation starts from the root and does not need a node from the queue.
  if (heuristic != search_strategy_t::MUTATION) {
    bool success =
      bfs_worker->node_queue.diving_init(worker->start_node, worker->domain_propagation);
    if (!success) {
      DEBUG_CONTROLLER("{}: not launched, no node in the diving queue\n", id)
      stats_mutex_.lock();
      --heuristic_num_launched_[static_cast<i_t>(heuristic)];
      stats_mutex_.unlock();
      worker_pool_.return_worker_to_pool(worker);
      return;
    }

    if (bnb_ptr->get_upper_bound() < worker->start_node.lower_bound) {
      DEBUG_CONTROLLER("{}: not launched, start node is cut off\n", id)
      stats_mutex_.lock();
      --heuristic_num_launched_[static_cast<i_t>(heuristic)];
      stats_mutex_.unlock();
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
    heuristic_result_t<i_t, f_t> result =
      run_heuristic(original_problem, settings, worker, bnb_stats, heuristic_stats);
    result.id = id;
    update_stats(worker, result, settings);
    worker_pool_.return_worker_to_pool(worker);

  } else {
#pragma omp task affinity(*worker) priority(CUOPT_DEFAULT_TASK_PRIORITY) default(none) \
  firstprivate(worker, settings, id) shared(original_problem, bnb_stats, heuristic_stats)
    {
      heuristic_result_t<i_t, f_t> result =
        run_heuristic(original_problem, settings, worker, bnb_stats, heuristic_stats);
      result.id = id;
      update_stats(worker, result, settings);
      worker_pool_.return_worker_to_pool(worker);
    }
  }
}

template <typename i_t, typename f_t>
void heuristic_manager_t<i_t, f_t>::update_stats(
  const heuristic_worker_t<i_t, f_t>* worker,
  const heuristic_result_t<i_t, f_t>& result,
  const simplex::simplex_solver_settings_t<i_t, f_t>& settings)
{
  std::lock_guard lock(stats_mutex_);

  const mip_hyper_params_t<i_t, f_t>& params = settings.mip_hyper_params;

  i_t k = static_cast<i_t>(worker->search_strategy.load(std::memory_order_relaxed));
  heuristic_total_cost_[k] += result.cost;
  heuristic_total_runs_[k] += 1;

  // Decay by the work of this run relative to an average run of the costliest heuristic
  f_t max_avg_cost = 0;
  for (i_t j = 0; j < heuristic_total_runs_.size(); ++j) {
    if (heuristic_total_runs_[j] > 0) {
      max_avg_cost = std::max(max_avg_cost, heuristic_total_cost_[j] / heuristic_total_runs_[j]);
    }
  }
  f_t work  = max_avg_cost > 0 ? std::min<f_t>(result.cost / max_avg_cost, 1) : 1;
  f_t decay = std::pow(params.heuristic_observation_decay, work);
  for (i_t j = 0; j < reward_sum_on_success_.size(); ++j) {
    reward_sum_on_success_[j] *= decay;
    reward_sum_on_failure_[j] *= decay;
  }

  f_t reward_sol = result.success ? params.heuristic_reward_sol_weight : 0;
  f_t reward_gap = params.heuristic_reward_gap_weight * std::clamp<f_t>(result.closed_gap, 0, 1);
  max_pseudocost_update_sum_ = std::max(max_pseudocost_update_sum_, result.pseudocost_update_sum);
  f_t reward_tree =
    params.heuristic_reward_tree_weight * result.pseudocost_update_sum / max_pseudocost_update_sum_;
  f_t reward = reward_sol + reward_gap + reward_tree;
  reward_sum_on_success_[k] += reward;
  reward_sum_on_failure_[k] += 1 - reward;

  DEBUG_CONTROLLER(
    "{}: heuristic={}, reward_sol={:.4g}, reward_gap={:.4g}, reward_tree={:.4g}, reward={:.4g}, "
    "pseudocost_update_sum={:.4g}, max_pseudocost_update_sum={:.4g}, cost={:.4g}, "
    "nodes_explored={}, start_gap={:.4g}, time={:.2f}s\n",
    result.id,
    search_strategy_to_string(worker->search_strategy),
    reward_sol,
    reward_gap,
    reward_tree,
    reward,
    result.pseudocost_update_sum,
    max_pseudocost_update_sum_,
    result.cost,
    result.explored_nodes,
    worker->start_gap,
    result.elapsed_time)

#if CONTROLLER_VERBOSE
  for (i_t i = 0; i < reward_sum_on_success_.size(); ++i) {
    DEBUG_CONTROLLER(
      "{}: reward_sum_on_success={:.4g}, reward_sum_on_failure={:.4g}, cost={:.4g}, "
      "num_calls={:.4g}",
      i,
      reward_sum_on_success_[i],
      reward_sum_on_failure_[i],
      heuristic_total_cost_[i],
      heuristic_total_runs_[i]);
  }
#endif
}

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE
template class heuristic_manager_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::mip
