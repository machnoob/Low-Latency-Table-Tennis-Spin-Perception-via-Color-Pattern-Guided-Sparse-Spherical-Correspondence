#include "assga/assga.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace method::assga {
namespace {
using Clock = std::chrono::steady_clock;
constexpr double kForbidden = -1e12;
constexpr double kPi = 3.14159265358979323846;
struct Edge { int node; double weight; };
using Graph = std::vector<std::vector<Edge>>;

struct CliqueSelection {
  std::vector<std::vector<int>> selected;
  int enumerated = 0;
  int eligible = 0;
};

// Enumerate all maximal cliques with pivoted Bron--Kerbosch; for each node,
// retain its greatest edge-weight-sum clique and deduplicate the winners.
CliqueSelection select_maximal_cliques(const Graph& graph, int minimum) {
  const int count = static_cast<int>(graph.size());
  std::vector<std::set<int>> neighbors(count);
  std::vector<std::vector<double>> weights(count, std::vector<double>(count, 0.0));
  for (int a = 0; a < count; ++a) for (const auto& edge : graph[a]) {
    neighbors[a].insert(edge.node);
    weights[a][edge.node] = edge.weight;
  }
  CliqueSelection result;
  std::vector<std::vector<int>> winners(count);
  std::vector<double> best_weight(count, -std::numeric_limits<double>::infinity());
  std::vector<char> has_winner(count, false);
  auto intersection = [](const std::set<int>& lhs, const std::set<int>& rhs) {
    std::set<int> out;
    std::set_intersection(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
                          std::inserter(out, out.end()));
    return out;
  };
  std::function<void(std::vector<int>&, std::set<int>, std::set<int>)> visit;
  visit = [&](std::vector<int>& clique, std::set<int> possible, std::set<int> excluded) {
    if (possible.empty() && excluded.empty()) {
      ++result.enumerated;
      if (static_cast<int>(clique.size()) < minimum) return;
      ++result.eligible;
      std::vector<int> nodes = clique;
      std::sort(nodes.begin(), nodes.end());
      double weight = 0.0;
      for (int a = 0; a < static_cast<int>(nodes.size()); ++a)
        for (int b = a + 1; b < static_cast<int>(nodes.size()); ++b)
          weight += weights[nodes[a]][nodes[b]];
      for (int node : nodes) {
        if (!has_winner[node] || weight > best_weight[node] ||
            (weight == best_weight[node] && nodes < winners[node])) {
          has_winner[node] = true;
          best_weight[node] = weight;
          winners[node] = nodes;
        }
      }
      return;
    }
    std::set<int> union_nodes = possible;
    union_nodes.insert(excluded.begin(), excluded.end());
    int pivot = -1, pivot_count = -1;
    for (int node : union_nodes) {
      const int overlap = static_cast<int>(intersection(possible, neighbors[node]).size());
      if (overlap > pivot_count) { pivot = node; pivot_count = overlap; }
    }
    std::vector<int> candidates;
    for (int node : possible)
      if (pivot < 0 || !neighbors[pivot].count(node)) candidates.push_back(node);
    for (int node : candidates) {
      clique.push_back(node);
      visit(clique, intersection(possible, neighbors[node]), intersection(excluded, neighbors[node]));
      clique.pop_back();
      possible.erase(node);
      excluded.insert(node);
    }
  };
  std::set<int> possible;
  for (int node = 0; node < count; ++node) possible.insert(node);
  std::vector<int> clique;
  visit(clique, possible, {});
  std::map<std::vector<int>, double> unique;
  for (int node = 0; node < count; ++node)
    if (has_winner[node]) unique[winners[node]] = best_weight[node];
  std::vector<std::pair<std::vector<int>, double>> ranked(unique.begin(), unique.end());
  std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
    return a.second == b.second ? a.first < b.first : a.second > b.second;
  });
  for (const auto& item : ranked) result.selected.push_back(item.first);
  return result;
}

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::vector<int> hungarian_min(const Eigen::MatrixXd& cost) {
  const int n = cost.rows(), m = cost.cols();
  if (n > m) throw std::invalid_argument("Hungarian requires rows <= columns");
  std::vector<double> u(n + 1), v(m + 1);
  std::vector<int> p(m + 1), way(m + 1);
  for (int i = 1; i <= n; ++i) {
    p[0] = i; int j0 = 0;
    std::vector<double> minv(m + 1, std::numeric_limits<double>::infinity());
    std::vector<char> used(m + 1, false);
    do {
      used[j0] = true; const int i0 = p[j0];
      double delta = std::numeric_limits<double>::infinity(); int j1 = 0;
      for (int j = 1; j <= m; ++j) if (!used[j]) {
        const double cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do { const int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  std::vector<int> column(n, -1);
  for (int j = 1; j <= m; ++j) if (p[j]) column[p[j] - 1] = j - 1;
  return column;
}

Eigen::VectorXi solve_assignment(const Eigen::MatrixXd& scores,
                                 const std::vector<int>& templates) {
  auto columns = hungarian_min(-scores);
  Eigen::VectorXi out = Eigen::VectorXi::Constant(scores.rows(), -1);
  for (int row = 0; row < scores.rows(); ++row) {
    const int col = columns[row];
    if (col >= 0 && col < static_cast<int>(templates.size()) && scores(row, col) > -5e11)
      out[row] = templates[col];
  }
  return out;
}

Eigen::Matrix3d estimate_rotation(const Eigen::VectorXi& assignment,
                                  const Eigen::MatrixXd& obs,
                                  const Eigen::MatrixXd& ref,
                                  int minimum, bool* valid) {
  std::vector<int> rows;
  for (int i = 0; i < assignment.size(); ++i) if (assignment[i] >= 0) rows.push_back(i);
  if (static_cast<int>(rows.size()) < minimum) { *valid = false; return Eigen::Matrix3d::Identity(); }
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  for (int i : rows) covariance += obs.row(i).transpose() * ref.row(assignment[i]);
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d correction = Eigen::Matrix3d::Identity();
  correction(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant();
  *valid = true;
  return svd.matrixU() * correction * svd.matrixV().transpose();
}

struct Verification {
  std::tuple<int, double, double> score;
  Eigen::VectorXi assignment;
  Eigen::VectorXd residual;
};

Verification verify(const Eigen::Matrix3d& rotation, const Eigen::MatrixXd& obs,
                    const Eigen::MatrixXd& ref, const Eigen::VectorXi& obs_colors,
                    const Eigen::VectorXd& confidence, const Eigen::VectorXi& ref_colors,
                    const std::vector<std::vector<char>>& allowed, double threshold,
                    bool use_color_prior) {
  const int m = obs.rows(), n = ref.rows();
  const Eigen::MatrixXd rotated = ref * rotation.transpose();
  Eigen::MatrixXd angular(m, n);
  Eigen::MatrixXd costs = Eigen::MatrixXd::Constant(m, n + m, 1e6);
  for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {
    angular(i, j) = std::acos(std::clamp(obs.row(i).dot(rotated.row(j)), -1.0, 1.0)) * 180.0 / kPi;
    if (allowed[i][j]) costs(i, j) = angular(i, j);
  }
  for (int i = 0; i < m; ++i) costs(i, n + i) = threshold;
  auto columns = hungarian_min(costs);
  Eigen::VectorXi assignment = Eigen::VectorXi::Constant(m, -1);
  Eigen::VectorXd residual = Eigen::VectorXd::Constant(m, std::numeric_limits<double>::infinity());
  int count = 0; double attribute = 0.0, residual_sum = 0.0;
  for (int i = 0; i < m; ++i) {
    const int j = columns[i];
    if (j >= 0 && j < n && allowed[i][j] && angular(i, j) <= threshold) {
      assignment[i] = j; residual[i] = angular(i, j); ++count; residual_sum += angular(i, j);
      attribute += confidence[i] * (!use_color_prior || obs_colors[i] == ref_colors[j] ? 1.0 : 0.0);
    }
  }
  const double attr_mean = count ? attribute / count : 0.0;
  const double residual_mean = count ? residual_sum / count : std::numeric_limits<double>::infinity();
  return {{count, attr_mean, -residual_mean}, assignment, residual};
}

bool score_better(const std::tuple<int,double,double>& a,
                  const std::tuple<int,double,double>& b) { return a > b; }

}  // namespace

Result run(const Eigen::MatrixXd& obs, const Eigen::MatrixXd& ref,
           const Eigen::MatrixXd& od, const Eigen::MatrixXd& td,
           const Eigen::VectorXi& obs_colors, const Eigen::VectorXd& confidence,
           const Eigen::VectorXi& ref_colors, const Config& cfg) {
  const auto started = Clock::now(); const int m = obs.rows(), n = ref.rows();
  if (m < 1 || n < 1 || obs.cols() != 3 || ref.cols() != 3 || od.rows() != m || od.cols() != m ||
      td.rows() != n || td.cols() != n || obs_colors.size() != m ||
      confidence.size() != m || ref_colors.size() != n)
    throw std::invalid_argument("ASSGA input shapes are incompatible");
  if (cfg.refinement_policy != "adaptive" && cfg.refinement_policy != "always" &&
      cfg.refinement_policy != "never")
    throw std::invalid_argument("refinement_policy must be adaptive, always, or never");
  for (int i = 0; i < m; ++i) {
    bool found = false;
    for (int j = 0; j < n; ++j) found = found || obs_colors[i] == ref_colors[j];
    if (obs_colors[i] < 0 || !found)
      throw std::invalid_argument("Every observed color ID must occur in the template");
  }
  Result result; result.node_affinity.resize(m, n);
  for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j)
    result.node_affinity(i,j) = confidence[i] * (!cfg.use_color_prior || obs_colors[i] == ref_colors[j] ? 1.0 : 0.0);

  const auto one_start = Clock::now();
  std::vector<int> candidate_obs, candidate_ref;
  for (int i = 0; i < m; ++i) {
    std::vector<int> pool;
    if (cfg.use_color_prior && cfg.use_color_candidate_reduction) {
      for (int j = 0; j < n; ++j)
        if (obs_colors[i] == ref_colors[j]) pool.push_back(j);
    } else {
      pool.resize(n); std::iota(pool.begin(), pool.end(), 0);
    }
    for (int j : pool) { candidate_obs.push_back(i); candidate_ref.push_back(j); }
  }
  result.candidate_observations = candidate_obs; result.candidate_templates = candidate_ref;
  const int c = candidate_obs.size(); Eigen::VectorXd prior(c), propagated(c);
  for (int a=0;a<c;++a) prior[a]=result.node_affinity(candidate_obs[a],candidate_ref[a]);
  Graph graph(c); int edges=0;
  for (int a=0;a<c;++a) for (int b=a+1;b<c;++b) {
    const int oi=candidate_obs[a], ok=candidate_obs[b], ti=candidate_ref[a], tk=candidate_ref[b];
    if (oi==ok || ti==tk) continue;
    const double delta=od(oi,ok)-td(ti,tk);
    if (std::abs(delta)>cfg.distance_consistency_threshold) continue;
    const double w=std::exp(-(delta*delta)/(2*cfg.sigma_distance*cfg.sigma_distance));
    graph[a].push_back({b,w}); graph[b].push_back({a,w}); ++edges;
  }
  propagated=prior; const double edge_scale=cfg.lambda_edge/std::max(m-1,1);
  if (cfg.use_graph_propagation) for (int a=0;a<c;++a) for (const auto& e:graph[a])
    propagated[a]+=edge_scale*e.weight*prior[e.node];
  std::vector<std::map<int,double>> score_maps(m);
  for (int a=0;a<c;++a) score_maps[candidate_obs[a]][candidate_ref[a]]=propagated[a];
  std::set<int> template_set; for(const auto& row:score_maps) for(const auto& kv:row) template_set.insert(kv.first);
  std::vector<int> retained(template_set.begin(),template_set.end()); std::map<int,int> col;
  for(int j=0;j<(int)retained.size();++j) col[retained[j]]=j;
  Eigen::MatrixXd score_matrix=Eigen::MatrixXd::Constant(m,retained.size()+m,kForbidden);
  for(int i=0;i<m;++i){ for(const auto& kv:score_maps[i]) score_matrix(i,col[kv.first])=kv.second; score_matrix(i,retained.size()+i)=cfg.outlier_score; }
  Eigen::VectorXi initial=solve_assignment(score_matrix,retained);
  result.one_step_time_ms=elapsed_ms(one_start);

  Eigen::VectorXd margins(m);
  for(int i=0;i<m;++i){
    const double selected=initial[i]<0?cfg.outlier_score:score_maps[i].at(initial[i]);
    double alternative=-std::numeric_limits<double>::infinity();
    for(const auto& kv:score_maps[i]) if(kv.first!=initial[i]) alternative=std::max(alternative,kv.second);
    if(initial[i]>=0) alternative=std::max(alternative,cfg.outlier_score);
    if(!std::isfinite(alternative)) alternative=cfg.outlier_score;
    margins[i]=selected-alternative;
  }
  result.mean_assignment_margin=margins.mean(); result.minimum_assignment_margin=margins.minCoeff();
  std::vector<int> matched; for(int i=0;i<m;++i) if(initial[i]>=0) matched.push_back(i);
  double consistency_sum=0; int consistency_count=0;
  for(int a=0;a<(int)matched.size();++a) for(int b=a+1;b<(int)matched.size();++b){
    int i=matched[a],k=matched[b]; double d=od(i,k)-td(initial[i],initial[k]);
    consistency_sum+=std::exp(-(d*d)/(2*cfg.sigma_distance*cfg.sigma_distance)); ++consistency_count;
  }
  result.graph_consistency_score=consistency_count?consistency_sum/consistency_count:0.0;
  if(result.mean_assignment_margin<cfg.ambiguity_margin) result.ambiguity_reasons.push_back("mean_assignment_margin");
  if(result.minimum_assignment_margin<cfg.minimum_assignment_margin) result.ambiguity_reasons.push_back("minimum_assignment_margin");
  if(result.graph_consistency_score<cfg.graph_consistency_threshold) result.ambiguity_reasons.push_back("graph_consistency");
  result.ambiguous=!result.ambiguity_reasons.empty(); result.assignment=initial;
  bool rotation_valid=false; result.rotation=estimate_rotation(result.assignment,obs,ref,cfg.verification_min_inliers,&rotation_valid);
  result.angular_residual_deg=Eigen::VectorXd::Constant(m,std::numeric_limits<double>::infinity());
  result.refinement_triggered = cfg.refinement_policy == "always" ||
      (cfg.refinement_policy == "adaptive" && result.ambiguous);

  if(result.refinement_triggered){
    const auto refine_start=Clock::now();
    std::vector<Eigen::VectorXi> hypotheses{initial}; std::set<std::vector<int>> seen;
    auto to_vector=[](const Eigen::VectorXi& x){return std::vector<int>(x.data(),x.data()+x.size());}; seen.insert(to_vector(initial));
    const auto search_start = Clock::now();
    const auto selection = select_maximal_cliques(graph, cfg.verification_min_inliers);
    result.maximal_cliques_enumerated = selection.enumerated;
    result.clique_candidate_count = selection.eligible;
    result.node_guided_clique_count = static_cast<int>(selection.selected.size());
    for (const auto& clique : selection.selected) {
      Eigen::VectorXi candidate = Eigen::VectorXi::Constant(m, -1);
      for (int node : clique) candidate[candidate_obs[node]] = candidate_ref[node];
      if (seen.insert(to_vector(candidate)).second) hypotheses.push_back(candidate);
    }
    result.clique_hypotheses_retained = static_cast<int>(hypotheses.size()) - 1;
    result.clique_search_time_ms = elapsed_ms(search_start);

    std::vector<std::vector<char>> allowed(m,std::vector<char>(n,false));for(int a=0;a<c;++a)allowed[candidate_obs[a]][candidate_ref[a]]=true;
    bool have_best=false;std::tuple<int,double,double> best_score;Eigen::VectorXi best_assignment;Eigen::VectorXd best_residual;Eigen::Matrix3d best_rotation;std::string best_type;
    auto consider=[&](const Eigen::VectorXi& h){bool ok=false;auto R=estimate_rotation(h,obs,ref,cfg.verification_min_inliers,&ok);if(!ok)return;auto v=verify(R,obs,ref,obs_colors,confidence,ref_colors,allowed,cfg.verification_inlier_threshold_deg,cfg.use_color_prior);++result.assignment_hypotheses_evaluated;if(!have_best||score_better(v.score,best_score)){have_best=true;best_score=v.score;best_assignment=v.assignment;best_residual=v.residual;best_rotation=R;best_type="assignment_hypothesis";}};
    for(const auto&h:hypotheses)consider(h);
    if(have_best&&std::get<0>(best_score)>=cfg.verification_min_inliers){result.assignment=best_assignment;result.angular_residual_deg=best_residual;result.rotation=best_rotation;result.selected_hypothesis_type=best_type;bool ok=false;auto refined=estimate_rotation(result.assignment,obs,ref,cfg.verification_min_inliers,&ok);if(ok){result.rotation=refined;auto v=verify(refined,obs,ref,obs_colors,confidence,ref_colors,allowed,cfg.verification_inlier_threshold_deg,cfg.use_color_prior);result.assignment=v.assignment;result.angular_residual_deg=v.residual;}}
    else result.selected_hypothesis_type="one_step_fallback";
    result.refinement_time_ms=elapsed_ms(refine_start);
  }
  result.transport=Eigen::MatrixXd::Zero(m,n);result.matched_scores=Eigen::VectorXd::Zero(m);
  const Eigen::MatrixXd rotated=ref*result.rotation.transpose();
  for(int i=0;i<m;++i)if(result.assignment[i]>=0){int j=result.assignment[i];result.transport(i,j)=1.0;auto it=score_maps[i].find(j);if(it!=score_maps[i].end())result.matched_scores[i]=it->second;if(!result.refinement_triggered)result.angular_residual_deg[i]=std::acos(std::clamp(obs.row(i).dot(rotated.row(j)),-1.0,1.0))*180.0/kPi;}
  result.original_candidate_count=m*n;result.retained_candidate_count=c;result.graph_edge_count=edges;result.pruning_ratio=1.0-double(c)/(m*n);result.hungarian_matrix_shape={m,(int)score_matrix.cols()};result.matching_time_ms=elapsed_ms(started);return result;
}
}  // namespace method::assga
