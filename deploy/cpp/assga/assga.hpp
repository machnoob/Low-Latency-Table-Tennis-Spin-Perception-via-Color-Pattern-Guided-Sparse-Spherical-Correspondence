#pragma once

#include <Eigen/Dense>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace method::assga {

struct Config {
  double lambda_edge = 1.0;
  double sigma_distance = 0.15;
  double distance_consistency_threshold = 0.30;
  double outlier_score = 0.40;
  double ambiguity_margin = 0.18;
  double minimum_assignment_margin = -0.40;
  double graph_consistency_threshold = 0.82;
  double verification_inlier_threshold_deg = 12.0;
  int verification_min_inliers = 3;
  bool use_color_prior = true;
  bool use_color_candidate_reduction = true;
  bool use_graph_propagation = true;
  std::string refinement_policy = "adaptive";
};

struct Result {
  Eigen::VectorXi assignment;
  Eigen::MatrixXd transport;
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::VectorXd angular_residual_deg;
  Eigen::MatrixXd node_affinity;
  Eigen::VectorXd matched_scores;
  double matching_time_ms = 0.0;
  double one_step_time_ms = 0.0;
  double refinement_time_ms = 0.0;
  bool ambiguous = false;
  bool refinement_triggered = false;
  std::string selected_hypothesis_type = "one_step";
  std::vector<std::string> ambiguity_reasons;
  double mean_assignment_margin = 0.0;
  double minimum_assignment_margin = 0.0;
  double graph_consistency_score = 0.0;
  int assignment_hypotheses_evaluated = 0;
  int maximal_cliques_enumerated = 0;
  int clique_candidate_count = 0;
  int node_guided_clique_count = 0;
  int clique_hypotheses_retained = 0;
  double clique_search_time_ms = 0.0;
  int original_candidate_count = 0;
  int retained_candidate_count = 0;
  int graph_edge_count = 0;
  double pruning_ratio = 0.0;
  std::pair<int, int> hungarian_matrix_shape{0, 0};
  std::vector<int> candidate_observations;
  std::vector<int> candidate_templates;
};

Result run(const Eigen::MatrixXd& observation_points,
           const Eigen::MatrixXd& template_points,
           const Eigen::MatrixXd& observation_distances,
           const Eigen::MatrixXd& template_distances,
           const Eigen::VectorXi& observation_color_ids,
           const Eigen::VectorXd& valid_confidences,
           const Eigen::VectorXi& template_color_ids,
           const Config& config);

}  // namespace method::assga
