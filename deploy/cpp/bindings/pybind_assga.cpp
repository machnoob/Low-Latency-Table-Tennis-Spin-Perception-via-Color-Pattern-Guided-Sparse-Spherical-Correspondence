#include "assga/assga.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using method::assga::Config;

void bind_temporal(py::module_& m);

PYBIND11_MODULE(_assga_cpp, m) {
  bind_temporal(m);
  m.doc() = "C++/Eigen maximal-clique ASSGA matcher and temporal fitting";
  py::class_<Config>(m, "ASSGAConfig")
      .def(py::init<>())
#define FIELD(name) .def_readwrite(#name, &Config::name)
      FIELD(lambda_edge) FIELD(sigma_distance) FIELD(distance_consistency_threshold)
      FIELD(outlier_score) FIELD(ambiguity_margin) FIELD(minimum_assignment_margin)
      FIELD(graph_consistency_threshold) FIELD(verification_inlier_threshold_deg)
      FIELD(verification_min_inliers)
      FIELD(use_color_prior) FIELD(use_color_candidate_reduction)
      FIELD(use_graph_propagation) FIELD(refinement_policy)
      ;
#undef FIELD
  m.def("assga", [](const Eigen::MatrixXd& obs, const Eigen::MatrixXd& ref,
                     const Eigen::MatrixXd& od, const Eigen::MatrixXd& td,
                     const Eigen::VectorXi& colors, const Eigen::VectorXd& confidence,
                     const Eigen::VectorXi& ref_colors, const Config& config) {
    py::gil_scoped_release release;
    auto r = method::assga::run(obs, ref, od, td, colors, confidence, ref_colors, config);
    py::gil_scoped_acquire acquire;
    py::dict out;
#define PUT(name) out[#name] = r.name
    PUT(assignment); PUT(transport); out["rotation_matrix"] = r.rotation;
    PUT(angular_residual_deg); PUT(node_affinity); PUT(matched_scores);
    PUT(matching_time_ms); PUT(one_step_time_ms); PUT(refinement_time_ms);
    PUT(ambiguous); PUT(refinement_triggered); PUT(selected_hypothesis_type);
    PUT(ambiguity_reasons); PUT(mean_assignment_margin); PUT(minimum_assignment_margin);
    PUT(graph_consistency_score); PUT(assignment_hypotheses_evaluated);
    PUT(maximal_cliques_enumerated); PUT(clique_candidate_count);
    PUT(node_guided_clique_count); PUT(clique_hypotheses_retained); PUT(clique_search_time_ms);
    PUT(original_candidate_count); PUT(retained_candidate_count); PUT(graph_edge_count);
    PUT(pruning_ratio); PUT(hungarian_matrix_shape); PUT(candidate_observations); PUT(candidate_templates);
#undef PUT
    return out;
  });
}
