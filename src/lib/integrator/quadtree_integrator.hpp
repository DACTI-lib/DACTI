#pragma once
#include "core/types.hpp"
#include "scene/common.hpp"
#include <chrono>
#include <cstddef>
#include <numbers>
#include <omp.h>
#include <span>
#include <unordered_set>

#include <integrator/quadtree_domain.hpp>

#define LOOP_SCHEDULE schedule(guided, 4)

namespace dacti::integrator {

	template<typename Model, typename Scene, typename Limiter, typename ErrorEstimator>
	struct quadtree_integrator_impl;

	template<typename Limiter, typename ErrorEstimator>
	struct quadtree_integrator {
		Limiter limiter;
		ErrorEstimator error_estimator;

		scalar_t max_error;
		scalar_t min_error;
		size_t max_tree_depth;
		scalar_t max_dt;
		scalar_t max_cfl;

		quadtree_integrator(Limiter limiter,
		                    ErrorEstimator error_estimator,
		                    scalar_t max_dt,
		                    scalar_t max_cfl
		                 )
		    : limiter(limiter), error_estimator(error_estimator), max_dt(max_dt), max_cfl(max_cfl) {}

		template<typename Model, typename Scene>
		using impl_t = quadtree_integrator_impl<Model, Scene, Limiter, ErrorEstimator>;

		template<typename Model, typename Scene>
		impl_t<Model, Scene> make_impl(const Model &model, const Scene &scene) {
			return {*this, model, scene};
		}
	};

	template<typename Model, typename Scene, typename Limiter, typename ErrorEstimator>
	struct quadtree_integrator_impl {
		// setup
		quadtree_integrator<Limiter, ErrorEstimator> config;
		const Model &model;
		const Scene &scene;
		_internal::quadtree_domain<Model, Scene> domain;
		const size_t a_smooth_iter = 3;
		const size_t k_smooth_iter = 1;

		// model related types
		static constexpr size_t NumDims = Model::NumDims;
		using model_t = Model;
		using conserved_t = model::conserved_t<Model>;
		using primitive_t = model::primitive_t<Model>;
		using flux_t = model::flux_t<Model>;
		using grad_t = model::grad_t<Model>;
		using vecn_t = linalg::vec<scalar_t, NumDims>;
		using node_t = typename _internal::quadtree_domain<Model, Scene>::node;

		// ACTI settings
		static constexpr int MAX_LEVEL = 16;
		static constexpr size_t NumMeta = 4;
		static constexpr std::array<const char *, NumMeta> METADATA_NAMES = {"acti_level", "error", "max_dt", "cfl"};

		std::array<std::vector<size_t>, MAX_LEVEL> acti_clusters;// holds indices of cells active at a given ACTI level
		std::array<std::vector<size_t>, MAX_LEVEL> acti_buffers; // holds indices of cells that are ahead of their ACTI level


		std::array<int, MAX_LEVEL> acti_counter;
		std::array<scalar_t, MAX_LEVEL> acti_time;

		int n_substeps = 0;
		int n_global_steps = 0;
		int max_acti_level = 0;
		unsigned long long total_flux_computations = 0;
		unsigned long long total_cell_updates = 0;

		scalar_t global_dt;
		scalar_t last_global_dt_optimization_diff_percentage_change = INFINITY;
		scalar_t iterations_since_last_global_dt_optimization = INFINITY;
		scalar_t runtime_duration = 0.0;
		scalar_t global_step_start_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();

		/**
		 * @brief Quadtree integrator impl constructor
		 * @brief Iterate through all nodes and find leaves. For each leaf:
				- Assign initial conditions and compute initial time step.
				- Compute neighbors and slopes.
				- Add leaf to leaf list.
				- Find globally maximal time step.
		 * @param config General setup for the refinement
		 * @param model Physical model, e.g. euler
		 * @param scene mesh scene and initial conditions
		 */
		quadtree_integrator_impl(quadtree_integrator<Limiter, ErrorEstimator> config,
		                         const Model &model,
		                         const Scene &scene)
		    : config(config), model(model), scene(scene), domain(scene, model, MAX_LEVEL) {
			spdlog::trace("Initializing domain from initial condition...");

			std::vector<size_t> leaf_indices;
			scalar_t max_dt = -INFINITY;

			int n_leaves = 0;

			scene.init_domain(domain);


			/*
				loop over all nodes and assign initial conditions
			*/
			for (int i = 1; i < domain.tree.size(); ++i) {
				auto &node = domain.tree[i];

				if (node.is_leaf) ++n_leaves;

				if (node.is_leaf && node.is_active) {

					assert(node.tree_level == domain.tree[node.parent_index].tree_level + 1);

					leaf_indices.push_back(i);

					node.cell.u = model.conserved_from_primitive(node.cell.p);
					if constexpr (Model::NumParam > 0) 
						model.compute_parameters(node.cell);

					node.cell.t_slope = linalg::zero<grad_t>();

					node.max_dt = model.max_delta_time(node.cell);
					max_dt = std::max(max_dt, node.max_dt);
					node.op = _internal::creation_op::INIT;
					node.flux = linalg::zero<flux_t>();
				}
			}

			/*
				Compute initial neighbors and slopes for all leaves
			*/
			spdlog::trace("Computing initial neighbors and slopes...");

			for (int i = 0; i < leaf_indices.size(); ++i) {
				domain.update_neighbors(leaf_indices[i]);
				compute_slope(leaf_indices[i]);
			}

			if constexpr (Model::Multiphase) {
				smooth_alpha(leaf_indices);
				for (int i = 0; i < leaf_indices.size(); ++i) {
					compute_normal(leaf_indices[i]);
				}
				for (int i = 0; i < leaf_indices.size(); ++i) {
					compute_curvature(leaf_indices[i]);
				}
				smooth_curvature(leaf_indices);
			}

			/*
				Initialize for ACTI
			*/
			spdlog::trace("Computing initial time step and ACTI levels...");

			global_dt = std::min(0.9 * max_dt, config.max_dt);// global time step is 90% of the maximum time step

			assign_to_acti_clusters(leaf_indices);

			acti_counter.fill(0);
			acti_time.fill(0.0);
			max_acti_level = 0;

			for (int i = 0; i < MAX_LEVEL; i++) {
				if (acti_clusters[i].size() > 0) max_acti_level = std::max(max_acti_level, i);
			}

			runtime_duration = 0.0;
		}

		/**
		* @brief Compute the slope of a node.
		* 		 Compute gradients.
		* 
		* @param node_index Index of the node to compute the slope for.	
		* 
		* This function computes the slope of a node by computing the slopes to both neighbors and applying the slope limiter, in each dimension separately.
		* The slope is stored in the node's slope member.
		* If a boundary is present instead of a neighbor, the boundary condition is used instead of the neighbor's cell.
		*/
		void compute_slope(size_t node_index) {
			auto &node = domain.tree[node_index];
			conserved_t pc = node.cell.p;

			for (size_t dim = 0; dim < NumDims; ++dim) {
				size_t in = node.neighbors.get(dim, 0);
				size_t ip = node.neighbors.get(dim, 1);

				scalar_t xc = 0.0;
				conserved_t pn, pp;
				scalar_t xn, xp;
				scalar_t tn, tp;

				/*
					find neighboring values 
				*/
				if (in == 0) {// boundary
					assert(node.boundaries.get(dim, 0).has_value());
					pn = (*node.boundaries.get(dim, 0)).boundary_value(node.cell);
					xn = -node.cell.size;
					tn = node.cell.t;
				} else {
					if (!domain.tree[in].is_leaf) {// upscaling
						pn = domain.interpolate_p(in);
						tn = domain.interpolate_t(in);
					} else {// downscaling
						pn = domain.tree[in].cell.p;
						tn = domain.tree[in].cell.t;
					}

					xn = -0.5 * (node.cell.size + domain.tree[in].cell.size);
				}

				if (ip == 0) {// boundary
					assert(node.boundaries.get(dim, 1).has_value());
					pp = (*node.boundaries.get(dim, 1)).boundary_value(node.cell);
					xp = node.cell.size;
					tp = node.cell.t;
				} else {
					if (!domain.tree[ip].is_leaf) {// upscaling
						pp = domain.interpolate_p(ip);
						tp = domain.interpolate_t(ip);
					} else {// downscaling
						pp = domain.tree[ip].cell.p;
						tp = domain.tree[ip].cell.t;
					}

					xp = 0.5 * (node.cell.size + domain.tree[ip].cell.size);
				}

				/*
					compute slopes for cell reconstruction
				*/
				auto sn = (pc - pn) / (xc - xn);
				auto sp = (pp - pc) / (xp - xc);

				for (int i = 0; i < Model::NumEq; i++) {
					node.cell.slope[dim][i] = config.limiter(sn[i], sp[i]);
				}

				/*
					compute gradients
				*/
				if constexpr (Model::NumGrad > 0) {
					node.cell.gradient[dim] = (model.get_grad_input(pp) - model.get_grad_input(pn) - (tp - tn) * node.cell.t_slope) / (xp - xn);
				}
			}

			/*
				update rhs for MUSCL-Hancock scheme
			*/
			if constexpr (Model::HLLC_solver) {
				model.compute_rhs(node.cell);
			}
		}

		void smooth_alpha(std::vector<size_t>& cell_cluster) {
			ZoneScoped;
			std::vector<scalar_t> alpha_smooth(cell_cluster.size(), 0);

			for (size_t iter = 0; iter < a_smooth_iter; iter++) {
#pragma omp parallel for LOOP_SCHEDULE
				for (size_t i_ind = 0; i_ind < cell_cluster.size(); i_ind++) {
					auto &node = domain.tree[cell_cluster[i_ind]];

					for (size_t dim = 0; dim < NumDims; dim++) {
						size_t in = node.neighbors.get(dim, 0);
						size_t ip = node.neighbors.get(dim, 1);

						scalar_t an, ap;
						if (in == 0) {// boundary
							an = (*node.boundaries.get(dim, 0)).boundary_value(node.cell)[Model::ia];
						} else {
							if (!domain.tree[in].is_leaf) {// upscaling
								an = domain.interpolate_k(in, Model::alphas);
							} else {// downscaling
								an = domain.tree[in].cell.k[Model::alphas];
							}
						}

						if (ip == 0) {// boundary
							ap = (*node.boundaries.get(dim, 1)).boundary_value(node.cell)[Model::ia];
						} else {
							if (!domain.tree[ip].is_leaf) {// upscaling
								ap = domain.interpolate_k(ip, Model::alphas);
							} else {// downscaling
								ap = domain.tree[ip].cell.k[Model::alphas];
							}
						}
						alpha_smooth[i_ind] += 0.5 * (an + ap) + node.cell.k[Model::alphas];
						// alpha_smooth[i_ind] += an + ap;
					}
					// alpha_smooth[i_ind] = 0.5 * alpha_smooth[i_ind] / (2*NumDims) + 0.5 * node.cell.k[Model::alphas];
					alpha_smooth[i_ind] = alpha_smooth[i_ind] / (2*NumDims);

					// scalar_t D = 1.0 / (2 * NumDims);
					// alpha_smooth[i_ind] = (1.0 - 2 * NumDims * D) * node.cell.k[Model::alphas] + D * alpha_smooth[i_ind];
				}

#pragma omp parallel for LOOP_SCHEDULE
				for (size_t i_ind = 0; i_ind < cell_cluster.size(); i_ind++) {
					auto &node = domain.tree[cell_cluster[i_ind]];
					node.cell.k[Model::alphas] = alpha_smooth[i_ind];
					alpha_smooth[i_ind] = 0.0;
				}
			}
		}

		void smooth_curvature(std::vector<size_t>& cell_cluster) {
			ZoneScoped;
			std::vector<scalar_t> kappa_smooth(cell_cluster.size(), 0);

			for (size_t iter = 0; iter < k_smooth_iter; iter++) {
#pragma omp parallel for LOOP_SCHEDULE
				for (size_t i_ind = 0; i_ind < cell_cluster.size(); i_ind++) {
					auto &node = domain.tree[cell_cluster[i_ind]];
					scalar_t kc = node.cell.k[Model::kappa];
					scalar_t wc = std::pow(node.cell.k[Model::alphas] * (1 - node.cell.k[Model::alphas]), 2.0);
					// scalar_t wc = std::sqrt(node.cell.p[Model::ia] * (1 - node.cell.p[Model::ia]));
					scalar_t w  = 0.0;

					// kappa_smooth[i_ind] = kc*wc;
					// w = wc;

					for (size_t dim = 0; dim < NumDims; dim++) {
						size_t in = node.neighbors.get(dim, 0);
						size_t ip = node.neighbors.get(dim, 1);

						scalar_t kn, kp;
						scalar_t an, ap;
						if (in == 0) {// boundary
							kn = 0.0;
							an = (*node.boundaries.get(dim, 0)).boundary_value(node.cell)[Model::ia];
						} else {
							if (!domain.tree[in].is_leaf) {// upscaling
								kn = domain.interpolate_k(in, Model::kappa);
								// an = domain.interpolate_k(in, Model::alphas);
								an = domain.interpolate_p(in)[Model::ia];
							} else {// downscaling
								kn = domain.tree[in].cell.k[Model::kappa];
								// an = domain.tree[in].cell.k[Model::alphas];
								an = domain.tree[in].cell.p[Model::ia];
							}
						}

						if (ip == 0) {// boundary
							kp = 0.0;
							ap = (*node.boundaries.get(dim, 1)).boundary_value(node.cell)[Model::ia];
						} else {
							if (!domain.tree[ip].is_leaf) {// upscaling
								kp = domain.interpolate_k(ip, Model::kappa);
								// ap = domain.interpolate_k(ip, Model::alphas);
								ap = domain.interpolate_p(ip)[Model::ia];
							} else {// downscaling
								kp = domain.tree[ip].cell.k[Model::kappa];
								// ap = domain.tree[ip].cell.k[Model::alphas];
								ap = domain.tree[ip].cell.p[Model::ia];
							}
						}

						// scalar_t wn = std::sqrt(an * (1 - an));
						// scalar_t wp = std::sqrt(ap * (1 - ap));

						scalar_t wn = std::pow(an * (1 - an), 2.0);
						scalar_t wp = std::pow(ap * (1 - ap), 2.0);

						kappa_smooth[i_ind] += 0.5 *(wn * kn + wp * kp) + kc * wc;
						w += 0.5 * (wn + wp) + wc;

						// kappa_smooth[i_ind] += wn * kn + wp * kp;
						// w += wn + wp;
					}
					if (w > 1e-6)
						// kappa_smooth[i_ind] = (1.0 - 2.0 * wc) * kappa_smooth[i_ind] / w + 2.0 * wc * kc;
						kappa_smooth[i_ind] = kappa_smooth[i_ind] / w ;
					else
					 	kappa_smooth[i_ind] = 0.0;
				}

#pragma omp parallel for LOOP_SCHEDULE
				for (size_t i_ind = 0; i_ind < cell_cluster.size(); i_ind++) {
					auto &node = domain.tree[cell_cluster[i_ind]];
					node.cell.k[Model::kappa] = kappa_smooth[i_ind];
					kappa_smooth[i_ind] = 0.0;
				}
			}
		}

		void compute_normal(size_t node_index) {
			auto &node = domain.tree[node_index];

			vecn_t normal;

			for (size_t dim = 0; dim < NumDims; ++dim) {
				size_t in = node.neighbors.get(dim, 0);
				size_t ip = node.neighbors.get(dim, 1);

				scalar_t xn, xp;
				scalar_t an, ap;// surface normals

				if (in == 0) {// boundary
					an = (*node.boundaries.get(dim, 0)).boundary_value(node.cell)[Model::ia];
					xn = -0.5 * node.cell.size;
				} else {
					if (!domain.tree[in].is_leaf) {// upscaling
						an = domain.interpolate_k(in, Model::alphas);
					} else {// downscaling
						an = domain.tree[in].cell.k[Model::alphas];
					}
					xn = -0.5 * (node.cell.size + domain.tree[in].cell.size);
				}

				if (ip == 0) {// boundary
					ap = (*node.boundaries.get(dim, 1)).boundary_value(node.cell)[Model::ia];
					xp = 0.5 * node.cell.size;
				} else {
					if (!domain.tree[ip].is_leaf) {// upscaling
						ap = domain.interpolate_k(ip, Model::alphas);
					} else {// downscaling
						ap = domain.tree[ip].cell.k[Model::alphas];
					}
					xp = 0.5 * (node.cell.size + domain.tree[ip].cell.size);
				}

				normal[dim] = (ap - an) / (xp - xn);
			}

			if (normal.norm() < 1e-10) {
				normal = vecn_t::Zero();
			} else {
				normal = normal / normal.norm();
			}

			for (size_t dim = 0; dim < NumDims; ++dim) {
				node.cell.k[Model::ikn + dim] = normal[dim];
			}
		}

		/**
		 * @brief Compute interface curvature for the multiphase models.
		 * 
		 */
		void compute_curvature(size_t node_index) {
			auto &node = domain.tree[node_index];

			scalar_t kappa = 0.0;

			// TODO: time corrected stencil might be needed
			for (int dim = 0; dim < NumDims; ++dim) {
				size_t in = node.neighbors.get(dim, 0);
				size_t ip = node.neighbors.get(dim, 1);

				scalar_t xn, xp;
				scalar_t nn, np;// surface normals

				if (in == 0) {// boundary
					nn = 0.0;
					xn = -0.5 * node.cell.size;
				} else {
					if (!domain.tree[in].is_leaf) {// upscaling
						nn = domain.interpolate_k(in, Model::ikn + dim);
					} else {// downscaling
						nn = domain.tree[in].cell.k[Model::ikn + dim];
					}

					xn = -0.5 * (node.cell.size + domain.tree[in].cell.size);
				}

				if (ip == 0) {// boundary
					np = 0.0;
					xp = 0.5 * node.cell.size;
				} else {
					if (!domain.tree[ip].is_leaf) {// upscaling
						np = domain.interpolate_k(ip, Model::ikn + dim);
					} else {// downscaling
						np = domain.tree[ip].cell.k[Model::ikn + dim];
					}

					xp = 0.5 * (node.cell.size + domain.tree[ip].cell.size);
				}

				kappa -= (np - nn) / (xp - xn);
			}

			node.cell.k[Model::kappa] = kappa;
		}

		/**
		 * @brief Clears all ACTI clusters.
		 * 
		 */
		void clear_acti_clusters() {
			for (int i = 0; i < acti_clusters.size(); ++i) {
				acti_clusters[i].clear();
			}
		}

		double _compute_best_global_dt_simple(std::span<size_t> node_indices) {
			ZoneScoped;
			auto start_time = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
			double last_change = last_global_dt_optimization_diff_percentage_change;

			// lambda for non linear computation of factor so that min is at 0.5 and max at 1.5 but their focus is around 1.0 where x in [0.0; 1.0]
			auto non_lin_factor = [last_change](double x) {
				// if last_global_dt_optimization_diff_percentage_change big then we want to be more conservative with exploring the whole range
				// but if it is small (below 1%) we want to be more aggressive and explore the range closer to 1.0
				// so we take the power of the sin

				double scaled = std::pow(std::sin(x * std::numbers::pi), std::exp(-1.0 / (last_change / 30. + 0.25))) / 2.0;
				// if > 0.5 we need 1-scaled
				if (x > 0.5) {
					scaled = 1.0 - scaled;
				}

				// add 0.5 to be around 1.0
				return scaled + 0.5;
			};

			const unsigned num_tests = 31;// should be uneven
			double costs[num_tests];
			double factors[num_tests];
			for (unsigned int fi = 0; fi < num_tests; ++fi) {
				costs[fi] = 0.0;
				factors[fi] = non_lin_factor(double(fi) / double(num_tests - 1));
			}

			unsigned active_tests = num_tests;
			for (unsigned int fi = 0; fi < num_tests; ++fi) {
				double factor = factors[fi];
				double local_global_dt = global_dt * factor;

				// if local_global_dt >  config.max_dt set to fi and break
				if (local_global_dt > config.max_dt) {
					active_tests = fi;
					break;
				}
			}

#pragma omp parallel
			{
				double local_costs[num_tests];// thread private cost array for each local_global_dt
				// is it 0 initialized?
				for (unsigned int fi = 0; fi < num_tests; ++fi) {
					local_costs[fi] = 0.0;
				}

// go through cells and comput the cost for each possible global_dt
#pragma omp for LOOP_SCHEDULE
				for (int i = 0; i < node_indices.size(); ++i) {
					auto &node = domain.tree[node_indices[i]];

					if (!node.is_active || !node.is_leaf) {
						continue;
					}

					// for each global dt compute the cost and add to private cost
					for (unsigned int fi = 0; fi < active_tests; ++fi) {
						double factor = factors[fi];
						double local_global_dt = global_dt * factor;
						double cfl = local_global_dt / node.max_dt;
						int acti_level = std::clamp((int) std::log2(cfl / config.max_cfl), 0, MAX_LEVEL - 1);

						local_costs[fi] += double(1 << acti_level) / local_global_dt;
					}
				}

// add private costs to global costs
#pragma omp critical
				{
					for (unsigned int fi = 0; fi < active_tests; ++fi) {
						costs[fi] += local_costs[fi];
					}
				}
			}

			// find best global dt
			double best_cost = INFINITY;
			double best_global_dt = 0.0;
			int best_fi;
			for (unsigned int fi = 0; fi < active_tests; ++fi) {
				// fmt::print("costs[{}]: {:.2f} = {:.2f}\n", fi, factors[fi], double(costs[fi])/double(node_indices.size()));
				if (costs[fi] < best_cost) {
					best_cost = costs[fi];
					best_global_dt = global_dt * factors[fi];
					best_fi = fi;
				}
			}
			double previous_cost = costs[num_tests / 2];

			last_global_dt_optimization_diff_percentage_change = std::abs((best_cost - previous_cost) / previous_cost * 100.);

			double end_time = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();


			spdlog::debug("[[Global Time Step Optimization]]");
			spdlog::debug("best_index = {}, best_factor = {}, best_global_dt = {}, time = {:.3f} ms", best_fi, best_global_dt / global_dt, best_global_dt, (end_time - start_time) / 1.e6);
			spdlog::debug("cost saved: {:.2f}%, cell updates saved per simulation second per runtime second: {:.2f}", 100.0 * (previous_cost - best_cost) / previous_cost, (previous_cost - best_cost) / (end_time - start_time) * 1e9);

			return best_global_dt;
		}

		/**
		 * @brief Assigns given nodes to ACTI clusters, ignoring nodes that are not leaves or not active.
		 * 
		 */
		void assign_to_acti_clusters(std::span<size_t> node_indices) {
			for (int i = 0; i < node_indices.size(); ++i) {
				auto &node = domain.tree[node_indices[i]];

				if (!node.is_active || !node.is_leaf) {
					continue;
				}

				node.cfl = global_dt / node.max_dt;
				node.acti_level = std::clamp((int) std::log2(node.cfl / config.max_cfl), 0, MAX_LEVEL - 1);
				node.cfl /= (1 << node.acti_level);

				// Add leaf to ACTI cluster corresponding to the computed ACTI level.
				acti_clusters[node.acti_level].push_back(node_indices[i]);
			}
		}

		/**
		 * @brief Adds deferred nodes from specified acti_level to the corresponding ACTI cluster.
		 * 
		 * @param acti_level ACTI buffer level to flush.
		 *
		 */
		void flush_acti_buffer(int acti_level) {
			for (size_t index: acti_buffers[acti_level]) {
				acti_clusters[acti_level].push_back(index);
				domain.tree[index].acti_level = acti_level;
			}
			acti_buffers[acti_level].clear();
		}

		/**
		 * @brief Garbage collects the domain.
		 * 
		 * This function loops through all nodes in the domain and removes all nodes that are not leaves and have no active children.
		 * It then reassigns all leaves to ACTI clusters.
		 */
		void gc() {
			ZoneScoped;
			domain.gc();
			std::vector<size_t> leaves;

			for (int i = 1; i < domain.tree.size(); ++i) {
				auto &node = domain.tree[i];

				if (node.is_leaf && node.is_active) {
					leaves.push_back(i);
				}
			}

			clear_acti_clusters();
			assign_to_acti_clusters(leaves);
		}

		/* Flux Computation 
		*	Assumes cell values, slopes and neighbors to have been computed either during initialization or the previous step.
		* 	Fluxes are computed using Model::flux for each face associated with the ACTI level and accumulated to the faces' neighboring cells.
		*/
		void flux_computation(int acti_level) {

			ZoneScoped;

			scalar_t dt = global_dt / (1 << acti_level);

			scene::domain_info<Model> domain_info = scene.get_domain_info();

#pragma omp parallel for LOOP_SCHEDULE
			for (size_t i_ind = 0; i_ind < acti_clusters[acti_level].size(); i_ind++) {

				size_t node_index = acti_clusters[acti_level][i_ind];

				auto &node = domain.tree[node_index];

				/*
					Loop through all cell faces. 
				*/
				for (int dim = 0; dim < NumDims; dim++) {
					for (int dir = 0; dir < 2; dir++) {

						size_t neighbor_index = node.neighbors.get(dim, dir);

						model::interface<NumDims> face{
						        node.cell.center + node.cell.size * vecn_t::unit(dim) * (dir - 0.5),
						        node.cell.size,
						        node.cell.t,     // t0
						        node.cell.t + dt,// t1
						        dim,
						        dir,
						};
// #pragma omp atomic
// 						total_flux_computations++;

						/*
							Fluxes are computed when
							- The face is a boundary
							- neighbor is a leaf &&
								has a lower or equal ACTI level &&
								has a lower tree level || equal tree level but lower ACTI level
						*/
						if (neighbor_index == 0) {
							assert(node.boundaries.get(dim, dir).has_value());

							flux_t flux = (*node.boundaries.get(dim, dir)).boundary_flux(node.cell, face);
							node.flux.fetch_add(-flux);
						} else {
							auto &neighbor = domain.tree[neighbor_index];

							if (neighbor.is_leaf && neighbor.acti_level <= node.acti_level &&
							    (neighbor.tree_level < node.tree_level || neighbor.tree_level == node.tree_level && (dir == 1 || neighbor.acti_level < node.acti_level))) {

								assert(node.is_leaf);
								assert(neighbor.is_leaf);
								assert(neighbor.is_active);

								auto neighbor_copy = neighbor;

								// for periodic boundary conditions, find the correct neighbor
								if (domain_info.periodic[dim]) {
									if (dir == 1) {
										if (node.cell.center[dim] + node.cell.size > 0.5 * domain_info.active_size[dim]) {
											neighbor_copy.cell.center[dim] += domain_info.active_size[dim];
										}
									} else {
										if (node.cell.center[dim] - node.cell.size < -0.5 * domain_info.active_size[dim]) {
											neighbor_copy.cell.center[dim] -= domain_info.active_size[dim];
										}
									}
								}

								// Fluxes in negative directions are handled by swapping the cells and flipping the direction.
								flux_t flux;
								if (dir == 1) {
									flux = model.flux(node.cell, neighbor_copy.cell, face);
									node.flux.fetch_add(-flux);
									neighbor.flux.fetch_add(flux);
								} else {
									face.dir = 1;
									flux = model.flux(neighbor_copy.cell, node.cell, face);
									node.flux.fetch_add(flux);
									neighbor.flux.fetch_add(-flux);
								}
							}
						}
					}// loop dirs
				}    // loop dims
			}        // loop cells
		}

		/* Cell Update
		* The cell update step loops through all cells in the ACTI level and updates their values using the accumulated fluxes
		*/
		void cell_update(int acti_level, bool signal, bool& force_break) {
			ZoneScoped;
			scalar_t dt = global_dt / (1 << acti_level);

#pragma omp parallel for LOOP_SCHEDULE
			for (size_t i_ind = 0; i_ind < acti_clusters[acti_level].size(); i_ind++) {
				size_t node_index = acti_clusters[acti_level][i_ind];
				auto &node = domain.tree[node_index];

				grad_t grad_input_old;
				node.cell.t_slope = linalg::zero<grad_t>();
				if constexpr (Model::NumGrad > 0) 
					grad_input_old = model.get_grad_input(node.cell.p);

				/*
					cell updates
				*/
				flux_t du = node.flux / node.cell.volume();
				for (size_t k = 0; k < Model::NumEq; k++) {
					node.cell.u[k] += du[k];
				}

				// Hold droplet still
				if constexpr (Model::Multiphase) {
					if (!signal) {
						if (node.cell.u[Model::ia] > 0.001) {
							for (size_t k = Model::iu; k < Model::iu + NumDims; k++) {
								node.cell.u[k] = 0.0;
							}
						}
					}
				}

				/*
					add source terms
				*/
				if constexpr (Model::HasSource) {
					node.cell.u += model.source(node.cell, dt, du);
				}

				node.cell.p = model.primitive_from_conserved(node.cell.u);

				if (isnan(node.cell.p[Model::ip]) || isnan(node.cell.p[0])) {
#pragma omp critical
					{
						force_break = true;
					}
				}

				/*
					limit unphysical values
				*/
				if constexpr (Model::Multiphase) {
					node.cell.p[0] = std::max(node.cell.p[0], 1e-3);
					node.cell.p[1] = std::max(node.cell.p[1], 1e-6);
				} else {
					node.cell.p[0] = std::max(node.cell.p[0], 1e-3);
				}
				node.cell.p[Model::ip] = std::max(node.cell.p[Model::ip], 1e-3);
				node.cell.u = model.conserved_from_primitive(node.cell.p);

				if constexpr (Model::HasCellUpdate) {
					model.cell_update(node.cell, dt);
				}


				/*
					compute t_slope for gradient computation
				*/
				if constexpr (Model::NumGrad > 0) {
					node.cell.t_slope = (model.get_grad_input(node.cell.p) - grad_input_old) / dt;
				}

				/*
					update parameters
				*/
				if constexpr (Model::NumParam > 0) 
					model.compute_parameters(node.cell);
				
				node.flux = linalg::zero<flux_t>();
				node.cell.t += dt;

// #pragma omp atomic
// 				total_cell_updates++;
			}
		}


		/* Slope Update
		* The slope update step loops through all cells in the ACTI level and updates their slopes.
		* This is done by computing the slopes of the neighbors and applying the slope limiter.
		*/
		void slope_update(int acti_level) {
			ZoneScoped;
#pragma omp parallel for LOOP_SCHEDULE
			for (size_t i_ind = 0; i_ind < acti_clusters[acti_level].size(); i_ind++) {
				size_t node_index = acti_clusters[acti_level][i_ind];
				compute_slope(node_index);
			}
		}

		void normal_update(int acti_level) {
			ZoneScoped;
#pragma omp parallel for LOOP_SCHEDULE
			for (size_t i_ind = 0; i_ind < acti_clusters[acti_level].size(); i_ind++) {
				size_t node_index = acti_clusters[acti_level][i_ind];
				compute_normal(node_index);
			}
		}

		void curvature_update(int acti_level) {
			ZoneScoped;
#pragma omp parallel for LOOP_SCHEDULE
			for (size_t i_ind = 0; i_ind < acti_clusters[acti_level].size(); i_ind++) {
				size_t node_index = acti_clusters[acti_level][i_ind];
				compute_curvature(node_index);
			}
		}

		void adaptive_refinement(int acti_level) {
			ZoneScoped;
			scalar_t dt = global_dt / (1 << acti_level);


			scene::domain_info<Model> domain_info = scene.get_domain_info();

			/* Error Estimation 
				The error estimation step loops through all cells in the ACTI level and estimates the error due to the spatial discretization.
				The error is stored in the node's error member.
			*/

			std::vector<size_t> split_cells;
			std::vector<size_t> maybe_unsplit;
			{
				ZoneScopedN("Error Estimation");
#pragma omp parallel
				{
					std::vector<size_t> split_cells_private;
					std::vector<size_t> maybe_unsplit_private;

					split_cells_private.reserve(acti_clusters[acti_level].size() / omp_get_num_threads() / 4);
					maybe_unsplit_private.reserve(acti_clusters[acti_level].size() / omp_get_num_threads() / 4);

#pragma omp for LOOP_SCHEDULE
					for (size_t i_ind = 0; i_ind < acti_clusters[acti_level].size(); i_ind++) {

						size_t node_index = acti_clusters[acti_level][i_ind];
						auto &node = domain.tree[node_index];

						/* Many error estimators require neighbor information. */
						if constexpr (decltype(config.error_estimator)::RequiresNeighborhood) {
							typename decltype(domain)::template neighborhood_t<std::optional<model::primitive_t<Model>>> neighborhood;

							for (int dim = 0; dim < NumDims; dim++) {
								for (int dir = 0; dir < 2; dir++) {
									size_t neighbor_index = node.neighbors.get(dim, dir);

									if (neighbor_index == 0) {
										neighborhood.get(dim, dir) = std::nullopt;
									} else {
										if (!domain.tree[neighbor_index].is_leaf) {
											neighborhood.get(dim, dir) = domain.interpolate_p(neighbor_index);
										} else {
											if (domain.tree[neighbor_index].tree_level < node.tree_level) {
												vecn_t x = node.cell.get_center() + node.cell.size * vecn_t::unit(dim) * (2 * dir - 1.0);

												if (domain_info.periodic[dim] && dir == 0 && x[dim] < -0.5 * domain_info.active_size[dim]) {
													x[dim] += domain_info.active_size[dim];
												}

												if (domain_info.periodic[dim] && dir == 1 && x[dim] > 0.5 * domain_info.active_size[dim]) {
													x[dim] -= domain_info.active_size[dim];
												}

												neighborhood.get(dim, dir) = domain.tree[neighbor_index].cell.get_p(x, node.cell.t);
											} else {
												neighborhood.get(dim, dir) = domain.tree[neighbor_index].cell.p;
											}
										}
									}
								}
							}

							node.error = config.error_estimator.estimate(node.cell, neighborhood);
						} else {
							node.error = config.error_estimator.estimate(node.cell);
						}

						int max_depth = domain.max_depth;

						scene::runtime_numeric_info numinf = scene.get_runtime_numeric_info(scene::cell_geometry<Model> {
							.center = node.cell.get_center(),
							.side_length = node.cell.size,
							.level = node.tree_level
						});

						if(node.can_split)
						 	node.can_split = scene.can_split(node.cell.center, node.tree_level);

						if ((node.error > numinf.max_error && node.can_split) || node.should_split) {
							split_cells_private.push_back(node_index);
						}

						if (node.error < numinf.min_error && node.can_unsplit && node.tree_level > 0 && acti_counter[acti_level] == 1) {
							maybe_unsplit_private.push_back(node_index);
						}
					}

#pragma omp critical
					{
						ZoneScopedN("Critical");
						split_cells.insert(split_cells.end(), split_cells_private.begin(), split_cells_private.end());
						maybe_unsplit.insert(maybe_unsplit.end(), maybe_unsplit_private.begin(), maybe_unsplit_private.end());
					}
				}
			}// Error Estimation


			std::vector<size_t> new_acti_cluster;
			std::unordered_set<size_t> unsplit_parents;
			std::unordered_set<size_t> unsplit_children;
			std::unordered_set<size_t> invalid_neighborhoods;


			/* Splitting / Unsplitting */
			/* 
				Loops through all cells in the ACTI level and checks if they should be split or unsplit.
				Neighboring cells should never differ by more than one spatial refinement level.
				Cells are split if their error is too large and they are not at the maximum tree depth and if the above criterion would not be violated.
				Cells are unsplit if the converse is true.
			*/
			{
				ZoneScopedN("Spatial Refinement");
				{
					ZoneScopedN("Detection");
					//#pragma omp parallel
					{

						std::vector<size_t> unsplit_parents_private;
						std::vector<size_t> unsplit_children_private;

						//#pragma omp for
						for (size_t node_index: maybe_unsplit) {
							auto &node = domain.tree[node_index];

							if (!node.can_unsplit) continue;

							bool unsplit = true;

							node.neighbors.for_each(
							        [&](size_t neighbor_index) {
								        if (neighbor_index != 0) {
									        if (!domain.tree[neighbor_index].is_leaf || domain.tree[neighbor_index].acti_level > acti_level) {
										        unsplit = false;
									        }
								        }
							        });

							if (unsplit) {
								unsplit_parents_private.push_back(node.parent_index);
								unsplit_children_private.push_back(node_index);
							}
						}

						//#pragma omp critical
						{
							unsplit_parents.insert(unsplit_parents_private.begin(), unsplit_parents_private.end());
							unsplit_children.insert(unsplit_children_private.begin(), unsplit_children_private.end());
						}
					}
				}

				{
					ZoneScopedN("Application");

					for (size_t node_index: split_cells) {

						bool ready_to_split = true;
						domain.tree[node_index].neighbors.for_each(
						        [&](size_t neighbor_index) {
							        if (neighbor_index != 0) {
								        if (domain.tree[neighbor_index].tree_level < domain.tree[node_index].tree_level - 1) {
									        ready_to_split = false;
								        }
							        }
						        });
						if (!ready_to_split) continue;

						auto old_boundaries = domain.tree[node_index].boundaries;

						compute_slope(node_index);

						domain.split(node_index);


						auto &node = domain.tree[node_index];

						node.should_split = false;

						node.child_indices.enumerate(
						        [&](int ci, size_t child_index) {
							        auto &child = domain.tree[child_index];

							        child.is_active = true;// TODO: only works if no boundary cells are

							 		for(int dim = 0; dim < NumDims; dim++) {
								        for(int dir = 0; dir < 2; dir++) {
									        if((ci & (1 << dim)) == dir << dim)
									        	child.boundaries.get(dim, dir) = node.boundaries.get(dim, dir);
								        }
							        }



							        child.acti_level = acti_level;
							        acti_clusters[acti_level].push_back(child_index);
							        invalid_neighborhoods.insert(child_index);
						        });
					}

					for (size_t parent_index: unsplit_parents) {
						bool ready_to_unsplit = true;

						auto &parent = domain.tree[parent_index];

						parent.child_indices.for_each(
						        [&](size_t child_index) {
							        if (!unsplit_children.contains(child_index)) {
								        ready_to_unsplit = false;
							        }
						        });


						if (ready_to_unsplit) {
							domain.unsplit(parent_index);

							acti_clusters[acti_level].push_back(parent_index);
							parent.acti_level = acti_level;
							parent.is_active = true;

							invalid_neighborhoods.insert(parent_index);
						}
					}
				}


				{
					ZoneScopedN("Neighbor Update");

					std::unordered_set<size_t> secondary_invalid_neighborhoods;

					std::vector<size_t> invalid_neighborhoods_vector{invalid_neighborhoods.begin(), invalid_neighborhoods.end()};

#pragma omp parallel
					{
						std::vector<size_t> secondary_invalid_neighborhoods_private;

#pragma omp for
						for (size_t node_index: invalid_neighborhoods_vector) {

							domain.update_neighbors(node_index);
							// compute_slope(node_index);// TODO: not technically necessary

							for (int dim = 0; dim < NumDims; dim++) {
								for (int dir = 0; dir < 2; dir++) {
									size_t neighbor_index = domain.tree[node_index].neighbors.get(dim, dir);
									if (neighbor_index != 0 && (domain.tree[neighbor_index].is_active || !domain.tree[neighbor_index].is_leaf)) {
										domain.update_neighbors(neighbor_index);
									}
								}
							}
						}

#pragma omp critical
						{
							secondary_invalid_neighborhoods.insert(secondary_invalid_neighborhoods_private.begin(), secondary_invalid_neighborhoods_private.end());
						}
					}

					for (size_t node_index: secondary_invalid_neighborhoods) {
						if (!invalid_neighborhoods.contains(node_index))
							domain.update_neighbors(node_index);
					}
				}
			}// spatial refinement

			// Temporal refinement
			{
				ZoneScopedN("ACTI reassignment");
#pragma omp parallel
				{

					std::vector<size_t> new_acti_cluster_private;
					std::vector<size_t> lowered_cells_private;
					std::vector<size_t> raised_cells_private;

#pragma omp for
					for (size_t i_ind = 0; i_ind < acti_clusters[acti_level].size(); i_ind++) {
						size_t node_index = acti_clusters[acti_level][i_ind];
						auto &node = domain.tree[node_index];

						scalar_t new_max_dt = model.max_delta_time(node.cell);

						node.max_dt = new_max_dt;
						node.cfl = dt / node.max_dt;



						if (!node.is_leaf || node.is_garbage) {
							continue;
						}

						/* ACTI counter of 1 means that level is synchronized with level n-1, and has been updated twice*/
						if (node.cfl < 0.5 * config.max_cfl && acti_counter[acti_level] == 1 && acti_level > 0) {
							lowered_cells_private.push_back(node_index);
							node.cfl *= 2;
						} else if (node.cfl > config.max_cfl && acti_level < MAX_LEVEL - 1) {

							int acti_raise = std::log2(node.cfl / config.max_cfl) + 1;

							if(acti_level + acti_raise < MAX_LEVEL) {
								raised_cells_private.push_back(node_index);
								node.acti_level = acti_level + acti_raise;
								node.cfl /= 1 << acti_raise;
							}
						} else {
							new_acti_cluster_private.push_back(node_index);
						}
					}


#pragma omp critical
					{
						new_acti_cluster.insert(new_acti_cluster.end(), new_acti_cluster_private.begin(), new_acti_cluster_private.end());
						if (acti_level > 0) acti_buffers[acti_level - 1].insert(acti_buffers[acti_level - 1].end(), lowered_cells_private.begin(), lowered_cells_private.end());


						for (int i = 0; i < raised_cells_private.size(); i++) {
							int acti_level = domain.tree[raised_cells_private[i]].acti_level;
							acti_clusters[acti_level].push_back(raised_cells_private[i]);
						}
					}
				}

				acti_clusters[acti_level] = new_acti_cluster;
			}// Temporal refinement
		}


		/**
		 * @brief Runs the integrator.
		 * 
		 * Terminates when the simulation time exceeds the end time specified by the scene.
		 */
		scalar_t integrate(auto substep_hook, bool signal, bool& force_break) {
			spdlog::debug("[Step {}]", n_global_steps);
			spdlog::debug("Global dt: {:.3e}", global_dt);
			spdlog::debug("Max. ACTI Level: {}", max_acti_level);


			global_step_start_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();

			/*
				Loops through ACTI levels in the correct order. e.g. for MAX_LEVEL = 3, the order is 2,2,1,2,2,1,0
			*/
			for (int acti_seq = 1; acti_seq <= (1 << (MAX_LEVEL - 1)); acti_seq++) {
				for (int l = 0; l < MAX_LEVEL; l++) {
					if (acti_seq % (1 << l) == 0) {
						ZoneScoped;

						int acti_level = MAX_LEVEL - l - 1;

						if (acti_clusters[acti_level].size() > 0) {
							if (acti_level > max_acti_level) {
								max_acti_level = acti_level;
								acti_time[acti_level] = acti_time[acti_level - 1];
							}
						}

						if (acti_level > max_acti_level) {
							continue;
						}

						//fmt::print("\rIntegrating ACTI Level {}...", acti_level);


						flux_computation(acti_level);
						cell_update(acti_level, signal, force_break);

						if (force_break) {
							return global_dt;
						}

						slope_update(acti_level);
						if constexpr (Model::Multiphase) {
							smooth_alpha(acti_clusters[acti_level]);
							normal_update(acti_level);
							curvature_update(acti_level);
							smooth_curvature(acti_clusters[acti_level]);
						}
						adaptive_refinement(acti_level);

						acti_counter[acti_level] = (acti_counter[acti_level] + 1) % 2;
						acti_time[acti_level] += global_dt / (1 << acti_level);

						flush_acti_buffer(acti_level);

						n_substeps++;

						substep_hook(*this, acti_level, acti_time[acti_level], n_substeps, global_dt / (1 << acti_level));
					}
				}
			}

			scalar_t end_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
			scalar_t duration = (end_time - global_step_start_time) / 1000.0;
			runtime_duration += duration;

			//fmt::print("\n---------------------------------------- \n");

			/*// otpimizing the global dt from time to time, after te --- print since it prits in the function
			if (iterations_since_last_global_dt_optimization * last_global_dt_optimization_diff_percentage_change > 10. || iterations_since_last_global_dt_optimization > 100.) {
				std::vector<size_t> leaves;
				for (int i = 1; i < domain.tree.size(); ++i) {
					auto &node = domain.tree[i];

					if (node.is_leaf && node.is_active) {
						leaves.push_back(i);
					}
				}
				global_dt = _compute_best_global_dt_simple(leaves);
				iterations_since_last_global_dt_optimization = 1;
			} else {
				iterations_since_last_global_dt_optimization++;
			}*/

			//fmt::print("Step {}, t = {:2e}, step_runtime = {:2e}, total_runtime = {:2e}, simulation_s_per_runtime_s: {:2e}\n", n_global_steps, acti_time[0], duration, runtime_duration, acti_time[0] / runtime_duration);


			int n_active_cells = 0;
			for (int ll = 0; ll < MAX_LEVEL; ll++) {
				n_active_cells += acti_clusters[ll].size();
			}

			scalar_t memory_efficiency = n_active_cells / (scalar_t) (domain.tree.size() - 1);
			n_global_steps++;

			if (memory_efficiency < 0.2) {
				spdlog::debug("Memory efficiency threshold met, garbage collecting...");
				gc();
			}


			return global_dt;
		}

		auto get_nodes() const {
			return domain.tree;
		}

		void for_each_active_cell(auto action) const {
			int i = 0;
			for (int level = 0; level < MAX_LEVEL; level++) {
				for (size_t node_index: acti_clusters[level]) {
					auto &node = domain.tree[node_index];

					action(i, node);
					i++;
				}
			}

			for (int level = 0; level < MAX_LEVEL; level++) {
				for (size_t node_index: acti_buffers[level]) {
					auto &node = domain.tree[node_index];

					action(i, node);
					i++;
				}
			}
		}

		void for_each_boundary_cell(auto action) const {
			for (size_t node_index : domain.boundary_cell_set) {
				auto &node = domain.tree[node_index];

				action(node);
			}
		}

		size_t n_active_cells() const {
			size_t n = 0;
			for (int level = 0; level < MAX_LEVEL; level++) {
				n += acti_clusters[level].size();
			}
			for (int level = 0; level < MAX_LEVEL; level++) {
				n += acti_buffers[level].size();
			}
			return n;
		}

		size_t get_cell_index(vecn_t pos) const {
			return domain.find(pos, domain.max_depth);
		}

		auto& get_node(size_t index) const {
			return domain.tree[index];
		}


		model::primitive_t<Model> get_primitive(vecn_t pos) const {
			size_t index = domain.find(pos, domain.max_depth);

			return domain.tree[index].cell.get_p(pos, domain.tree[index].cell.t);
		}

		void save_debug_info(int step) {
			//domain.debug(step);
		}
	};


}// namespace dacti::integrator
