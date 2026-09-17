#pragma once

#include "integrator/quadtree_domain.hpp"
#include "scene/mesh.hpp"
#include "scene/common.hpp"

#include <igl/AABB.h>
#include <igl/orient_outward.h>
#include <igl/orientable_patches.h>
#include <igl/per_edge_normals.h>
#include <igl/per_face_normals.h>
#include <igl/per_vertex_normals.h>
#include <igl/remove_duplicate_vertices.h>
#include <igl/signed_distance.h>
#include <igl/unique_edge_map.h>
#include <igl/writeOBJ.h>
#include <igl/writeSTL.h>

#include <Eigen/Dense>

#include <limits>
#include <optional>
#include <unordered_set>


namespace dacti::scene {


	template<typename Model>
	struct scene {

		/***
		Vector type corresponding to the model's number of dimensions,
		either vec2_t or vec3_t
		**/
		using vecn_t = linalg::vec<scalar_t, Model::NumDims>;

		/*** 
        Boundary condition function type
        (x, n) -> (boundary_t)
        ***/
		using bc_t = std::function<boundary_t<Model>(vecn_t, vecn_t)>;

		/***
        Initial condition function type

        (x) -> (primitive_t)
        ***/

		using ic_t = std::function<typename Model::primitive_t(vecn_t)>;

		struct initial_t {
			ic_t p;
			std::string type;
			size_t jump_axis;
			scalar_t jump_location;

			bool diffuse_ic;
		};

		struct mesh_object {
			mesh m;
			std::string type;
			std::optional<bc_t> boundary;
		};

		int min_refinement_level = 4;

		int object_refinement_level = 8;
		scalar_t refinement_radius = 3.0;
		scalar_t side_length = 2.0;
		vecn_t active_size = vecn_t::constant(side_length);
		vec2_t ref_error = {5e-3, 1e-2};
		size_t max_refinement_level = 8;
		size_t max_refinement_level_geom = 11;

		Model::primitive_t reference_state;
		vecn_t reference_velocity;
		vec2_t reference_density;

		struct refinement_zone {
			vec3_t x0;
			vec3_t x1;
			transform t;
			size_t refinement_level;

			[[nodiscard]] bool contains(const vec3_t& x) const {
				vec3_t x_local = t.transform_point_inverse(x);

				return x_local.cwiseLesserThan(x1).all() && x_local.cwiseGreaterThan(x0).all();
			}
		};

		std::vector<refinement_zone> zones;

		std::string name = DACTI_EXAMPLE_NAME;

		std::string out_dir;

		std::vector<mesh_object> mesh_objects;

		initial_t initial_condition;

		std::array<std::optional<std::array<bc_t, 2>>, Model::NumDims> domain_boundary_conditions;

		using domain_t = integrator::_internal::quadtree_domain<Model, scene<Model>>;
		using node_t = domain_t::node;
		using cell_t = integrator::_internal::linear_cell<Model>;

		/***
		Default constructor

		Constructs an empty periodic scene with no meshes and zero initial condition
		***/
		scene() : initial_condition(
			[](auto) {return Model::primitive_t::Zero();},
			"uniform", 0, 0.0, false) {}

		void add_mesh(const mesh &m, std::string type, std::optional<bc_t> boundary) {
			mesh_object obj;

			obj.m = m;
			obj.type = type;
			obj.boundary = boundary;

			mesh_objects.push_back(obj);
		}

		void add_mesh_group(const std::vector<mesh>& meshes, std::string type, std::optional<bc_t> boundary) {
			for (const mesh &m: meshes) {
				add_mesh(m, type, boundary);
			}
		}

		void set_boundary_condition(int dim, auto negative, auto positive) {
			domain_boundary_conditions[dim] = std::array<bc_t, 2>{
			        bc_t{negative},
			        bc_t(positive)};
		}

		domain_info<Model> get_domain_info() const {
			domain_info<Model> info;


			info.side_length = side_length;

			for (int i = 0; i < Model::NumDims; i++) {
				info.periodic[i] = !domain_boundary_conditions[i].has_value();
			}

			info.active_size = active_size;

			return info;
		}

		runtime_numeric_info get_runtime_numeric_info(cell_geometry<Model> geom) const {
			return runtime_numeric_info {
				.max_level = max_refinement_level,
				.max_error = ref_error[1],
				.min_error = ref_error[0],
				.max_cfl = 0.4, // unused at the moment
			};
		}

		bool is_outside_boundary(vecn_t q) const {
			for (int mi = 0; mi < mesh_objects.size(); mi++) {
				const mesh &obj = mesh_objects[mi].m;

				if (obj.outer_dir) {
					vecn_t n, c;
					double dist = closest_mesh_point(obj, q, c, n);
					
					if ((q - c).dot(obj.outer_dir.value()) > 0) {
						return true;
					} else {
						return false;
					}
				}
			}

			return false;
		}

		boundary_t<Model> nearest_boundary(vecn_t point, vecn_t& wall_pos) const {
			scalar_t min_dist = std::numeric_limits<scalar_t>::max();

			boundary_t<Model> bc_min;

			for (int mi = 0; mi < mesh_objects.size(); mi++) {
				if (mesh_objects[mi].type != "solid")
					continue;

				const mesh &obj = mesh_objects[mi].m;
				vecn_t n, c;

				double dist = closest_mesh_point(obj, point, c, n);

				n /= n.norm();

				if (dist < min_dist) {
					min_dist = dist;

					assert(mesh_objects[mi].boundary);
					bc_min = mesh_objects[mi].boundary.value()(c, n);

					wall_pos = c;
				}
			}

			return bc_min;
		}

		bool raycast(vecn_t a, vecn_t b, scalar_t& t) const {
			for (int mi = 0; mi < mesh_objects.size(); mi++) {
				if (!mesh_objects[mi].boundary) {
					return false;
				}

				const mesh &obj = mesh_objects[mi].m;

				if(intersect(obj, a.template project<3>(), b.template project<3>(), t)) {
					return true;
				}
			}

			return false;
		}

		void compute_sdf(
			const std::vector<size_t>& node_set, 
			domain_t& domain, 
			std::vector<scalar_t>& sdf, 
			std::vector<size_t>& closest_mesh_object,
			bool set_active = true) const 
		{
			sdf.resize(domain.tree.size());
			closest_mesh_object.resize(domain.tree.size());

#pragma omp parallel for
			for(int i = 0; i < node_set.size(); i++) {
				size_t index = node_set[i];
				sdf[index] = std::numeric_limits<scalar_t>::max();
				closest_mesh_object[index] = 0;
			}

			for (int mi = 0; mi < mesh_objects.size(); mi++) {

				const mesh &obj = mesh_objects[mi].m;

				igl::WindingNumberAABB<Eigen::RowVector3d, Eigen::MatrixXd, Eigen::MatrixXi> wn_aabb(obj.V, obj.F);

#pragma omp parallel for
				for(int i = 0; i < node_set.size(); i++) {
					size_t index = node_set[i];
					node_t &n = domain.tree[index];
					cell_t &cell = n.cell;

					scalar_t dist = igl::signed_distance_winding_number(obj.aabb, obj.V, obj.F, wn_aabb, cell.center.template to_iterable<Eigen::RowVector3d>());

					if (dist < sdf[index]) {
						closest_mesh_object[index] = mi;
						sdf[index] = dist;
					}

					if(set_active) {
						if (sdf[index] < 0.0) {
							n.is_active = !mesh_objects[closest_mesh_object[index]].boundary.has_value();
						} else {
							n.is_active = true;
						}
					}
				}
			}
		}

		void compute_node_boundaries(const std::vector<size_t>& node_set, const std::vector<scalar_t>& sdf, domain_t& domain, std::unordered_set<size_t>& split_set, bool raytrace = true) const {
#pragma omp parallel for
			for(int i = 0; i < node_set.size(); i++) {
				size_t index = node_set[i];
				node_t &n = domain.tree[index];
				cell_t &cell = n.cell;

				bool has_open_face = false;
				bool has_object_boundary = false;

				n.boundaries.clear();

				for (int dim = 0; dim < Model::NumDims; dim++) {
					for (int dir = 0; dir < 2; dir++) {

						vecn_t neighbor_center = cell.center + vecn_t::unit(dim) * (2 * dir - 1) * cell.size;

						if (domain_boundary_conditions[dim] && neighbor_center[dim] * (2 * dir - 1) > active_size[dim] / 2.0) {

							n.boundaries.get(dim, dir) = domain_boundary_conditions[dim].value()[dir](cell.center, -vecn_t::unit(dim) * (2 * dir - 1));

						} else {
							size_t neighbor_index = domain.find(neighbor_center, n.tree_level);

							bool sdf_boundary = domain.tree[neighbor_index].is_active != n.is_active;

							scalar_t t;
							bool ray_boundary = raycast(cell.center, neighbor_center, t) && raytrace;

							if (sdf_boundary || ray_boundary) {
								vecn_t wall_pos;
								n.boundaries.get(dim, dir) = nearest_boundary(cell.get_center(), wall_pos);
								n.can_unsplit = false;
								has_object_boundary = true;

							} else {
								has_open_face = true;
							}
						}
					}
				}

				if(!has_open_face) {
					n.is_active = false;
				}

				if(has_object_boundary) {
					n.can_unsplit = false;
					n.is_boundary = true;
#pragma omp critical
					{
					    domain.boundary_cell_set.insert(index);
					};
				}

				if(n.should_split) {
#pragma omp critical
					{
						split_set.insert(index);
					}
				}
			}
		}

		bool can_split(vecn_t x, size_t current_level) const {
			if(current_level < max_refinement_level)
				return true;

			for(const auto& zone : zones) {
				if(current_level < zone.refinement_level && zone.contains(x.template project<3>())) {
					return true;
				}
			}

			return false;
		}

		void detect_splits(
			const std::vector<size_t>&node_set, 
			const std::vector<scalar_t>& sdf, 
			const std::vector<size_t>& closest_mesh_object, 
			domain_t& domain, 
			std::unordered_set<size_t>&split_set) const 
		{
#pragma omp parallel for
			for(int i = 0; i < node_set.size(); i++) {
				size_t index = node_set[i];
				node_t &n = domain.tree[index];
				cell_t &cell = n.cell;

				// split if below the minimum refinement level
				if(n.tree_level < min_refinement_level) {
					n.should_split = true;
					n.can_unsplit = false;
				}

				// split if close to a geometry
				if (std::abs(sdf[index]) < cell.size * refinement_radius) {
					if (mesh_objects[closest_mesh_object[index]].type == "solid") {
						if (n.tree_level < max_refinement_level_geom) {
							n.should_split = true;
							n.can_unsplit = false;
						}
					} else {
						if (n.tree_level < max_refinement_level) {
							n.should_split = true;
							n.can_unsplit = true;
						}
					}
				}
				
				// split if close to a inflow boundary
				for (int dim = 0; dim < Model::NumDims; dim++) {
					for (int dir = 0; dir < 2; dir++) {
						if (n.boundaries.get(dim, dir)) {
							if (n.boundaries.get(dim, dir)->type == boundary_t<Model>::Type::inflow) {
								if (n.tree_level < max_refinement_level) {
									n.should_split = true;
									n.can_unsplit = true;
								}
							}
						}
					}
				}

				// split if close to an initial jump
				if (initial_condition.type == "jump") {
					if (std::abs(cell.center[initial_condition.jump_axis] - initial_condition.jump_location) < cell.size) {
						if (n.tree_level < max_refinement_level) {
							n.should_split = true;
							n.can_unsplit = true;
						}
					}
				}

				// for(const auto& zone : zones) {
				// 	if(zone.contains(cell.center.template project<3>()) && n.tree_level < zone.refinement_level) {
				// 		n.should_split = true;
				// 	}
				// }

				if(n.should_split) {
#pragma omp critical
					{
						split_set.insert(index);
					}
				}

			}
		}

		void split_detected_nodes(std::unordered_set<size_t>&split_set, domain_t& domain, std::vector<size_t>&node_set) const {
			node_set.clear();

			std::unordered_set<size_t> secondary_splits;

			for(size_t index: split_set) {

				if(!domain.tree[index].is_leaf) continue;

				domain.split(index);

				assert(domain.tree[index].is_leaf == false);
				assert(domain.tree[domain.tree[index].parent_index].tree_level == domain.tree[index].tree_level - 1);

				domain.tree[index].child_indices.for_each([&](size_t child_index) {
					assert(domain.tree[child_index].parent_index == index);
					assert(domain.tree[child_index].is_leaf);
					assert(domain.tree[child_index].tree_level == domain.tree[index].tree_level + 1);

					domain.tree[child_index].can_unsplit = domain.tree[index].can_unsplit;


					node_set.push_back(child_index);
				});

				domain.tree[index].should_split = false;
			}
		}

		void fix_boundary(domain_t& domain) const {

			std::unordered_set<size_t> new_leaves;

			for(size_t index = 0; index < domain.tree.size(); index++) {
				if(!domain.tree[index].is_active && domain.tree[index].is_leaf) {
					for (int dim = 0; dim < Model::NumDims; dim++) {
						for (int dir = 0; dir < 2; dir++) {
							vecn_t neighbor_center = domain.tree[index].cell.center + vecn_t::unit(dim) * (2 * dir - 1) * domain.tree[index].cell.size;

							while (true) {
								size_t neighbor_index = domain.find(neighbor_center, domain.tree[index].tree_level);

								if (neighbor_index && domain.tree[neighbor_index].is_active && domain.tree[neighbor_index].tree_level < domain.tree[index].tree_level) {
									domain.split(neighbor_index);

									if(new_leaves.contains(neighbor_index)) {
										new_leaves.erase(neighbor_index);
									}

									domain.tree[neighbor_index].child_indices.enumerate([&](int ci, size_t child_index) {
										domain.tree[child_index].can_unsplit = domain.tree[neighbor_index].can_unsplit;

										for(int dim = 0; dim < Model::NumDims; dim++) {
											for(int dir = 0; dir < 2; dir++) {
												if((ci & (1 << dim)) == dir << dim)
													domain.tree[child_index].boundaries.get(dim, dir) = domain.tree[neighbor_index].boundaries.get(dim, dir);
											}
										}

										domain.tree[child_index].is_active = true;
										new_leaves.insert(child_index);
									});
								} else {
									break;
								}
							}
						}
					}
				}
			}

			for(size_t index  : new_leaves) {
				node_t &n = domain.tree[index];
				n.boundaries.clear();

				for (int dim = 0; dim < Model::NumDims; dim++) {
					for (int dir = 0; dir < 2; dir++) {

						vecn_t neighbor_center = n.cell.center + vecn_t::unit(dim) * (2 * dir - 1) * domain.tree[index].cell.size;

						size_t neighbor_index = domain.find(neighbor_center, n.tree_level);

						bool sdf_boundary = domain.tree[neighbor_index].is_active != n.is_active;

						scalar_t t;
						bool ray_boundary = raycast(n.cell.center, neighbor_center, t);

						if (sdf_boundary || ray_boundary) {
							vecn_t wall_pos;
							if (ray_boundary)
								n.boundaries.get(dim, dir) = nearest_boundary(n.cell.get_center(), wall_pos);
							else
								n.boundaries.get(dim, dir) = nearest_boundary(n.cell.get_center(), wall_pos);
						}
					}
				}
			}

			for(size_t index = 0; index < domain.tree.size(); index++) {
				node_t &n = domain.tree[index];

				if (n.is_active && n.is_leaf) {



					for (int dim = 0; dim < Model::NumDims; dim++) {
						for (int dir = 0; dir < 2; dir++) {
							if(n.boundaries.get(dim, dir)) {

								vecn_t neighbor_center = n.cell.center + vecn_t::unit(dim) * (2 * dir - 1) * domain.tree[index].cell.size;

								size_t neighbor_index = domain.find(neighbor_center, n.tree_level);
								if(neighbor_index && !domain.tree[neighbor_index].boundaries.get(dim, 1 - dir)) {
									n.boundaries.get(dim, dir) = std::nullopt;
								}
							}
						}
					}
				}
			}
		}

		void init_interface(scalar_t sdf, scalar_t closest_mesh_object, cell_t &cell) const {
			scalar_t alpha = 0.0;

			if (mesh_objects[closest_mesh_object].type == "droplet") {
				if (sdf < 0) alpha = 1.0;				
			} else if (mesh_objects[closest_mesh_object].type == "bubble") {
				if (sdf > 0) alpha = 1.0;
				sdf *= -1;
			} else {
				return;
			}

			// diffuse alpha field a little
			if (initial_condition.diffuse_ic) {
				if (std::abs(sdf) < cell.size * refinement_radius) {
					alpha = 0.5 * (1.0 - std::tanh(sdf / (side_length / (1 << max_refinement_level))));
				}
			}

			cell.p[0] = reference_density[0] * alpha;
			cell.p[1] = reference_density[1] * (1.0 - alpha);
			cell.p[Model::ia] = alpha;
		}

		void init_domain(integrator::_internal::quadtree_domain<Model, scene<Model>>& domain) const {
			std::vector<size_t> node_set;

			node_set.push_back(1);

			spdlog::info("Constructing initial domain...");

			std::vector<scalar_t> sdf = {-1.0, 0.0};
			std::vector<size_t> closest_mesh_object = {0, 0};

			int level = 0;
			while (!node_set.empty()) {
				spdlog::info("Tree level {}: {} Nodes", level, node_set.size());
				level++;

				compute_sdf(node_set, domain, sdf, closest_mesh_object);

				std::unordered_set<size_t> split_set;
				compute_node_boundaries(node_set, sdf, domain, split_set);
				detect_splits(node_set, sdf, closest_mesh_object, domain, split_set);
				split_detected_nodes(split_set, domain, node_set);
			}

			if (mesh_objects.size() == 0) {
#pragma omp parallel for
				for (int i = 0; i < domain.tree.size(); i++) {
					node_t &node = domain.tree[i];

					if (node.is_leaf) {
						node.is_active = true;
					}
				}
			}

			for(int i = 0; i < 10; i++)
				fix_boundary(domain);

			size_t n_active_cells = 0;
#pragma omp parallel for
			for(size_t index = 0; index < domain.tree.size(); index++) {
				node_t& n = domain.tree[index];

				// check if cell is outside of active domain
				for (size_t dim = 0; dim < Model::NumDims; dim++) {
					if (n.cell.center[dim] > 0.5 * active_size[dim] || n.cell.center[dim] < -0.5 * active_size[dim]) {
						n.is_active = false;
					}
				}

				if(n.is_active && n.is_leaf) {
					n.cell.p = initial_condition.p(n.cell.get_center());

					if constexpr (Model::Multiphase && Model::NumDims > 1) {
						init_interface(sdf[index], closest_mesh_object[index], n.cell);
					}
#pragma omp atomic
					n_active_cells++;
				}
			}



			spdlog::info("Final Tree Size: {} Nodes", domain.tree.size());
			spdlog::info("Active Cells: {}", n_active_cells);
		}

		const std::string& get_simulation_name() const {
			return name;
		}
	};

}// namespace dacti::scene
