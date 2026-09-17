#pragma once

#include <Eigen/Dense>
#include <igl/readSTL.h>
#include <fstream>

#include <toml++/toml.hpp>
#include "util.hpp"

#include "geometry.hpp"
#include "geometry_to_mesh.hpp"

namespace dacti::config::geometry {

	struct mesh_data {
		Eigen::MatrixXd V;
		Eigen::MatrixXi F;
		Eigen::MatrixXd N;
		bool is_smooth = false;
		std::optional<vec2_t> outer_dir = std::nullopt;

		/**
		 * @brief Constructor for geometry from stl files
		 */
		mesh_data(const std::string& filename) {
			std::ifstream in(filename);
			igl::readSTL(in, V, F, N);
		};

		/**
		 * @brief Constructor for build-in 2D geometries
		 */
		mesh_data(toml::table p_tbl) {
			std::string primitive_type = get_entry<std::string>(p_tbl, "shape");

			if(primitive_type == "ellipse") {
				scalar_t a = get_entry<scalar_t>(p_tbl, "a");
				scalar_t b = get_entry<scalar_t>(p_tbl, "b");

				curve_to_3d_mesh(
					ellipse(a, b),
					0.0,
					2* std::numbers::pi,
					1e-3,
					4,
					13,
					2.0
				);
			}
			else if(primitive_type == "circle") {
				scalar_t r = get_entry<scalar_t>(p_tbl, "radius");

				curve_to_3d_mesh(
						circle(r),
						0.0,
						2* std::numbers::pi,
						1e-3,
						4,
						13,
						2.0
				);
			}
			else if(primitive_type == "naca_airfoil") {
				scalar_t m = get_entry<scalar_t>(p_tbl, "camber");
				scalar_t p = get_entry<scalar_t>(p_tbl, "position");
				scalar_t t = get_entry<scalar_t>(p_tbl, "thickness");

				curve_to_3d_mesh(
						naca_4digit_airfoil(m, p, t),
						-1.0,
						1.0,
						1e-3,
						4,
						13,
						2.0
				);
			}
			else if(primitive_type == "Joukowski_airfoil") {
				scalar_t m = get_entry<scalar_t>(p_tbl, "camber");
				scalar_t t = get_entry<scalar_t>(p_tbl, "thickness");
				scalar_t delta = get_entry<scalar_t>(p_tbl, "trailing_edge_angle", 0.0);

				curve_to_3d_mesh(
						Joukowski_airfoil(m, t, delta),
						0.0,
						2* std::numbers::pi,
						1e-3,
						4,
						13,
						2.0
				);
			}
			else if(primitive_type == "line") {
				scalar_t length = get_entry<scalar_t>(p_tbl, "length", 0.0);

				Eigen::MatrixXd vertices(2, 2);

				if (length > 0.0) {
					vertices << -length/2.0, 0,
								length/2.0, 0;
				} else {
					vec2_t v1 = get_entry<vec2_t>(p_tbl, "v1");
					vec2_t v2 = get_entry<vec2_t>(p_tbl, "v2");

					vertices << v1[0], v1[1],
								v2[0], v2[1];
				}

				polygon line{vertices};

				polygon_to_3d_mesh(line);
			}
			else if (primitive_type == "diamond") {
				scalar_t a = get_entry<scalar_t>(p_tbl, "width");
				scalar_t b = get_entry<scalar_t>(p_tbl, "height");

				Eigen::MatrixXd vertices(4, 2);

				vertices << 0, b/2,
							a/2, 0,
							0, -b/2,
							-a/2, 0;

				polygon diamond{vertices};

				polygon_to_3d_mesh(diamond);
			}
			else if (primitive_type == "quadrilateral") {
				vec2_t v1 = get_entry<vec2_t>(p_tbl, "v1");
				vec2_t v2 = get_entry<vec2_t>(p_tbl, "v2");
				vec2_t v3 = get_entry<vec2_t>(p_tbl, "v3");
				vec2_t v4 = get_entry<vec2_t>(p_tbl, "v4");

				Eigen::MatrixXd vertices(4, 2);

				vertices << v1[0], v1[1],
							v2[0], v2[1],
							v3[0], v3[1],
							v4[0], v4[1];

				polygon quadrilateral{vertices};

				polygon_to_3d_mesh(quadrilateral);
			}
			else if (primitive_type == "triangle") {
				vec2_t v1 = get_entry<vec2_t>(p_tbl, "v1");
				vec2_t v2 = get_entry<vec2_t>(p_tbl, "v2");
				vec2_t v3 = get_entry<vec2_t>(p_tbl, "v3");

				Eigen::MatrixXd vertices(3, 2);

				vertices << v1[0], v1[1],
							v2[0], v2[1],
							v3[0], v3[1];

				polygon triangle{vertices};

				polygon_to_3d_mesh(triangle);
			}
			else {
				spdlog::error("Unknown shape type '{}'.", primitive_type);
				throw std::runtime_error("Unknown shape type");
			}

			if (p_tbl["outer_dir"]) {
				outer_dir = get_entry<vec2_t>(p_tbl, "outer_dir");
			}
		}

		void curve_to_3d_mesh(const curve_base& curve, scalar_t t_min, scalar_t t_max,
                            scalar_t max_error, int min_level, int max_level, scalar_t extrusion_height) {
			std::vector<scalar_t> adaptive_sampling = compute_adaptive_sampling(curve, t_min, t_max, max_error, min_level, max_level);

			extract_vertices(curve, adaptive_sampling, V, N,  extrusion_height);

			size_t num_2d_vertices = V.rows() / 2;

			create_side_faces(curve, F, num_2d_vertices);

			is_smooth = true;
		}

		void polygon_to_3d_mesh(const polygon &poly) {
			extract_polygon_vertices(poly, V, N, 2.0);

			size_t num_2d_vertices = V.rows() / 2;
			create_side_faces_polygon(F, num_2d_vertices);

			is_smooth = false;
		}
	};
}