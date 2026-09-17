#pragma once

#include "scene/scene.hpp"
#include <dacti.hpp>
#include <model/model.hpp>

namespace dacti::driver::observers {
	template<typename Model>
	struct aerodynamic {
		static constexpr size_t NumObservables = 2;
		static constexpr size_t NumInjections = 2;


		static_assert(Model::NumDims == 2, "Only 2D cases are supported at the moment.");


		/**
		TODO: The following io functionality should be standardized.
		TODO: Only works for 2D cases at the moment.
		**/

		/**
		@brief Current step of the simulation
		**/
		mutable int step = 0;

		/**
		@brief Boundary mesh along which to sample pressure, lazily initialized
		**/
		mutable bool mesh_initialized = false;
		mutable int n_samples = -1;
		mutable std::vector<vec2_t> mesh_line_centers;// centers of the line segments
		mutable std::vector<scalar_t> mesh_areas;     // area of the line segments
		mutable std::vector<vec2_t> mesh_normals;     // normals of the line segments

		/**
		@brief Sample resolution for the pressure distribution, given in number of points per unit length
		**/
		int sample_resolution;

		void ensure_sample_points(const scene::scene<Model> &scene) const {
			if (mesh_initialized) return;

			n_samples = 0;

			for (auto mesh_object: scene.mesh_objects) {
				scene::mesh m = mesh_object.m;
				Eigen::MatrixXd V = m.V;

				int N = V.rows();

				for (int i = 0; i < N; i += 2) {
					// TODO: Right now mesh periodicity/watertightness is assumed.
					vec2_t a{V(i, 0), V(i, 1)};
					vec2_t b{V((i + 2) % N, 0), V((i + 2) % N, 1)};

					// Constant for the line segment
					vec2_t ab = b - a;
					scalar_t length = ab.norm();
					vec2_t normal = (ab / length).rotaten90();


					int n_samples_local = std::max(static_cast<int>(sample_resolution * length), 1);

					for (int j = 0; j < n_samples_local; j++) {
						vec2_t sample_pos = a + (j + 0.5) * ab / n_samples_local;

						sample_pos -= normal * 0.01;// move the sample point slightly off the surface

						mesh_line_centers.push_back(sample_pos);
						mesh_areas.push_back(length / n_samples_local);
						mesh_normals.push_back(normal);
					}

					n_samples += n_samples_local;
				}
			}

			mesh_initialized = true;
		}

		aerodynamic(int sample_resolution = 10) : sample_resolution(sample_resolution) {}

		/**
		@brief Run the observer, computes the lift and drag coefficients and prints the pressure distribution to a file
		**/
		template<typename Integrator, typename Scene>
		linalg::vec<scalar_t, NumObservables> observe(const Integrator &integrator, const Scene &scene, std::array<std::vector<scalar_t>, NumInjections> &injections) const {
			ZoneScoped;
			ensure_sample_points(scene);

			scalar_t rho_ref = scene.reference_state[0];
			scalar_t p_ref = scene.reference_state[Model::ip];
			auto vel_ref = scene.reference_velocity;

			std::vector<scalar_t> Cp;

			// reciprocal of the reference kinetic energy
			scalar_t e_ref_r = 2.0 / (rho_ref * vel_ref.squaredNorm());

			for (int i = 0; i < n_samples; i++) {
				size_t cell_index = integrator.get_cell_index(mesh_line_centers[i]);

				Cp.push_back((integrator.get_node(cell_index).cell.p[Model::ip] - p_ref) * e_ref_r);
			}

			// auto filename = scene.out_dir + "/aerodynamics_" + scene.name + "_" + std::to_string(step) + ".csv";
			// std::ofstream file(filename);
			// file << "x,y,nx,ny,a,Cp\n";

			// for(int i = 0; i < n_samples; i++) {
			// 	file << mesh_line_centers[i][0] << "," << mesh_line_centers[i][1] << "," << mesh_normals[i][0] << "," << mesh_normals[i][1] << "," << mesh_areas[i] << "," << Cp[i] << "\n";
			// }

			integrator.for_each_active_cell([&](int i, auto &node) {
				scalar_t C_p = 0.0;
				bool ObjectSurface = false;
				if (node.is_boundary) {
					C_p = (node.cell.p[Model::ip] - p_ref) / (0.5 * rho_ref * vel_ref.squaredNorm());
					ObjectSurface = true;
				}

				injections[0][i] = C_p;
				injections[1][i] = ObjectSurface;
			});

			scalar_t Cl = 0.0, Cd = 0.0;

			for (int i = 0; i < n_samples; i++) {
				Cl += Cp[i] * mesh_areas[i] * mesh_normals[i][1];
				Cd += Cp[i] * mesh_areas[i] * mesh_normals[i][0];
			}

			step++;

			return {Cl, Cd};
		}

		std::string get_name() const {
			return "Aerodynamic";
		}

		std::vector<std::string> get_observable_names() const {
			return {"Cl", "Cd"};
		}

		std::vector<std::string> get_injection_names() const {
			return {"Cp", "ObjectSurface"};
		}
	};
}// namespace dacti::driver::observers