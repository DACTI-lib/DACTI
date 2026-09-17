#pragma once

#include <dacti.hpp>
#include <model/model.hpp>

namespace dacti::driver::observers {
	template<typename Model>
	struct aerodynamic {
		static constexpr size_t NumObservables = 2;	
		static constexpr size_t NumInjections  = 2;

		template<typename Integrator, typename Scene>
		linalg::vec<scalar_t, NumObservables> observe(const Integrator &integrator, const Scene &scene, std::array<std::vector<scalar_t>, NumInjections> &injections) const {
			ZoneScoped;

			scalar_t rho_ref = scene.reference_state[0];
			scalar_t p_ref = scene.reference_state[Model::ip];
			auto vel_ref = scene.reference_velocity;

			scalar_t Cl = 0.0, Cd = 0.0;

			std::vector<scalar_t> Cp_upper, Cp_lower;
			std::vector<scalar_t> dx_upper, dx_lower;

			integrator.for_each_active_cell([&](int i, auto &node) {
				scalar_t Cp = 0.0;
				bool ObjectSurface = false;
				if (node.is_boundary) {
					Cp = (node.cell.p[Model::ip] - p_ref) / (0.5 * rho_ref * vel_ref.squaredNorm());
					if (node.cell.center[1] > 0) {
						Cp_upper.push_back(Cp);
						dx_upper.push_back(node.cell.size);
					} else {
						Cp_lower.push_back(Cp);
						dx_lower.push_back(node.cell.size);
					}
					ObjectSurface = true;
				}
				
				injections[0][i] = Cp;
				injections[1][i] = ObjectSurface;
			});

			for (int i = 0; i < Cp_upper.size(); i++) {
				Cl -= Cp_upper[i] * dx_upper[i];
			}
			for (int i = 0; i < Cp_lower.size(); i++) {
				Cl += Cp_lower[i] * dx_lower[i];
			}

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