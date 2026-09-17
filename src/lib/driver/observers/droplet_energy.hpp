#pragma once

#include "core/types.hpp"
#include <core/linalg.hpp>
#include <dacti.hpp>


namespace dacti::driver::observers {

	template<typename Model>
	struct droplet_energy {
		static constexpr size_t NumObservables = 2;
		static constexpr size_t NumInjections  = 0;

		template<typename Integrator, typename Scene>
		linalg::vec<scalar_t, NumObservables> observe(const Integrator &integrator, 
													  const Scene &scene, 
													  std::array<std::vector<scalar_t>, NumInjections> &injections) const 
		{
			ZoneScoped;

			scalar_t ke = 0;
			scalar_t Fs_x = 0, Fs_y = 0;
			scalar_t Etot = 0;

			integrator.for_each_active_cell([&](int i, auto &node) {
				scalar_t alpha = node.cell.get_p()[Model::ia];
				scalar_t vol = node.cell.volume();
				
				// if (alpha > 1e-10) {
				scalar_t rho = node.cell.get_p()[0] + node.cell.get_p()[1];
				typename Model::vecn_t velocity = node.cell.get_velocity();
				ke += vol * 0.5 * rho * velocity.squaredNorm();
				// }

				scalar_t norm = std::sqrt(node.cell.get_gradient()[0][Model::da] * node.cell.get_gradient()[0][Model::da] + 
										  node.cell.get_gradient()[1][Model::da] * node.cell.get_gradient()[1][Model::da]);
				Etot += vol * (0.5 * rho * velocity.squaredNorm() + Model::sigma * norm);

				// Fs_x += Model::sigma * node.cell.get_k()[Model::kappa] * node.cell.get_gradient()[0][Model::da] * node.cell.volume();
				// Fs_y += Model::sigma * node.cell.get_k()[Model::kappa] * node.cell.get_gradient()[1][Model::da] * node.cell.volume();
			});
			return {ke, Etot};
		}

		std::string get_name() const {
			return "droplet_energy";
		}

		std::vector<std::string> get_observable_names() const {
			return {"ke","Etot"};
		}

		std::vector<std::string> get_injection_names() const {
			return {};
		}
	};
}// namespace dacti::driver::observers