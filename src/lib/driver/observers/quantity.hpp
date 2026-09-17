#pragma once

#include "core/types.hpp"
#include <core/linalg.hpp>
#include <cstddef>
#include <dacti.hpp>


namespace dacti::driver::observers {
	/**
	 *	@brief Observer that computes user-defined quantities at every output frame
	 */
	template<typename Func>
	struct quantity {
		size_t NumObs;				// number of observables
		size_t NumInj;				// number of injections
		Func compute_injections;	// lambda function that computes user-defined quantities
		std::vector<scalar_t> observables;
		std::vector<scalar_t> injections;
		std::vector<std::string> names;

		quantity(size_t NumObs, size_t NumInj, Func compute_observables, std::vector<std::string> names) 
			: NumObs(NumObs), NumInj(NumInj), observables(NumObs), injections(NumInj), compute_injections(compute_injections), names(names) {}

		/**
		 *	@brief Compute user-defined quantities for each active cell
		 *	@param integrator The integrator
		 */
		template<typename Integrator, typename Scene>
		void observe(const Integrator &integrator, const Scene &scene) {
			ZoneScoped;

			double t = integrator.acti_time[0];
			integrator.for_each_active_cell([&](size_t i, auto &node) {
				typename Scene::vecn_t x = node.cell.get_center();
				typename Scene::primitive_t p = node.cell.get_p(x, node.cell.get_t());

				injections = compute_injections(p, x, t);
			});
		}

		std::string get_name() const {
			return "Quantity Observer";
		}

		std::vector<std::string> get_observable_names() const {
			return names;
		}

		std::vector<std::string> get_injection_names() const {
			return names;
		}
	};
}// namespace dacti::driver::observers