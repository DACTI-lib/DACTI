#pragma once

#include <core/linalg.hpp>
#include <dacti.hpp>


namespace dacti::driver::observers {
	template<typename ReferenceFunction>
	struct analytic {
		static constexpr size_t NumObservables = 2;
		static constexpr size_t NumInjections = 2;

		ReferenceFunction reference_function;

		template<typename Integrator, typename Scene>
		linalg::vec<scalar_t, NumObservables> observe(const Integrator &integrator, const Scene &scene, std::array<std::vector<scalar_t>, NumInjections> &injections) const {
			ZoneScoped;

			double l2_error = 0.0;
			double linfty_norm = 0.0;

			double t = integrator.acti_time[0];

			integrator.for_each_active_cell([&](int i, auto &node) {
				auto center = node.cell.get_center();
				auto vol = node.cell.volume();


				auto ref = reference_function(center, t)[0];
				auto p = node.cell.get_p(center, node.cell.get_t())[0];

				linfty_norm = std::max(linfty_norm, std::fabs(p - ref));

				l2_error += (p - ref) * (p - ref) * vol;

				injections[0][i] = std::fabs(p - ref);
				injections[1][i] = ref;
			});

			double sim_area = scene.domain_size().product();

			l2_error = std::sqrt(l2_error / sim_area);

			return {l2_error, linfty_norm};
		}

		std::string get_name() const {
			return "Analytic";
		}

		std::vector<std::string> get_observable_names() const {
			return {"L2 Error", "Linf Error"};
		}

		std::vector<std::string> get_injection_names() const {
			return {"Abs. Error", "Reference"};
		}
	};
}// namespace dacti::driver::observers