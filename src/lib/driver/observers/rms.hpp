#pragma once

#include <core/linalg.hpp>
#include <dacti.hpp>


namespace dacti::driver::observers {
	template<typename Model>
	struct rms_observer {
		static constexpr size_t NumObservables = Model::NumEq;
		static constexpr size_t NumInjections = 0;

		template<typename Integrator, typename Scene>
		linalg::vec<scalar_t, NumObservables> observe(const Integrator &integrator, const Scene &scene, std::array<std::vector<scalar_t>, NumInjections> &injections) const {
			ZoneScoped;

			auto rms = linalg::vec<scalar_t, NumObservables>::Zero();

			integrator.for_each_active_cell([&](int i, auto &node) {
				auto center = node.cell.get_center();
				auto vol = node.cell.volume();

				auto p = node.cell.get_p(center, node.cell.get_t());

				rms += p.cwiseMul(p) * vol;
			});

			double sim_area = scene.domain_size().product();

			rms = (rms / sim_area).cwiseSqrt();

			return rms;
		}

		std::string get_name() const {
			return "Analytic";
		}

		std::vector<std::string> get_observable_names() const {
			std::vector<std::string> names;

			for (size_t i = 0; i < NumObservables; i++) {
				names.push_back(fmt::format("p_{}_rms", i));
			}

			return names;
		}

		std::vector<std::string> get_injection_names() const {
			return {};
		}
	};
}// namespace dacti::driver::observers