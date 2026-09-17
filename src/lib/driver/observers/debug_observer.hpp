#pragma once

#include "scene/common.hpp"
#include <core/linalg.hpp>
#include <dacti.hpp>


namespace dacti::driver::observers {
	template<typename Model>
	struct debug_observer {
		static constexpr size_t NumObservables = 0;
		static constexpr size_t NumInjections = Model::NumDims;

		template<typename Integrator, typename Scene>
		linalg::vec<scalar_t, NumObservables> observe(const Integrator &integrator, const Scene &scene, std::array<std::vector<scalar_t>, NumInjections> &injections) const {
			ZoneScoped;

			integrator.for_each_active_cell([&](int i, auto &node) {
				vec_t<Model::NumDims> normal = vec_t<Model::NumDims>::Zero();

				for(int dim = 0; dim < Model::NumDims; dim++) {
					for (int dir = 0; dir < 2; dir++) {

						if(node.boundaries.get(dim, dir).has_value()) {

							scene::boundary_t<Model> b = *node.boundaries.get(dim, dir);

							if (b.type == scene::boundary_t<Model>::Type::wall && normal.norm() < 1e-6) {
								normal = b.normal;
							}

						}
					}
				}

				for (int d = 0; d < Model::NumDims; d++) {
					injections[d][i] = normal[d];
				}
			});

			return {};
		}

		std::string get_name() const {


			return "Debug";
		}

		std::vector<std::string> get_observable_names() const {
		

			return {};
		}

		std::vector<std::string> get_injection_names() const {

			std::vector<std::string> names;

			for(int dim = 0; dim < Model::NumDims; ++dim) {
				names.push_back(fmt::format("WallNormal_{}", dim));
			}

			return names;
		}
	};
}// namespace dacti::driver::observers