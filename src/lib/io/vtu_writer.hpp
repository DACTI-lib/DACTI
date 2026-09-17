#pragma once


#include <dacti.hpp>
#include <io/common.hpp>

#include "fmt/core.h"
#include "vtu11/inc/alias.hpp"
#include <span>
#include <unordered_map>

#include <vtu11/vtu11.hpp>

namespace dacti::io {
	namespace _internal {

		template<typename Integrator>
		struct vtu_writer_impl {
			std::string simulation_name;
			std::string out_dir;

			static_assert(Integrator::NumDims <= 3);

			using vecn_t = vec_t<Integrator::NumDims>;

			void write_data(const Integrator &integrator, scalar_t t, int frame_index, std::vector<std::vector<scalar_t>> injections, std::vector<std::string> injection_names) {
				ZoneScoped;

				constexpr size_t NumMeta = Integrator::NumMeta;

				auto METADATA_NAMES = Integrator::METADATA_NAMES;

				const auto nodes = integrator.get_nodes();

				using Model = typename Integrator::model_t;

				std::vector<double> points;

				std::array<std::vector<double>, Model::NumEq> data_p;
				std::array<std::vector<double>, Model::NumParam> data_k;

				std::array<std::vector<double>, NumMeta> data_meta;

				std::vector<double> time;

				std::vector<vtu11::VtkCellType> cell_types;

				std::vector<vtu11::VtkIndexType> point_indices;
				std::vector<vtu11::VtkIndexType> cell_offset;

				int cell_index = 0;

				integrator.for_each_active_cell([&](int i, const auto &node) {
					const auto cell = node.cell;

					cell_types.push_back(11);
					cell_offset.push_back(cell_index + 8);

					std::array index_order = {0, 1, 3, 2, 4, 5, 7, 6};
					for (int j = 0; j < 8; ++j) {
						vec3_t vertex = cell.get_center().template project<3>() + 0.5 * vec3_t::quadrant(index_order[j]).cwiseMul(cell.get_size().template project_with_default<3>(0.01));

						vecn_t x = vertex.template project<Integrator::NumDims>();

						points.push_back(vertex[0]);
						points.push_back(vertex[1]);
						points.push_back(vertex[2]);

						point_indices.push_back(cell_index + index_order[j]);

						auto p = cell.get_p(x, cell.t);

						for (int k = 0; k < Model::NumEq; ++k) {
							data_p[k].push_back(p[k]);
						}
					}

					for (int k = 0; k < Model::NumParam; ++k) {
						data_k[k].push_back(cell.get_k()[k]);
					}

					for (int k = 0; k < NumMeta; ++k) {
						data_meta[k].push_back(node.get_metadata()[k]);
					}

					time.push_back(cell.t);

					cell_index += 8;
				});

				std::vector<vtu11::DataSetInfo> datasets;
				std::vector<std::vector<double>> data;


				for (int i = 0; i < Model::NumEq; ++i) {
					datasets.emplace_back(fmt::format("p_{}", i), vtu11::DataSetType::PointData, 1);
					data.emplace_back(data_p[i]);
				}

				for (int i = 0; i < Model::NumParam; ++i) {
					datasets.emplace_back(fmt::format("k_{}", i), vtu11::DataSetType::CellData, 1);
					data.emplace_back(data_k[i]);
				}

				for (int i = 0; i < NumMeta; ++i) {
					datasets.emplace_back(METADATA_NAMES[i], vtu11::DataSetType::CellData, 1);
					data.emplace_back(data_meta[i]);
				}

				for (int i = 0; i < injections.size(); ++i) {
					datasets.emplace_back(injection_names[i], vtu11::DataSetType::CellData, 1);
					data.emplace_back(injections[i]);
				}

				vtu11::Vtu11UnstructuredMesh mesh{points, point_indices, cell_offset, cell_types};

				std::string sim_name = fmt::format("{}/{}_{:04}.vtu", out_dir, simulation_name, frame_index);

				spdlog::info("Wrote file {}", sim_name);

				vtu11::writeVtu(sim_name, mesh, datasets, data, "Base64Inline");
			}
		};
	}// namespace _internal

	struct vtu_writer {
		vtu_writer() {}

		template<typename Integrator>
		using impl_t = _internal::vtu_writer_impl<Integrator>;

		std::string out_dir;

		template<typename Integrator>
		auto make_impl(std::string simulation_name) const {
			return impl_t<Integrator>{simulation_name, out_dir};
		}
	};


}// namespace dacti::io
