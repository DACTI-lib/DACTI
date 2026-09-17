#pragma once

#include <dacti.hpp>

#include <core/util.hpp>

#include <optional>
#include <filesystem>
#include <toml++/toml.hpp>

#include <model/model.hpp>

#include <config/model_dict.hpp>
#include <config/util.hpp>

#include <scene/scene.hpp>
#include <driver/default_driver.hpp>

#include "geometry_mesh_data.hpp"

namespace dacti::config {

	template<typename Model, typename Integrator, typename Writer>
	void load_and_apply(
		const std::string& scene_file_path, 
		scene::scene<Model>& scn, 
		driver::run_config& rc, 
		Integrator& integrator, 
		Model& model, 
		Writer& writer) 
	{
		std::filesystem::path p = std::filesystem::canonical(scene_file_path);

		std::filesystem::path parent = p.parent_path();

		std::string out_dir = parent / "out";

		toml::table tbl;

		spdlog::info("Reading case file at '{}'...", p.string());

		tbl = toml::parse_file(p.string());

		std::filesystem::create_directories(out_dir);

		scn.name = get_entry<std::string>(tbl, "scene.name");
		scn.active_size = get_entry<vec_t<Model::NumDims>>(tbl, "scene.domain_size");

		scn.side_length = scn.active_size.maxCoeff();

		scn.out_dir = out_dir;


		rc.io_interval = get_entry<scalar_t>(tbl, "run.print_interval");
		rc.end_time = get_entry<scalar_t>(tbl, "run.end_time");
		rc.signal_time = get_entry<scalar_t>(tbl, "run.signal_time", -1.0);
		rc.convergence_tol = get_entry<scalar_t>(tbl, "run.steady_tol", -1.0);

		scn.ref_error = get_entry<vec2_t>(tbl, "integrator.error_threshold");
		scn.min_refinement_level = get_entry<size_t>(tbl, "integrator.min_refinement_level");
		scn.max_refinement_level = get_entry<size_t>(tbl, "integrator.max_refinement_level");
		scn.max_refinement_level_geom = get_entry<size_t>(tbl, "integrator.max_refinement_level_geom", scn.max_refinement_level);
		scn.refinement_radius = get_entry<scalar_t>(tbl, "integrator.refinement_radius", 2.0);

		model_dict<Model> dict(tbl["model"]);
		scn.initial_condition = dict.parse_initial_condition(tbl["initial_condition"]);
		scn.reference_state = dict.get_primitive_ref();
		scn.reference_velocity = dict.get_velocity_ref();
		scn.reference_density = dict.get_density_ref();

		integrator.max_cfl = get_entry<scalar_t>(tbl, "integrator.max_cfl");
		integrator.max_dt = get_entry<scalar_t>(tbl, "integrator.max_dt", rc.io_interval);
		integrator.error_estimator.weights = get_entry<typename Model::primitive_t>(tbl, "integrator.error_weights", Model::primitive_t::One());
		
		std::array<std::string, 3> DIM_NAMES = {"X", "Y", "Z"};

		for(int dim = 0; dim < Model::NumDims; dim++) {
			if(auto type = tbl["boundary_conditions"][DIM_NAMES[dim]]["type"].value<std::string>()) {
				if(*type == "periodic") {
					// Don't have to do anything
				}

			} else {

				typename scene::scene<Model>::bc_t neg = dict.parse_boundary_condition(tbl["boundary_conditions"][DIM_NAMES[dim]]["neg"]);
				typename scene::scene<Model>::bc_t pos = dict.parse_boundary_condition(tbl["boundary_conditions"][DIM_NAMES[dim]]["pos"]);

				scn.domain_boundary_conditions[dim] = {neg, pos};
			}
		}

		std::unordered_map<std::string, scene::transform> transforms;

		if (tbl.contains("geometry")) {
			tbl["geometry"].as_array()->for_each([&](toml::table geom) {

				std::string name = geom["name"].as_string()->get();
				std::string type = get_entry<std::string>(geom, "type", "solid");

				scene::transform t;
				t.rotation 	  = get_entry<vec3_t>(geom, "rotation", vec3_t::Zero());
				t.scaling 	  = get_entry<vec3_t>(geom, "scaling", vec3_t::One());
				t.translation = get_entry<vec3_t>(geom, "translation", vec3_t::Zero());

				bool is_boundary = false;
				std::string as_domain_boundary = get_entry<std::string>(geom, "as_domain_boundary", "none");
				if (type == "solid") is_boundary = true;

				if(geom["path"]) {
					std::string path = geom["path"].as_string()->get();
					std::filesystem::path file_path = parent / path;

					std::string mp = std::filesystem::canonical(file_path).string();

					spdlog::info("Reading mesh file at '{}'...", mp);

					geometry::mesh_data mesh_data(mp);

					toml::table geo = *geom.as_table();

					mesh_data.is_smooth = get_entry<bool>(geo, "smooth", true);
	
					auto mesh_group = scene::process_mesh_data(mesh_data, t, true);

					spdlog::info("Loading boundary mesh {}...", file_path.string());
					spdlog::info("Contained {} objects.", mesh_group.size());

					for (int i = 0; auto mesh: mesh_group) {
#ifdef NDEBUG
						igl::writeSTL(fmt::format("{}/{}_component_{}.stl", out_dir, name, i), mesh.V, mesh.F, mesh.VN);
#endif
						i++;
					}
					
					if (is_boundary)
						scn.add_mesh_group(mesh_group, type, dict.parse_boundary_condition(tbl["boundary_conditions"][name]));
					else
						scn.add_mesh_group(mesh_group, type, std::nullopt);

				} else if(geom["shape"]) {	// 2D Geometries
					geometry::mesh_data mesh_data(*geom.as_table());

					auto mesh_group = scene::process_mesh_data(mesh_data, t, false, false);

					for (int i = 0; auto mesh: mesh_group) {
#ifdef NDEBUG
						igl::writeSTL(fmt::format("{}/{}_component_{}.stl", out_dir, name, i), mesh.V, mesh.F, mesh.VN);
#endif
						i++;
					}

					if (as_domain_boundary != "none") {
						size_t delimiter = as_domain_boundary.find(".");
						std::string dim = as_domain_boundary.substr(0, delimiter);
						std::string dir = as_domain_boundary.substr(delimiter + 1);

						scn.add_mesh_group(mesh_group, type, dict.parse_boundary_condition(tbl["boundary_conditions"][dim][dir]));
					}
					else if (is_boundary)
						scn.add_mesh_group(mesh_group, type, dict.parse_boundary_condition(tbl["boundary_conditions"][name]));
					else
						scn.add_mesh_group(mesh_group, type, std::nullopt);

				} else {
					spdlog::error("Geometry '{}' needs to either have an associated file path or a shape.");
					throw std::runtime_error("Undefined Geometry");
				}

				if(transforms.contains(name)) {
					spdlog::warn("Duplicate Object name: {}", name);
				}

				transforms[name] = t;


			});
		}

		if(tbl.contains("refinement_zone")) {
			tbl["refinement_zone"].as_array()->for_each([&](toml::table zone) {
				scene::transform t;
				if (zone["transform_like"])
					t = transforms[zone["transform_like"].as_string()->get()];

				scn.zones.emplace_back(
					get_entry<vec3_t>(zone, "start"), 
					get_entry<vec3_t>(zone, "end"), 
					t, 
					get_entry<size_t>(zone, "max_refinement_level")
				);
			});
		}

		writer.out_dir = out_dir;
	}
}