#pragma once

#include "core/types.hpp"
#include <dacti.hpp>
#include <toml++/toml.hpp>
#include <model/model.hpp>
#include <scene/scene.hpp>
#include <config/util.hpp>

namespace dacti::config {

	template<typename Model>
	struct model_dict {
	private:
		using vecn_t  = Model::vecn_t;
		using primitive_t = Model::primitive_t;
		static constexpr size_t NumDims = Model::NumDims;

		primitive_t prim_ref;
		primitive_t weights_ref;
		vecn_t vel_ref;
		vec2_t density_ref;

	public:
		explicit model_dict(toml::node_view<toml::node> view) {
			toml::table model_table = *view.as_table();
			toml::table ref_table   = *view["reference_values"].as_table();

			if constexpr (Model::Multiphase) {
				prim_ref = parse_primitive_variables_multi(view["reference_values"]);

				for(int i = 0; i < NumDims; i++) 
					vel_ref[i] = prim_ref[Model::iu + i];
				
				scalar_t L = get_entry<scalar_t>(ref_table, "L", 1.0);
				scalar_t mu_ratio = get_entry<scalar_t>(ref_table, "mu_ratio", 1.0);
				scalar_t Re, We, Oh = 0.0;

				// surface tension
				if (ref_table["We"]) {
					We = get_entry<scalar_t>(ref_table, "We");
					Model::sigma = 1.0 / We;
				}

				// viscosity
				if (ref_table["Re"]) {
					Re = get_entry<scalar_t>(ref_table, "Re");
					Model::mu1 = std::sqrt(density_ref[0] * Model::sigma * L) * std::sqrt(We) / Re;
					Model::mu2 = Model::mu1 / mu_ratio;
				}

				if (ref_table["Oh"]) {
					Oh = get_entry<scalar_t>(ref_table, "Oh");
					Model::sigma = get_entry<scalar_t>(ref_table, "sigma");
					Model::mu1 = std::sqrt(density_ref[0] * Model::sigma * L) * Oh;
					Model::mu2 = Model::mu1 / mu_ratio;
				}

				// thermo properties of fluid 1
				if (model_table.contains("fluid_1")) {
					Model::P1 = get_entry<scalar_t>(*model_table["fluid_1"].as_table(), "P0", Model::P1);
					Model::gamma1 = get_entry<scalar_t>(*model_table["fluid_1"].as_table(), "gamma", Model::gamma1);
				}

				// thermo properties of fluid 2
				if (model_table.contains("fluid_2")) {
					Model::P2 = get_entry<scalar_t>(*model_table["fluid_2"].as_table(), "P0", Model::P2);
					Model::gamma2 = get_entry<scalar_t>(*model_table["fluid_2"].as_table(), "gamma", Model::gamma2);
				}

			} else {
				prim_ref = parse_primitive_variables(view["reference_values"]);

				for(int i = 0; i < NumDims; i++) 
					vel_ref[i] = prim_ref[Model::iu + i];

				if constexpr (Model::Viscosity) {
					scalar_t Re = get_entry<scalar_t>(ref_table, "Re");
					scalar_t L  = get_entry<scalar_t>(ref_table, "L");

					Model::mu_ = prim_ref[0] * vel_ref.norm() * L / Re;

					if (ref_table["Pr"]) {
						scalar_t Pr = get_entry<scalar_t>(ref_table, "Pr");
						Model::lambda_ = Model::mu_ * Model::cp / Pr;
					}
				}
			}
		}

		primitive_t parse_primitive_variables(toml::node_view<toml::node> view) {
			scalar_t rho = view["rho"].as_floating_point()->get();
			scalar_t p = view["p"].as_floating_point()->get();
			vecn_t velocity;

			toml::table ref_table = *view.as_table();

			if(ref_table["vel_magnt"]) {
				scalar_t vel_magnt = get_entry<scalar_t>(ref_table, "vel_magnt");
				scalar_t vel_angle = get_entry<scalar_t>(ref_table, "vel_angle", 0.0);
				
				velocity[0] = vel_magnt * std::cos(vel_angle * std::numbers::pi / 180);
				velocity[1] = vel_magnt * std::sin(vel_angle * std::numbers::pi / 180); 		
			} else if(ref_table["Ma"]) {
				scalar_t mach = get_entry<scalar_t>(ref_table, "Ma");
				scalar_t vel_angle = get_entry<scalar_t>(ref_table, "vel_angle", 0.0);

				scalar_t vel_magnt = mach * std::sqrt(1.4 * p / rho);

				// TODO: implement arbitrary velocity direction and angle
				if constexpr (Model::NumDims == 2) {
					velocity[0] = vel_magnt * std::cos(vel_angle * std::numbers::pi / 180);
					velocity[1] = vel_magnt * std::sin(vel_angle * std::numbers::pi / 180);
				} else if constexpr (Model::NumDims == 3) {
					velocity[0] = -vel_magnt * std::cos(vel_angle * std::numbers::pi / 180);
					velocity[1] = 0.0;
					velocity[2] =  vel_magnt * std::sin(vel_angle * std::numbers::pi / 180);
				}
				
			} else {
				velocity = get_entry<vecn_t>(ref_table, "vel");
			}

			primitive_t prim;

			prim[0] = rho;
			for(int i = 0; i < NumDims; i++) {
				prim[Model::iu + i] = velocity[i];
			}
			prim[Model::ip] = p;

			return prim;
		}

		primitive_t parse_primitive_variables_multi(toml::node_view<toml::node> view) {
			scalar_t p = view["p"].as_floating_point()->get();
			scalar_t alpha = view["alpha"].as_floating_point()->get();

			toml::table ref_table = *view.as_table();

			vec2_t rho = get_entry<vec2_t>(ref_table, "rho");
			density_ref = rho;

			vecn_t velocity;
			if(ref_table["vel_magnt"]) {
				scalar_t vel_magnt = get_entry<scalar_t>(ref_table, "vel_magnt");
				scalar_t vel_angle = get_entry<scalar_t>(ref_table, "vel_angle", 0.0);
				
				velocity[0] = vel_magnt * std::cos(vel_angle * std::numbers::pi / 180);
				velocity[1] = vel_magnt * std::sin(vel_angle * std::numbers::pi / 180); 

			} else if(ref_table["Ma"]) {
				scalar_t mach = get_entry<scalar_t>(ref_table, "Ma");
				scalar_t vel_angle = get_entry<scalar_t>(ref_table, "vel_angle", 0.0);
				vec2_t rho_a = {rho[0] * alpha, rho[1] * (1 - alpha)};
				scalar_t vel_magnt = mach * Model::sound_speed(rho_a, p, alpha);

				velocity[0] = vel_magnt * std::cos(vel_angle * std::numbers::pi / 180);
				velocity[1] = vel_magnt * std::sin(vel_angle * std::numbers::pi / 180);
			} else {
				velocity = get_entry<vecn_t>(ref_table, "vel");
			}

			primitive_t prim;

			prim[0] = rho[0] * alpha;
			prim[1] = rho[1] * (1.0 - alpha);
			for(int i = 0; i < NumDims; i++) {
				prim[Model::iu + i] = velocity[i];
			}
			prim[Model::ip] = p;
			prim[Model::ia] = alpha;

			return prim;
		}

		typename scene::scene<Model>::initial_t parse_initial_condition(toml::node_view<toml::node> initial_condition) {
			toml::table ic_table = *initial_condition.as_table();

			auto type = get_entry<std::string>(ic_table, "type");

			bool diffuse_ic = false;
			if (ic_table["initial_condition"]["diffuse_ic"])
				diffuse_ic = ic_table["initial_condition"]["diffuse_ic"].as_boolean()->get();

			if(type == "uniform") {

				auto value = get_entry<std::string>(ic_table, "value", "reference");

				if(value == "reference") {
					return {[r=prim_ref](vecn_t x) {return r;}, type, 0, 0.0, diffuse_ic};
				} 
				if(value == "fixed") {
					auto r = parse_primitive_variables(initial_condition);
					return {[r=prim_ref](vecn_t x) {return r;}, type, 0, 0.0, diffuse_ic};
				}

				spdlog::error("Unknown uniform value type ""{}""", value);		
			}

			if (type == "jump") {
				size_t dim = get_entry<size_t>(ic_table, "axis");
				scalar_t location = get_entry<scalar_t>(ic_table, "location");
				primitive_t value_neg = get_entry<primitive_t>(ic_table, "value_neg");
				primitive_t value_pos = get_entry<primitive_t>(ic_table, "value_pos");

				return {
					[r_neg=value_neg, r_pos=value_pos, loc=location, dim=dim](vecn_t x) {
					if (x[dim] > loc) return r_pos;
					else 			  return r_neg;
				}, type, dim, location, diffuse_ic};
			}

			spdlog::error("Unknown initial condition type ""{}""", type);
			throw std::runtime_error("illegal arg");
		}

		
		typename scene::scene<Model>::bc_t parse_boundary_condition(toml::node_view<toml::node> boundary_condition) {
			auto _type = boundary_condition["type"].value<std::string>();

			if(!_type)
				throw std::runtime_error("bc doesn't have type");

			std::string type = *_type;

			if(type == "wall") {
				if(boundary_condition["normal"]) {
					// TODO: allow normal override
				}

				std::string slip_type = *boundary_condition["slip"].value<std::string>();

				if (slip_type == "noslip") {
					return [](vecn_t x, vecn_t n) {
						return scene::boundary_t<Model>::noslip(n);
					};
				} else if (slip_type == "freeslip") {
					return [](vecn_t x, vecn_t n) {
						return scene::boundary_t<Model>::freeslip(n);
					};
				} else {
					throw std::runtime_error {"illegal wall boundary condition"};
				}
			}

			if (type == "inflow") {
				toml::table btable = *boundary_condition.as_table();
				std::string value_type = get_entry<std::string>(btable, "value_type", "reference");
				scalar_t fade_in = get_entry<scalar_t>(btable, "fade_in", 0.0);

				// TODO: other types of inflow conditions
				if (value_type == "specified") {
					primitive_t p_in = get_entry<primitive_t>(btable, "value");
					return [r=p_in, fade_in=fade_in](vecn_t x, vecn_t n) {
						return scene::boundary_t<Model>::inflow(r, fade_in);
					};
				}

				// use reference value
				if (value_type == "reference") {
					return [r=prim_ref, fade_in=fade_in](vecn_t x, vecn_t n) {
						return scene::boundary_t<Model>::inflow(r, fade_in);
					};
				}

				throw  std::runtime_error {"illegal inflow condition specification"};
			}

			if(type == "outflow") {
				return [r=prim_ref](vecn_t x, vecn_t n) {
					return scene::boundary_t<Model>::outflow(r[Model::ip]);
				};
			}

			if(type == "zeroGradient") {
				return [r=prim_ref](vecn_t x, vecn_t n) {
					return scene::boundary_t<Model>::zeroGradient();
				};
			}

			throw  std::runtime_error {"illegal bc type"};
		}

		primitive_t get_primitive_ref() const {
			return prim_ref;
		}

		vecn_t get_velocity_ref() const {
			return vel_ref;
		}

		vec2_t get_density_ref() const {
			return density_ref;
		}
	};


}