#pragma once

#include "core/types.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <dacti.hpp>
#include "model/model.hpp"

namespace dacti::scene {

	/**
	 *	@brief Define the type of a boundary face
	 */
	template<typename Model>
	struct boundary_t {
	private:
		using primitive_t = Model::primitive_t;
		using flux_t = Model::flux_t;
		using vecn_t = Model::vecn_t;

		static constexpr size_t D = Model::NumDims;
		
	public:
		enum class Type {
			zeroGradient,
			wall,
			freeslip,
			noslip,
			inflow,
			outflow,
			dirichlet,
			neumann
		} type;

		primitive_t p;	
		vecn_t normal;
		scalar_t fade_in;
		/*
			Constructors used by the scene to set up boundary conditions
			return values are saved into scene::face_info
		*/
		static boundary_t zeroGradient() {
			return {Type::zeroGradient, primitive_t::Zero(), vecn_t::Zero(), 0.0};
		}

		static boundary_t wall(vecn_t normal) {
			return {Type::wall, primitive_t::Zero(), normal, 0.0};
		}

		static boundary_t freeslip(vecn_t normal) {
			return {Type::freeslip, primitive_t::Zero(), normal, 0.0};
		}

		static boundary_t noslip(vecn_t normal) {
			return {Type::noslip, primitive_t::Zero(), normal, 0.0};
		}

		static boundary_t inflow(primitive_t p_in, scalar_t fade_in) {
			return {Type::inflow, p_in, vecn_t::Zero(), fade_in};
		}

		static boundary_t outflow(scalar_t pressure) {
			primitive_t p_out = primitive_t::Zero();
			p_out[Model::ip] = pressure;
			return {Type::outflow, p_out, vecn_t::Zero(), 0.0};
		}

		static boundary_t dirichlet(primitive_t p_in) {
			return {Type::dirichlet, p_in, vecn_t::Zero(), 0.0};
		}

		/*
			return boundary values
			Only for fixed inlet conditions, member p remain unchanged; otherwise, p is updated based on boundary cell values
		*/
		primitive_t boundary_value(const auto &cell) {

			primitive_t p_cell = cell.get_p();

			if (type == Type::wall || type == Type::freeslip) {

				primitive_t pb = p_cell;
				project_velocity(pb, normal);

				return pb;

			}

			if (type == Type::noslip) {
				primitive_t pb = p_cell;
				for (size_t i = 0; i < D; ++i) {
					pb[Model::iu + i] *= -1.0;
				}
				return pb;
			}

			if (type == Type::inflow) {

				primitive_t pb = p;

				if(!Model::supersonic(p_cell)) {
					pb[Model::ip] = p_cell[Model::ip];
				}

				if(fade_in > 0.0) {
					scalar_t vel_mult = std::min(cell.get_t() / fade_in, 1.0);
					for(int i = 0; i < D; i++) {
						pb[Model::iu + i] *= vel_mult;
					}
				}
				
				return pb;
			}

			if (type == Type::dirichlet) {
				return p;
			}

			if (type == Type::outflow) {
				return p_cell;
			}

			if (type == Type::zeroGradient) {
				return p_cell;
			}

			assert(false && "Invalid boundary condition.");
			return primitive_t::Zero();
		}

		// TODO: heat flux boundary condition not included yet

		/*
			compute boundary flux
		*/
		flux_t boundary_flux(const auto &cell, const model::interface<D> &face) {
			flux_t flux;
			primitive_t pb = boundary_value(cell);

			if (type == Type::wall || type == Type::freeslip) {

				flux = Model::F(cell.get_p(), pb[Model::iu + face.dim], face.dim);

			} else if (type == Type::noslip) {

				flux = flux_t::Zero();
				flux[Model::iu + face.dim] = pb[Model::ip];

			} else {
				primitive_t pm;
				if constexpr (Model::Multiphase) {
					pm = Model::middle_state(pb, cell.get_p(), 0.0, face.dim);
				} else {
					pm = Model::middle_state(pb, cell.get_p(), face.dim);
				}
				flux = Model::F(pm, face.dim);
			}

			if constexpr (Model::Viscosity) {
				vec_t<D+1> Fv = model::Fv<D>(cell.get_gradient(), vec_t<D>::Zero(), Model::mu(cell.get_p()), face.dim);
				Model::add_viscous_flux(Fv, flux);
			}


			return flux * face.area() * (face.t_1 - face.t_0) * face.direction();
		}
		
		/*
			for wall boundary conditions
		*/
		vecn_t vel_projected(const primitive_t &p, const vecn_t& n) const {
			// extract velocity from primitive
			vecn_t vel;
			for (size_t i = 0; i < D; ++i) {
				vel[i] = p[Model::iu + i];
			}

			// return projected velocity
			return vel - vel.dot(n) * n;
		}

		void project_velocity(primitive_t &p, const vecn_t& n) {
			vecn_t vel = vel_projected(p, n);

			// assign it back to primitive
			for (size_t i = 0; i < D; ++i) {
				p[Model::iu + i] = vel[i];
			}
		}
	};



	template<typename Model>
	struct cell_geometry {
		vec_t<Model::NumDims> center;
		scalar_t side_length;
		int level;
	};

	const uint8_t SPLIT = 1;
	const uint8_t UNSPLIT = 2;

	template<typename Model>
	struct domain_info {
		scalar_t side_length;
		vec_t<Model::NumDims> active_size;
		std::array<bool, Model::NumDims> periodic;
	};

	/**
	* @brief Information about a cell, used by integrators to query the scene for information about the cell.
	*/
	template<typename Model>
	struct cell_info {
		bool should_split = false;
		bool active = true;
		uint8_t allowed_ops = SPLIT | UNSPLIT;

		typename Model::primitive_t initial_condition;
		typename Model::param_t params;
		
		std::array<std::array<std::optional<boundary_t<Model>>, 2>, Model::NumDims> boundary_conditions;
	};

	struct runtime_numeric_info {
		size_t max_level;
		scalar_t max_error;
		scalar_t min_error;
		scalar_t max_cfl;
	};


	auto constant_bc(auto bc) {
		return [bc](auto, auto) { return bc; };
	}

	auto constant_ic(auto primitive) {
		return [primitive](auto) { return primitive; };
	}
};// namespace dacti::scene