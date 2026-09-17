#pragma once

#include <cstddef>
#include <dacti.hpp>

#include "core/types.hpp"
#include "model.hpp"

namespace dacti::model {

	/**
	 * @brief The `navier_stokes_2d` model solve the Navier-Stokes-Fourier system in 2D.
	 * 
	 */
	struct navier_stokes_2d {
		static constexpr bool HasSource = false;
		static constexpr bool Multiphase = false;
		static constexpr bool HasCellUpdate = false;

		static constexpr size_t NumEq = 4;
		static constexpr size_t NumFlux = 4;
		static constexpr size_t NumParam = 2;
		static constexpr size_t NumDims = 2;

		static constexpr size_t NumGrad = 3;

		using conserved_t = conserved_t<navier_stokes_2d>;
		using primitive_t = primitive_t<navier_stokes_2d>;
		using param_t = param_t<navier_stokes_2d>;
		using grad_t = grad_t<navier_stokes_2d>;
		using flux_t = model::flux_t<navier_stokes_2d>;

		static constexpr scalar_t gamma = 1.4;

		static constexpr scalar_t c_v = 718.0;
		static constexpr scalar_t c_p = 1005.0;
		static constexpr scalar_t R = 287.0;

		static constexpr bool default_flux_solver = true;

		grad_t get_grad_input(const primitive_t &p) const {

			scalar_t vel_x = p[1];
			scalar_t vel_y = p[2];
			scalar_t temp = p[3] / p[0] / R;

			return {vel_x, vel_y, temp};
		}
		
		struct boundary_t {
			enum class type {
				zeroGradient,
				noslip,
				inflow,
				outflow
			} type;

			scalar_t density;
			vec2_t velocity;
			scalar_t pressure;

			static boundary_t zeroGradient() {
				return {type::zeroGradient, 0.0, {0.0, 0.0}, 0.0};
			}

			static boundary_t noslip() {
				return {type::noslip, 0.0, {0.0,0.0}, 0.0};
			}

			static boundary_t inflow(scalar_t density, vec2_t velocity, scalar_t pressure) {
				return {type::inflow, density, velocity, pressure};
			}

			static boundary_t outflow(scalar_t pressure) {
				return {type::outflow, 0.0, {0.0,0.0}, pressure};
			}
		};

		boundary_t default_boundary() const {
			return boundary_t::noslip();
		}

		template<typename Cell>
		scalar_t max_delta_time(const Cell &cell) const {


			// convective limit
			primitive_t p = cell.get_p();
			scalar_t a = std::sqrt(gamma * p[3] / p[0]);
			scalar_t conv_dt = std::min(cell.get_size()[0] / (a + std::abs(p[1])), cell.get_size()[1] / (a + std::abs(p[2])));

			// viscous limit
			scalar_t max_visc = std::max(cell.get_k()[0], cell.get_k()[1]/c_p);

			if(max_visc == 0.0) {
				return conv_dt;
			}

			scalar_t visc_dt = cell.get_size()[0] * cell.get_size()[0] / (max_visc * 8.0);	
		
			return std::min(conv_dt, visc_dt);
		}

		template<typename CellN, typename CellP>
		conserved_t flux(const CellN &cn, const CellP &cp, const interface<navier_stokes_2d> &face) const {
			vec2_t xn = face.center - 0.5_ds * face.side_length * face.normal();
			vec2_t xp = face.center + 0.5_ds * face.side_length * face.normal();

			scalar_t t_star = 0.5_ds * (face.t_1 + face.t_0);

			vec4_t pn = cn.get_p(face.center, t_star);
			vec4_t pp = cp.get_p(face.center, t_star);

			vec4_t p_tilde = 0.5_ds * (pn + pp);// estimate primitive variables at the face

			scalar_t u_tilde = p_tilde[1 + face.dim];
			scalar_t v_tilde = p_tilde[1 + (face.dim^1)];

			scalar_t a_tilde = std::sqrt(gamma * p_tilde[3] / p_tilde[0]);

			// first characteristic

			scalar_t lambda_1 = u_tilde - a_tilde;

			vec4_t p_1;

			if (lambda_1 > 0) {
				scalar_t delta_t = t_star - cn.get_t();
				
				p_1 = cn.get_p(face.center - delta_t * lambda_1 * face.normal(), cn.get_t());
			} else if (lambda_1 < 0) {
				scalar_t delta_t = t_star - cp.get_t();

				p_1 = cp.get_p(face.center - delta_t * lambda_1 * face.normal(), cp.get_t());
			} else {
				p_1 = p_tilde;
			}

			// second characteristic

			scalar_t lambda_2 = u_tilde;

			vec4_t p_2;

			if (lambda_2 > 0) {
				scalar_t delta_t = t_star - cn.get_t();
				
				p_2 = cn.get_p(face.center - delta_t * lambda_2 * face.normal(), cn.get_t());
			} else if (lambda_2 < 0) {
				scalar_t delta_t = t_star - cp.get_t();

				p_2 = cp.get_p(face.center - delta_t * lambda_2 * face.normal(), cp.get_t());
			} else {
				p_2 = p_tilde;
			}

			// third characteristic

			scalar_t lambda_3 = u_tilde + a_tilde;

			vec4_t p_3;

			if (lambda_3 > 0) {
				scalar_t delta_t = t_star - cn.get_t();
				
				p_3 = cn.get_p(face.center - delta_t * lambda_3 * face.normal(), cn.get_t());
			} else if (lambda_3 < 0){
				scalar_t delta_t = t_star - cp.get_t();

				p_3 = cp.get_p(face.center - delta_t * lambda_3 * face.normal(), cp.get_t());
			} else {
				p_3 = p_tilde;
			}

			scalar_t p_f = 0.5 * (p_3[3] + p_1[3]) + 0.5 * p_tilde[0] * a_tilde * (p_3[1 + face.dim] - p_1[1 + face.dim]);
			scalar_t rho_f = (p_f - p_2[3]) / (a_tilde * a_tilde) + p_2[0];
			scalar_t u_f = (p_f - p_1[3]) / (p_tilde[0] * a_tilde) + p_1[1 + face.dim];
			scalar_t v_f = p_2[1 + (face.dim^1)];

			vec4_t flux;

			flux[0] = rho_f * u_f;
			flux[1 + face.dim] = rho_f * u_f * u_f + p_f;
			flux[1 + (face.dim ^ 1)] = rho_f * u_f * v_f;
			flux[3] = u_f * (p_f * gamma / (gamma - 1) + 0.5 * rho_f * (u_f * u_f + v_f * v_f));

			/*
				viscous flux
			*/
			scalar_t mu 	= 0.5_ds * (cn.get_k()[0] + cp.get_k()[0]);
			scalar_t lambda = 0.5_ds * (cn.get_k()[1] + cp.get_k()[1]);

			linalg::vec<linalg::vec<scalar_t, NumDims+1>, NumDims> grad; // col: list of grads; row: dimensions

			// get du, dv, dT. TODO: time corrected stencil might be needed
			for (size_t row = 0; row < NumDims; ++row) {
				for (size_t col = 0; col < NumDims+1; ++col) {
					grad[row][col] = 0.5_ds * (cn.get_gradient()[row][col] + cp.get_gradient()[row][col]);
				}
			}

			scalar_t tau_ii = 4.0/3.0 * grad[face.dim][face.dim] - 2.0/3.0 * grad[1-face.dim][1-face.dim]; // diagonal of stress tensor
			scalar_t tau_ij = grad[face.dim][1-face.dim] + grad[1-face.dim][face.dim]; // off-diagonal of stress tensor

			flux[1 +   face.dim] -= mu * tau_ii;
			flux[1 + 1-face.dim] -= mu * tau_ij;
			flux[3]  			 -= mu * (u_tilde * tau_ii + v_tilde * tau_ij) + lambda * grad[face.dim][2];

			return flux * face.side_length * (face.t_1 - face.t_0);
		}

		/**
		 * @brief Return boundary values for slope and gradient computations
		 */
		template<typename Cell>
		primitive_t boundary_condition(const Cell &cell, const boundary_t &boundary, int dim) const {

			primitive_t p = cell.get_p();
		
			if (boundary.type == boundary_t::type::noslip) {
				return {p[0], 0.0, 0.0, p[3]};
			} else if (boundary.type == boundary_t::type::inflow) {
				return primitive_variables(boundary.density, boundary.velocity, boundary.pressure);
			} else if (boundary.type == boundary_t::type::outflow) {
				return cell.get_p();
			} else if (boundary.type == boundary_t::type::zeroGradient) {
				return cell.get_p();
			}

			assert(false && "Invalid boundary condition.");

			return vec4_t::Zero();
		}
		
		template<typename Cell>
		conserved_t boundary_flux(const Cell &cell, const boundary_t &boundary, const interface<navier_stokes_2d> &face) const {

			if(boundary.type == boundary_t::type::noslip) {
				vec4_t flux = vec4_t::Zero();

				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));

				if (face.dim == 0) { // x-direction
					flux[1] = p[3] - cell.get_k()[0] * p[1] / cell.get_size()[0] * 2.0;
					flux[2] = - cell.get_k()[0] * p[1] * 2.0 / cell.get_size()[0];
				} else { // y-direction
					flux[1] = - cell.get_k()[0] * p[1] / cell.get_size()[0] * 2.0;
					flux[2] = p[3] - cell.get_k()[0] * p[1] * 2.0 / cell.get_size()[0];
				}

				flux[1 + face.dim] = p[3] - cell.get_k()[0] * p[1 + face.dim] / cell.get_size()[0] * 8.0 / 3.0;
				flux[1 + 1-face.dim] = - cell.get_k()[0] * p[1 + 1-face.dim] / cell.get_size()[0] * 2.0;
				
				return flux * face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::inflow) {

				scalar_t rho = boundary.density;
				vec2_t velocity = boundary.velocity;
				scalar_t P = boundary.pressure;

				conserved_t flux;

				flux[0] = rho * velocity[face.dim];
				flux[1 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[1 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[3] = velocity[face.dim] * (P * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

				return flux * face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::outflow) {

				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));

				scalar_t rho = p[0];
				vec2_t velocity = {p[1], p[2]};
				scalar_t P = p[3];

				if (velocity[face.dim] < sound_speed(P, rho)) {
					P = boundary.pressure;
				}

				conserved_t flux;

				flux[0] = rho * velocity[face.dim];
				flux[1 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[1 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[3] = velocity[face.dim] * (P * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

				return flux * face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::zeroGradient) {
				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));

				scalar_t rho = p[0];
				vec2_t velocity = {p[1], p[2]};
				scalar_t P = p[3];

				conserved_t flux;

				flux[0] = rho * velocity[face.dim];
				flux[1 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[1 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[3] = velocity[face.dim] * (P * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

				return flux * face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			return flux_t::Zero();
		}

		vec2_t project_velocity(const vec2_t &velocity, const vec2_t &normal) const {
			return velocity - velocity.dot(normal) * normal;
		}

		primitive_t primitive_from_conserved(const conserved_t &u) const {
			return primitive_variables(u);
		}

		conserved_t conserved_from_primitive(const primitive_t &p) const {
			return conserved_variables(p[0], {p[1], p[2]}, p[3]);
		}
		
		static param_t from_mu_prandtl(scalar_t mu, scalar_t prandtl) {
			return {mu, mu * c_p / prandtl};
		}

		static scalar_t pressure(const conserved_t &u) {
			return (gamma - 1) * (u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2]) / u[0]);
		}

		static scalar_t sound_speed(const conserved_t &u) {
			return std::sqrt(gamma * pressure(u) / u[0]);
		}

		static scalar_t sound_speed(scalar_t p, scalar_t rho) {
			return std::sqrt(gamma * p / rho);
		}

		static vec4_t primitive_variables(const scalar_t rho, const vec2_t &velocity, const scalar_t pressure) {
			vec4_t result;
			result[0] = rho;
			result[1] = velocity[0];
			result[2] = velocity[1];
			result[3] = pressure;
			return result;
		}

		static vec4_t primitive_variables(const conserved_t &u) {
			vec4_t result;
			result[0] = u[0];
			result[1] = u[1] / u[0];
			result[2] = u[2] / u[0];
			result[3] = pressure(u);
			return result;
		}

		static vec4_t conserved_variables(scalar_t density, vec2_t velocity, scalar_t pressure) {
			vec4_t result;
			result[0] = density;
			result[1] = density * velocity[0];
			result[2] = density * velocity[1];
			result[3] = pressure / (gamma - 1) + 0.5 * density * (velocity[0] * velocity[0] + velocity[1] * velocity[1]);
			return result;
		}

		static vec4_t conserved_variables(const primitive_t &p) {
			return conserved_variables(p[0], {p[1], p[2]}, p[3]);
		}

		/**
		 * @brief Compute post shock states for an oblique shock
		 *
		 * @param rho pre-shock density
		 * @param p pre-shock pressure
		 * @param Ma shock Mach number
		 * @param theta shock angle, in degrees
		 * @return post-shock states in primitive variables
		 */
		static vec4_t post_oblique_shock(const scalar_t rho, const scalar_t p, const scalar_t Ma, const scalar_t theta) {
			scalar_t sint = std::sin(theta * std::numbers::pi / 180);
			scalar_t cost = std::cos(theta * std::numbers::pi / 180);
			scalar_t Ma_n = Ma * sint;
	
			scalar_t r_ratio = 1.0 / (2.0/(gamma+1.0) / (Ma_n*Ma_n) + (gamma-1.0)/(gamma+1.0));
			scalar_t p_ratio = 1.0 + 2.0*gamma/(gamma+1.0) * (Ma_n*Ma_n - 1.0);

			scalar_t un = Ma * std::sqrt(gamma*p/rho) * sint / r_ratio;
			scalar_t ut = Ma * std::sqrt(gamma*p/rho) * cost;

			scalar_t u = un * sint + ut * cost;
			scalar_t v = un * cost - ut * sint;

			return {rho*r_ratio, u, v, p*p_ratio};
		}
		
		
    };
	
}