#pragma once

#include <dacti.hpp>
#include <numbers>
#include <span>

#include "core/types.hpp"
#include "model.hpp"

namespace dacti::model {

	/**
	 * @brief The `euler` model uses a characteristics-based Riemann solver to solve the 2D inviscid compressible Euler equations.
	 * 
	 */
	struct euler_2d {


		/**
		 * @brief Defines the number of conserved quantities / equations of the model.
		 * 
		 */
		static constexpr size_t NumEq = 3;

		/**
		 * @brief Defines the number of parameters of the model, in this case zero.
		 * 
		 */
		static constexpr size_t NumParam = 0;

		/**
		 * @brief Defines the number of dimensions of the model, in this case two.
		 * 
		 */
		static constexpr size_t NumDims = 1;

		/**
		 * @brief Defines the number of gradients required for the model, in this case zero.
		 * 
		 */
		static constexpr size_t NumGrad = 0;

		static constexpr bool HasCellUpdate = true;

		// for convenience
		using conserved_t = model::conserved_t<euler_2d>;
		using param_t = model::param_t<euler_2d>;
		using primitive_t = model::primitive_t<euler_2d>;

		/**
		 * @brief Defines the models boundary conditions.
		 * 
		 * The euler model supports three different boundary conditions:
		 * - wall: The wall boundary condition enforces a zero normal velocity.
		 * - inflow: The inflow boundary condition enforces constant supersonic inlet flow. 
		 * - outflow: The outflow boundary condition enforces supersonic outlet flux based on extrapolation.
		 */
		struct boundary_t {
			enum class type {
				wall,
				inflow,
				outflow
			} type;

			scalar_t density;
			scalar_t velocity;
			scalar_t pressure;

			/**
 			 * @brief Constructs a wall-type boundary condition.
			 * 
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t wall() {
				return {type::wall, 0.0, 0.0, 0.0};
			}

			/**
 			 * @brief Constructs an inflow-type boundary condition.
			 * 
			 * @param density the density of the inflow.
			 * @param velocity the velocity of the inflow.
			 * @param pressure the pressure of the inflow.
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t inflow(scalar_t density, scalar_t velocity, scalar_t pressure) {
				return {type::inflow, density, velocity, pressure};
			}

			/**
 			 * @brief Constructs an outflow-type boundary condition.
			 * 
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t outflow(scalar_t pressure) {
				return {type::outflow, 0.0, 0.0, pressure};
			}
		};

		/**
		 * @brief Defines the stability condition of the model.
		 * 
		 * @param cell A reference to the cell for which the stability condition is calculated. (TODO: add concept constraint)
		 * @return scalar_t the time step corresponding to CFL = 1.
		 */
		template<typename Cell>
		scalar_t max_delta_time(const Cell &cell) const {

			scalar_t a = sound_speed(cell.get_u());
			scalar_t u = cell.get_u()[1] / cell.get_u()[0];

			return cell.get_size()[0] / (a + std::abs(u));
		}

		/**
		 * @brief Defines the flux between two domain-interior cells.
		 * 
		 * @param cn A reference to the cell on the negative side of the interface. (TODO: add concept constraint)
		 * @param cp A reference to the cell on the positive side of the interface. (TODO: add concept constraint)
		 * @param face A struct containing information about the interface between the two cells.
		 * @return conserved_t the flux between the two cells.
		 */
		template<typename CellN, typename CellP>
		conserved_t flux(const CellN &cn, const CellP &cp, const interface<euler_2d> &face) const {

			scalar_t t_star = 0.5_ds * (face.t_1 + face.t_0);

			vec3_t pn = cn.get_p(face.center, t_star);
			vec3_t pp = cp.get_p(face.center, t_star);

			vec3_t p_tilde = 0.5_ds * (pn + pp);// estimate primitive variables at the face

			scalar_t u_tilde = p_tilde[1 + face.dim];

			scalar_t a_tilde = std::sqrt(gamma * p_tilde[3] / p_tilde[0]);

			// first characteristic

			scalar_t lambda_1 = u_tilde - a_tilde;

			vec3_t p_1;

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

			vec3_t p_2;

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

			vec3_t p_3;

			if (lambda_3 > 0) {
				scalar_t delta_t = t_star - cn.get_t();

				p_3 = cn.get_p(face.center - delta_t * lambda_3 * face.normal(), cn.get_t());
			} else if (lambda_3 < 0) {
				scalar_t delta_t = t_star - cp.get_t();

				p_3 = cp.get_p(face.center - delta_t * lambda_3 * face.normal(), cp.get_t());
			} else {
				p_3 = p_tilde;
			}

			scalar_t p_f = 0.5 * (p_3[2] + p_1[2]) + 0.5 * p_tilde[0] * a_tilde * (p_3[1] - p_1[1]);
			scalar_t rho_f = (p_f - p_2[2]) / (a_tilde * a_tilde) + p_2[0];
			scalar_t u_f = (p_f - p_1[2]) / (p_tilde[0] * a_tilde);

			vec3_t flux;

			flux[0] = rho_f * u_f;
			flux[1] = rho_f * u_f * u_f + p_f;
			flux[2] = u_f * (p_f * gamma / (gamma - 1) + 0.5 * rho_f * (u_f * u_f));

			return flux * face.side_length * (face.t_1 - face.t_0);
		}

		/**
		 * @brief Gives the integrator information about the boundary conditions of a given cell.
		 * 
		 * @param cell A reference to the cell for which the boundary condition is calculated. (TODO: add concept constraint)
		 * @param boundary A struct containing information about the boundary condition.
		 * @param dim The boundary dimension, in 2D either 0 for x or 1 for y.
		 * @return primitive_t the primitive variables at the boundary.
		 */
		template<typename Cell>
		primitive_t boundary_condition(const Cell &cell, const boundary_t &boundary, int dim) const {

			primitive_t p = cell.get_p();

			auto velocity = vec2_t{p[1], p[2]};

			if (boundary.type == boundary_t::type::wall) {

				return {p[0], 0.0, p[2]};

			} else if (boundary.type == boundary_t::type::inflow) {
				if (boundary.velocity.dot(boundary.normal) > sound_speed(boundary.pressure, boundary.density)) {
					return primitive_variables(boundary.density, boundary.velocity, boundary.pressure);
				} else {
					return primitive_variables(boundary.density, boundary.velocity, cell.get_p()[3]);
				}
			} else if (boundary.type == boundary_t::type::outflow) {
				return cell.get_p();
			}

			assert(false && "Invalid boundary condition.");

			return vec4_t::Zero();
		}

		/**
		 * @brief Defines the flux at an interface between a cell and a boundary.
		 * 
		 * @tparam Cell the type of the cell. (TODO: add concept constraint)
		 * @param cell A reference to the cell for which the boundary flux is calculated.
		 * @param boundary A struct containing information about the boundary condition.
		 * @param face Geometric information about the cell interface.
		 * @return conserved_t The flux at the interface.
		 */
		template<typename Cell>
		conserved_t boundary_flux(const Cell &cell, const boundary_t &boundary, const interface<euler_2d> &face) const {

			conserved_t flux = conserved_t::Zero();

			if (boundary.type == boundary_t::type::wall) {
				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));

				scalar_t rho = p[0];
				vec2_t velocity = {p[1], p[2]};
				scalar_t P = p[3];

				vec2_t pvel = project_velocity(velocity, boundary.normal);


				flux[0] = rho * pvel[face.dim];
				flux[1 + face.dim] = rho * pvel[face.dim] * velocity[face.dim] + P;
				flux[1 + (1 - face.dim)] = rho * pvel[face.dim] * velocity[1 - face.dim];
				flux[3] = pvel[face.dim] * (P * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::inflow) {

				scalar_t rho = boundary.density;
				vec2_t velocity = boundary.velocity;
				scalar_t P;

				if (boundary.velocity.dot(boundary.normal) > sound_speed(boundary.pressure, boundary.density)) {
					P = boundary.pressure;
				} else {
					P = cell.get_p()[3];
				}

				flux[0] = rho * velocity[face.dim];
				flux[1 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[1 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[3] = velocity[face.dim] * (P * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::outflow) {

				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));


				scalar_t rho = p[0];
				vec2_t velocity = {p[1], p[2]};
				scalar_t P = p[3];

				if (velocity[face.dim] > sound_speed(P, rho)) {
					P = p[3];
				} else {
					P = boundary.pressure;
				}

				
				flux[0] = rho * velocity[face.dim];
				flux[1 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[1 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[3] = velocity[face.dim] * (P * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			return flux;
		}

		void cell_update(auto &cell, scalar_t delta_time) const {
			vec4_t p = primitive_variables(cell.u);

			p[0] = std::max(p[0], 1e-3);
			p[0] = std::min(p[0], 10.0);
			p[3] = std::max(p[3], 1000.0);
			p[3] = std::min(p[3], 1e7);

			cell.u = conserved_from_primitive(p);
		}

		/**
		 * @brief Converts a conserved variable vector to a primitive variable vector.
		 * 
		 * @param u The conserved variable vector.
		 * @return primitive_t The corresponding primitive variable vector.
		 */
		primitive_t primitive_from_conserved(const conserved_t &u) const {
			return primitive_variables(u);
		}

		/**
		 * @brief Converts a primitive variable vector to a conserved variable vector.
		 * 
		 * @param p The primitive variable vector.
		 * @return conserved_t The corresponding conserved variable vector.
		 */
		conserved_t conserved_from_primitive(const primitive_t &p) const {
			return conserved_variables(p[0], {p[1], p[2]}, p[3]);
		}

		/*
			End of the model interface, the integrator does not call any functions below this point directly.
		*/
		static constexpr scalar_t gamma = 1.4;

		vec2_t project_velocity(const vec2_t &velocity, const vec2_t &normal) const {
			return velocity - velocity.dot(normal) * normal;
		}

		static scalar_t pressure(const conserved_t &u) {
			return (gamma - 1) * (u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2]) / (u[0]));
		}

		static vec4_t primitive_variables(const conserved_t &u) {
			vec4_t result;
			result[0] = u[0];
			result[1] = u[1] / u[0];
			result[2] = u[2] / u[0];
			result[3] = pressure(u);
			return result;
		}

		static vec4_t primitive_variables(const scalar_t rho, const vec2_t &velocity, const scalar_t pressure) {
			vec4_t result;
			result[0] = rho;
			result[1] = velocity[0];
			result[2] = velocity[1];
			result[3] = pressure;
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

		static scalar_t sound_speed(const conserved_t &u) {
			return std::sqrt(gamma * pressure(u) / u[0]);
		}

		static scalar_t sound_speed(scalar_t p, scalar_t rho) {
			return std::sqrt(gamma * p / rho);
		}

		static bool supersonic(const primitive_t &p) {
			return p[1] * p[1] + p[2] * p[2] > gamma * p[3] / p[0];
		}
	};

}// namespace dacti::model