#pragma once

#include <cstddef>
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

		static constexpr bool HasSource = false;
		static constexpr bool Multiphase = false;
		static constexpr bool HasCellUpdate = true;

		/*
			default flux solver for euler is characteristics-based, otherwise it's HLLC
		*/
		static constexpr bool default_flux_solver = false;
		static constexpr bool transverse_wave = true;

		/**
		 * @brief Defines the number of conserved quantities / equations of the model.
		 * 
		 */
		static constexpr size_t NumEq = 4;

		/**
		 * @brief Defines the number of fluxes. 
		 * 
		 */
		static constexpr size_t NumFlux = 4;

		/**
		 * @brief Defines the number of parameters of the model, in this case zero.
		 * 
		 */
		static constexpr size_t NumParam = 0;

		/**
		 * @brief Defines the number of dimensions of the model, in this case two.
		 * 
		 */
		static constexpr size_t NumDims = 2;

		/**
		 * @brief Defines the number of gradients required for the model, in this case zero.
		 * 
		 */
		static constexpr size_t NumGrad = 0;

		static constexpr scalar_t gamma = 1.4;

		// for convenience
		using conserved_t = model::conserved_t<euler_2d>;
		using param_t = model::param_t<euler_2d>;
		using primitive_t = model::primitive_t<euler_2d>;

		std::optional<std::array<primitive_t, 2>> bounds = {};
		primitive_t source = primitive_t::Zero();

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
				zeroGradient,
				wall,
				inflow,
				outflow
			} type;

			scalar_t density;
			vec2_t velocity;
			scalar_t pressure;
			vec2_t normal;

			static boundary_t zeroGradient() {
				return {type::zeroGradient, 0.0, {0.0, 0.0}, 0.0};
			}

			/**
 			 * @brief Constructs a wall-type boundary condition.
			 * 
			 * @param normal the normal vector of the object causing the boundary.
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t wall(vec2_t normal) {
				return {type::wall, 0.0, {0.0, 0.0}, 0.0, normal};
			}

			/**
 			 * @brief Constructs an inflow-type boundary condition.
			 * 
			 * @param density the density of the inflow.
			 * @param velocity the velocity of the inflow.
			 * @param pressure the pressure of the inflow.
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t inflow(scalar_t density, vec2_t velocity, scalar_t pressure) {
				return {type::inflow, density, velocity, pressure};
			}

			/**
 			 * @brief Constructs an outflow-type boundary condition.
			 * 
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t outflow(scalar_t pressure) {
				return {type::outflow, 0.0, {0.0, 0.0}, pressure};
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
			scalar_t v = cell.get_u()[2] / cell.get_u()[0];

			return std::min(cell.get_size()[0] / (a + std::abs(u)), cell.get_size()[1] / (a + std::abs(v)));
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

			vec4_t pn = cn.get_p(face.center, t_star);
			vec4_t pp = cp.get_p(face.center, t_star);

			// linearize around state tilde
			vec4_t 	 p_tilde = 0.5_ds * (pn + pp);
			scalar_t u_tilde = p_tilde[1 + face.dim];
			scalar_t v_tilde = p_tilde[1 + (face.dim ^ 1)];
			scalar_t c_tilde = std::sqrt(gamma * p_tilde[3] / p_tilde[0]);

			// lambda func to solve inteface state
			auto solve_system = [&](const vec4_t &p_1, const vec4_t &p_2, const vec4_t &p_3, size_t dim) {
				scalar_t p_f = 0.5 * (p_3[3] + p_1[3]) + 0.5 * p_tilde[0] * c_tilde * (p_3[1 + dim] - p_1[1 + dim]);
				scalar_t rho_f = (p_f - p_2[3]) / (c_tilde * c_tilde) + p_2[0];
				scalar_t u_f = (p_f - p_1[3]) / (p_tilde[0] * c_tilde) + p_1[1 + dim];
				scalar_t v_f = p_2[1 + (dim ^ 1)];

				vec4_t pf;
				pf[0] = rho_f;
				pf[1 + dim] = u_f;
				pf[1 + (dim ^ 1)] = v_f;
				pf[3] = p_f;
				return pf;
			};

			// lambda func to backtrace characteristics
			auto back_trace = [&](vec2_t lambda) {
				if (lambda[0] > 0) {

					scalar_t delta_t = t_star - cn.get_t();
					return cn.get_p(face.center - delta_t * lambda[0] * face.normal(), cn.get_t())
							- cn.get_slope(1-face.dim) * delta_t * lambda[1];

				} else if (lambda[0] < 0) {

					scalar_t delta_t = t_star - cp.get_t();
					return cp.get_p(face.center - delta_t * lambda[0] * face.normal(), cp.get_t())
							- cp.get_slope(1-face.dim) * delta_t * lambda[1];

				} else {	
					return p_tilde;
				}
			};

			vec4_t pf;
			if constexpr (transverse_wave) {
				vec4_t pt_1, pt_2, pt_3;

				// first characteristic wave
				pt_1 = back_trace(vec2_t{u_tilde - c_tilde, v_tilde - c_tilde});
				pt_2 = back_trace(vec2_t{u_tilde - c_tilde, v_tilde});
				pt_3 = back_trace(vec2_t{u_tilde - c_tilde, v_tilde + c_tilde});
				vec4_t pn_1 = solve_system(pt_1, pt_2, pt_3, 1-face.dim);

				// second characteristic wave
				pt_1 = back_trace(vec2_t{u_tilde, v_tilde - c_tilde});
				pt_2 = back_trace(vec2_t{u_tilde, v_tilde});
				pt_3 = back_trace(vec2_t{u_tilde, v_tilde + c_tilde});
				vec4_t pn_2 = solve_system(pt_1, pt_2, pt_3, 1-face.dim);

				// third characteristic wave
				pt_1 = back_trace(vec2_t{u_tilde + c_tilde, v_tilde - c_tilde});
				pt_2 = back_trace(vec2_t{u_tilde + c_tilde, v_tilde});
				pt_3 = back_trace(vec2_t{u_tilde + c_tilde, v_tilde + c_tilde});
				vec4_t pn_3 = solve_system(pt_1, pt_2, pt_3, 1-face.dim);

				pf = solve_system(pn_1, pn_2, pn_3, face.dim);

			} else {
				// first characteristic wave
				vec4_t p_1 = back_trace(vec2_t{u_tilde - c_tilde, 0.0});

				// second characteristic wave
				vec4_t p_2 = back_trace(vec2_t{u_tilde, 0.0});

				// third characteristic wave
				vec4_t p_3 = back_trace(vec2_t{u_tilde + c_tilde, 0.0});

				pf = solve_system(p_1, p_2, p_3, face.dim);
			}

			vec4_t flux;
			flux[0] = pf[0] * pf[1+face.dim];
			flux[1 + face.dim] = pf[0] * pf[1+face.dim] * pf[1+face.dim] + pf[3];
			flux[1 + (face.dim ^ 1)] = pf[0] * pf[1+face.dim] * pf[1+1-face.dim];
			flux[3] = pf[1+face.dim] * (pf[3] * gamma / (gamma - 1) + 0.5 * pf[0] * (pf[1+face.dim] * pf[1+face.dim] + pf[1+1-face.dim] * pf[1+1-face.dim]));

			return flux * face.side_length * (face.t_1 - face.t_0);
		}

		/**
		 * @brief HLLC Riemann solver for the Euler equations.
		 * 
		 */
		template<typename CellN, typename CellP>
		conserved_t flux_hllc(const CellN &cn, const CellP &cp, const interface<euler_2d> &face) const {
			// normal and transverse direction indices
			size_t in = 1 + face.dim;
			size_t it = 1 + 1-face.dim;

			// slopes and boundary extrapolated values
			primitive_t sn1 = cn.get_slope(face.dim);
			primitive_t sn2 = cn.get_slope(1-face.dim);
			primitive_t sp1 = cp.get_slope(face.dim);
			primitive_t sp2 = cp.get_slope(1-face.dim);
			primitive_t pn = cn.get_p(face.center, cn.get_t(), face.dim);
			primitive_t pp = cp.get_p(face.center, cp.get_t(), face.dim);

			// speed of sound
			scalar_t c2n = sound_speed_2(cn.get_p()[3], cn.get_p()[0]);
			scalar_t c2p = sound_speed_2(cp.get_p()[3], cp.get_p()[0]);
			scalar_t dt_n = 0.5_ds * (face.t_1 + face.t_0) - cn.get_t();
			scalar_t dt_p = 0.5_ds * (face.t_1 + face.t_0) - cp.get_t();

			/*
				evolve by delta_t/2
				using Eqs in primitive variables: Pt + A*Px + B*Py = 0
			*/
			pn[0] -= dt_n * (cn.get_p()[in] * sn1[0 ] + 	cn.get_p()[0] * sn1[in]);
			pn[in]-= dt_n * (cn.get_p()[in] * sn1[in] + 1.0/cn.get_p()[0] * sn1[3 ]); 
			pn[it]-= dt_n * (cn.get_p()[in] * sn1[it]);
			pn[3] -= dt_n * (cn.get_p()[in] * sn1[3 ] + c2n*cn.get_p()[0] * sn1[in]);
			pn[0] -= dt_n * (cn.get_p()[it] * sn2[0 ] + 	cn.get_p()[0] * sn2[it]);
			pn[it]-= dt_n * (cn.get_p()[it] * sn2[it] + 1.0/cn.get_p()[0] * sn2[3 ]); 
			pn[in]-= dt_n * (cn.get_p()[it] * sn2[in]);
			pn[3] -= dt_n * (cn.get_p()[it] * sn2[3 ] + c2n*cn.get_p()[0] * sn2[it]);
			//
			pp[0] -= dt_p * (cp.get_p()[in] * sp1[0 ] + 	cp.get_p()[0] * sp1[in]);
			pp[in]-= dt_p * (cp.get_p()[in] * sp1[in] + 1.0/cp.get_p()[0] * sp1[3 ]); 
			pp[it]-= dt_p * (cp.get_p()[in] * sp1[it]);
			pp[3] -= dt_p * (cp.get_p()[in] * sp1[3 ] + c2p*cp.get_p()[0] * sp1[in]);
			pp[0] -= dt_p * (cp.get_p()[it] * sp2[0 ] + 	cp.get_p()[0] * sp2[it]);
			pp[it]-= dt_p * (cp.get_p()[it] * sp2[it] + 1.0/cp.get_p()[0] * sp2[3 ]); 
			pp[in]-= dt_p * (cp.get_p()[it] * sp2[in]);
			pp[3] -= dt_p * (cp.get_p()[it] * sp2[3 ] + c2p*cp.get_p()[0] * sp2[it]);

			/* 
				estimate wave speed. TODO: average
			*/
			scalar_t c_n = sound_speed(pn[3], pn[0]);
			scalar_t c_p = sound_speed(pp[3], pp[0]);
			scalar_t u   = 0.5_ds * (pn[in] + pp[in]);
			scalar_t c   = 0.5_ds * (c_n + c_p);
			scalar_t Sn  = std::min(u - c, pn[in] - c_n);
			scalar_t Sp  = std::max(u + c, pp[in] + c_p);
			scalar_t Sm  = (pp[3] - pn[3] + pn[0]*pn[in]*(Sn - pn[in]) - pp[0]*pp[in]*(Sp - pp[in])) / 
						(pn[0]*(Sn - pn[in]) - pp[0]*(Sp - pp[in]));

			/*
				compute middle state
			*/
			primitive_t pm;
			if (Sn > 0)
				pm = pn;
			else if (Sp < 0)
				pm = pp;
			else if (Sm > 0 && Sn < 0) {
				pm[0]  = pn[0] * (Sn - pn[in]) / (Sn - Sm);
				pm[in] = Sm;
				pm[it] = pn[it];
				pm[3]  = pn[3] + pn[0] * (Sn - pn[in]) * (Sm - pn[in]);
			} else {
				pm[0]  = pp[0] * (Sp - pp[in]) / (Sp - Sm);
				pm[in] = Sm;
				pm[it] = pp[it];
				pm[3]  = pp[3] + pp[0] * (Sp - pp[in]) * (Sm - pp[in]);
			}

			conserved_t flux;

			flux[0]  = pm[0] * pm[in];
			flux[in] = pm[0] * pm[in] * pm[in] + pm[3];
			flux[it] = pm[0] * pm[in] * pm[it];
			flux[3]  = pm[in] * (gamma / (gamma - 1) * pm[3] + 0.5 * pm[0] * (pm[in]*pm[in] + pm[it]*pm[it]));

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

				vec2_t velocity = project_velocity({p[1], p[2]}, boundary.normal);
				return {p[0], velocity[0], velocity[1], p[3]};

			} else if (boundary.type == boundary_t::type::inflow) {
				if (boundary.velocity.dot(boundary.normal) > sound_speed(boundary.pressure, boundary.density)) {
					return primitive_variables(boundary.density, boundary.velocity, boundary.pressure);
				} else {
					return primitive_variables(boundary.density, boundary.velocity, cell.get_p()[3]);
				}
			} else if (boundary.type == boundary_t::type::outflow) {
				return cell.get_p();
			} else if (boundary.type == boundary_t::type::zeroGradient) {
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

				primitive_t p = cell.get_p();

				if (boundary.normal.norm() < 1e-6) {
					flux[1+face.dim] = p[3];
				} else {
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

				primitive_t p = cell.get_p(face.center, cell.get_t());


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

			if (boundary.type == boundary_t::type::zeroGradient) {
				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));

				scalar_t rho = p[0];
				vec2_t velocity = {p[1], p[2]};
				scalar_t P = p[3];

				flux[0] = rho * velocity[face.dim];
				flux[1 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[1 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[3] = velocity[face.dim] * (P * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			return flux;
		}

		primitive_t apply_bounds(primitive_t p) const {
			if(bounds) {
				return p.clamp((*bounds)[0], (*bounds)[1]);
			}

			return p;
		}

		void cell_update(auto &cell, scalar_t delta_time) const {
			cell.p += source * delta_time;
			cell.p = apply_bounds(cell.p);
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

		conserved_t primitive_to_flux(const primitive_t &prim, int dim) const {
			scalar_t rho = prim[0];
			vec2_t velocity = {prim[1], prim[2]};
			scalar_t p = prim[3];

			conserved_t flux;

			flux[0] = rho * velocity[dim];
			flux[1 + dim] = rho * velocity[dim] * velocity[dim] + p;
			flux[1 + (1 - dim)] = rho * velocity[dim] * velocity[1 - dim];
			flux[3] = velocity[dim] * (p * gamma / (gamma - 1) + 0.5 * rho * velocity.squaredNorm());

			return flux;
		}

		/*
			End of the model interface, the integrator does not call any functions below this point directly.
		*/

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

		static scalar_t sound_speed_2(scalar_t p, scalar_t rho) {
			return gamma * p / rho;
		}

		static bool supersonic(const primitive_t &p) {
			return p[1] * p[1] + p[2] * p[2] > gamma * p[3] / p[0];
		}
	};

}// namespace dacti::model