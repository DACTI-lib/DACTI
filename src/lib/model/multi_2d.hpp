#pragma once

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <dacti.hpp>
#include <numbers>
#include <optional>
#include <span>

#include "core/types.hpp"
#include "model.hpp"

namespace dacti::model {

	/**
	 * @brief The `multi_2d` model uses the HLLC Riemann solver to solve the Allaire's Five-Equation-Model for compressible two-phase flows in 2D.
	 * 
	 */
	struct multi_2d {
		static constexpr bool HasSource = true;
		static constexpr bool Multiphase = true;
		static constexpr bool HasCellUpdate = true;
		
		/*
			default flux solver for multi is HLLC
		*/
		static constexpr bool default_flux_solver = true;

		/**
		 * @brief Defines the number of conserved quantities / equations of the model.
		 * 
		 */
		static constexpr size_t NumEq = 6;

		/**
		 * @brief Defines the number of fluxes. The additional one is for the non-conservative term in the alpha equation.
		 * 
		 */
		static constexpr size_t NumFlux = 7;

		// static constexpr size_t NumPseudoFlux = 2;

		/**
		 * @brief Defines the number of dimensions of the model.
		 * 
		 */
		static constexpr size_t NumDims = 2;

		/**
		 * @brief Defines the number of parameters of the model.
		 * 		  inteface normal vector, curvature, viscosity, conductivity
		 */
		static constexpr size_t NumParam = NumDims + 3;

		/**
		 * @brief Defines the number of gradients required for the model.
		 * 		  du, dv, dalpha, dT, dbeta (beta is diffused alpha)
		 */
		static constexpr size_t NumGrad = 5;

		/**
		 * @brief model constants
		 * 
		 */
		static constexpr scalar_t eps = 1e-20;	// tolerance for flash calculation
		static constexpr scalar_t uc  = 1.0;	// compression velocity scale
		static constexpr scalar_t gamma_a = 1.4;
		static constexpr scalar_t gamma_w = 6.12;
		static constexpr scalar_t cp_a = 1005.0;
		static constexpr scalar_t cp_w = 4181.0;
		static constexpr scalar_t cv_a = cp_a / gamma_a;
		static constexpr scalar_t cv_w = cp_w / gamma_w;

		inline static scalar_t sigma = 100.0;	// surface tension coefficient
		inline static scalar_t p0_w = 343000000.0;

		// for convenience
		using conserved_t = model::conserved_t<multi_2d>;
		using param_t = model::param_t<multi_2d>;
		using primitive_t = model::primitive_t<multi_2d>;
		using grad_t = model::grad_t<multi_2d>;
		using flux_t = model::flux_t<multi_2d>;

		/**
		 * @brief Defines the models boundary conditions.
		 * 
		 * The multi model supports three different boundary conditions:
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

			vec2_t density;
			vec2_t velocity;
			scalar_t pressure;
			scalar_t alpha;
			vec2_t normal;

			static boundary_t zeroGradient() {
				return {type::zeroGradient, {0.0, 0.0}, {0.0, 0.0}, 0.0, 0.0, {0.0, 0.0}};
			}

			/**
 			 * @brief Constructs a wall-type boundary condition.
			 * 
			 * @param normal the normal vector of the object causing the boundary.
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t wall(vec2_t normal) {
				return {type::wall, {0.0, 0.0}, {0.0, 0.0}, 0.0, 0.0, normal};
			}

			/**
 			 * @brief Constructs an inflow-type boundary condition.
			 * 
			 * @param density the density of the inflow.
			 * @param velocity the velocity of the inflow.
			 * @param pressure the pressure of the inflow.
			 * @param alpha the volume fraction of the inflow.
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t inflow(vec2_t density, vec2_t velocity, scalar_t pressure, scalar_t alpha) {
				return {type::inflow, density, velocity, pressure, alpha, {0.0, 0.0}};
			}

			/**
 			 * @brief Constructs an outflow-type boundary condition.
			 * 
			 * @return boundary_t instance of the boundary condition used by the integrator.
			 */
			static boundary_t outflow(scalar_t pressure) {
				return {type::outflow, {0.0, 0.0}, {0.0, 0.0}, pressure, 0.0, {0.0, 0.0}};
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

			// convective limit
			scalar_t c = sound_speed(cell.get_u());
			scalar_t u = cell.get_p()[2];
			scalar_t v = cell.get_p()[3];

			scalar_t dt = std::min(cell.get_size()[0] / (c + std::abs(u)), cell.get_size()[1] / (c + std::abs(v)));

			// surface limit
			// scalar_t alpha = cell.get_p()[5];
			// if (alpha > eps && sigma > eps) {
			// 	scalar_t rho1 = cell.get_p()[0] / alpha;
			// 	scalar_t rho2 = cell.get_p()[1] / (1.0 - alpha);
			// 	scalar_t dt_surf = std::sqrt((rho1 + rho2) * std::pow(cell.get_size()[0], 3.0) / (4.0 * sigma * std::numbers::pi));

			// 	return std::min(dt, dt_surf);
			// }

			return dt;

			// TODO: viscous limit
		}

		/**
		 * @brief Defines the quantities whose gradients are required for the model.
		**/
		grad_t get_grad_input(const primitive_t &p) const {
			// diffused alpha. HACK: _eps is just a small number, can be adjusted
			// scalar_t _eps = 1e-6;
			// scalar_t beta = _eps * std::log((p[5] + _eps) / (1.0 - p[5] + _eps));	
			scalar_t beta = p[5];	

			return {p[2], p[3], temperature({p[0],p[1]}, p[4], p[5]), p[5], beta};
		}

		/**
		 * @brief Defines the flux between two domain-interior cells.
		 * 
		 * @param cn A reference to the cell on the negative side of the interface. (TODO: add concept constraint)
		 * @param cp A reference to the cell on the positive side of the interface. (TODO: add concept constraint)
		 * @param face A struct containing information about the interface between the two cells.
		 * @return conserved_t the flux between the two cells.
		 * @return scalar_t flux_nonconv, the non-conservative term in alpha equation.
		 */
		template<typename CellN, typename CellP>
		flux_t flux(const CellN &cn, const CellP &cp, const interface<multi_2d> &face) const {
			// normal and transverse direction indices
			size_t in = 2 + face.dim;
			size_t it = 2 + 1-face.dim;

			// slopes and boundary extrapolated values
			primitive_t sn1 = cn.get_slope(face.dim);
			primitive_t sn2 = cn.get_slope(1-face.dim);
			primitive_t sp1 = cp.get_slope(face.dim);
			primitive_t sp2 = cp.get_slope(1-face.dim);
			primitive_t pn = cn.get_p(face.center, cn.get_t(), face.dim);
			primitive_t pp = cp.get_p(face.center, cp.get_t(), face.dim);

			// density and speed of sound
			scalar_t rn  = cn.get_p()[0] + cn.get_p()[1];
			scalar_t rp  = cp.get_p()[0] + cp.get_p()[1];
			scalar_t c2n = sound_speed_2({cn.get_p()[0], cn.get_p()[1]}, cn.get_p()[4], cn.get_p()[5]);
			scalar_t c2p = sound_speed_2({cp.get_p()[0], cp.get_p()[1]}, cp.get_p()[4], cp.get_p()[5]);

			scalar_t dt_n = 0.5_ds * (face.t_1 + face.t_0) - cn.get_t();
			scalar_t dt_p = 0.5_ds * (face.t_1 + face.t_0) - cp.get_t();

			/*
				evolve by delta_t/2
				using Eqs in primitive variables: Pt + A*Px + B*Py = 0
			*/
			pn[0] -= dt_n * (cn.get_p()[in] * sn1[0 ] + cn.get_p()[0] * sn1[in]);
			pn[1] -= dt_n * (cn.get_p()[in] * sn1[1 ] + cn.get_p()[1] * sn1[in]);
			pn[in]-= dt_n * (cn.get_p()[in] * sn1[in] + 	   1.0/rn * sn1[4 ]); 
			pn[4] -= dt_n * (cn.get_p()[in] * sn1[4 ] + 	   rn*c2n * sn1[in]);
			pn[it]-= dt_n * (cn.get_p()[in] * sn1[it]);
			pn[5] -= dt_n * (cn.get_p()[in] * sn1[5 ]);
			pn[0] -= dt_n * (cn.get_p()[it] * sn2[0 ] + cn.get_p()[0] * sn2[it]);
			pn[1] -= dt_n * (cn.get_p()[it] * sn2[1 ] + cn.get_p()[1] * sn2[it]);
			pn[it]-= dt_n * (cn.get_p()[it] * sn2[it] + 	   1.0/rn * sn2[4 ]); 
			pn[4] -= dt_n * (cn.get_p()[it] * sn2[4 ] + 	   rn*c2n * sn2[it]);
			pn[in]-= dt_n * (cn.get_p()[it] * sn2[in]);
			pn[5] -= dt_n * (cn.get_p()[it] * sn2[5 ]);
			//
			pp[0] -= dt_p * (cp.get_p()[in] * sp1[0 ] + cp.get_p()[0] * sp1[in]);
			pp[1] -= dt_p * (cp.get_p()[in] * sp1[1 ] + cp.get_p()[1] * sp1[in]);
			pp[in]-= dt_p * (cp.get_p()[in] * sp1[in] + 	   1.0/rp * sp1[4 ]); 
			pp[4] -= dt_p * (cp.get_p()[in] * sp1[4 ] + 	   rp*c2p * sp1[in]);
			pp[it]-= dt_p * (cp.get_p()[in] * sp1[it]);
			pp[5] -= dt_p * (cp.get_p()[in] * sp1[5 ]);
			pp[0] -= dt_p * (cp.get_p()[it] * sp2[0 ] + cp.get_p()[0] * sp2[it]);
			pp[1] -= dt_p * (cp.get_p()[it] * sp2[1 ] + cp.get_p()[1] * sp2[it]);
			pp[it]-= dt_p * (cp.get_p()[it] * sp2[it] + 	   1.0/rp * sp2[4 ]); 
			pp[4] -= dt_p * (cp.get_p()[it] * sp2[4 ] + 	   rp*c2p * sp2[it]);
			pp[in]-= dt_p * (cp.get_p()[it] * sp2[in]);
			pp[5] -= dt_p * (cp.get_p()[it] * sp2[5 ]);

			/* 
				estimate wave speed. TODO: average
			*/
			scalar_t c_n = sound_speed({pn[0], pn[1]}, pn[4], pn[5]);
			scalar_t c_p = sound_speed({pp[0], pp[1]}, pp[4], pp[5]);
			scalar_t u   = 0.5_ds * (pn[in] + pp[in]);
			scalar_t c   = 0.5_ds * (c_n + c_p);
			scalar_t Sn  = std::min(u-c, pn[in]-c_n);
			scalar_t Sp  = std::max(u+c, pp[in]+c_p);
			scalar_t Sm  = (pp[4]-pn[4] + (pn[0]+pn[1])*pn[in]*(Sn-pn[in]) - (pp[0]+pp[1])*pp[in]*(Sp-pp[in])) / ((pn[0]+pn[1])*(Sn-pn[in]) - (pp[0]+pp[1])*(Sp-pp[in]));

			/*
				compute middle state
			*/
			primitive_t pm;
			if (Sn > 0)
				pm = pn;
			else if (Sp < 0)
				pm = pp;
			else if (Sm > 0 && Sn < 0) {
				pm[0]  = pn[0] * (Sn-pn[in]) / (Sn-Sm);
				pm[1]  = pn[1] * (Sn-pn[in]) / (Sn-Sm);
				pm[in] = Sm;
				pm[it] = pn[it];
				pm[4]  = pn[4] + (pn[0]+pn[1]) * (Sn-pn[in]) * (Sm-pn[in]);
				pm[5]  = pn[5];
			} else {
				pm[0]  = pp[0] * (Sp-pp[in]) / (Sp-Sm);
				pm[1]  = pp[1] * (Sp-pp[in]) / (Sp-Sm);
				pm[in] = Sm;
				pm[it] = pp[it];
				pm[4]  = pp[4] + (pp[0]+pp[1]) * (Sp-pp[in]) * (Sm-pp[in]);
				pm[5]  = pp[5];
			}

			flux_t flux;

			flux[0]  = pm[0] * pm[in];
			flux[1]  = pm[1] * pm[in];
			flux[in] = (pm[0]+pm[1]) * pm[in] * pm[in] + pm[4];
			flux[it] = (pm[0]+pm[1]) * pm[in] * pm[it];
			flux[4]  = pm[in] * (gamma(pm[5])/(gamma(pm[5])-1) * (pm[4] + p0(pm[5])) + 0.5 * (pm[0]+pm[1]) * (pm[in]*pm[in] + pm[it]*pm[it]));
			flux[5]  = pm[5] * pm[in];
			flux[6]  = pm[in];

			/*
				artificial compression to sharpen the interface
			*/
			scalar_t n = 0.5_ds * (cn.get_k()[face.dim] + cp.get_k()[face.dim]);
			scalar_t u_compress = uc * std::abs(pm[in]) * n;

			flux[0]  += u_compress *  (1 - pm[5])*pm[0];
			flux[1]  += u_compress *  (  - pm[5])*pm[1];
			flux[in] += u_compress * ((1 - pm[5])*pm[0] - pm[5]*pm[1]) * pm[in];
			flux[it] += u_compress * ((1 - pm[5])*pm[0] - pm[5]*pm[1]) * pm[it];
			flux[4]  += u_compress * ((1 - pm[5])*pm[0] - pm[5]*pm[1]) * 0.5*(pm[in]*pm[in] + pm[it]*pm[it]) + 
						u_compress *  (1 - pm[5])*pm[5] * (pm[4]*(1/(gamma_w-1) - 1/(gamma_a-1)) + gamma_w*p0_w/(gamma_w-1));
			flux[5]  += u_compress *  (1 - pm[5])*pm[5];

			/*
				viscous flux
			*/
			scalar_t mu 	= 0.5_ds * (cn.get_k()[NumDims+1] + cp.get_k()[NumDims+1]);
			scalar_t lambda = 0.5_ds * (cn.get_k()[NumDims+2] + cp.get_k()[NumDims+2]);
			
			scalar_t t_star = 0.5_ds * (face.t_1 + face.t_0);
			scalar_t u_tilde = 0.5_ds * (cn.get_p(face.center, t_star)[in] + cp.get_p(face.center, t_star)[in]);
			scalar_t v_tilde = 0.5_ds * (cn.get_p(face.center, t_star)[it] + cp.get_p(face.center, t_star)[it]);

			linalg::vec<linalg::vec<scalar_t, NumDims+1>, NumDims> grad; // col, row

			// get du, dv, dT. TODO: time corrected stencil might be needed
			for (size_t row = 0; row < NumDims; ++row) {
				for (size_t col = 0; col < NumDims+1; ++col) {
					grad[row][col] = 0.5_ds * (cn.get_gradient()[row][col] + cp.get_gradient()[row][col]);
				}
			}

			scalar_t tau_ii = 4.0/3.0 * grad[face.dim][face.dim] - 2.0/3.0 * grad[1-face.dim][1-face.dim]; // diagonal of stress tensor
			scalar_t tau_ij = grad[face.dim][1-face.dim] + grad[1-face.dim][face.dim]; // off-diagonal of stress tensor

			flux[in] -= mu * tau_ii;
			flux[it] -= mu * tau_ij;
			flux[4]  -= mu * (u_tilde * tau_ii + v_tilde * tau_ij) + lambda * grad[face.dim][NumDims];

			return flux * face.side_length * (face.t_1 - face.t_0);
		}

		/**
		 * @brief Gives the integrator information about the boundary conditions of a given cell.
		 *		  used when computing slopes
		 * 
		 * @param cell A reference to the cell for which the boundary condition is calculated. (TODO: add concept constraint)
		 * @param boundary A struct containing information about the boundary condition.
		 * @param dim The boundary dimension, in 2D either 0 for x or 1 for y.
		 * @return primitive_t the primitive variables at the boundary.
		 */
		template<typename Cell>
		primitive_t boundary_condition(const Cell &cell, const boundary_t &boundary, int dim) const {

			primitive_t p = cell.get_p();

			auto velocity = vec2_t{p[2], p[3]};

			if (boundary.type == boundary_t::type::wall) {

				vec2_t velocity = project_velocity({p[2], p[3]}, boundary.normal);
				return {p[0], p[1], velocity[0], velocity[1], p[4]};

			} else if (boundary.type == boundary_t::type::inflow) {
				if (boundary.velocity.dot(boundary.normal) > sound_speed(boundary.density, boundary.pressure, boundary.alpha)) {
					return {boundary.density[0], boundary.density[1], boundary.velocity[0], boundary.velocity[1], boundary.pressure, boundary.alpha};
				} else {
					return {boundary.density[0], boundary.density[1], boundary.velocity[0], boundary.velocity[1], cell.get_p()[4], boundary.alpha};
				}
			} else if (boundary.type == boundary_t::type::outflow) {
				return cell.get_p();
			} else if (boundary.type == boundary_t::type::zeroGradient) {
				return cell.get_p();
			}

			assert(false && "Invalid boundary condition.");

			return primitive_t::Zero();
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
		flux_t boundary_flux(const Cell &cell, const boundary_t &boundary, const interface<multi_2d> &face) const {

			flux_t flux = flux_t::Zero();

			if (boundary.type == boundary_t::type::wall) {
				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));

				scalar_t rho = p[0] + p[1];
				vec2_t velocity = {p[2], p[3]};

				vec2_t pvel = project_velocity(velocity, boundary.normal);

				flux[0] = p[0] * pvel[face.dim];
				flux[1] = p[1] * pvel[face.dim];
				flux[2 + face.dim] = rho * pvel[face.dim] * velocity[face.dim] + p[4];
				flux[2 + (1 - face.dim)] = rho * pvel[face.dim] * velocity[1 - face.dim];
				flux[4] = pvel[face.dim] * (gamma(p[5])/(gamma(p[5])-1) * (p[4] + p0(p[5])) + 0.5 * rho * velocity.squaredNorm());
				flux[5] = p[5] * pvel[face.dim];
				flux[6] = pvel[face.dim];
				
				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::inflow) {

				scalar_t rho = boundary.density[0] + boundary.density[1];
				scalar_t alpha = boundary.alpha;
				vec2_t velocity = boundary.velocity;
				scalar_t P;

				if (boundary.velocity.dot(boundary.normal) > sound_speed(boundary.density, boundary.pressure, boundary.alpha)) {
					P = boundary.pressure;
				} else {
					P = cell.get_p()[4];
				}

				flux[0] = boundary.density[0] * velocity[face.dim];
				flux[1] = boundary.density[1] * velocity[face.dim];
				flux[2 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[2 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[4] = velocity[face.dim] * (gamma(alpha)/(gamma(alpha)-1) * (P + p0(alpha)) + 0.5 * rho * velocity.squaredNorm());
				flux[5] = alpha * velocity[face.dim];
				flux[6] = velocity[face.dim];

				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::outflow) {

				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));

				scalar_t rho = p[0] + p[1];
				vec2_t velocity = {p[2], p[3]};
				scalar_t P = p[4];

				if (velocity[face.dim] > sound_speed({p[0], p[1]}, P, p[5])) {
					P = p[4];
				} else {
					P = boundary.pressure;
				}
				
				flux[0] = p[0] * velocity[face.dim];
				flux[1] = p[1] * velocity[face.dim];
				flux[2 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[2 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[4] = velocity[face.dim] * (gamma(p[5])/(gamma(p[5])-1) * (p[4] + p0(p[5])) + 0.5 * rho * velocity.squaredNorm());
				flux[5] = p[5] * velocity[face.dim];
				flux[6] = velocity[face.dim];

				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			if (boundary.type == boundary_t::type::zeroGradient) {
				primitive_t p = cell.get_p(face.center, 0.5 * (face.t_0 + face.t_1));
				scalar_t rho = p[0] + p[1];
				vec2_t velocity = {p[2], p[3]};
				scalar_t P = p[4];

				flux[0] = p[0] * velocity[face.dim];
				flux[1] = p[1] * velocity[face.dim];
				flux[2 + face.dim] = rho * velocity[face.dim] * velocity[face.dim] + P;
				flux[2 + (1 - face.dim)] = rho * velocity[face.dim] * velocity[1 - face.dim];
				flux[4] = velocity[face.dim] * (gamma(p[5])/(gamma(p[5])-1) * (p[4] + p0(p[5])) + 0.5 * rho * velocity.squaredNorm());
				flux[5] = p[5] * velocity[face.dim];
				flux[6] = velocity[face.dim];

				flux *= face.side_length * (face.t_1 - face.t_0) * face.direction();
			}

			return flux;
		}

		/**
		 * @brief Defines the source term of the model.
		 */
		template<typename Cell>
		conserved_t source(const Cell &cell, scalar_t dt, flux_t& flux) const {
			conserved_t s = conserved_t::Zero();
			scalar_t kappa = cell.get_k()[NumDims];

			s[0] = 0.0;
			s[1] = 0.0;
			s[2] = dt * sigma * kappa * cell.get_gradient()[0][NumDims+1]; // sigma * kappa * d_alpha/dx
			s[3] = dt * sigma * kappa * cell.get_gradient()[1][NumDims+1]; // sigma * kappa * d_alpha/dy
			s[4] = (s[2] * cell.get_u()[2] + s[3] * cell.get_u()[3]) / (cell.get_u()[0] + cell.get_u()[1]);
			s[5] = - cell.get_p()[5] * flux[6] / cell.volume();

			return s;
		}

		/**
		 * @brief Limit negative values
		 */
		void cell_update(auto &cell, scalar_t delta_time) const {
			vec6_t p = primitive_variables(cell.u);

			// p[0] = std::max(p[0], 1e-3);
			// p[0] = std::min(p[0], 10.0);
			p[4] = std::max(p[4], 0.0);
			// p[4] = std::min(p[4], 1e7);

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
			return conserved_variables(p);
		}

		/*
			End of the model interface, the integrator does not call any functions below this point directly.
		*/
		vec2_t project_velocity(const vec2_t &velocity, const vec2_t &normal) const {
			return velocity - velocity.dot(normal) * normal;
		}

		/**
			Effective gamma
		 	1/(gamma-1) = alpha/(gamma_w-1) + (1-alpha)/(gamma_a-1)
		*/
		static scalar_t gamma(const scalar_t alpha) {
			if (alpha < eps)
				return gamma_a;
			else if (alpha > 1-eps)
				return gamma_w;
			else
				return 1 + 1 / (alpha/(gamma_w-1) + (1-alpha)/(gamma_a-1));
		}

		/*
			Effective p0
			gamma*p0/(gamma-1) = alpha*gamma_w*p0_w/(gamma_w-1)
		*/
		static scalar_t p0(const scalar_t alpha) {
			if (alpha < eps)
				return 0.0;
			else if (alpha > 1-eps)
				return p0_w;
			else
				return alpha*gamma_w*p0_w/(gamma_w-1) / (1 + alpha/(gamma_w-1) + (1-alpha)/(gamma_a-1));
		}

		/*
			Temperature
			rho*e  = rho*cv*T + p0
			rho*cv = alpha*rho_w*cv_w + (1-alpha)*rho_a*cv_a; p0 = alpha*p0_w + (1-alpha)*p0_a
		*/
		static scalar_t temperature(const conserved_t &u) {
			return (u[4] - 0.5*(u[2]*u[2] + u[3]*u[3])/(u[0]+u[1]) - p0_w*u[5]) / (u[0]*cv_w + u[1]*cv_a);
		}

		static scalar_t temperature(const vec2_t r, const scalar_t p, const scalar_t a) {
			if (a < eps)
				return p / ((gamma_a-1)*cv_a*r[1]);
			else if (a > 1-eps)
				return (p+p0_w) / ((gamma_w-1)*cv_w*r[0]);
			else
				return (p/(gamma(a)-1) + a*p0_w/(gamma_w-1)) / (r[0]*cv_w + r[1]*cv_a);
		}

		/*	
			Pressure
			rho*e = (p + gamma*p0) / (gamma-1)
		*/
		static scalar_t pressure(const conserved_t &u) {
			scalar_t g = gamma(u[5]);
			scalar_t p_0 = p0(u[5]);
			scalar_t press = (g - 1) * (u[4] - 0.5*(u[2]*u[2] + u[3]*u[3])/(u[0]+u[1])) - g*p_0;
			return press;
		}

		/*
			Speed of sound
			c^2 = gamma*(p+p0)/rho
		*/
		static scalar_t sound_speed(const conserved_t &u) {
			return std::sqrt(gamma(u[5]) * (pressure(u) + p0(u[5])) / (u[0]+u[1]));
		}

		static scalar_t sound_speed(const vec2_t r, const scalar_t p, const scalar_t a) {
			return std::sqrt(gamma(a) * (p + p0(a)) / (r[0]+r[1]));
		}

		static scalar_t sound_speed_2(const vec2_t r, const scalar_t p, const scalar_t a) {
			return gamma(a) * (p + p0(a)) / (r[0]+r[1]);
		}

		static vec6_t primitive_variables(const conserved_t &u) {
			vec6_t result;
			result[0] = u[0];
			result[1] = u[1];
			result[2] = u[2] / (u[0]+u[1]);
			result[3] = u[3] / (u[0]+u[1]);
			result[4] = pressure(u);
			result[5] = u[5];
			return result;
		}

		static vec6_t conserved_variables(const primitive_t &p) {
			vec6_t result;
			result[0] = p[0];
			result[1] = p[1];
			result[2] = (p[0]+p[1]) * p[2];
			result[3] = (p[0]+p[1]) * p[3];
			result[4] = (p[4] + gamma(p[5])*p0(p[5])) / (gamma(p[5]) - 1) 
						+ 0.5 * (p[0]+p[1]) * (p[2]*p[2] + p[3]*p[3]);
			result[5] = p[5];
			return result;
		}

		bool supersonic(const primitive_t &p) {
			return (p[2]*p[2] + p[3]*p[3]) > sound_speed_2({p[0], p[1]}, p[4], p[5]);
		}

		/**
		 * @brief Rankine-Hugoniot jump conditions for a stationary normal shock
		 *
		 * @param rho pre-shock density
		 * @param p pre-shock pressure
		 * @param alpha the fluid phase where the shock sits
		 * @param Ma shock Mach number
		 * @return post-shock states in primitive variables
		 */
		vec3_t post_normal_shock(const scalar_t rho, const scalar_t p, const scalar_t alpha, scalar_t Ma) {
			scalar_t gamma = gamma_a, p0 = 0.0;

			if (alpha > 1-eps) {gamma = gamma_w; p0 = p0_w;}
	
			scalar_t r_ratio = 1.0 - 2.0/(gamma + 1) * (1 - 1/(Ma*Ma));
			scalar_t p_ratio = ((2*p0/p + 1) * (1 - r_ratio)*gamma + 1 + r_ratio) / ((r_ratio - 1)*gamma + 1 + r_ratio);
			scalar_t u_post  = 2/(gamma + 1) * (Ma - 1/Ma) * sound_speed({rho*alpha, rho*(1-alpha)}, p, alpha);

			return {rho/r_ratio, u_post, p*p_ratio};
		}
	};

}// namespace dacti::model