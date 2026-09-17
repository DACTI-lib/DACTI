#pragma once

#include "core/linalg.hpp"
#include "core/types.hpp"
#include "model.hpp"

namespace dacti::model {

	/**
	 * @brief The `multi` model is based on the Allaire's Five-Equation-Model for compressible two-phase flows
	 * 
	 */
	template<const size_t NDims>
	struct multi {
		/*
			settings
		*/
		static constexpr bool Multiphase    = true;
		static constexpr bool HasSource 	= true;
		static constexpr bool HasCellUpdate = true;
		static constexpr bool HLLC_solver   = true;
		static constexpr bool Viscosity     = true;
		static constexpr bool HeatDiffusion = true;
		
		/*
			constants
		*/
		static constexpr size_t NumDims  = NDims;
		static constexpr size_t NumEq    = NumDims + 4;
		static constexpr size_t NumFlux  = NumEq   + NDims + 1;
		static constexpr size_t NumParam = NumDims + 4;	// normal vector, curvature, viscosity, conductivity
		static constexpr size_t NumGrad  = NumDims + 3;	// du, dv, dw, dT, dalpha, dbeta (beta is diffused alpha)
		// index in conserved/primitive variables
		static constexpr size_t iu  = 2;			// the first velocity in primitive
		static constexpr size_t ip  = NumEq - 2;	// pressure
		static constexpr size_t ia  = NumEq - 1;	// alpha 
		// index in parameter
		static constexpr size_t ikn = 2;				// 1st component of interface normal
		static constexpr size_t kappa = ikn + NDims;	// curvature
		static constexpr size_t alphas = kappa + 1;		// smoothed alpha field
		// index in gradient input
		static constexpr size_t dT = NDims;		// temperature gradient
		static constexpr size_t da = NDims + 1;	// alpha gradient

		/*
			parameters
		*/
		static constexpr scalar_t eps = 1e-20;	// tolerance for flash calculation
		static constexpr scalar_t uc  = 1.0;	// compression velocity scale
		static constexpr scalar_t beta = 0.05;
		inline static scalar_t sigma  = 0.0;	// surface tension coefficient
		inline static scalar_t gamma1 = 6.12;
		inline static scalar_t gamma2 = 1.4;
		inline static scalar_t P1  	  = 343000000.0;
		inline static scalar_t P2  	  = 0.0;
		inline static scalar_t cp1 	  = 4181.0;
		inline static scalar_t cp2 	  = 1005.0;
		inline static scalar_t cv1 	  = cp1 / gamma1;
		inline static scalar_t cv2 	  = cp2 / gamma2;
		inline static scalar_t mu1 = 0.0;
		inline static scalar_t mu2 = 0.0;
		inline static scalar_t lambda1 = 0.0;
		inline static scalar_t lambda2 = 0.0;

		// for convenience
		using vecn_t 	  = vec_t<NumDims>;
		using conserved_t = vec_t<NumEq>;
		using primitive_t = vec_t<NumEq>;
		using flux_t 	  = vec_t<NumFlux>;
		using param_t 	  = vec_t<NumParam>;
		using grad_t      = vec_t<NumGrad>;
		using matrix_t 	  = linalg::vec<vec_t<NumEq>, NumEq>;
		

		static flux_t F(const primitive_t p, const size_t dim) {
			flux_t F = flux_t::Zero();
			size_t in = iu + dim;	// normal velocity index
			scalar_t ke = 0.0;		// specific kinetic energy

			for (size_t i = 0; i < NumDims; ++i) {
				F[iu + i] = (p[0] + p[1]) * p[in] * p[iu + i];
				ke += 0.5 * p[iu + i] * p[iu + i];
			}

			F[0]   = p[in] * p[0];
			F[1]   = p[in] * p[1];
			F[in] += p[ip];
			F[ip]  = p[in] * (gamma(p[ia])/(gamma(p[ia]) - 1) * (p[ip] + p0(p[ia])) + ke * (p[0] + p[1]));
			F[ia]  = p[in] * p[ia];

			F[ia+1]= p[in];
			F[ia+2 + dim] = p[ia];

			return F;
		}
		
		/*
			projected flux
		*/
		static flux_t F(const primitive_t p, scalar_t u_projected, const size_t dim) {
			flux_t F = flux_t::Zero();
			size_t in = iu + dim;	// normal velocity index
			scalar_t ke = 0.0;		// specific kinetic energy

			for (size_t i = 0; i < NumDims; ++i) {
				F[iu + i] = (p[0] + p[1]) * u_projected * p[iu + i];
				ke += 0.5 * p[iu + i] * p[iu + i];
			}

			F[0]   = u_projected * p[0];
			F[1]   = u_projected * p[1];
			F[in] += p[ip];
			F[ip]  = u_projected * (gamma(p[ia])/(gamma(p[ia]) - 1) * (p[ip] + p0(p[ia])) + ke * (p[0] + p[1]));
			F[ia]  = u_projected * p[ia];

			F[ia+1]= u_projected;
			F[ia+2 + dim] = p[ia];

			return F;
		}


		static matrix_t A(const primitive_t &p, const size_t ka, const size_t dim) {
			matrix_t A;
			size_t in = iu + dim;	// normal velocity index

			for (size_t i = 0; i < NumEq; ++i) {
				for (size_t j = 0; j < NumEq; ++j) {
					if (i==j) A[i][j] = p[in];
					else 	  A[i][j] = 0.0;
				}
			}

			A[0][in] = p[0];
			A[1][in] = p[1];
			A[ip][in] = (p[0] + p[1]) * sound_speed_2({p[0], p[1]}, p[ip], p[ia]);
			A[in][ip] = 1.0 / (p[0] + p[1]);
			A[in][ia] = sigma * ka / (p[0] + p[1]);

			return A;
		} 


		grad_t get_grad_input(const primitive_t &p) const {
			grad_t dp;
			for (size_t i = 0; i < NumDims; ++i) {
				dp[i] = p[iu + i];
			}
			dp[dT] = temperature({p[0], p[1]}, p[ip], p[ia]);
			dp[da] = p[ia];
			return dp;
		}

		void compute_rhs(auto& cell) const {
			cell.rhs.fill(0.0);

			for(size_t i = 0; i < NumEq; ++i) {
				for(size_t j = 0; j < NumDims; ++j) {
					matrix_t A_ = A(cell.get_p(), cell.get_k()[kappa], j);
					for(size_t k = 0; k < NumEq; ++k) {
						cell.rhs[i] += A_[i][k] * cell.get_slope()[j][k];
					}
				}
			}
		}

		/**
		 * @brief Update parameters
		 */
		void compute_parameters(auto &cell) const {
			cell.k[0] = mu1 * cell.get_p()[ia] + mu2 * (1 - cell.get_p()[ia]);

			// diffused alpha field
			cell.k[alphas] = cell.get_p()[ia];
			// cell.k[alphas] = std::pow(cell.get_p()[ia], beta) / (std::pow(cell.get_p()[ia], beta) + std::pow(1 - cell.get_p()[ia], beta));
			
			// scalar_t _eps = 1e-6;
			// dp[da+1] = _eps * std::log((p[ia] + _eps) / (1.0 - p[ia] + _eps));	
		}

		 
		conserved_t source(const auto &cell, scalar_t dt, flux_t& du) const {
			conserved_t s = conserved_t::Zero();

			for (size_t i = 0; i < NumDims; ++i) {
				s[iu + i] = -sigma * cell.get_k()[kappa] * du[ia+2 + i];
			}
			s[ip] = sigma * cell.get_k()[kappa] * (-du[ia] + cell.get_p()[ia] * du[ia+1]);
			s[ia] = -cell.get_p()[ia] * du[ia+1];
			
			// for (size_t i = 0; i < NumDims; ++i) {
			// 	s[iu + i] = dt * sigma * cell.get_k()[kappa] * cell.get_gradient()[i][da]; // kappa * du/dx
			// 	s[ip] += s[iu + i] * cell.get_u()[iu + i];
			// }
			// s[ip] /= (cell.get_u()[0] + cell.get_u()[1]);
			// s[ia] = -cell.get_p()[ia] * du[ia+1];

			return s;
		}

		static primitive_t middle_state(const primitive_t& pn, const primitive_t& pp, const scalar_t ka, int dim) {
			size_t in = iu + dim;

			// estimate wave speeds
			// scalar_t ka  = 0.0;
			scalar_t c_n = sound_speed({pn[0], pn[1]}, pn[ip], pn[ia]);
			scalar_t c_p = sound_speed({pp[0], pp[1]}, pp[ip], pp[ia]);
			scalar_t u   = 0.5_ds * (pn[in] + pp[in]);
			scalar_t c   = 0.5_ds * (c_n + c_p);
			scalar_t Sn  = std::min(u - c, pn[in] - c_n);
			scalar_t Sp  = std::max(u + c, pp[in] + c_p);
			scalar_t Sm  = (pp[ip]-pn[ip] + (pn[0]+pn[1])*pn[in]*(Sn-pn[in]) - (pp[0]+pp[1])*pp[in]*(Sp-pp[in]) - sigma*ka*(pp[ia]-pn[ia])) / ((pn[0]+pn[1])*(Sn-pn[in]) - (pp[0]+pp[1])*(Sp-pp[in]));
			// scalar_t Sm  = (pp[ip]-pn[ip] + (pn[0]+pn[1])*pn[in]*(Sn-pn[in]) - (pp[0]+pp[1])*pp[in]*(Sp-pp[in])) / ((pn[0]+pn[1])*(Sn-pn[in]) - (pp[0]+pp[1])*(Sp-pp[in]));

			// compute middle state
			primitive_t pm;
			if (Sn > 0)
				pm = pn;
			else if (Sp < 0)
				pm = pp;
			else if (Sm > 0 && Sn < 0) {
				pm[0]  = pn[0] * (Sn - pn[in]) / (Sn - Sm);
				pm[1]  = pn[1] * (Sn - pn[in]) / (Sn - Sm);
				pm[ip] = pn[ip] + (pn[0] + pn[1]) * (Sn - pn[in]) * (Sm - pn[in]);
				pm[ia] = pn[ia];
				linalg::for_each_codim<NumDims>(dim, [&](size_t i) {
					pm[iu + i] = pn[iu + i];
				});
				pm[in] = Sm;
			} else {
				pm[0]  = pp[0] * (Sp - pp[in]) / (Sp - Sm);
				pm[1]  = pp[1] * (Sp - pp[in]) / (Sp - Sm);
				pm[ip] = pp[ip] + (pp[0] + pp[1]) * (Sp - pp[in]) * (Sm - pp[in]);
				pm[ia] = pp[ia];
				linalg::for_each_codim<NumDims>(dim, [&](size_t i) {
					pm[iu + i] = pp[iu + i];
				});
				pm[in] = Sm;
			}

			return pm;
		}


		flux_t flux(const auto &cn, const auto &cp, const auto &face) const {
			size_t in = iu + face.dim;	// normal velocity index

			/*
				evolve boundary extrapolated value by delta_t/2
				using Eqs in primitive variables: Wt + A*Wx + B*Wy + C*Wz = 0
				W^{n+1} = W^n - dt/2 * (A*Wx + B*Wy + C*Wz)
			*/
			scalar_t dt_n = 0.5_ds * (face.t_1 + face.t_0) - cn.get_t();
			scalar_t dt_p = 0.5_ds * (face.t_1 + face.t_0) - cp.get_t();
			primitive_t pn = cn.get_p(face.center, cn.get_t(), face.dim) - dt_n * cn.get_rhs();
			primitive_t pp = cp.get_p(face.center, cp.get_t(), face.dim) - dt_p * cp.get_rhs();

			scalar_t ka = 0.5_ds * (cn.get_k()[kappa] + cp.get_k()[kappa]);
			primitive_t pm = middle_state(pn, pp, ka, face.dim);

			flux_t flux = F(pm, face.dim);

			/*
				artificial compression to sharpen the interface
			*/
			if (pm[ia] > 1e-5 && pm[ia] < 1-1e-5) {
				scalar_t n = 0.5_ds * (cn.get_k()[ikn + face.dim] + cp.get_k()[ikn + face.dim]);
				scalar_t u_compress = uc * std::abs(pm[iu + face.dim]) * n;

				scalar_t ke = 0.0;
				for (size_t i = 0; i < NumDims; ++i) {
					flux[iu + i] += u_compress * ((1 - pm[ia])*pm[0] - pm[ia]*pm[1]) * pm[iu + i];
					ke += 0.5 * pm[iu + i] * pm[iu + i];
				}

				flux[0]  += u_compress *  (1 - pm[ia])*pm[0];
				flux[1]  += u_compress *  (  - pm[ia])*pm[1];
				flux[ip] += u_compress * ((1 - pm[ia])*pm[0] - pm[ia]*pm[1]) * ke + 
							u_compress *  (1 - pm[ia])*pm[ia] * (pm[ip]*(1/(gamma1-1) - 1/(gamma2-1)) + gamma1*P1/(gamma1-1) - gamma2*P2/(gamma2-1));
				flux[ia] += u_compress *  (1 - pm[ia])*pm[ia];
			}

			// viscous flux
			linalg::vec<grad_t, NDims> du;
			for (size_t i = 0; i < NDims; ++i) {
				du[i] = 0.5_ds * (cn.get_gradient()[i] + cp.get_gradient()[i]);
			}
			vecn_t vel = 0.5_ds * (cn.get_velocity() + cp.get_velocity());

			add_viscous_flux(Fv<NDims>(du, vel, mu(pm), face.dim), flux);
			 
			// heat diffusion
			if constexpr (HeatDiffusion) {
				add_heat_flux(du[face.dim][dT] * lambda(pm), flux);
			}

			return flux * face.area() * (face.t_1 - face.t_0);
		}

		inline static void add_viscous_flux(const vec_t<NDims+1> &flux_v, flux_t &flux) {
			for (size_t i = 0; i <= NDims; ++i)
				flux[iu + i] -= flux_v[i];
		}

		inline static void add_heat_flux(const scalar_t flux_heat, flux_t &flux) {
			flux[iu + NDims] -= flux_heat;
		}

		inline static scalar_t mu(const primitive_t &p) {
			return mu1 * p[ia] + mu2 * (1 - p[ia]);
		}

		inline static scalar_t lambda(const primitive_t &p) {
			return lambda1 * p[ia] + lambda2 * (1 - p[ia]);
		}


		scalar_t max_delta_time(const auto &cell) const {

			// convective limit
			scalar_t c = sound_speed(cell.get_p());
			vecn_t vel = cell.get_velocity();
			vecn_t dt;

			for (size_t i = 0; i < NumDims; ++i) {
				dt[i] = cell.get_size()[i] / (c + std::abs(vel[i]));
			}

			scalar_t dt_conv = dt.minCoeff();
			if constexpr (!Viscosity) 
				return dt_conv;

			// viscous limit
			scalar_t k = std::max(mu(cell.get_p()), lambda(cell.get_p()) / std::min(cp1, cp2)); 

			if (k < 1e-15) {
				return dt_conv;
			} else {
				scalar_t dt_visc = cell.get_size()[0] * cell.get_size()[0] / k / 4.0;	
				return std::min(dt_conv, dt_visc);
			}
		}

		/**
		 * @brief Limit negative values
		 */
		void cell_update(auto &cell, scalar_t delta_time) const {
			primitive_t p = primitive_variables(cell.u);

			p[ip] = std::max(p[ip], 0.0);

			cell.u = conserved_from_primitive(p);
		}

		/**
		 * @brief Converts a conserved variable vector to a primitive variable vector.
		 */
		primitive_t primitive_from_conserved(const conserved_t &u) const {
			return primitive_variables(u);
		}

		/**
		 * @brief Converts a primitive variable vector to a conserved variable vector.
		 */
		conserved_t conserved_from_primitive(const primitive_t &p) const {
			return conserved_variables(p);
		}


		/*
			Effective gamma
		 	1/(gamma-1) = alpha/(gamma_w-1) + (1-alpha)/(gamma_a-1)
		*/
		static scalar_t gamma(const scalar_t alpha) {
			if (alpha < eps)
				return gamma2;
			else if (alpha > 1-eps)
				return gamma1;
			else
				return 1 + 1 / (alpha/(gamma1-1) + (1-alpha)/(gamma2-1));
		}

		/*
			Effective p0
			gamma*p0/(gamma-1) = alpha*gamma_w*p0_w/(gamma_w-1)
		*/
		static scalar_t p0(const scalar_t alpha) {
			if (alpha < eps)
				return P2;
			else if (alpha > 1-eps)
				return P1;
			else
				return (alpha*gamma1*P1/(gamma1-1) + (1-alpha)*gamma2*P2/(gamma2-1)) / (1 + alpha/(gamma1-1) + (1-alpha)/(gamma2-1));
		}

		/*
			Temperature
			rho*e  = rho*cv*T + p0
			rho*cv = alpha*rho_w*cv_w + (1-alpha)*rho_a*cv_a; p0 = alpha*p0_w + (1-alpha)*p0_a
		*/
		static scalar_t temperature(const vec2_t r, const scalar_t p, const scalar_t alpha) {
			if (alpha < eps)
				return (p + P2) / ((gamma2-1)*r[1]*cv2);
			else if (alpha > 1-eps)
				return (p + P1) / ((gamma1-1)*r[0]*cv1);
			else
				return (p/(gamma(alpha)-1) + alpha*P1/(gamma1-1) + (1-alpha)*P2/(gamma2-1)) / (r[0]*cv1 + r[1]*cv2);
		}

		/*	
			Pressure
			rho*e = (p + gamma*p0) / (gamma-1)
		*/
		static scalar_t pressure(const conserved_t &u) {
			scalar_t ke = 0;
			for (size_t i = 0; i < NumDims; ++i) {
				ke += 0.5 * u[iu + i] * u[iu + i];
			}
			scalar_t press = (gamma(u[ia]) - 1) * (u[ip] - ke/(u[0]+u[1])) - gamma(u[ia]) * p0(u[ia]);
			return press;
		}

		/*
			Speed of sound
			c^2 = gamma*(p+p0)/rho
		*/
		static scalar_t sound_speed(const primitive_t &p) {
			return std::sqrt(gamma(p[ia]) * (p[ip] + p0(p[ia])) / (p[0]+p[1]));
		}

		static scalar_t sound_speed(const vec2_t r, const scalar_t p, const scalar_t a) {
			return std::sqrt(gamma(a) * (p + p0(a)) / (r[0]+r[1]));
		}

		static scalar_t sound_speed_2(const vec2_t r, const scalar_t p, const scalar_t a) {
			return gamma(a) * (p + p0(a)) / (r[0]+r[1]);
		}

		static bool supersonic(const primitive_t &p) {
			scalar_t u2 = 0;
			for (size_t i = 0; i < NumDims; ++i) {
				u2 += p[iu + i] * p[iu + i];
			}
			return u2 > sound_speed_2(p[0], p[ip], p[ia]);
		}

		static scalar_t mach(const primitive_t& p) {
			scalar_t u2 = 0;
			for (size_t i = 0; i < NumDims; ++i) {
				u2 += p[iu + i] * p[iu + i];
			}
			return std::sqrt(u2 / sound_speed_2(p[0], p[ip], p[ia]));
		}

		static primitive_t primitive_variables(const conserved_t &u) {
			primitive_t p;
			p[0] = u[0];
			p[1] = u[1];
			for (size_t i = 0; i < NumDims; ++i) {
				p[iu + i] = u[iu + i] / (u[0] + u[1]);
			}
			p[ip] = pressure(u);
			p[ia] = u[ia];
			return p;
		}

		static conserved_t conserved_variables(const primitive_t &p) {
			conserved_t u;
			scalar_t ke = 0;
			u[0] = p[0];
			u[1] = p[1];
			for (size_t i = 0; i < NumDims; ++i) {
				u[iu + i] = (p[0] + p[1]) * p[iu + i];
				ke += 0.5 * p[iu + i] * p[iu + i];
			}
			u[ip] = (p[ip] + gamma(p[ia])*p0(p[ia])) / (gamma(p[ia]) - 1) + (p[0]+p[1]) * ke;
			u[ia] = p[ia];
			return u;
		}
	};

}// namespace dacti::model