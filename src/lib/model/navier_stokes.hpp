#pragma once

#include "core/types.hpp"
#include "model.hpp"
#include "model/euler.hpp"
namespace dacti::model {

	/**
	 * @struct navier_stokes, inherited from euler
	 * @brief The compressible Navier-Stokes equations
	 * 
	 */
	template<const size_t NDims>
	struct navier_stokes : public euler<NDims> {
		/*
			settings
		*/
		static constexpr bool Viscosity     = true;
		static constexpr bool HeatDiffusion = true;

		/*
			constants
		*/
		// static constexpr size_t NumParam = 2;			// viscosity(mu), conductivity(lambda)
		static constexpr size_t NumGrad  = NDims + 1;	// du, dv, dw, dT

		static constexpr scalar_t cp = 1005.0;	// specific heat capacity at constant pressure
		static constexpr scalar_t R  = 287.0;	// gas constant
		
		inline static scalar_t mu_ = 0.0;
		inline static scalar_t lambda_ = 0.0;

		/*
			for convenience
		*/
		static constexpr size_t iu = euler<NDims>::iu;
		static constexpr size_t ip = euler<NDims>::ip;
		static constexpr size_t dT = NDims;


		using vecn_t 	  = euler<NDims>::vecn_t;
		using conserved_t = euler<NDims>::conserved_t;
		using primitive_t = euler<NDims>::primitive_t;
		using flux_t 	  = euler<NDims>::flux_t;
		using grad_t      = vec_t<NumGrad>;


		grad_t get_grad_input(const primitive_t &p) const {
			grad_t dp;
			for (size_t i = 0; i < NDims; ++i) {
				dp[i] = p[iu + i];
			}
			dp[dT] = temperature(p[0], p[ip]);

			return dp;
		}

		flux_t flux(const auto &cn, const auto &cp, const interface<NDims> &face) const {
			// convective flux
			flux_t flux = euler<NDims>::flux(cn, cp, face);	

			// viscous flux
			linalg::vec<grad_t, NDims> du;
			for (size_t i = 0; i < NDims; ++i) {
				du[i] = 0.5_ds * (cn.get_gradient()[i] + cp.get_gradient()[i]);
			}
			vecn_t vel = 0.5_ds * (cn.get_velocity() + cp.get_velocity());

			vec_t<NDims+1> flux_v = Fv<NDims>(du, vel, mu(cn.get_p()), face.dim) * face.area() * (face.t_1 - face.t_0);

			add_viscous_flux(flux_v, flux);
			 
			// heat diffusion
			if constexpr (HeatDiffusion) {
				scalar_t flux_heat = lambda_ * du[face.dim][dT] * face.area() * (face.t_1 - face.t_0);
				add_heat_flux(flux_heat, flux);
			}
			return flux;
		}

		inline static void add_viscous_flux(const vec_t<NDims+1> &flux_v, flux_t &flux) {
			for (size_t i = 0; i <= NDims; ++i)
				flux[iu + i] -= flux_v[i];
		}

		inline static void add_heat_flux(const scalar_t flux_heat, flux_t &flux) {
			flux[iu + NDims] -= flux_heat;
		}

		inline static scalar_t mu(const primitive_t &p) {
			return mu_;
		}

		inline static scalar_t lambda(const primitive_t &p) {
			return lambda_;
		}

		scalar_t max_delta_time(const auto &cell) const {
			// convective limit
			scalar_t dt_conv = euler<NDims>::max_delta_time(cell);

			// viscous limit
			scalar_t k = std::max(mu(cell.get_p()), lambda(cell.get_p()) / cp);

			if (k < 1e-15) {
				return dt_conv;
			} else {
				scalar_t dt_visc = cell.get_size()[0] * cell.get_size()[0] / k * 0.5;	
				return std::min(dt_conv, dt_visc);
			}
		}

		inline static scalar_t temperature(const scalar_t rho, const scalar_t p) {
			return p / (rho * R);
		}

    };
	
}