#pragma once

#include "core/types.hpp"
#include "model.hpp"

namespace dacti::model {

	/**
	 * @brief Defines the Euler equations for compressible gas dynamics.
	 * 
	 */
	template<const size_t NDims>
	struct euler {
		/*
			settings
		*/
		static constexpr bool Multiphase    = false;
		static constexpr bool HasSource     = false;
		static constexpr bool HasCellUpdate = false;
		static constexpr bool Viscosity     = false;
		static constexpr bool HLLC_solver   = true;

		/*
			constants
		*/
		static constexpr size_t NumDims  = NDims;
		static constexpr size_t NumEq    = NumDims + 2;
		static constexpr size_t NumFlux  = NumEq;
		static constexpr size_t NumParam = 0;
		static constexpr size_t NumGrad  = 0;
		static constexpr size_t iu 		 = 1;
		static constexpr size_t ip 		 = NumEq - 1;

		static constexpr scalar_t gamma = 1.4;

		// for convenience
		using vecn_t 	  = vec_t<NumDims>;
		using conserved_t = vec_t<NumEq>;
		using primitive_t = vec_t<NumEq>;
		using flux_t 	  = vec_t<NumFlux>;
		using param_t 	  = vec_t<NumParam>;
		using grad_t      = vec_t<NumGrad>;
		using matrix_t 	  = linalg::vec<vec_t<NumEq>, NumEq>;


		static flux_t F(const primitive_t p, const size_t dim) {
			flux_t F;
			size_t in = iu + dim;	// normal velocity index
			scalar_t ke = 0.0;		// specific kinetic energy

			for (size_t i = 0; i < NumDims; ++i) {
				F[iu + i] = p[0] * p[in] * p[iu + i];
				ke += 0.5 * p[iu + i] * p[iu + i];
			}

			F[0]   = p[in] * p[0];
			F[in] += p[ip];
			F[ip]  = p[in] * (gamma/(gamma-1) * p[ip] + ke * p[0]);

			return F;
		}


		static flux_t F(const primitive_t p, scalar_t u_projected, const size_t dim) {
			flux_t F;
			size_t in = iu + dim;	// normal velocity index
			scalar_t ke = 0.0;		// specific kinetic energy

			for (size_t i = 0; i < NumDims; ++i) {
				F[iu + i] = p[0] * u_projected * p[iu + i];
				ke += 0.5 * p[iu + i] * p[iu + i];
			}

			F[0]   = u_projected * p[0];
			F[in] += p[ip];
			F[ip]  = u_projected * (gamma/(gamma-1) * p[ip] + ke * p[0]);

			return F;
		}


		static matrix_t A(const primitive_t p, const size_t dim) {
			matrix_t A;
			size_t in = iu + dim;	// normal velocity index

			for (size_t i = 0; i < NumEq; ++i) {
				for (size_t j = 0; j < NumEq; ++j) {
					if (i==j) A[i][j] = p[in];
					else 	  A[i][j] = 0.0;
				}
			}

			A[0][in]  = p[0];
			A[ip][in] = p[0] * sound_speed_2(p[0], p[ip]);
			A[in][ip] = 1.0 / p[0];

			return A;
		}

		void compute_rhs(auto& cell) const {
			cell.rhs.fill(0.0);

			for(size_t i = 0; i < NumEq; ++i) {
				for(size_t j = 0; j < NumDims; ++j) {
					matrix_t A_ = A(cell.get_p(), j);
					for(size_t k = 0; k < NumEq; ++k) {
						cell.rhs[i] += A_[i][k] * cell.get_slope()[j][k];
					}
				}
			}
		}

		static primitive_t middle_state(const primitive_t& pn, const primitive_t& pp, int dim) {
			size_t in = iu + dim;	// normal velocity index
			primitive_t pm;	// middle state

			// estimate wave speeds
			scalar_t c_n = sound_speed(pn[0], pn[ip]);
			scalar_t c_p = sound_speed(pp[0], pp[ip]);
			scalar_t u   = 0.5_ds * (pn[in] + pp[in]);
			scalar_t c   = 0.5_ds * (c_n + c_p);
			scalar_t Sn  = std::min(u - c, pn[in] - c_n);
			scalar_t Sp  = std::max(u + c, pp[in] + c_p);
			scalar_t Sm  = (pp[ip]-pn[ip] + pn[0]*pn[in]*(Sn-pn[in]) - pp[0]*pp[in]*(Sp-pp[in])) / (pn[0]*(Sn-pn[in]) - pp[0]*(Sp-pp[in]));

			// compute middle state
			if (Sn > 0)
				pm = pn;
			else if (Sp < 0)
				pm = pp;
			else if (Sm > 0 && Sn < 0) {
				pm[0]  = pn[0] * (Sn - pn[in]) / (Sn - Sm);
				pm[ip] = pn[ip] + pn[0] * (Sn - pn[in]) * (Sm - pn[in]);
				for (size_t i = 0; i < NumDims; ++i) {
					pm[iu + i] = pn[iu + i];
				}
				pm[in] = Sm;
			} else {
				pm[0]  = pp[0] * (Sp - pp[in]) / (Sp - Sm);
				pm[ip] = pp[ip] + pp[0] * (Sp - pp[in]) * (Sm - pp[in]);
				for (size_t i = 0; i < NumDims; ++i) {
					pm[iu + i] = pp[iu + i];
				}
				pm[in] = Sm;
			}

			return pm;
		}


		flux_t flux(const auto &cn, const auto &cp, const interface<NumDims> &face) const {
			scalar_t dt_n  = 0.5_ds * (face.t_1 + face.t_0) - cn.get_t();
			scalar_t dt_p  = 0.5_ds * (face.t_1 + face.t_0) - cp.get_t();
			primitive_t pn = cn.get_p(face.center, cn.get_t(), face.dim);
			primitive_t pp = cp.get_p(face.center, cp.get_t(), face.dim);

			primitive_t pm;	// middle state

			if constexpr (HLLC_solver) {
				// evolve boundary extrapolated value by delta_t/2
				pn -= dt_n * cn.get_rhs();
				pp -= dt_p * cp.get_rhs();
				pm  = middle_state(pn, pp, face.dim);
			} else {
				size_t in = iu + face.dim;	// normal velocity index
				// linearize around state tilde
				primitive_t p_tilde = 0.5_ds * (pn + pp);// estimate primitive variables at the face
				scalar_t u_tilde = p_tilde[in];
				scalar_t a_tilde = sound_speed(p_tilde[0], p_tilde[ip]);

				// Lambda function to backtrace the characteristics
				auto back_trace = [&](scalar_t lambda) {
					if (lambda > 0) {
						return cn.get_p(face.center - dt_n * lambda * face.normal(), cn.get_t());
					} else if (lambda < 0) {
						return cp.get_p(face.center - dt_p * lambda * face.normal(), cp.get_t());
					} else {
						return p_tilde;
					}
				};
				primitive_t p_1 = back_trace(u_tilde - a_tilde);	// backtrace characteristic 1
				primitive_t p_2 = back_trace(u_tilde);				// backtrace characteristic 2
				primitive_t p_3 = back_trace(u_tilde + a_tilde);	// backtrace characteristic 3

				// compute middle state
				pm[ip] = 0.5 * (p_3[ip] + p_1[ip]) + 0.5 * p_tilde[0] * a_tilde * (p_3[in] - p_1[in]);
				pm[0]  = (pm[ip] - p_2[ip]) / (a_tilde * a_tilde) + p_2[0];
				pm[in] = (pm[ip] - p_1[ip]) / (p_tilde[0] * a_tilde) + p_1[in];
				linalg::for_each_codim<NumDims>(face.dim, [&](int i) {
					pm[iu + i] = p_2[iu + i];
				});
			}

			return F(pm, face.dim) * face.area() * (face.t_1 - face.t_0);
		}


		scalar_t max_delta_time(const auto &cell) const {

			// convective limit
			scalar_t c = sound_speed(cell.get_p());
			vecn_t vel = cell.get_velocity();
			vecn_t dt;

			for (size_t i = 0; i < NumDims; ++i) {
				dt[i] = cell.get_size()[i] / (c + std::abs(vel[i]));
			}
			
			return dt.minCoeff();
		}


		primitive_t primitive_from_conserved(const conserved_t &u) const {
			return primitive_variables(u);
		}


		conserved_t conserved_from_primitive(const primitive_t &p) const {
			return conserved_variables(p);
		}

		/*
			End of the model interface, the integrator does not call any functions below this point directly.
		*/
		static scalar_t pressure(const conserved_t &u) {
			scalar_t ke = 0;
			for (size_t i = 0; i < NumDims; ++i) {
				ke += 0.5 * u[iu + i] * u[iu + i];
			}
			return (gamma - 1) * (u[ip] - ke / u[0]);
		}

		static scalar_t sound_speed(const primitive_t &p) {
			return std::sqrt(gamma * p[ip] / p[0]);
		}

		static scalar_t sound_speed(const scalar_t rho, const scalar_t p) {
			return std::sqrt(gamma * p / rho);
		}

		static scalar_t sound_speed_2(const scalar_t rho, const scalar_t p) {
			return gamma * p / rho;
		}

		static bool supersonic(const primitive_t &p) {
			scalar_t u2 = 0;
			for (size_t i = 0; i < NumDims; ++i) {
				u2 += p[iu + i] * p[iu + i];
			}
			return u2 > sound_speed_2(p[0], p[ip]);
		}

		static scalar_t mach(const primitive_t& p) {
			scalar_t u2 = 0;
			for (size_t i = 0; i < NumDims; ++i) {
				u2 += p[iu + i] * p[iu + i];
			}
			return std::sqrt(u2 / sound_speed_2(p[0], p[ip]));
		}

		static primitive_t primitive_variables(const conserved_t &u) {
			primitive_t p;
			p[0] = u[0];
			for (size_t i = 0; i < NumDims; ++i) {
				p[iu + i] = u[iu + i] / u[0];
			}
			p[ip] = pressure(u);
			return p;
		}

		static conserved_t conserved_variables(const primitive_t &p) {
			conserved_t u;
			scalar_t ke = 0;
			u[0] = p[0];
			for (size_t i = 0; i < NumDims; ++i) {
				u[iu + i] = p[0] * p[iu + i];
				ke += 0.5 * p[iu + i] * p[iu + i];
			}
			u[ip] = p[ip] / (gamma - 1) + p[0] * ke;
			return u;
		}
    };
	
}