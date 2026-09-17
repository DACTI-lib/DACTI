#pragma once

#include "core/types.hpp"
#include <cstddef>
#include <dacti.hpp>

namespace dacti::model {

	template<typename Model>
	using conserved_t = linalg::vec<scalar_t, Model::NumEq>;

	template<typename Model>
	using primitive_t = linalg::vec<scalar_t, Model::NumEq>;

	template<typename Model>
	using param_t = linalg::vec<scalar_t, Model::NumParam>;

	template<typename Model>
	using grad_t = linalg::vec<scalar_t, Model::NumGrad>;

	template<typename Model>
	using flux_t = linalg::vec<scalar_t, Model::NumFlux>;

	template<typename Model>
	using matrix_t = linalg::vec<linalg::vec<scalar_t, Model::NumEq>, Model::NumEq>;

	template<typename Model>
	using vecn_t = linalg::vec<scalar_t, Model::NumDims>; 

	template<const size_t D>
	vec_t<D+1> Fv(const auto& du, const vec_t<D>& vel, const scalar_t mu, const scalar_t dim) {
		vec_t<D+1> fv = vec_t<D+1>::Zero();
		scalar_t trace = 0.0;

		for (size_t i = 0; i < D; ++i) {
			fv[i]  = du[dim][i] + du[i][dim];
			trace += du[i][i];
		}
		fv[dim] -= (2.0/3.0 * trace);
		
		for (size_t i = 0; i < D; ++i) {
			fv[D] += fv[i] * vel[i];
		}

		return fv * mu;
	}
	
	template<const size_t D>
	struct interface {
		vec_t<D> center;
		scalar_t side_length;
		scalar_t t_0;
		scalar_t t_1;
		int dim;
		int dir;

		interface (vec_t<D> center, scalar_t side_length, scalar_t t_0, scalar_t t_1, int dim, int dir) : 
			center(center), 
			side_length(side_length), 
			t_0(t_0), 
			t_1(t_1), 
			dim(dim), 
			dir(dir) {}

		scalar_t direction() const {
			return 2 * dir - 1;
		}

		vec_t<D> normal() const {
			return vec_t<D>::unit(dim) * direction();
		}

		scalar_t area() const {
			return std::pow(side_length, D - 1);
		}
	};
}