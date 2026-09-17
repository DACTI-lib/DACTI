#pragma once

#include <cstddef>
#include <dacti.hpp>
#include "core/linalg.hpp"
#include "model/model.hpp"

namespace dacti::integrator::_internal {

	template<typename Model>
	struct linear_cell {
		using vecn_t = linalg::vec<scalar_t, Model::NumDims>;

		vecn_t center;
		scalar_t size;
		scalar_t t;

		model::conserved_t<Model> u;
		model::primitive_t<Model> p;
		model::conserved_t<Model> rhs;
		model::param_t<Model> k;

		// reconstruction
		linalg::vec<model::primitive_t<Model>, Model::NumDims> slope;
		linalg::vec<model::grad_t<Model>, Model::NumDims> gradient;

		model::grad_t<Model> t_slope;

		model::primitive_t<Model> get_p(const vecn_t &x, scalar_t t) const {
			auto ret = p;

			for(size_t i = 0; i < Model::NumDims; ++i) {
				ret += slope[i] * (x[i] - center[i]);
			}

			return ret;
		}

		model::primitive_t<Model> get_p(const vecn_t &x, scalar_t t, size_t dim) const {
			auto ret = p;
			ret += slope[dim] * (x[dim] - center[dim]);

			return ret;
		}

		model::conserved_t<Model> get_u() const {
			return u;
		}

		model::primitive_t<Model> get_p() const {
			return p;
		}

		model::primitive_t<Model> get_slope(size_t dim) const {
			return slope[dim];
		}

		model::param_t<Model> get_k(const vecn_t &x, scalar_t t) const {
			return k;
		}

		model::param_t<Model> get_k() const {
			return k;
		}

		model::vecn_t<Model> get_velocity() const {
			model::vecn_t<Model> vel;
			for (size_t i = 0; i < Model::NumDims; ++i) {
				vel[i] = p[Model::iu + i];
			}
			return vel;
		}

		linalg::vec<model::primitive_t<Model>, Model::NumDims> get_slope() const {
			return slope;
		}

		linalg::vec<model::grad_t<Model>, Model::NumDims> get_gradient() const {
			return gradient;
		}

		vecn_t get_center() const {
			return center;
		}

		vecn_t get_size() const {
			return vecn_t::constant(size);
		}

		scalar_t get_t() const {
			return t;
		}

		scalar_t volume() const {
			return std::pow(size, Model::NumDims);
		}

		linear_cell translated(vec2_t dx) const {
			auto copy = *this;
			copy.center += dx;
			return copy;
		}

		model::conserved_t<Model> get_rhs() const {
			return rhs;
		}

		vecn_t face_position(int dim, int dir) const {
			vecn_t ret = center;
			ret[dim] += (2 * dir - 1) * size / 2.0;
			return ret;
		}
	};

}