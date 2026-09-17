#pragma once

#include <integrator/common.hpp>

namespace dacti::integrator::error {


	template<size_t NumEq>
	struct weighted_laplacian {

		static constexpr bool RequiresNeighborhood = true;

		vec_t<NumEq> weights;

		weighted_laplacian(vec_t<NumEq> weights) : weights(weights) {}

		template<typename Model>
		scalar_t estimate(const _internal::linear_cell<Model> &cell, const auto& neighborhood) const {
			scalar_t error = 0.0;
			
			for (int dim = 0; dim < Model::NumDims; dim++) {
				auto d2udx2 = -2.0 * cell.p;

				for (int dir = 0; dir < 2; dir++) {
					if(!neighborhood.get(dim,dir)) {
						d2udx2 = model::conserved_t<Model>::Zero();
						break;
					}
					d2udx2 += *neighborhood.get(dim,dir);
				}

				error += d2udx2.cwiseMul(weights).squaredNorm();
			}

			return std::sqrt(error);
		}
	};

}// namespace dacti::integrator::error