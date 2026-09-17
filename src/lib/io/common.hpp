#pragma once

#include <dacti.hpp>
#include <model/model.hpp>
#include <optional>

namespace dacti::io::_internal {

	template<typename Model>
	struct linear_cell_record {
		size_t id;
		scalar_t t;
		vec2_t position;
		vec2_t size;

		model::conserved_t<Model> u;
		model::param_t<Model> k;

		linalg::vec<model::conserved_t<Model>, 2> slope;
	};

	template<typename T, typename Cell>
	concept IntoCell = requires(T t) {
        {t.get_cell()} -> std::convertible_to<std::optional<Cell>>;
    };
}// namespace dacti::io::_internal