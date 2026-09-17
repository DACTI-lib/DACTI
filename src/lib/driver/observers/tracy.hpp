#pragma once

#include "core/types.hpp"
#include <core/linalg.hpp>
#include <dacti.hpp>

namespace dacti::driver::observers {
    struct tracy_observer {
        std::function<dacti::scalar_t(dacti::vec2_t, dacti::core::vec4_t)> error_function;

        static constexpr size_t NumObservables = 2;
        dacti::scalar_t p;

        tracy_observer(std::function<dacti::scalar_t(dacti::vec2_t, dacti::core::vec4_t)> error_function, dacti::scalar_t p) : error_function(error_function), p(p) {}

        template<typename Integrator, typename Scene>
        dacti::linalg::vec<dacti::scalar_t, NumObservables> observe(const Integrator& integrator, const Scene& scene) const {
            const auto &nodes = integrator.get_nodes();

            dacti::scalar_t lp_error = 0.0;

            size_t cell_count = 0;
            
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (const auto cell = nodes[i].get_cell()) {

                    ++cell_count;

                    dacti::scalar_t error = error_function(cell->get_center(), cell->get_p());

                    lp_error += std::pow(std::abs(error), p) * cell->get_size().product();
                }
            }

            return {std::pow(lp_error, 1.0/p), (dacti::scalar_t) cell_count};
        }

        std::vector<std::string> get_names() const {
            return {fmt::format("L{:.0} error", p), "Cell count"};
        }
    };
}