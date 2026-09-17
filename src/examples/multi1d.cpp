
#include <csignal>
#include <cstdlib>
#include <unistd.h>
#include <getopt.h>

#include <omp.h>
#include <spdlog/spdlog.h>

#include <integrator/quadtree_integrator.hpp>
#include <integrator/error_estimators.hpp>
#include <integrator/slope_limiters.hpp>

#include "io/vtu_writer.hpp"
#include "driver/default_driver.hpp"
#include "model/multi.hpp"
#include "scene/scene.hpp"

using namespace dacti;

template<typename Model>
void run() {
	auto model = Model{};

	integrator::quadtree_integrator integrator{
	        integrator::slope::minmod{},
	        integrator::error::weighted_laplacian{Model::primitive_t::constant(1.0)},
	        0.0,
	        0.0
	};

	io::vtu_writer writer{};
	scene::scene<Model> scene;
	driver::run_config rc;

	rc.io_interval = 10e-4;
	rc.end_time = 10e-4;
	rc.convergence_tol = -1.0;
	rc.signal_time = -1.0;

	scene.name = "multi-shock-tube";
	scene.active_size = 2.0;
	scene.side_length = scene.active_size.maxCoeff();
	scene.ref_error = vec2_t{0.0, INFINITY};
	// scene.ref_error = vec2_t{1e-2, 2e-2};
	scene.min_refinement_level = 9;
	scene.max_refinement_level = 9;

	scene.domain_boundary_conditions[0] = {
		[=](Model::vecn_t x, Model::vecn_t n) {
			return scene::boundary_t<Model>::zeroGradient();
		},
		[=](Model::vecn_t x, Model::vecn_t n) {
			return scene::boundary_t<Model>::zeroGradient();
		}
	};

	scene.initial_condition.p = [=] (Model::vecn_t x) {
		if (x[0] < -0.3) 
			return vec5_t{1094.0, 0.0, 149.0, 2.6e8, 1.0};
			// return vec5_t{1016.389, 0.0, 24.0667, 36020257.0, 1.0};
		else if (x[0] > 0.5)
			return vec5_t{0.0, 1.0, 0.0, 1e5, 0.0};
		else
			return vec5_t{1e3, 0.0, 0.0, 1e5, 1.0};
	};

	integrator.max_cfl = 0.4;
	integrator.max_dt  = rc.io_interval;
	integrator.error_estimator.weights = Model::primitive_t::One();

	writer.out_dir = "cases/out";

	auto driver = driver::default_driver{integrator, scene, model, writer, std::tuple{}};

	driver.run(rc);
}

int main(int argc, char* argv[]) {

	run<model::multi<1>>();

	return EXIT_SUCCESS;
}
