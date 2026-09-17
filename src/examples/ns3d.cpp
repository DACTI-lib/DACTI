#include <integrator/quadtree_integrator.hpp>
#include <integrator/error_estimators.hpp>
#include <integrator/slope_limiters.hpp>

#include "io/htg_writer.hpp"
#include "driver/default_driver.hpp"
#include "model/navier_stokes.hpp"
#include "scene/scene.hpp"
#include "config/config.hpp"

using namespace dacti;

template<typename Model>
void run(const std::string& case_name) {
	auto model = Model{};

	integrator::quadtree_integrator integrator{
	        integrator::slope::minmod{},
	        integrator::error::weighted_laplacian{Model::primitive_t::constant(1.0)},
	        0.0,
	        0.0
	};

	io::htg_writer writer{};
	scene::scene<Model> scene;
	driver::run_config rc;

	// Load and apply configuration
	config::load_and_apply(case_name, scene, rc, integrator, model, writer);

	auto driver = driver::default_driver{
	        integrator, scene, model, writer, {}
	};

	driver.run(rc);
}

int main(int argc, char* argv[]) {

	std::string case_name = argv[1];

	run<model::navier_stokes<3>>(case_name);

	return EXIT_SUCCESS;
}
