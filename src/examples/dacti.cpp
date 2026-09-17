
#include <csignal>
#include <cstdlib>
#include <unistd.h>
#include <getopt.h>

#include <Eigen/Dense>
#include <omp.h>
#include <spdlog/spdlog.h>

#include <integrator/quadtree_integrator.hpp>
#include <integrator/error_estimators.hpp>
#include <integrator/slope_limiters.hpp>

#include "io/vtu_writer.hpp"
#include "driver/default_driver.hpp"
#include "model/euler.hpp"
#include "model/navier_stokes.hpp"
#include "model/multi.hpp"
#include "scene/scene.hpp"
#include "config/config.hpp"

#include <igl/opengl/glfw/Viewer.h>

using namespace dacti;

template<typename Model>
void visualize_mesh(const auto& driver) {
	std::vector<Eigen::RowVector3d> origins;
	std::vector<Eigen::RowVector3d> normals;
	std::vector<scalar_t> areas;
	std::vector<int> dims;

	for(int i = 0; i < driver.get_integrator().domain.tree.size(); i++) {
		const auto& node = driver.get_integrator().domain.tree[i];

		if(!node.is_leaf) continue;

		node.boundaries.enumerate([&](int dim, int dir, const std::optional<scene::boundary_t<Model>>& boundary) {
			if(boundary) {
				if(boundary->type == scene::boundary_t<Model>::Type::freeslip ||
				   boundary->type == scene::boundary_t<Model>::Type::noslip) {
					origins.push_back(node.cell.face_position(dim, dir).template project<3>().template to_iterable<Eigen::RowVector3d>());
					normals.push_back(boundary->normal.template project<3>().template to_iterable<Eigen::RowVector3d>());
					areas.push_back(node.cell.size);
					dims.push_back(dim);
				}
			}
		});
	}

	Eigen::MatrixXd W(2 * origins.size(), 3);
	Eigen::MatrixXi E(origins.size(), 2);

	Eigen::MatrixXd Q(4 * origins.size(), 3);
	Eigen::MatrixXi F(2 * origins.size(), 3);

	for(int i = 0; i < origins.size(); i++) {
		W.row(2 * i) = origins[i];
		W.row(2 * i + 1) = origins[i] + normals[i] * 0.005;

		E.row(i) << 2 * i, 2 * i + 1;

		Eigen::RowVector3d unit_1 = Eigen::RowVector3d::Zero();
		Eigen::RowVector3d unit_2 = Eigen::RowVector3d::Zero();

		unit_1[(dims[i] + 1) % 3] = 1.0;
		unit_2[(dims[i] + 2) % 3] = 1.0;

		scalar_t size = areas[i];

		Q.row(4 * i) = origins[i] + unit_1 * size / 2.0 + unit_2 * size / 2.0;
		Q.row(4 * i + 1) = origins[i] + unit_1 * size / 2.0 - unit_2 * size / 2.0;
		Q.row(4 * i + 2) = origins[i] - unit_1 * size / 2.0 - unit_2 * size / 2.0;
		Q.row(4 * i + 3) = origins[i] - unit_1 * size / 2.0 + unit_2 * size / 2.0;

		F.row(2 * i) = Eigen::RowVector3i(4 * i, 4 * i + 2, 4 * i + 1);
		F.row(2 * i + 1) = Eigen::RowVector3i(4 * i, 4 * i + 3, 4 * i + 2);
	}

	igl::writeSTL("mesh.stl", Q, F);

	//viewer.data().set_mesh(scene.mesh_objects[0].m.V, scene.mesh_objects[0].m.F);


	igl::opengl::glfw::Viewer viewer;
	viewer.data().clear();
	viewer.data().set_mesh(Q, F);


	viewer.data().set_edges(W, E, Eigen::RowVector3d(1.0, 0.0, 0.0));

	viewer.launch();
}

template<typename Model>
void run(const std::string& case_name, bool visualize, bool run_driver) {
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

	// Load and apply configuration
	config::load_and_apply(case_name, scene, rc, integrator, model, writer);

	auto driver = driver::default_driver{integrator, scene, model, writer, std::tuple{}};

	if (visualize) {
		visualize_mesh<Model>(driver);
	}

	if (run_driver) {
		driver.run(rc);
	}
}

void print_help(const char* program_name) {
	std::cerr << "Usage: " << program_name << " --case <case_name> --dim <dimension> [--viz] [--run]\n"
	          << "Options:\n"
	          << "  --case, -c    Specify the case name (required)\n"
	          << "  --model, -m   Specify the model name (required)\n"
	          << "  --dim, -d     Specify the dimension (2 or 3) (required)\n"
	          << "  --viz, -v     Visualize the mesh\n"
	          << "  --run, -r     Run the driver\n"
	          << "  --help, -h    Show this help message\n";
}

int main(int argc, char* argv[]) {
	// Parse command-line options
	struct option long_options[] = {
	        {"case", required_argument, 0, 'c'},
	        {"model", required_argument, 0, 'm'},
	       	{"viz", no_argument, 0, 'v'},
	        {"run", no_argument, 0, 'r'},
	        {"dim", required_argument, 0, 'd'},
	        {"help", no_argument, 0, 'h'},
	        {0, 0, 0, 0}
	};

	std::string case_name;
	std::string model_name;
	bool visualize = false;
	bool run_driver = false;
	int dimension = 0;

	int opt;
	while ((opt = getopt_long(argc, argv, "c:m:d:vrh", long_options, nullptr)) != -1) {
		switch (opt) {
			case 'c':
				case_name = optarg;
				break;
			case 'm':
				model_name = optarg;
				break;
			case 'd':
				dimension = std::atoi(optarg);
				if (dimension != 2 && dimension != 3) {
					std::cerr << "Error: unsupported dimensionality. Supported values are 2 and 3.\n";
					return EXIT_FAILURE;
				}
				break;
			case 'v':
				visualize = true;
				break;
			case 'r':
				run_driver = true;
				break;
			case 'h':
			default:
				print_help(argv[0]);
				return EXIT_FAILURE;
		}
	}

	if (case_name.empty()) {
		std::cerr << "Error: --case option is required\n";
		print_help(argv[0]);
		return EXIT_FAILURE;
	}

	if (model_name == "euler") {
		
		if (dimension == 2) 
			run<model::euler<2>>(case_name, visualize, run_driver);
		else if (dimension == 3)
			run<model::euler<3>>(case_name, visualize, run_driver);

	} else if (model_name == "navier_stokes") {

		if (dimension == 2) 
			run<model::navier_stokes<2>>(case_name, visualize, run_driver);
		else if (dimension == 3)
			run<model::navier_stokes<3>>(case_name, visualize, run_driver);

	} else if (model_name == "multi") {

		if (dimension == 2) 
			run<model::multi<2>>(case_name, visualize, run_driver);
		else if (dimension == 3)
			run<model::multi<3>>(case_name, visualize, run_driver);

	} else {
		std::cerr << "Error: unsupported model name\n"
				  << "Supported models are: euler, navier_stokes\n";
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}
