#pragma once

#include "core/util.hpp"
#include "spdlog/common.h"
#include <dacti.hpp>

#include <fenv.h>
#include <omp.h>
#include <spdlog/spdlog.h>

#include <chrono>

#include <fstream>
#include <iostream>

namespace dacti::driver {

	struct run_config {
		scalar_t io_interval;
		scalar_t end_time;
		scalar_t signal_time;
		scalar_t convergence_tol;
	};


	template<typename IntegratorConfig, typename Scene, typename Model, typename WriterConfig, typename... Observers>
	class default_driver {

		using Integrator = typename IntegratorConfig::template impl_t<Model, Scene>;
		using Writer = typename WriterConfig::template impl_t<Integrator>;

		Integrator integrator;
		Scene scene;
		Model model;
		Writer writer;

		std::tuple<Observers...> observers;

	public:
		// driver constructor with analytic observer
		default_driver(
			const IntegratorConfig &integrator, 
			const Scene &scene, 
			const Model &model, 
			const WriterConfig &writer, 
			std::tuple<Observers...> observers) :
				integrator(integrator, model, scene), 
				scene(scene), 
				model(model), 
				writer(writer.template make_impl<Integrator>(scene.get_simulation_name())),
				observers(observers) {}

		void run(const run_config& config) {

			std::optional<scalar_t> end_time = config.end_time;
			scalar_t print_interval = config.io_interval;

			spdlog::set_level(spdlog::level::info);

			int n_cells = integrator.n_active_cells();
			std::vector<std::vector<double>> all_injections;
			std::vector<std::string> injection_names;
			std::vector<scalar_t> observables;

			/*
				write the first frame (the initial condition)
			*/
			util::for_each_in_tuple([&](const auto &observer) {
				// get additional injections given by the observer		
				using T = std::decay_t<decltype(observer)>;
				std::array<std::vector<scalar_t>, T::NumInjections> injections;

				for(int i = 0; i < T::NumInjections; ++i) {
					injections[i].resize(n_cells);
					std::fill(injections[i].begin(), injections[i].end(), 0.0);
					injection_names.push_back(fmt::format("{}/{}", observer.get_name(), observer.get_injection_names()[i]));
				}

				auto obs= observer.observe(integrator, scene, injections);

				for(int i = 0; i < T::NumInjections; ++i) {
					all_injections.push_back(std::move(injections[i]));
				}

				for(int i = 0; i < obs.size(); ++i) {
					observables.push_back(obs[i]);
				}
			}, observers);

			writer.write_data(integrator, 0.0, 0, all_injections, injection_names);

			spdlog::info("Starting simulation \"" + scene.get_simulation_name() + "\"");
			spdlog::info("Number of threads: {}", omp_get_max_threads());

			std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
			double time = 0.0;
			double last_print_time = 0.0;
			int frame_index = 0;
			int step_index  = 0;
			int last_print_step = 0;

			/*
				create a csv file to store observables
				if there are no user-defined observables, the default quantities stored are
				- time, frame, step, cells
			*/
			std::vector<std::string> observable_names;

			std::ofstream observables_csv = std::ofstream(fmt::format("{}/{}_observables.csv", writer.out_dir, scene.get_simulation_name()));

			observables_csv << "time,frame,step,n_cells";

			int n_observables = 0;
			util::for_each_in_tuple([&](const auto &observer) {
				auto names = observer.get_observable_names();

				for (int i = 0; i < names.size(); ++i) {
					observable_names.push_back(names[i]);
					observables_csv << "," << names[i];
					n_observables++;
				}

			}, observers);

			observables_csv << "\n";

			bool converged = false;

			
			/*
				write data
			*/
			auto try_write = [&](auto &integrator, int acti_level, scalar_t acti_time, int n_substeps, scalar_t dt, bool force_break) {
				
				// Check convergence for steady state simulations
				if (config.convergence_tol > 0) {
					assert(n_observables > 0 && "Convergence check requires observables");
					spdlog::info("[[Observables]]");

					size_t n_cells = integrator.n_active_cells();
					observables_csv << time << "," << frame_index << "," << step_index << "," << n_cells;

					std::vector<scalar_t> old_observables = observables;
					observables.clear();

					// Get observables
					util::for_each_in_tuple([&](const auto &observer) {
						using T = std::decay_t<decltype(observer)>;
						std::array<std::vector<scalar_t>, T::NumInjections> injections;
						for (int i = 0; i < T::NumInjections; ++i) {
							injections[i].resize(n_cells);
						}

						auto quantities = observer.observe(integrator, scene, injections);

						for (int i = 0; i < quantities.size(); ++i) {
							observables.push_back(quantities[i]);
							spdlog::info("{}: {}", observable_names[i], quantities[i]);
							observables_csv << "," << quantities[i];
						}
					},
					observers);

					observables_csv << "\n";
					observables_csv.flush();

					scalar_t max_delta = 0.0;
					for (int i = 0; i < observables.size(); i++) {
						max_delta = std::max(max_delta, std::abs(observables[i] - old_observables[i]) / dt);
					}

					spdlog::info("Max Delta: {:.2e} (tol: {:.2e})", max_delta, config.convergence_tol);

					if (max_delta < config.convergence_tol) {
						spdlog::info("Converged!");
						converged = true;
					}
				} // Check convergence for steady state simulations


				// Write data
				if (acti_time - last_print_time >= print_interval || converged || force_break) {
					frame_index++;
					
					fmt::print("\n");

					spdlog::info("[Case \"{}\" | Frame {}]", scene.get_simulation_name(), frame_index);
					if (acti_level > 0)
						spdlog::info("ACTI Level: {}", acti_level);
					spdlog::info("Integration Steps: {}", step_index - last_print_step);
					if(end_time) {
						spdlog::info("Sim. Time: {:.2e} / {:.2e} ({:.1f}%)", time, *end_time, 100.0 * time / *end_time);
					}
					spdlog::info("Number of Cells: {}", integrator.n_active_cells());
					spdlog::info("Global DT: {:.2e}", integrator.global_dt);

					double cpu_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now() - start_time).count();
					spdlog::info("CPU Time: {:.2f}s", cpu_seconds);

					if(end_time) {
						double eta = (*end_time - time) * cpu_seconds / (time + 1e-12);
						if (acti_level < 0) spdlog::info("ETA: {:.2f}s", eta);
						spdlog::info("Number of flux computations: {}", integrator.total_flux_computations);
						spdlog::info("Number of cell updates: {}", integrator.total_cell_updates);
					}


					// Get observables and additional fields (injections) in the observer
					all_injections.clear();
					std::tuple<Observers...> observers = this->observers;
					std::vector<scalar_t> observables;
					size_t n_cells = integrator.n_active_cells();

					if (n_observables > 0) spdlog::info("[[Observables]]");
					observables_csv << time << "," << frame_index << "," << step_index << "," << n_cells;

					util::for_each_in_tuple([&](const auto &observer) {
						using T = std::decay_t<decltype(observer)>;
						std::array<std::vector<scalar_t>, T::NumInjections> injections;

						for (int i = 0; i < T::NumInjections; ++i) {
							injections[i].resize(n_cells);
							std::fill(injections[i].begin(), injections[i].end(), 0.0);
						}

						auto quantities = observer.observe(integrator, scene, injections);

						for (int i = 0; i < T::NumInjections; ++i) {
							all_injections.push_back(std::move(injections[i]));
						}

						spdlog::info("[[[{}]]]", observer.get_name());

						for (int i = 0; i < quantities.size(); ++i) {
							observables.push_back(quantities[i]);
							spdlog::info("{}: {}", observable_names[i], quantities[i]);
							observables_csv << "," << quantities[i];
						}
					}, 
					observers);

					observables_csv << "\n";
					observables_csv.flush();

					last_print_time = acti_time;
					last_print_step = step_index;

					// write results
					writer.write_data(integrator, time, frame_index, all_injections, injection_names);

#ifndef NDEBUG
					integrator.save_debug_info(frame_index);
#endif
					return true;
				}
				return false;
			};


			//feenableexcept(FE_INVALID);

			bool force_break = false;

			while ((!end_time || time < *end_time) && !converged) {
				auto substep_hook = [](
					auto &integrator, 
					int acti_level, 
					scalar_t acti_time, 
					int n_substeps, 
					scalar_t dt
				) {return;};

				scalar_t global_dt = integrator.integrate(substep_hook, time > config.signal_time, force_break);
				time += global_dt;

				try_write(integrator, -1, time, 0, global_dt, force_break);

				if (force_break) {
					spdlog::error("Forcing break due to nan");
					break;
				}

				step_index++;
			}
		}

		const Integrator &get_integrator() const {
			return integrator;
		}
	};
}// namespace dacti::driver