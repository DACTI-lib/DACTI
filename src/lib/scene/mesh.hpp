#pragma once

#include "core/types.hpp"
#include "igl/Hit.h"
#include "igl/barycentric_coordinates.h"
#include "igl/bfs_orient.h"
#include "igl/readSTL.h"
#include "igl/vertex_components.h"
#include <Eigen/src/Core/Matrix.h>
#include <Eigen/src/Core/util/Constants.h>
#include <fstream>
#include <igl/AABB.h>
#include <igl/loop.h>
#include <igl/orient_outward.h>
#include <igl/orientable_patches.h>
#include <igl/per_edge_normals.h>
#include <igl/per_face_normals.h>
#include <igl/per_vertex_normals.h>
#include <igl/remove_duplicate_vertices.h>
#include <igl/signed_distance.h>
#include <igl/unique_edge_map.h>
#include <igl/upsample.h>
#include <igl/writeOBJ.h>
#include <igl/writeSTL.h>

#include <igl/fast_winding_number.h>

#include <igl/extract_manifold_patches.h>

#include <igl/embree/EmbreeIntersector.h>

#include <Eigen/Dense>

#include <dacti.hpp>

#include "config/geometry_mesh_data.hpp"

namespace dacti::scene {
	struct mesh {
		Eigen::MatrixXd V;
		Eigen::MatrixXi F;
		Eigen::MatrixXd FN;
		Eigen::MatrixXd EN;
		Eigen::MatrixXd VN;
		Eigen::MatrixXi E;
		Eigen::VectorXi EMAP;
		igl::AABB<Eigen::MatrixXd, 3> aabb;
		std::shared_ptr<igl::WindingNumberAABB<Eigen::RowVector3d, Eigen::MatrixXd, Eigen::MatrixXi>> wn_aabb;
		std::shared_ptr<igl::FastWindingNumberBVH> fwnb;
		std::shared_ptr<igl::embree::EmbreeIntersector> intersector;
		bool is_smooth;
		// TODO: only works in 2D
		std::optional<vec2_t> outer_dir = std::nullopt;
	};


	/// @brief
	/// Compute the signed distance of a point to a 3D mesh
	/// @tparam N dimension of the point
	/// @param obj mesh representation
	/// @param point point to compute the distance to
	/// @return signed distance
	template<size_t N>
	scalar_t signed_distance(const mesh &obj, const linalg::vec<scalar_t, N> &point) {
		auto q = point.template to_iterable<Eigen::RowVector3d>();
		return igl::signed_distance_winding_number(obj.aabb, obj.V, obj.F, *obj.wn_aabb, q);
	}

	/// Compute the closest point on a 3D mesh to a given point and its normal
	/// @tparam N dimension of the point
	/// @param obj mesh representation
	/// @param point point to compute the closest point to
	/// @param closest closest point on the mesh [out]
	/// @param normal normal at the closest point [out]
	/// @return absolute distance to the closest point
	/// # Example
	/// ```cpp
	/// vec3_t closest;
	/// vec3_t normal;
	/// mesh obj = ...;
	/// scalar_t dist = closest_mesh_point(obj, point, closest, normal);
	/// ```
	template<size_t N>
	scalar_t closest_mesh_point(const mesh &obj, const linalg::vec<scalar_t, N> &point, vec_t<N> &closest, vec_t<N> &normal) {

		Eigen::RowVector3d p = Eigen::Vector3d::Zero();

		for (int i = 0; i < N; i++) {
			p[i] = point[i];
		}

		int i;
		Eigen::RowVector3d c;

		double sq_dist = obj.aabb.squared_distance(obj.V, obj.F, p, i, c);

		Eigen::RowVector3d A = obj.V.row(obj.F(i, 0));
		Eigen::RowVector3d B = obj.V.row(obj.F(i, 1));
		Eigen::RowVector3d C = obj.V.row(obj.F(i, 2));

		Eigen::RowVector3d L = Eigen::Vector3d::Zero();

		igl::barycentric_coordinates(c, A, B, C, L);

		Eigen::RowVector3d n_interp = L[0] * obj.VN.row(obj.F(i, 0)) + L[1] * obj.VN.row(obj.F(i, 1)) + L[2] * obj.VN.row(obj.F(i, 2));
		Eigen::RowVector3d n_face = obj.FN.row(i);

		Eigen::RowVector3d n;
		
		if(obj.is_smooth) {
			n = n_interp;
		} else {
			n = n_face;
		}

		for (int i = 0; i < N; i++) {
			closest[i] = c[i];
			normal[i] = n[i];
		}


		return std::sqrt(sq_dist);
	}

	template<size_t N>
	inline bool intersect(const mesh &obj, const linalg::vec<scalar_t, N> &_a, const linalg::vec<scalar_t, N> &_b, scalar_t& t) {

		Eigen::RowVector3d a = Eigen::Vector3d::Zero();
		Eigen::RowVector3d b = Eigen::Vector3d::Zero();

		for (int i = 0; i < N; i++) {
			a(i) = _a[i];
			b(i) = _b[i];
		}

		Eigen::RowVector3d v = b - a;

		igl::Hit hit;


		if(obj.intersector->intersectSegment(a.cast<float>(), v.cast<float>(), hit)) {
			t = hit.t;

			return true;
		}

		return false;
	}


	struct transform {
		vec3_t translation = vec3_t::Zero();
		vec3_t rotation    = vec3_t::Zero();
		vec3_t scaling     = vec3_t::One(); 
		scalar_t normalization = 1.0;	

		[[nodiscard]] Eigen::Matrix3d rotate() const {
			return (Eigen::AngleAxisd(rotation[0]*M_PI / 180.0, Eigen::Vector3d::UnitX()) *
			        Eigen::AngleAxisd(rotation[1]*M_PI / 180.0, Eigen::Vector3d::UnitY()) *
			        Eigen::AngleAxisd(rotation[2]*M_PI / 180.0, Eigen::Vector3d::UnitZ())).toRotationMatrix();
		}

		[[nodiscard]] Eigen::Matrix3d scale() const {
			return scaling.to_iterable<Eigen::Vector3d>().asDiagonal();
		}

		[[nodiscard]] vec3_t transform_point(const vec3_t&  x) const {
			return vec3_t::from_iterable(rotate().transpose() * scale() * x.to_iterable<Eigen::Vector3d>()) + translation;
		}

		[[nodiscard]] vec3_t transform_point_inverse(const vec3_t& x) const {
			return vec3_t::from_iterable(rotate().transpose() * scale().inverse() * (x - translation).to_iterable<Eigen::Vector3d>());
		}
	};

	void normalize_mesh(const Eigen::MatrixXd &V, transform& t) {
		Eigen::RowVector3d min_corner = V.colwise().minCoeff();
		Eigen::RowVector3d max_corner = V.colwise().maxCoeff();

		Eigen::RowVector3d center_ = (min_corner + max_corner) / 2.0;
		vec3_t center;
		for(int i = 0; i < 3; i++) {
			center[i] = center_[i];
		}

		double max_extent = (max_corner - min_corner).maxCoeff();

		t.normalization /= max_extent;
		t.translation   -= center * t.normalization;
	}

	inline int split_mesh(const Eigen::MatrixXd &V, const Eigen::MatrixXi &F, std::vector<Eigen::MatrixXd> &V_split, std::vector<Eigen::MatrixXi> &F_split) {
		Eigen::VectorXi C;
		igl::vertex_components(F, C);

		V_split.clear();
		F_split.clear();
		V_split.resize(C.maxCoeff() + 1);
		F_split.resize(C.maxCoeff() + 1);

		for (int component_idx = 0; component_idx < C.maxCoeff() + 1; component_idx++) {
			V_split[component_idx].resize(0, 3);
			F_split[component_idx].resize(0, 3);
		}


		std::vector<size_t> vertex_map(V.rows());

		for (int vertex_idx = 0; vertex_idx < V.rows(); vertex_idx++) {
			int component = C(vertex_idx);
			vertex_map[vertex_idx] = V_split[component].rows();

			Eigen::MatrixXd &component_vertices = V_split[component];

			size_t new_vertex_idx = component_vertices.rows();


			component_vertices.conservativeResize(new_vertex_idx + 1, 3);
			component_vertices.row(new_vertex_idx) = V.row(vertex_idx);
		}

		for (int face_idx = 0; face_idx < F.rows(); face_idx++) {
			int component = C(F(face_idx, 0));
			assert(C(F(face_idx, 1)) == component && C(F(face_idx, 2)) == component);

			Eigen::MatrixXi &component_faces = F_split[component];

			component_faces.conservativeResize(F_split[component].rows() + 1, 3);

			for (int vertex_idx = 0; vertex_idx < 3; vertex_idx++) {
				component_faces(component_faces.rows() - 1, vertex_idx) = vertex_map[F(face_idx, vertex_idx)];
			}
		}

		return C.maxCoeff() + 1;
	}


	inline std::vector<mesh> process_mesh_data(const config::geometry::mesh_data& mesh_data, transform& t, bool deduplicate, bool normalize = true, bool subdivide = false) {

		Eigen::MatrixXd V_dup = mesh_data.V;
		Eigen::MatrixXi F_dup = mesh_data.F;

		if (normalize) {
			normalize_mesh(V_dup, t);
			V_dup *= t.normalization;
		}

		V_dup = V_dup * t.scale() * t.rotate().transpose();

		V_dup.rowwise() += Eigen::RowVector3d(t.translation[0], t.translation[1], t.translation[2]);

		Eigen::MatrixXd V;
		Eigen::MatrixXi F;

		Eigen::VectorXi _SVI;
		Eigen::VectorXi _SVJ;

		if(deduplicate) {
			igl::remove_duplicate_vertices(V_dup, F_dup, 1e-12, V, _SVI, _SVJ, F);
		} else {
			V = V_dup;
			F = F_dup;
		}

		std::vector<Eigen::MatrixXd> V_split;
		std::vector<Eigen::MatrixXi> F_split;

		int num_components = split_mesh(V, F, V_split, F_split);

		std::vector<mesh> meshes;

		for (int i = 0; i < num_components; i++) {

			Eigen::VectorXi _EMAP;
			Eigen::MatrixXi _E;

			Eigen::VectorXi C;
			Eigen::VectorXi _I;
			Eigen::MatrixXi FF;

			Eigen::MatrixXd V;
			Eigen::MatrixXi F;

			if(subdivide) {
				igl::loop(V_split[i], F_split[i], V, F, 3);
			} else {
				V = V_split[i];
				F = F_split[i];
			}

			igl::orientable_patches(F, C);

			Eigen::VectorXi I_;
			igl::orient_outward(V, F, C, FF, I_);
			F = FF;

			igl::bfs_orient(F, FF, C);

			Eigen::MatrixXd FN;
			Eigen::MatrixXd VN;
			Eigen::MatrixXd EN;
			Eigen::MatrixXi E;
			Eigen::VectorXi EMAP;

			igl::per_face_normals(V, FF, FN);
			igl::per_vertex_normals(V, FF, igl::PerVertexNormalsWeightingType::PER_VERTEX_NORMALS_WEIGHTING_TYPE_ANGLE, VN);
			igl::per_edge_normals(V, FF, igl::PerEdgeNormalsWeightingType::PER_EDGE_NORMALS_WEIGHTING_TYPE_UNIFORM, FN, EN, E, _EMAP);

			igl::unique_edge_map(FF, _E, E, EMAP);

			mesh obj {
			        .V = V,
			        .F = FF,
			        .FN = FN,
			        .EN = EN,
			        .VN = VN,
			        .E = E,
			        .EMAP = EMAP,
			        .aabb = igl::AABB<Eigen::MatrixXd, 3>(),
			        .wn_aabb = std::make_shared<igl::WindingNumberAABB<Eigen::RowVector3d, Eigen::MatrixXd, Eigen::MatrixXi>>(V, F),
			        .fwnb = std::make_shared<igl::FastWindingNumberBVH>(),
			        .intersector = std::make_shared<igl::embree::EmbreeIntersector>(),
			};

			igl::fast_winding_number(V, FF, 8, *obj.fwnb);

			obj.aabb.init(V, FF);
			obj.intersector->init(V.cast<float>(), FF, true);
			obj.is_smooth = mesh_data.is_smooth;

			if (mesh_data.outer_dir) {
				obj.outer_dir = mesh_data.outer_dir;
			}

			meshes.push_back(obj);
		}

		return meshes;
	}




}// namespace dacti::scene