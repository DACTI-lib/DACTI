#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <complex>
#include <dacti.hpp>
#include "core/types.hpp"


namespace dacti::config::geometry {

	typedef Eigen::Vector2d evec2_t;
	typedef Eigen::Vector3d evec3_t;

	struct polygon {
		Eigen::MatrixXd vertices;
	};

	/// Base class for 2D parametric curves
    struct curve_base {
        /// Evaluate the curve at parameter a
        /// @param a The parameter value
        /// @return A 2D point on the curve
        virtual evec2_t operator()(scalar_t a) const = 0;

        /// Check if the curve is closed
        /// @return true if the curve is closed, false otherwise
        virtual bool is_closed() const = 0;

    };

    /// Represents an ellipse
    struct ellipse : public curve_base {
        scalar_t a; ///< Semi-major axis
        scalar_t b; ///< Semi-minor axis

        /// Constructor
        /// @param a Semi-major axis
        /// @param b Semi-minor axis
        ellipse(scalar_t a, scalar_t b) : a(a), b(b) {}

        /// Evaluate the ellipse at parameter t
        /// @param t The parameter value (angle in radians)
        /// @return A point on the ellipse
        evec2_t operator()(scalar_t t) const override {
            return evec2_t(a * std::cos(t), b * std::sin(t));
        }

        /// Check if the ellipse is closed
        /// @return Always true for ellipses
        bool is_closed() const override { return true; }
    };

    /// Represents a circle
    struct circle : public curve_base {
        scalar_t r; ///< Radius of the circle

        /// Constructor
        /// @param r Radius of the circle
        circle(scalar_t r) : r(r) {}

        /// Evaluate the circle at parameter t
        /// @param t The parameter value (angle in radians)
        /// @return A point on the circle
        evec2_t operator()(scalar_t t) const override {
            return evec2_t(r * std::cos(t), r * std::sin(t));
        }

        /// Check if the circle is closed
        /// @return Always true for circles
        bool is_closed() const override { return true; }
    };

    /// Represents a NACA 4-digit airfoil
    struct naca_4digit_airfoil : public curve_base {
        scalar_t m; ///< Maximum camber
        scalar_t p; ///< Position of maximum camber
        scalar_t t; ///< Maximum thickness

        /// Constructor
        /// @param m Maximum camber
        /// @param p Position of maximum camber
        /// @param t Maximum thickness
        naca_4digit_airfoil(scalar_t m, scalar_t p, scalar_t t) : m(m), p(p), t(t) {}

        /// Evaluate the NACA 4-digit airfoil at parameter x
        /// @param x The parameter value (0 <= x <= 1)
        /// @return A point on the airfoil
        evec2_t operator()(scalar_t x) const override {

            scalar_t sgn = (x >= 0) ? 1.0 : -1.0;
            x *= sgn;

            // if (x == 1.0) {
            //     std::cout << "trailing edge" << std::endl;
            //     return evec2_t(0.5, 0.0);
            // }

            auto yt = [this](scalar_t x) {
                return 5 * t * (0.2969 * std::sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
            };

            auto yc = [this](scalar_t x) {
                if (x < p) {
                    return m * (2 * p * x - x * x) / (p * p);
                } else {
                    return m * (1 - 2 * p + 2 * p * x - x * x) / ((1 - p) * (1 - p));
                }
            };

            auto dyc_dx = [this](scalar_t x) {
                if (x < p) {
                    return 2 * m * (p - x) / (p * p);
                } else {
                    return 2 * m * (p - x) / ((1 - p) * (1 - p));
                }
            };

            scalar_t theta = std::atan(dyc_dx(x));
            scalar_t y_c = yc(x);
            scalar_t y_t = yt(x);

            return evec2_t(x - sgn * y_t * std::sin(theta) - 0.5, y_c + sgn * y_t * std::cos(theta));
        }

        /// Check if the NACA 4-digit airfoil is closed
        /// @return Always false for NACA 4-digit airfoils
        bool is_closed() const override { return false; }
    };

    /**
    * @brief Karman-Trefftz (Joukowski) airfoil
    */
    struct Joukowski_airfoil : public curve_base {
        const std::complex<scalar_t> I; // imaginary number

        scalar_t m;     ///< approximate maximum camber
        scalar_t t;     ///< approximate maximum thickness
        scalar_t delta; ///< trailing edge slope (angle in degree)

        scalar_t beta;
        scalar_t a;
        scalar_t n;

        std::complex<scalar_t> zeta0;

        scalar_t LE, TE;
        scalar_t chord;

        /// Constructor
        /// @param m Maximum camber
        /// @param t Maximum thickness
        /// @param delta trailing edge slope (angle in degree)
        Joukowski_airfoil(scalar_t m, scalar_t t, scalar_t delta) 
            : I(0.0, 1.0), m(m), t(t), delta(delta) {

            // center of the unit circle in zeta-plane
            scalar_t xc = -1/1.299 * t;
            scalar_t yc = 2.0 * m;
            zeta0.real(xc);
            zeta0.imag(yc);

            beta = std::asin(yc);
            a = std::cos(beta) + xc;
            n = 2.0 - delta / 180.0;

            // leading and trailing edge in zeta plane
            std::complex<scalar_t> zeta_le = std::exp(I * (beta + M_PI)) + zeta0;
            std::complex<scalar_t> zeta_te = std::exp(I * (-beta)) + zeta0;

            // leading and trailing edge in z plane
            LE = std::real(transform(zeta_le));
            TE = std::real(transform(zeta_te));
            chord = TE - LE;
        }

        std::complex<scalar_t> transform(std::complex<scalar_t> zeta) const {
            return 0.5 * n * a * (std::pow(zeta + a, n) + std::pow(zeta - a, n)) / (std::pow(zeta + a, n) - std::pow(zeta - a, n));
        }

        std::complex<scalar_t> inverse_transform(std::complex<scalar_t> z) const {
            // only work if delta = 0
            z = z * chord + (LE + TE) * 0.5;
            if (std::real(z) > 0) 
                return 0.5 * (z + std::sqrt(z * z - 4.0 * a * a));
            else
                return 0.5 * (z - std::sqrt(z * z - 4.0 * a * a));
        }

        /// Evaluate the Joukowski airfoil at parameter theta, chord length = 1
        /// @param x The parameter value (0 <= theta <= 2*pi)
        /// @return A point on the airfoil
        evec2_t operator()(scalar_t theta) const override {
            std::complex<scalar_t> zeta = std::exp(I * theta) + zeta0;
            std::complex<scalar_t> z = transform(zeta) - (LE + TE) * 0.5;

            return evec2_t(std::real(z) / chord, std::imag(z) / chord);
        }

        /// Check if the Joukowski airfoil is closed
        /// @return Always true for Joukowski airfoils
        bool is_closed() const override { return true; }
    };

}// namespace dacti::scene::primitive