// SPDX-License-Identifier: MIT
// Non-reassociating symbolic ExprDag recorder for atome-astro CUDA C++20
// kernel formulas (mirrors opgraph/src/lib.rs 1-to-1).

#ifndef ATOME_ASTRO_OPGRAPH_EXPR_DAG_H
#define ATOME_ASTRO_OPGRAPH_EXPR_DAG_H

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace astro_opgraph {

struct Expr {
    std::string s;
};

inline Expr input(const char* name) { return Expr{name}; }

inline Expr c(const double val)
{
    std::uint64_t bits = 0ULL;
    std::memcpy(&bits, &val, sizeof(bits));
    char buf[24];
    std::snprintf(buf, sizeof(buf), "#%016llx",
                  static_cast<unsigned long long>(bits));
    return Expr{buf};
}

inline Expr bin(const char* op, const Expr& a, const Expr& b)
{
    return Expr{std::string("(") + op + " " + a.s + " " + b.s + ")"};
}

inline Expr un(const char* op, const Expr& a)
{
    return Expr{std::string("(") + op + " " + a.s + ")"};
}

inline Expr operator+(const Expr& a, const Expr& b) { return bin("+", a, b); }
inline Expr operator-(const Expr& a, const Expr& b) { return bin("-", a, b); }
inline Expr operator*(const Expr& a, const Expr& b) { return bin("*", a, b); }
inline Expr operator/(const Expr& a, const Expr& b) { return bin("/", a, b); }
inline Expr operator-(const Expr& a) { return un("neg", a); }
inline Expr e_sqrt(const Expr& a) { return un("sqrt", a); }

}  // namespace astro_opgraph

#endif
