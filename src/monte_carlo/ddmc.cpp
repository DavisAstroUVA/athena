//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file ddmc.cpp
//! \brief discrete diffusion Monte Carlo (<ddmc>): the DDMC lattice of leakage rates, the
//!        walk, and the interface with transport photons
//
// A cell whose Thomson optical depth across its smallest width is above <ddmc> tau is a
// diffusion cell. A photon in one is a walker (Photon::ddmcp set): it carries no
// direction, and instead of flying it dwells for an exponential time at the cell's total
// leakage rate and hops through a face chosen in proportion to the face rates.  A hop
// into another diffusion cell is a move to that cell's center; a hop through any other
// face (a transport cell, a mesh boundary, a block at another refinement level) is its
// emergence as a transport photon on that face.  A transport photon that reaches the
// face of a diffusion cell is converted with the probability of the asymptotic
// diffusion-limit boundary condition, and otherwise sent back the way it came.
// Absorption acts over the dwell; under Compton scattering the energy over a dwell is
// drawn from the Kompaneets Green's function, under Thomson it is unchanged.
//
// In a moving medium the walker's energy is the comoving one, and it keeps that energy
// at a hop.  During a dwell the walker drifts with its cell's fluid, and a face the
// drift reaches is crossed by advection: the walker is at rest in the fluid, so the
// crossing is no leak and makes no deposit.  Over a dwell the walker loses the factor
// exp(-c t div(beta) / 3), the work isotropic radiation does on an expanding fluid.
//
// With <ddmc> line = lya the lattice has a second frequency axis. A node is a (cell, bin)
// of one grid of comoving frequencies, spatial rates take the bin-averaged extinction
// of the line profile in place of the Thomson one, and two bin faces are added. A spatial
// hop keeps the energy, a frequency hop draws it uniformly in the new bin.
//
// Everything the DDMC lattice needs is rebuilt from the fluid in BuildDDMCRates, so
// restarts and redistributions carry nothing but the walkers.  The table holds the rates
// of pure Thomson scattering; a walker that is also absorbed diffuses with the total
// extinction at its energy, so its rates are formed per dwell (DDMCRates).  The formulas
// and the derivation are in doc/monte_carlo/ddmc_guide.tex; the phases in
// compton_ddmc_plan.md.
//
// The moments of a diffusion cell: the energy density by the time-spent estimator over
// each dwell (UpdateMomentsMRW, isotropic in the comoving frame with the diffusion
// closure P = E/3), the flux by counting the energy carried through each face of the
// cell (a hop deposits s w E Delta_i / 2 into the flux along i of both cells sharing the
// face, which after the normalization by volume and time is the face-average flux), and
// the radiation force from the same crossings, chi F / c.

// C++ headers
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../mesh/mesh.hpp"
#include "kgreens.hpp"
#include "mccoord.hpp"
#include "montecarlo.hpp"
#include "photon.hpp"
#include "photon_frames.hpp"
#include "photonpusher.hpp"
#include "tetrad.hpp"

namespace {
//! the determinant of the spatial part of a 4 x 4 metric
Real SpatialDeterminant(const Real g[4][4]) {
  return g[1][1]*(g[2][2]*g[3][3] - g[2][3]*g[3][2])
       - g[1][2]*(g[2][1]*g[3][3] - g[2][3]*g[3][1])
       + g[1][3]*(g[2][1]*g[3][2] - g[2][2]*g[3][1]);
}

//! the extrapolation distance of the asymptotic diffusion-limit boundary condition in
//! mean free paths (Habetler & Matkowsky 1975), photonpusher.hpp
const Real kLambda = kDDMCLambda;
//! how far inside a cell a photon is placed when it is put on a face, as a fraction of
//! the cell's width in that coordinate
const Real kFaceNudge = 1.e-7;

//! a unit direction with component sign*mu along axis and the rest at azimuth phi
void FaceDirection(int axis, Real sign, Real mu, Real phi, Real k[3]) {
  const Real smu = std::sqrt(std::max(1. - mu*mu, 0.));
  const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
  k[axis] = sign*mu;
  k[a1] = smu*std::cos(phi);
  k[a2] = smu*std::sin(phi);
}

//! a unit direction with cosine sign*mu about the unit vector n and azimuth phi about
//! it.  The azimuth is counted from the projection of the coordinate axis after axis,
//! so that for n along the basis vector of axis the direction is FaceDirection's
void DirectionAboutNormal(const Real n[3], int axis, Real sign, Real mu, Real phi,
                          Real k[3]) {
  const Real smu = std::sqrt(std::max(1. - mu*mu, 0.));
  Real t1[3], t2[3];
  Real norm = 0.;
  for (int trial=1; trial<=2 && norm < 1.e-6; ++trial) {
    const int a1 = (axis + trial) % 3;
    for (int a=0; a<3; ++a) t1[a] = -n[a1]*n[a];
    t1[a1] += 1.;
    norm = std::sqrt(SQR(t1[0]) + SQR(t1[1]) + SQR(t1[2]));
  }
  for (int a=0; a<3; ++a) t1[a] /= norm;
  t2[0] = n[1]*t1[2] - n[2]*t1[1];
  t2[1] = n[2]*t1[0] - n[0]*t1[2];
  t2[2] = n[0]*t1[1] - n[1]*t1[0];
  const Real cphi = std::cos(phi), sphi = std::sin(phi);
  for (int a=0; a<3; ++a) k[a] = sign*mu*n[a] + smu*(cphi*t1[a] + sphi*t2[a]);
}

//! mu drawn from W(mu) = mu + 3/2 mu^2 on (0, 1), the asymptotic emergent distribution:
//! the root of mu^2/2 + mu^3/2 = xi, by Newton from the small-mu limit
Real SampleAsymptoticMu(Real xi) {
  Real mu = std::min(std::sqrt(2.*xi), 1.);
  for (int it=0; it<8; ++it) {
    const Real f = 0.5*mu*mu + 0.5*mu*mu*mu - xi;
    const Real fp = mu + 1.5*mu*mu;
    if (fp <= 0.) break;
    mu -= f/fp;
    mu = std::min(std::max(mu, 1.e-12), 1.);
  }
  return mu;
}

//! The drift of a walker along one axis: the fluid's gamma beta varies linearly across
//! the cell, gb + grad u with u the offset from the center, so that at the faces it is
//! the mean of the cell's value and the neighbor's.  DriftTime is the comoving path
//! at which a walker at u0 reaches uf, HUGE_NUMBER when the flow turns before it does;
//! DriftMove the offset after a comoving path ct.
Real DriftTime(Real gb, Real grad, Real u0, Real uf) {
  const Real w0 = gb + grad*u0, wf = gb + grad*uf;
  if (w0 == 0. || wf*w0 <= 0.) return HUGE_NUMBER;
  if (std::abs(grad*(uf - u0)) < 1.e-8*std::abs(w0)) return (uf - u0)/w0;
  return std::log(wf/w0)/grad;
}

Real DriftMove(Real gb, Real grad, Real u0, Real ct) {
  const Real w0 = gb + grad*u0;
  if (std::abs(grad*ct) < 1.e-8) return u0 + w0*ct;
  return u0 + w0*std::expm1(grad*ct)/grad;
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn void MonteCarloBlock::DDMCCellWidths(int i3, int i2, int i1, Real W[3]) const
//! \brief the widths of a cell along its three coordinate directions at its center, in
//!        code length; a spherical-polar cell is the box dr x r dtheta x r sin(theta)
//!        dphi.  Under the general pusher the depths in the fluid's frame the build
//!        stored, the ones the leakage rates and the face conversion take

void MonteCarloBlock::DDMCCellWidths(int i3, int i2, int i1, Real W[3]) const {
  if (pmy_mc->general_pusher_flag) {
    for (int a=0; a<3; ++a) W[a] = ddmc_rate(DDMC_RATE_WF + a, i3, i2, i1)/l_cgs;
    return;
  }
  W[0] = pcoord->x1f(i1+1) - pcoord->x1f(i1);
  W[1] = pcoord->x2f(i2+1) - pcoord->x2f(i2);
  W[2] = pcoord->x3f(i3+1) - pcoord->x3f(i3);
  if (topology == MCTOPO_SPHERICAL) {
    const Real r = 0.5*(pcoord->x1f(i1) + pcoord->x1f(i1+1));
    const Real th = 0.5*(pcoord->x2f(i2) + pcoord->x2f(i2+1));
    W[1] *= r;
    W[2] *= r*std::sin(th);
  }
}

//----------------------------------------------------------------------------------------
//! \fn void MonteCarloBlock::DDMCFaceFactors(int i3, int i2, int i1, Real g[6]) const
//! \brief for each face, the ratio of its area to the cell's volume times the cell's
//!        width along the face's axis: 1 for a box, and for a spherical polar cell the
//!        factor that turns the leakage rate of the box form into the finite-volume
//!        one of the curved cell (the outer radial face larger than the inner one, a
//!        theta face on the axis of no area)

void MonteCarloBlock::DDMCFaceFactors(int i3, int i2, int i1, Real g[6]) const {
  if (pmy_mc->general_pusher_flag) {
    for (int f=0; f<6; ++f) g[f] = ddmc_rate(DDMC_RATE_G + f, i3, i2, i1);
    return;
  }
  for (int f=0; f<6; ++f) g[f] = 1.;
  if (topology != MCTOPO_SPHERICAL) return;
  const Real r0 = pcoord->x1f(i1), r1 = pcoord->x1f(i1+1);
  const Real t0 = pcoord->x2f(i2), t1 = pcoord->x2f(i2+1);
  const Real dr = r1 - r0, dth = t1 - t0;
  const Real rc = 0.5*(r0 + r1), thc = 0.5*(t0 + t1);
  // the radial and polar factors of the volume, and the radial factor of a theta or
  // phi face; the azimuthal extent cancels
  const Real vr = (r1*r1*r1 - r0*r0*r0)/3.;
  const Real vth = std::cos(t0) - std::cos(t1);
  const Real ar = 0.5*(r1*r1 - r0*r0);
  g[0] = r0*r0*dr/vr;
  g[1] = r1*r1*dr/vr;
  g[2] = ar*std::sin(t0)*rc*dth/(vr*vth);
  g[3] = ar*std::sin(t1)*rc*dth/(vr*vth);
  g[4] = ar*dth*rc*std::sin(thc)/(vr*vth);
  g[5] = g[4];
}

//----------------------------------------------------------------------------------------
//! \fn void MonteCarloBlock::DDMCCellGeometry(int i3, int i2, int i1, Real W[3],
//!                                           Real WF[3], Real G[6], Real ucon[4],
//!                                           Real &gam_tet, Real beta_tet[3]) const
//! \brief the general pusher's cell as the lattice sees it: the volume and the face
//!        areas are the normal observer's proper ones, the spatial metric's determinant
//!        integrated over the cell and over each face by two-point Gauss quadrature
//!        along each coordinate (exact for the r^2 of a spherical cell, and the
//!        innermost cells need it: the value at the center is a quarter low in the
//!        first cell from the origin); the widths are the volume over the mean area of
//!        the pair of faces; WF is the depth along each axis in the fluid's frame,
//!        the coordinate width over the magnitude of the coordinate's gradient on the
//!        comoving tetrad's spatial basis vectors (the distance between the faces on the
//!        fluid's simultaneity surface, which is what its diffusion sees); the fluid's
//!        four-velocity is carried onto the normal observer's tetrad.  In flat spacetime
//!        vel holds (gamma, gamma beta^i) in the local orthonormal basis and is taken to
//!        coordinate components with the static tetrad, as the random walk's frame does

void MonteCarloBlock::DDMCCellGeometry(int i3, int i2, int i1, Real W[3], Real WF[3],
                                       Real G[6], Real ucon[4], Real &gam_tet,
                                       Real beta_tet[3]) const {
  const Real lo[3] = {pcoord->x1f(i1), pcoord->x2f(i2), pcoord->x3f(i3)};
  const Real hi[3] = {pcoord->x1f(i1+1), pcoord->x2f(i2+1), pcoord->x3f(i3+1)};
  const Real dx[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
  Real xc[4] = {0., 0.5*(lo[0] + hi[0]), 0.5*(lo[1] + hi[1]), 0.5*(lo[2] + hi[2])};
  Real gcov[4][4], gcon[4][4], ncon[4], econ[4][4], ecov[4][4];
  pcoord->MetricAndInverse(xc, gcov, gcon);
  // the proper volume: sqrt of the determinant of the spatial metric over the cell
  const Real gq = 0.5/std::sqrt(3.);  // the two-point Gauss abscissa per unit width
  Real vol = 0.;
  for (int q1=0; q1<2; ++q1) {
    for (int q2=0; q2<2; ++q2) {
      for (int q3=0; q3<2; ++q3) {
        Real xq[4] = {xc[0], xc[1] + (q1 ? gq : -gq)*dx[0], xc[2] + (q2 ? gq : -gq)*dx[1],
                      xc[3] + (q3 ? gq : -gq)*dx[2]};
        Real gcq[4][4];
        pcoord->Metric(xq, gcq);
        vol += 0.125*std::sqrt(std::max(SpatialDeterminant(gcq), 0.));
      }
    }
  }
  vol *= dx[0];
  vol *= dx[1];
  vol *= dx[2];
  // the proper area of each face: the induced metric's determinant over the face
  Real area[6];
  for (int a=0; a<3; ++a) {
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    for (int side=0; side<2; ++side) {
      Real sum = 0.;
      for (int qb=0; qb<2; ++qb) {
        for (int qc=0; qc<2; ++qc) {
          Real xf[4] = {xc[0], xc[1], xc[2], xc[3]};
          xf[a+1] = side ? hi[a] : lo[a];
          xf[b+1] += (qb ? gq : -gq)*dx[b];
          xf[c+1] += (qc ? gq : -gq)*dx[c];
          Real gf[4][4];
          pcoord->Metric(xf, gf);
          const Real det2 = gf[b+1][b+1]*gf[c+1][c+1] - gf[b+1][c+1]*gf[c+1][b+1];
          sum += 0.25*std::sqrt(std::max(det2, 0.));
        }
      }
      area[2*a + side] = sum*dx[b];
      area[2*a + side] *= dx[c];
    }
    // the depth along the axis and the face factors (A_f W_a / V)
    const Real amean = 0.5*(area[2*a] + area[2*a+1]);
    W[a] = (amean > 0.) ? vol/amean : 0.;
    for (int side=0; side<2; ++side)
      G[2*a + side] = (vol > 0.) ? area[2*a + side]*W[a]/vol : 0.;
  }
  // the fluid against the normal observer
  if (!NormalObserver(gcon, ncon)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in MonteCarloBlock::DDMCCellGeometry" << std::endl
        << "no normal observer at cell (" << i1 << "," << i2 << "," << i3 << ")"
        << std::endl;
    ATHENA_ERROR(msg);
  }
  ConstructTetrad(ncon, gcov, econ, ecov);
  if (GENERAL_RELATIVITY) {
    FluidFourVelocity(xc, i3, i2, i1, ucon);
  } else if (boosts && vel.GetSize() > 0) {
    Real tet[4][4];
    pcoord->Tetrad(xc, tet);
    for (int j=0; j<4; ++j) {
      ucon[j] = 0.;
      for (int a=0; a<4; ++a) ucon[j] += tet[j][a]*vel(i3,i2,i1,a);
    }
  } else {
    for (int j=0; j<4; ++j) ucon[j] = ncon[j];
  }
  Real ut[4];
  CoordinateToTetrad(ucon, ut, ecov);
  gam_tet = ut[0];
  for (int a=0; a<3; ++a) beta_tet[a] = ut[a+1]/ut[0];
  // the depths in the fluid's frame: the normal observer's depth scaled by the ratio
  // of the coordinate's gradient on that observer's slice (the inverse spatial metric)
  // to its gradient on the comoving tetrad's spatial basis vectors
  Real econf[4][4], ecovf[4][4];
  ConstructTetrad(ucon, gcov, econf, ecovf);
  for (int a=0; a<3; ++a) {
    Real gradf2 = 0.;
    for (int ihat=1; ihat<4; ++ihat) gradf2 += SQR(econf[ihat][a+1]);
    const Real grads2 = gcon[a+1][a+1] + ncon[a+1]*ncon[a+1];
    WF[a] = (gradf2 > 0. && grads2 > 0.) ? W[a]*std::sqrt(grads2/gradf2) : W[a];
  }
}

//----------------------------------------------------------------------------------------
//! \fn bool MonteCarloBlock::DDMCCellTetradVelocity(int i3, int i2, int i1,
//!                                                 Real beta[3], Real &gam) const
//! \brief the fluid velocity of cell (i3,i2,i1) for the moments; see montecarlo.hpp

bool MonteCarloBlock::DDMCCellTetradVelocity(int i3, int i2, int i1, Real beta[3],
                                             Real &gam) const {
  if (GENERAL_RELATIVITY) {
    if (!boosts) return false;
    gam = ddmc_rate(DDMC_RATE_GT, i3, i2, i1);
    for (int m=0; m<3; ++m) beta[m] = ddmc_rate(DDMC_RATE_BT + m, i3, i2, i1);
    return true;
  }
  return DDMCCellVelocity(i3, i2, i1, beta, gam);
}

//----------------------------------------------------------------------------------------
//! \fn bool MonteCarloBlock::DDMCPoleFace(int i2, int side) const
//! \brief whether the lower (side 0) or upper (side 1) theta face of the cells in row i2
//!        lies on the polar axis of spherical polar coordinates: a face of no area,
//!        through which nothing diffuses and which no walker, emergence or conversion
//!        crosses; the pusher carries a transport photon across the axis

bool MonteCarloBlock::DDMCPoleFace(int i2, int side) const {
  if (topology != MCTOPO_SPHERICAL) return false;
  const Real th = (side == 0) ? pcoord->x2f(i2) : pcoord->x2f(i2+1);
  return (side == 0) ? (th < 1.e-10) : (th > PI - 1.e-10);
}

//----------------------------------------------------------------------------------------
//! \fn bool MonteCarloBlock::DDMCMarginCell(int i3, int i2, int i1) const
//! \brief whether cell (i3,i2,i1) lies within <ddmc> margin cells of a face of its block
//!        that is a mesh boundary whose Monte Carlo condition is escape.  The margin is
//!        counted from the block's own faces, which is exact while it does not exceed
//!        the block's width (refused at start-up), and the ghost cells of a block get the
//!        answer the neighbor that owns them would give, since same-level neighbors
//!        share their extent in the other directions.  An absorbing or destroying
//!        boundary is not counted: a photon reaching it is lost whether it walked or
//!        flew, so there is no competition between the dwell and the escape for the
//!        lattice to misjudge there

bool MonteCarloBlock::DDMCMarginCell(int i3, int i2, int i1) const {
  const int margin = pmy_mc->ddmc_margin;
  if (margin <= 0) return false;
  const BoundaryFlag *bcs = pmy_block->pbval->block_bcs;
  const int dist_in[3] = {i1 - is, i2 - js, i3 - ks};
  const int dist_out[3] = {ie - i1, je - i2, ke - i3};
  const int ncell[3] = {nx1, nx2, nx3};
  for (int axis=0; axis<3; ++axis) {
    if (ncell[axis] == 1) continue;
    const bool in_escapes = bcs[2*axis] != BoundaryFlag::block
                            && pmy_mc->mc_bcs[2*axis] == MC_ESCAPE_BNDRY;
    const bool out_escapes = bcs[2*axis + 1] != BoundaryFlag::block
                             && pmy_mc->mc_bcs[2*axis + 1] == MC_ESCAPE_BNDRY;
    if (in_escapes && dist_in[axis] < margin) return true;
    if (out_escapes && dist_out[axis] < margin) return true;
  }
  return false;
}

//----------------------------------------------------------------------------------------
//! \fn bool MonteCarloBlock::DDMCCellVelocity(int i3, int i2, int i1, Real beta[3],
//!                                           Real &gam) const
//! \brief the fluid velocity in cell (i3,i2,i1) as the walk reads it; see montecarlo.hpp

bool MonteCarloBlock::DDMCCellVelocity(int i3, int i2, int i1, Real beta[3],
                                       Real &gam) const {
  if (GENERAL_RELATIVITY) {
    if (!boosts) return false;
    gam = ddmc_rate(DDMC_RATE_U, i3, i2, i1);
    for (int m=0; m<3; ++m) beta[m] = ddmc_rate(DDMC_RATE_U + 1 + m, i3, i2, i1)/gam;
    return true;
  }
  if (!boosts || vel.GetSize() == 0) return false;
  gam = vel(i3,i2,i1,0);
  for (int m=0; m<3; ++m) beta[m] = vel(i3,i2,i1,m+1)/gam;
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn Real MonteCarloBlock::DDMCCellGammaBeta(int i3, int i2, int i1, int axis) const
//! \brief gamma beta along axis in cell (i3,i2,i1)

Real MonteCarloBlock::DDMCCellGammaBeta(int i3, int i2, int i1, int axis) const {
  if (GENERAL_RELATIVITY) return ddmc_rate(DDMC_RATE_U + 1 + axis, i3, i2, i1);
  return vel(i3,i2,i1,axis+1);
}

namespace {
//! the determinant of a 4 x 4 metric
Real MetricDeterminant(const Real g[4][4]) {
  Real det = 0.;
  for (int c=0; c<4; ++c) {
    // the 3 x 3 minor without row 0 and column c
    Real m[3][3];
    for (int r=1; r<4; ++r) {
      int cc = 0;
      for (int k=0; k<4; ++k) {
        if (k == c) continue;
        m[r-1][cc++] = g[r][k];
      }
    }
    const Real minor = m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1])
                     - m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0])
                     + m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]);
    det += ((c % 2 == 0) ? 1. : -1.)*g[0][c]*minor;
  }
  return det;
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn void MonteCarloBlock::BuildDDMCRates()
//! \brief which cells are diffusion cells and the leakage rates of each
//
// ddmc_cell, the flag that marks the diffusion cells (1) among the transport cells (0),
// covers the ghost cells too: a ghost cell across a block face whose neighbor is at the
// same refinement level is tested like an active cell, on the neighbor's values that
// the mesh put in the ghost zone, so a walker can hop into it (and be buffered to that
// block) and a transport photon can convert at that face.  A ghost cell beyond any
// other kind of face (a mesh boundary of any sort, periodic included, or a block at
// another level) is never a diffusion cell, which makes that face a boundary face of
// the DDMC lattice.  A cell that a problem generator's accel_mask excludes is a transport
// cell, as it is for the random walk, and so is a cell within <ddmc> margin cells of a
// mesh boundary through which photons escape (DDMCMarginCell).
//
// The rates, per cm of comoving path, for the active diffusion cells only:
//   interior face   2 / (3 Delta_c (chi_c Delta_c + chi_n Delta_n))
//   boundary face   2 / (3 Delta_c (chi_c Delta_c + 2 lambda))
// with chi the Thomson extinction and Delta the width along the face's axis, in cm; a
// direction the mesh does not resolve (one cell) has no rate.  Slots 0..5 are the
// faces (-x1, +x1, -x2, +x2, -x3, +x3), 6 the sum, 7..9 the widths in cm, 10 the
// divergence of the fluid velocity in units of c per cm (differenced over the
// neighboring centers, one-sided at the lattice's boundary faces),
// which a dwell's adiabatic energy change needs; zero when the medium is at rest.

void MonteCarloBlock::BuildDDMCRates() {
  if (ddmc_cell.GetSize() == 0) return;
  const Real sigt = MCConstants::sigmat;
  const int nc3 = ddmc_cell.GetDim3(), nc2 = ddmc_cell.GetDim2();
  const int nc1 = ddmc_cell.GetDim1();
  const int level = pmy_block->loc.level;
  const BoundaryValues *pbv = pmy_block->pbval;
  const bool use_mask = (accel_mask.GetSize() > 0);
  const bool active2 = (nx2 > 1), active3 = (nx3 > 1);
  const bool line = (pmy_mc->ddmc_line != DDMC_LINE_NONE);
  const bool general = pmy_mc->general_pusher_flag;
  const int core = pmy_mc->ddmc_line_nwing + 1;
  int64_t ncell = 0, ncell_jump = 0, nnode = 0, ncore_partial = 0;
  Real edge_sum = 0.;

  for (int k=0; k<nc3; ++k) {
    for (int j=0; j<nc2; ++j) {
      for (int i=0; i<nc1; ++i) {
        if (general) {
          // the cell's proper geometry and the fluid's frame at its center, over the
          // ghosts, which a neighbor's rate, a drift or an advective crossing reads;
          // in general relativity the coordinate four-velocity for the walk's drift,
          // time and expansion, and sqrt(-g) for the expansion
          Real W[3], WF[3], G[6], u[4], gt, bt[3];
          DDMCCellGeometry(k, j, i, W, WF, G, u, gt, bt);
          for (int a=0; a<3; ++a) {
            ddmc_rate(DDMC_RATE_W + a, k, j, i) = W[a]*l_cgs;
            ddmc_rate(DDMC_RATE_WF + a, k, j, i) = WF[a]*l_cgs;
          }
          for (int f=0; f<6; ++f) ddmc_rate(DDMC_RATE_G + f, k, j, i) = G[f];
          ddmc_rate(DDMC_RATE_GT, k, j, i) = gt;
          for (int m=0; m<3; ++m) ddmc_rate(DDMC_RATE_BT + m, k, j, i) = bt[m];
          if (GENERAL_RELATIVITY) {
            Real x[4] = {0., 0.5*(pcoord->x1f(i) + pcoord->x1f(i+1)),
                         0.5*(pcoord->x2f(j) + pcoord->x2f(j+1)),
                         0.5*(pcoord->x3f(k) + pcoord->x3f(k+1))};
            Real gcov[4][4], gcon[4][4], ncon[4];
            for (int m=0; m<4; ++m) ddmc_rate(DDMC_RATE_U + m, k, j, i) = u[m];
            pcoord->MetricAndInverse(x, gcov, gcon);
            ddmc_rate(DDMC_RATE_SQRTG, k, j, i) = std::sqrt(-MetricDeterminant(gcov));
            // the covariant four-velocity of the frame the walk reads: the fluid's,
            // or without boosts the normal observer's
            const Real *frame = u;
            if (!boosts) {
              NormalObserver(gcon, ncon);
              frame = ncon;
            }
            for (int m=0; m<4; ++m) {
              Real um = 0.;
              for (int n=0; n<4; ++n) um += gcov[m][n]*frame[n];
              ddmc_rate(DDMC_RATE_UCOV + m, k, j, i) = um;
            }
          }
        }
        bool diffusion = DDMCRealCell(k, j, i);
        if (diffusion && use_mask && accel_mask(k,j,i) == 0) diffusion = false;
        if (diffusion && DDMCMarginCell(k, j, i)) diffusion = false;
        if (diffusion) {
          Real W[3];
          DDMCCellWidths(k, j, i, W);
          Real wmin = W[0];
          if (active2) wmin = std::min(wmin, W[1]);
          if (active3) wmin = std::min(wmin, W[2]);
          if (line) {
            // the frequency lattice
            diffusion = (DDMCLineCell(k, j, i, wmin*l_cgs) >= 0);
          } else {
            const Real chi = species(0,k,j,i)*sigt;
            diffusion = (chi > 0.) && (chi*wmin*l_cgs >= pmy_mc->ddmc_tau)
                        && (tgas(k,j,i) > 0.);
            // Compton: the Kompaneets description holds for theta up to 0.03
            if (diffusion && pmy_mc->scattering_meth == SCATCOMP
                && MCConstants::kmec2*tgas(k,j,i) > 0.03)
              diffusion = false;
          }
        } else if (line) {
          for (int b=0; b<pmy_mc->ddmc_line_nbin+2; ++b) ddmc_line_k(b,k,j,i) = 0.;
          ddmc_line_edge(k,j,i) = -1;
          ddmc_line_xc(k,j,i) = 0.;
        }
        ddmc_cell(k,j,i) = diffusion ? 1 : 0;
      }
    }
  }
  if (general && GENERAL_RELATIVITY) DDMCBuildAcceleration();

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        // the widths of the general pusher's table came from the build above
        for (int n=0; n<(general ? DDMC_RATE_W : DDMC_RATE_U); ++n)
          ddmc_rate(n,k,j,i) = 0.;
        ddmc_rate(DDMC_RATE_DIV,k,j,i) = 0.;
        ddmc_jump(k,j,i) = 0;
        if (ddmc_cell(k,j,i) == 0) continue;
        ++ncell;
        if (line) {
          nnode += 2*ddmc_line_edge(k,j,i) + 1;
          if (ddmc_line_xc(k,j,i) < pmy_mc->ddmc_line_core) {
            ++ncore_partial;
            edge_sum += ddmc_line_xc(k,j,i);
          }
        }
        // the table's rates: pure Thomson, or on the frequency lattice the core bin's
        const Real chi_c = line ? ddmc_line_k(core,k,j,i) : species(0,k,j,i)*sigt;
        Real W[3], G[6];
        DDMCCellWidths(k, j, i, W);
        DDMCFaceFactors(k, j, i, G);
        Real total = 0.;
        for (int axis=0; axis<3; ++axis) {
          const Real wc = general ? ddmc_rate(DDMC_RATE_WF + axis, k, j, i)
                                  : W[axis]*l_cgs;
          if (!general) ddmc_rate(DDMC_RATE_W + axis, k, j, i) = wc;
          if ((axis == 1 && !active2) || (axis == 2 && !active3)) continue;
          for (int side=0; side<2; ++side) {
            const int di = (axis == 0) ? (side ? 1 : -1) : 0;
            const int dj = (axis == 1) ? (side ? 1 : -1) : 0;
            const int dk = (axis == 2) ? (side ? 1 : -1) : 0;
            // a theta face on the polar axis has no area: no leakage, no interface
            if (axis == 1 && DDMCPoleFace(j, side)) continue;
            Real rate;
            // a face into a ghost cell beyond a block face to another level: a boundary
            // face of the lattice, flagged for the report
            const int nn1 = i + di, nn2 = j + dj, nn3 = k + dk;
            const int ox1 = (nn1 < is) ? -1 : (nn1 > ie) ? 1 : 0;
            const int ox2 = (nn2 < js) ? -1 : (nn2 > je) ? 1 : 0;
            const int ox3 = (nn3 < ks) ? -1 : (nn3 > ke) ? 1 : 0;
            if (ox1 != 0 || ox2 != 0 || ox3 != 0) {
              const BoundaryFace bf = (ox1 < 0) ? BoundaryFace::inner_x1
                                    : (ox1 > 0) ? BoundaryFace::outer_x1
                                    : (ox2 < 0) ? BoundaryFace::inner_x2
                                    : (ox2 > 0) ? BoundaryFace::outer_x2
                                    : (ox3 < 0) ? BoundaryFace::inner_x3
                                                : BoundaryFace::outer_x3;
              if (pbv->block_bcs[bf] == BoundaryFlag::block
                  && pbv->nblevel[ox3+1][ox2+1][ox1+1] != level)
                ddmc_jump(k,j,i) |= (1 << (2*axis + side));
            }
            if (ddmc_cell(k+dk, j+dj, i+di) != 0) {
              const Real chi_n = line ? ddmc_line_k(core,k+dk,j+dj,i+di)
                                      : species(0,k+dk,j+dj,i+di)*sigt;
              Real Wn[3];
              DDMCCellWidths(k+dk, j+dj, i+di, Wn);
              rate = 2./(3.*wc*(chi_c*wc + chi_n*Wn[axis]*l_cgs));
            } else {
              rate = 2./(3.*wc*(chi_c*wc + 2.*kLambda));
            }
            rate *= G[2*axis + side];
            ddmc_rate(2*axis + side, k, j, i) = rate;
            total += rate;
          }
        }
        ddmc_rate(DDMC_RATE_TOT, k, j, i) = total;
        if (GENERAL_RELATIVITY && boosts) {
          // the expansion of the fluid, (sqrt(-g) u^a),a / sqrt(-g), differenced over
          // the neighboring centers, per cm of comoving path
          Real div = 0.;
          for (int axis=0; axis<3; ++axis) {
            if ((axis == 1 && !active2) || (axis == 2 && !active3)) continue;
            int lo3, lo2, lo1, hi3, hi2, hi1;
            Real dx;
            if (!DDMCDifferenceCells(k, j, i, axis, lo3, lo2, lo1, hi3, hi2, hi1, dx))
              continue;
            const Real fp = ddmc_rate(DDMC_RATE_SQRTG, hi3, hi2, hi1)
                            *ddmc_rate(DDMC_RATE_U + 1 + axis, hi3, hi2, hi1);
            const Real fm = ddmc_rate(DDMC_RATE_SQRTG, lo3, lo2, lo1)
                            *ddmc_rate(DDMC_RATE_U + 1 + axis, lo3, lo2, lo1);
            div += (fp - fm)/dx;
          }
          ddmc_rate(DDMC_RATE_DIV, k, j, i) = div/(ddmc_rate(DDMC_RATE_SQRTG, k, j, i)
                                                   *l_cgs);
        } else if (boosts && vel.GetSize() > 0) {
          Real div = 0.;
          for (int axis=0; axis<3; ++axis) {
            if ((axis == 1 && !active2) || (axis == 2 && !active3)) continue;
            int lo3, lo2, lo1, hi3, hi2, hi1;
            Real dx;
            if (!DDMCDifferenceCells(k, j, i, axis, lo3, lo2, lo1, hi3, hi2, hi1, dx))
              continue;
            const Real bp = vel(hi3,hi2,hi1,axis+1)/vel(hi3,hi2,hi1,0);
            const Real bm = vel(lo3,lo2,lo1,axis+1)/vel(lo3,lo2,lo1,0);
            div += (bp - bm)/(dx*l_cgs);
          }
          if (topology == MCTOPO_SPHERICAL) {
            // the geometric terms of the divergence,
            // 2 beta_r / r + cot(theta) beta_theta / r
            const Real rc = 0.5*(pcoord->x1f(i) + pcoord->x1f(i+1))*l_cgs;
            const Real thc = 0.5*(pcoord->x2f(j) + pcoord->x2f(j+1));
            div += 2.*vel(k,j,i,1)/(vel(k,j,i,0)*rc);
            if (active2)
              div += vel(k,j,i,2)/(vel(k,j,i,0)*rc*std::tan(thc));
          }
          ddmc_rate(DDMC_RATE_DIV, k, j, i) = div;
        }
        if (ddmc_jump(k,j,i) != 0) ++ncell_jump;
      }
    }
  }
  nddmc_cells = ncell;
  nddmc_core_partial = ncore_partial;
  ddmc_core_edge_sum = edge_sum;
  nddmc_cells_jump = ncell_jump;
  nddmc_nodes = nnode;
}

//----------------------------------------------------------------------------------------
//! \fn bool MonteCarloBlock::DDMCRealCell(int i3, int i2, int i1) const
//! \brief whether cell (i3,i2,i1) of the table holds fluid: an active cell, or a ghost
//!        across a same-level block face.  A ghost beyond any other face holds the
//!        boundary condition's extrapolation of the primitives and nothing the lattice
//!        reads as fluid; such a face is a boundary face of the lattice

bool MonteCarloBlock::DDMCRealCell(int i3, int i2, int i1) const {
  if (i1 < 0 || i1 >= ddmc_cell.GetDim1() || i2 < 0 || i2 >= ddmc_cell.GetDim2()
      || i3 < 0 || i3 >= ddmc_cell.GetDim3()) return false;
  const int ox1 = (i1 < is) ? -1 : (i1 > ie) ? 1 : 0;
  const int ox2 = (i2 < js) ? -1 : (i2 > je) ? 1 : 0;
  const int ox3 = (i3 < ks) ? -1 : (i3 > ke) ? 1 : 0;
  if (ox1 == 0 && ox2 == 0 && ox3 == 0) return true;
  const BoundaryValues *pbv = pmy_block->pbval;
  const BoundaryFace f1 = (ox1 < 0) ? BoundaryFace::inner_x1 : BoundaryFace::outer_x1;
  const BoundaryFace f2 = (ox2 < 0) ? BoundaryFace::inner_x2 : BoundaryFace::outer_x2;
  const BoundaryFace f3 = (ox3 < 0) ? BoundaryFace::inner_x3 : BoundaryFace::outer_x3;
  if (ox1 != 0 && pbv->block_bcs[f1] != BoundaryFlag::block) return false;
  if (ox2 != 0 && pbv->block_bcs[f2] != BoundaryFlag::block) return false;
  if (ox3 != 0 && pbv->block_bcs[f3] != BoundaryFlag::block) return false;
  return pbv->nblevel[ox3+1][ox2+1][ox1+1] == pmy_block->loc.level;
}

//----------------------------------------------------------------------------------------
//! \fn bool MonteCarloBlock::DDMCDifferenceCells(int i3, int i2, int i1, int axis,
//!          int &lo3, int &lo2, int &lo1, int &hi3, int &hi2, int &hi1, Real &dx) const
//! \brief the two cells a difference of a fluid quantity along axis is taken over at
//!        cell (i3,i2,i1), and the distance between their centers: the two neighbors
//!        where both hold fluid (DDMCRealCell), else the cell and the one neighbor that
//!        does, so that no boundary condition's ghost enters.  False when neither does

bool MonteCarloBlock::DDMCDifferenceCells(int i3, int i2, int i1, int axis,
                                          int &lo3, int &lo2, int &lo1,
                                          int &hi3, int &hi2, int &hi1, Real &dx) const {
  const int d3 = (axis == 2) ? 1 : 0, d2 = (axis == 1) ? 1 : 0, d1 = (axis == 0) ? 1 : 0;
  const bool lo_real = DDMCRealCell(i3 - d3, i2 - d2, i1 - d1);
  const bool hi_real = DDMCRealCell(i3 + d3, i2 + d2, i1 + d1);
  if (!lo_real && !hi_real) return false;
  lo3 = lo_real ? i3 - d3 : i3;
  lo2 = lo_real ? i2 - d2 : i2;
  lo1 = lo_real ? i1 - d1 : i1;
  hi3 = hi_real ? i3 + d3 : i3;
  hi2 = hi_real ? i2 + d2 : i2;
  hi1 = hi_real ? i1 + d1 : i1;
  auto center = [this, axis](int c3, int c2, int c1) {
    return (axis == 0) ? 0.5*(pcoord->x1f(c1) + pcoord->x1f(c1+1))
         : (axis == 1) ? 0.5*(pcoord->x2f(c2) + pcoord->x2f(c2+1))
                       : 0.5*(pcoord->x3f(c3) + pcoord->x3f(c3+1));
  };
  dx = center(hi3, hi2, hi1) - center(lo3, lo2, lo1);
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn void MonteCarloBlock::DDMCBuildAcceleration()
//! \brief the covariant spatial components of the four-acceleration of the walk's frame
//!        at the center of every cell of the table, a_i = u^j d_j u_i
//!        - (1/2) u^m u^n d_i g_mn, into the table's acceleration slots.  The
//!        Christoffel contraction Gamma^l_ji u^j u_l collapses to the second term by the
//!        symmetry of u^j u^l; the metric's derivative is a centered difference over a
//!        small step at the center and the velocity's a difference over the neighboring
//!        centers (DDMCDifferenceCells, one-sided at the lattice's boundary faces).  The
//!        flow is taken as
//!        stationary, u^t d_t u_i = 0, which a snapshot cannot check; for a static fluid
//!        a_i is d_i ln(lapse) and for a fluid on geodesics zero

void MonteCarloBlock::DDMCBuildAcceleration() {
  const int nc1 = ddmc_rate.GetDim1(), nc2 = ddmc_rate.GetDim2();
  const int nc3 = ddmc_rate.GetDim3();
  const bool active[3] = {true, nx2 > 1, nx3 > 1};
  for (int k=0; k<nc3; ++k) {
    for (int j=0; j<nc2; ++j) {
      for (int i=0; i<nc1; ++i) {
        Real xc[4] = {0., 0.5*(pcoord->x1f(i) + pcoord->x1f(i+1)),
                      0.5*(pcoord->x2f(j) + pcoord->x2f(j+1)),
                      0.5*(pcoord->x3f(k) + pcoord->x3f(k+1))};
        const Real width[3] = {pcoord->x1f(i+1) - pcoord->x1f(i),
                               pcoord->x2f(j+1) - pcoord->x2f(j),
                               pcoord->x3f(k+1) - pcoord->x3f(k)};
        Real gcov[4][4], gcon[4][4], ucon[4];
        pcoord->MetricAndInverse(xc, gcov, gcon);
        if (boosts) {
          for (int m=0; m<4; ++m) ucon[m] = ddmc_rate(DDMC_RATE_U + m, k, j, i);
        } else {
          NormalObserver(gcon, ucon);
        }
        Real acc[3];
        for (int axis=0; axis<3; ++axis) {
          // the metric term, -(1/2) u^m u^n d_axis g_mn
          const Real h = 1.e-4*width[axis];
          Real xp[4] = {xc[0], xc[1], xc[2], xc[3]}, xm[4] = {xc[0], xc[1], xc[2], xc[3]};
          xp[axis+1] += h;
          xm[axis+1] -= h;
          Real gp[4][4], gm[4][4];
          pcoord->Metric(xp, gp);
          pcoord->Metric(xm, gm);
          Real term = 0.;
          for (int m=0; m<4; ++m)
            for (int n=0; n<4; ++n) term += ucon[m]*ucon[n]*(gp[m][n] - gm[m][n]);
          acc[axis] = -0.25*term/h;
        }
        // the convective term, u^j d_j u_i over the neighboring centers
        for (int jaxis=0; jaxis<3; ++jaxis) {
          if (!active[jaxis]) continue;
          int kl, jl, il, ku, ju, iu;
          Real dx;
          if (!DDMCDifferenceCells(k, j, i, jaxis, kl, jl, il, ku, ju, iu, dx)) continue;
          for (int a=0; a<3; ++a)
            acc[a] += ucon[jaxis+1]*(ddmc_rate(DDMC_RATE_UCOV + 1 + a, ku, ju, iu)
                                   - ddmc_rate(DDMC_RATE_UCOV + 1 + a, kl, jl, il))/dx;
        }
        for (int a=0; a<3; ++a) ddmc_rate(DDMC_RATE_A + a, k, j, i) = acc[a];
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void MonteCarloBlock::DDMCHopDeposit(int type, int i3, int i2, int i1, int axis,
//!                                          Real sign, Real we)
//! \brief the moments and source terms a crossing of a face of cell (i3,i2,i1) leaves in
//!        that cell: energy we = w E carried in the direction sign along axis
//
// The flux along axis, after the normalization by the cell's volume and the integration
// time, is the average of the energy crossing the cell's two faces per unit area and
// time; the deposit is therefore sign * we * Delta_axis / 2 with Delta the width.  The
// radiation force on the gas of a diffusion cell is chi F / c, so the same crossing
// deposits sign * we * chi * Delta / (2c) into the momentum source terms, both the
// total and the flux force (they coincide on the DDMC lattice), chi the total
// extinction the walker sees in that cell.  The flux is comoving; with
// the cell moving it is carried to the lab moments to first order in the velocity, the
// isotropic part having been deposited by the dwell already.  The held-back force
// contribution of sourceterms_error follows the photon's: a crossing into the other
// cell flushes the pending one, so the error of a cell counts a walker's visits to
// it separately, which overstates the independence somewhat.

void MonteCarloBlock::DDMCHopDeposit(int type, int i3, int i2, int i1, int axis,
                                     Real sign, Real we, Real chi) {
  const Real width = ddmc_rate(DDMC_RATE_W + axis, i3, i2, i1);
  const Real fx = 0.5*sign*we*width;
  if (call_moments && need_lab_moments) {
    moments(type, MCIFR1 + axis, i3, i2, i1) += fx;
    Real beta[3], gam;
    if (DDMCCellTetradVelocity(i3, i2, i1, beta, gam)) {
      const Real c = MCConstants::c_cgs;
      moments(type, MCIER, i3, i2, i1) += 2.*beta[axis]*fx/c;
      for (int b=0; b<3; ++b) {
        const int a = std::min(axis, b), d = std::max(axis, b);
        const Real term = (a == d) ? 2.*beta[b]*fx/c : beta[b]*fx/c;
        moments(type, MomentSlot[a+1][d+1], i3, i2, i1) += term;
      }
    }
  }
  if (call_moments && mom_flag_com && accumulate_com)
    moments_com(type, MCIFR1 + axis, i3, i2, i1) += fx;
  if (call_srcterms) {
    const Real f = fx*chi/MCConstants::c_cgs;
    sourceterms(MCRS1 + axis, i3, i2, i1) += f;
    sourceterms(MCRF1 + axis, i3, i2, i1) += f;
    if (i1 != force_pend_i1_ || i2 != force_pend_i2_ || i3 != force_pend_i3_) {
      FlushForceError();
      force_pend_i1_ = i1;
      force_pend_i2_ = i2;
      force_pend_i3_ = i3;
    }
    force_pend_sum_[axis] += f;
  }
}

//----------------------------------------------------------------------------------------
//! \fn bool PhotonPusher::DDMCIsNode(int i3, int i2, int i1, Real e)
//! \brief whether a photon of comoving energy e can be a walker in cell (i3,i2,i1): the
//!        cell is a diffusion cell (ghosts included, as BuildDDMCRates marks them) and,
//!        on the frequency lattice, the bin holding e is a node of it

bool PhotonPusher::DDMCIsNode(int i3, int i2, int i1, Real e) {
  const AthenaArray<int> &cell = pmy_mcb->ddmc_cell;
  // beyond the array: a direction the mesh does not resolve has no ghost zone
  if (i1 < 0 || i1 >= cell.GetDim1() || i2 < 0 || i2 >= cell.GetDim2()
      || i3 < 0 || i3 >= cell.GetDim3())
    return false;
  if (cell(i3,i2,i1) == 0) return false;
  return pmy_mc->ddmc_line == DDMC_LINE_NONE || pmy_mcb->DDMCLineNode(i3, i2, i1, e);
}

//----------------------------------------------------------------------------------------
//! \fn Real PhotonPusher::DDMCComovingEnergy(Photon *pphot, int ip)
//! \brief the energy of a transport photon in the frame of its cell's fluid, e gamma
//!        (1 - beta . n) in the legacy pushers' orthonormal basis

Real PhotonPusher::DDMCComovingEnergy(Photon *pphot, int ip) {
  MonteCarloBlock *pmcb = pmy_mcb;
  // the general pusher's wavevector is in coordinate components, and in general
  // relativity the fluid frame is built at the photon: the frame transform's shift
  if (GENERAL_RELATIVITY || pmy_mc->general_pusher_flag)
    return pphot->ep[ip]*FrequencyShiftComoving(pmcb, pphot, ip);
  if (!boosts || pmcb->vel.GetSize() == 0) return pphot->ep[ip];
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  const Real k1 = pphot->k1p[ip], k2 = pphot->k2p[ip], k3 = pphot->k3p[ip];
  const Real kn = std::sqrt(k1*k1 + k2*k2 + k3*k3);
  Real gbk = 0.;
  if (kn > 0.)
    gbk = (pmcb->vel(i3,i2,i1,1)*k1 + pmcb->vel(i3,i2,i1,2)*k2
           + pmcb->vel(i3,i2,i1,3)*k3)/kn;
  return pphot->ep[ip]*(pmcb->vel(i3,i2,i1,0) - gbk);
}

//----------------------------------------------------------------------------------------
//! \fn bool PhotonPusher::DDMCFrames() const
//! \brief whether a photon's lab storage differs from its comoving one

bool PhotonPusher::DDMCFrames() const {
  return boosts || pmy_mcb->tetrads;
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCFaceNormal(Photon *pphot, int ip, int axis, Real n[3])
//! \brief the unit normal of a face of constant x^axis, toward increasing x^axis, in
//!        the comoving frame at the photon (the frame TransformToComoving projects
//!        into, with the fluid of the photon's cell): the spatial part of the face's
//!        covector in the tetrad basis, normalized.  Under the legacy pushers the normal
//!        is the basis vector of axis

void PhotonPusher::DDMCFaceNormal(Photon *pphot, int ip, int axis, Real n[3]) {
  n[0] = n[1] = n[2] = 0.;
  if (!pmy_mc->general_pusher_flag) {
    n[axis] = 1.;
    return;
  }
  Real econ[4][4], ecov[4][4];
  ComovingFrame(pmy_mcb, pphot, ip, econ, ecov);
  Real norm = 0.;
  for (int a=0; a<3; ++a) {
    n[a] = econ[IMC1 + a][IMC1 + axis];
    norm += SQR(n[a]);
  }
  norm = std::sqrt(norm);
  if (norm > 0.) {
    for (int a=0; a<3; ++a) n[a] /= norm;
  } else {
    n[axis] = 1.;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCPlaceAtCenter(Photon *pphot, int ip, int i3, int i2,
//!                                         int i1)
//! \brief the walker's position: the center of cell (i3,i2,i1) in coordinates; the
//!        indices are left to the caller

void PhotonPusher::DDMCPlaceAtCenter(Photon *pphot, int ip, int i3, int i2, int i1) {
  pphot->x1p[ip] = 0.5*(pcoord->x1f(i1) + pcoord->x1f(i1+1));
  pphot->x2p[ip] = 0.5*(pcoord->x2f(i2) + pcoord->x2f(i2+1));
  pphot->x3p[ip] = 0.5*(pcoord->x3f(i3) + pcoord->x3f(i3+1));
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCSetWalker(Photon *pphot, int ip, bool comoving)
//! \brief the columns of a walker resident in an active cell: the energy comoving (the
//!        caller has put the lab energy and direction in place, unless it says the
//!        energy is comoving already), no direction, no polarization, no flight, the
//!        opacities those of the cell at that energy

void PhotonPusher::DDMCSetWalker(Photon *pphot, int ip, bool comoving) {
  MonteCarloBlock *pmcb = pmy_mcb;
  if (DDMCFrames() && !comoving) TransformToComoving(pmcb, pphot, ip, ip);
  pphot->k1p[ip] = pphot->k2p[ip] = pphot->k3p[ip] = 0.;
  if (IsPolarized(pmy_mc->polarized)) {
    pphot->sqp[ip] = 0.;
    pphot->sup[ip] = 0.;
    pphot->svp[ip] = 0.;
  }
  pphot->ddmcp[ip] = 1;
  pphot->taup[ip] = -1.;
  pphot->strp[ip] = 0.;
  pphot->nmvp[ip] = 0;
  pphot->acp[ip] = pmcb->AbsorptionOpacity(pmcb, pphot, ip);
  // on the frequency lattice the walker diffuses with its bin's extinction
  pphot->scp[ip] = (pmy_mc->ddmc_line != DDMC_LINE_NONE)
                   ? pmcb->DDMCLineK(pphot->i3p[ip], pphot->i2p[ip], pphot->i1p[ip],
                                     pphot->ep[ip])
                   : pmcb->ScatteringOpacity(pmcb, pphot, ip);
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCConvert(Photon *pphot, int ip)
//! \brief a transport photon starting a flight in a diffusion cell (emitted or just
//!        scattered there) becomes a walker at the cell's center.

void PhotonPusher::DDMCConvert(Photon *pphot, int ip) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  // the move to the center as a fraction of the cell along each axis, in the sign
  // convention of a hop (sign * width / 2)
  const Real frac[3] = {
      (0.5*(pcoord->x1f(i1) + pcoord->x1f(i1+1)) - pphot->x1p[ip])
          /(pcoord->x1f(i1+1) - pcoord->x1f(i1)),
      (0.5*(pcoord->x2f(i2) + pcoord->x2f(i2+1)) - pphot->x2p[ip])
          /(pcoord->x2f(i2+1) - pcoord->x2f(i2)),
      (0.5*(pcoord->x3f(i3) + pcoord->x3f(i3+1)) - pphot->x3p[ip])
          /(pcoord->x3f(i3+1) - pcoord->x3f(i3))};
  const Real we = pphot->wp[ip]*DDMCComovingEnergy(pphot, ip);
  for (int a=0; a<3; ++a) {
    if (a == 1 && pmcb->nx2 == 1) continue;
    if (a == 2 && pmcb->nx3 == 1) continue;
    if (frac[a] != 0.)
      pmcb->DDMCHopDeposit(pphot->type[ip], i3, i2, i1, a, 2.*frac[a], we, 0.);
  }
  // the projection into the comoving frame is made where the photon is, since its
  // coordinate components belong to that point (near the polar axis k^phi grows as
  // 1 / sin(theta)), and only then is the walker moved to the center
  const Real from[3] = {pphot->x1p[ip], pphot->x2p[ip], pphot->x3p[ip]};
  const Real center[3] = {0.5*(pcoord->x1f(i1) + pcoord->x1f(i1+1)),
                          0.5*(pcoord->x2f(i2) + pcoord->x2f(i2+1)),
                          0.5*(pcoord->x3f(i3) + pcoord->x3f(i3+1))};
  DDMCSetWalker(pphot, ip);
  DDMCShiftEnergy(pphot, ip, i3, i2, i1, from, center);
  DDMCPlaceAtCenter(pphot, ip, i3, i2, i1);
  pmcb->nddmc[DDMC_CONVERT_BIRTH]++;
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCRelease(Photon *pphot, MCRandom *pran, int ip)
//! \brief a walker in a cell that is not a diffusion cell (the DDMC lattice was rebuilt
//!        under it, or a block disagreed with its neighbor's ghost mask), or a Compton
//!        walker whose energy a dwell took outside the table (energy), goes back to
//!        transport where it is with an isotropic direction; DDMCWalk counts a release
//!        by the albedo floor apart

void PhotonPusher::DDMCRelease(Photon *pphot, MCRandom *pran, int ip, bool energy) {
  DDMCLeave(pphot, pran, ip);
  pmy_mcb->nddmc[energy ? DDMC_RELEASE_ENERGY : DDMC_RELEASE]++;
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCLeave(Photon *pphot, MCRandom *pran, int ip)
//! \brief a walker becomes a transport photon where it is, with its comoving energy, an
//!        isotropic direction in the comoving frame

void PhotonPusher::DDMCLeave(Photon *pphot, MCRandom *pran, int ip) {
  MonteCarloBlock *pmcb = pmy_mcb;
  {
    const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
    const Real center[3] = {0.5*(pcoord->x1f(i1) + pcoord->x1f(i1+1)),
                            0.5*(pcoord->x2f(i2) + pcoord->x2f(i2+1)),
                            0.5*(pcoord->x3f(i3) + pcoord->x3f(i3+1))};
    const Real to[3] = {pphot->x1p[ip], pphot->x2p[ip], pphot->x3p[ip]};
    DDMCShiftEnergy(pphot, ip, i3, i2, i1, center, to);
  }
  const Real mu = 2.*pran->uniform() - 1.;
  const Real smu = std::sqrt(std::max(1. - mu*mu, 0.));
  const Real phi = 2.*PI*pran->uniform();
  pphot->k1p[ip] = smu*std::cos(phi);
  pphot->k2p[ip] = smu*std::sin(phi);
  pphot->k3p[ip] = mu;
  pphot->ddmcp[ip] = 0;
  pphot->taup[ip] = -1.;
  pphot->strp[ip] = 0.;
  pphot->nmvp[ip] = 0;
  pphot->acp[ip] = pmcb->AbsorptionOpacity(pmcb, pphot, ip);
  pphot->scp[ip] = pmcb->ScatteringOpacity(pmcb, pphot, ip);
  if (DDMCFrames()) TransformToCoordinate(pmcb, pphot, ip, ip);
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCEmerge(Photon *pphot, MCRandom *pran, int ip, int face,
//!                                   bool advective)
//! \brief the walker leaves the DDMC lattice through face (0..5) of its cell: a transport
//!        photon at a uniform point of that face, a hair inside the cell, moving outward
//!        with mu from W(mu) (emergence = asymptotic) or uniform (isotropic),
//!        unpolarized, with a fresh flight ahead of it.  The crossing is the pusher's
//!        first step, so a mesh boundary is met by its boundary function as usual.
//!        Carried through the face by its fluid (advective), the walker leaves from
//!        where it is on the face, isotropic outward in the comoving frame, and
//!        deposits no flux: the lab moments of the dwell carry the advective flux.

void PhotonPusher::DDMCEmerge(Photon *pphot, MCRandom *pran, int ip, int face,
                              bool advective) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const int axis = face/2;
  const bool up = (face & 1) != 0;
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  // the crossing deposits the flux and force of the leaving side, with the extinction
  // at the crossing's frequency (DDMCLineDepositK)
  if (!advective)
    pmcb->DDMCHopDeposit(pphot->type[ip], i3, i2, i1, axis, up ? 1. : -1.,
                         pphot->wp[ip]*pphot->ep[ip],
                         DDMCDepositExtinction(pphot, ip, i3, i2, i1));
  // position
  Real lo[3] = {pcoord->x1f(i1), pcoord->x2f(i2), pcoord->x3f(i3)};
  Real hi[3] = {pcoord->x1f(i1+1), pcoord->x2f(i2+1), pcoord->x3f(i3+1)};
  Real x[3] = {pphot->x1p[ip], pphot->x2p[ip], pphot->x3p[ip]};
  for (int a=0; a<3; ++a) {
    if (a == axis) {
      x[a] = up ? hi[a] - kFaceNudge*(hi[a] - lo[a])
                : lo[a] + kFaceNudge*(hi[a] - lo[a]);
    } else if (!advective) {
      x[a] = lo[a] + pran->uniform()*(hi[a] - lo[a]);
    }
  }
  pphot->x1p[ip] = x[0];
  pphot->x2p[ip] = x[1];
  pphot->x3p[ip] = x[2];
  {
    const Real center[3] = {0.5*(lo[0] + hi[0]), 0.5*(lo[1] + hi[1]),
                            0.5*(lo[2] + hi[2])};
    DDMCShiftEnergy(pphot, ip, i3, i2, i1, center, x);
  }
  // direction: outward about the face's normal, in the local orthonormal basis of the
  // legacy pushers (the normal is the axis) or in the comoving frame at the photon
  // under the general pusher
  const Real xi = pran->uniform();
  const Real mu = (pmy_mc->ddmc_emergence == DDMC_EMERGE_ASYMPTOTIC && !advective)
                  ? SampleAsymptoticMu(xi) : std::max(xi, 1.e-12);
  Real k[3];
  if (pmy_mc->general_pusher_flag) {
    Real nrm[3];
    DDMCFaceNormal(pphot, ip, axis, nrm);
    DirectionAboutNormal(nrm, axis, up ? 1. : -1., mu, 2.*PI*pran->uniform(), k);
  } else {
    FaceDirection(axis, up ? 1. : -1., mu, 2.*PI*pran->uniform(), k);
  }
  pphot->k1p[ip] = k[0];
  pphot->k2p[ip] = k[1];
  pphot->k3p[ip] = k[2];
  pphot->ddmcp[ip] = 0;
  pphot->taup[ip] = -1.;
  pphot->strp[ip] = 0.;
  pphot->nmvp[ip] = 0;
  // on the frequency lattice the energy is drawn uniformly in the walker's wing bin; a
  // core walker's was drawn at the face choice (DDMCLineCoreDraw)
  if (pmy_mc->ddmc_line != DDMC_LINE_NONE) {
    const int b = pmy_mc->DDMCLineBin(pphot->ep[ip]);
    if (b >= 0 && b != pmy_mc->ddmc_line_nwing + 1)
      pphot->ep[ip] = pmy_mc->DDMCLineDraw(b, pran);
  }
  // the opacities at the comoving energy, which the transform to the lab then shifts
  pphot->acp[ip] = pmcb->AbsorptionOpacity(pmcb, pphot, ip);
  pphot->scp[ip] = pmcb->ScatteringOpacity(pmcb, pphot, ip);
  if (DDMCFrames()) TransformToCoordinate(pmcb, pphot, ip, ip);
  pmcb->nddmc[DDMC_EMERGED]++;
  if (advective) pmcb->nddmc[DDMC_EMERGED_ADVECT]++;
  if (pmcb->ddmc_jump(i3,i2,i1) & (1 << face)) pmcb->nddmc[DDMC_EMERGED_JUMP]++;
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCArrive(Photon *pphot, int ip)
//! \brief a walker that has just come through a block face with its comoving energy
//!        (ddmcp = 2 + face of its new cell after a hop, 8 + face carried by the fluid):
//!        its columns in this cell, and the entering side's deposit after a hop

void PhotonPusher::DDMCArrive(Photon *pphot, int ip) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const bool hop = (pphot->ddmcp[ip] < 8);
  const int face = (pphot->ddmcp[ip] - 2) % 6;
  const int axis = face/2;
  // in through the lower face means moving along +axis
  const Real sign = (face & 1) ? -1. : 1.;
  DDMCSetWalker(pphot, ip, true);
  if (hop && DDMCIsNode(pphot->i3p[ip], pphot->i2p[ip], pphot->i1p[ip], pphot->ep[ip]))
    pmcb->DDMCHopDeposit(pphot->type[ip], pphot->i3p[ip], pphot->i2p[ip],
                         pphot->i1p[ip], axis, sign, pphot->wp[ip]*pphot->ep[ip],
                         DDMCDepositExtinction(pphot, ip, pphot->i3p[ip], pphot->i2p[ip],
                                               pphot->i1p[ip]));
}

//----------------------------------------------------------------------------------------
//! \fn Real PhotonPusher::DDMCDepositExtinction(Photon *pphot, int ip, int i3, int i2,
//!                                              int i1)
//! \brief the extinction that weights a face crossing's force deposit in cell
//!        (i3,i2,i1): the walker's own (scattering plus absorption), or on the frequency
//!        lattice the cell's value at the crossing's frequency, which in the core bin
//!        differs from the node's mean by e^(x^2)

Real PhotonPusher::DDMCDepositExtinction(Photon *pphot, int ip, int i3, int i2, int i1) {
  if (pmy_mc->ddmc_line == DDMC_LINE_NONE) return pphot->scp[ip] + pphot->acp[ip];
  return pmy_mcb->DDMCLineKPhoton(i3, i2, i1, pphot->ep[ip]) + pphot->acp[ip];
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCShiftEnergy(Photon *pphot, int ip, int i3, int i2, int i1,
//!                                        const Real from[3], const Real to[3])
//! \brief under the general pusher in general relativity, the redshift of the walker's
//!        comoving energy over a displacement inside cell (i3,i2,i1), from one point to
//!        another in coordinates: d ln e = -a_i dx^i with the cell's four-acceleration
//!        (montecarlo.hpp).  A walker's energy is referred to its cell's center, so a
//!        conversion carries the photon's energy from where it scattered to the center,
//!        and an emergence or a release carries the walker's from the center to where
//!        the photon is set down; a hop takes the two cells' mean acceleration itself

void PhotonPusher::DDMCShiftEnergy(Photon *pphot, int ip, int i3, int i2, int i1,
                                   const Real from[3], const Real to[3]) {
  if (!(GENERAL_RELATIVITY && pmy_mc->general_pusher_flag && pmy_mc->ddmc_hop_redshift))
    return;
  Real arg = 0.;
  for (int a=0; a<3; ++a)
    arg += pmy_mcb->ddmc_rate(MonteCarloBlock::DDMC_RATE_A + a, i3, i2, i1)
           *(to[a] - from[a]);
  pphot->ep[ip] *= std::exp(-arg);
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCHop(Photon *pphot, MCRandom *pran, int ip, int face)
//! \brief an interior hop through face (0..5): the walker translated by one cell along
//!        the face's axis, keeping its offset from the center (at the center of a cell
//!        it entered as a photon, elsewhere where the drift has carried it, so that a
//!        hop neither advances nor sets back the drift), with its comoving energy
//!        unchanged; a neighbor in the ghost zone means the walker leaves the block,
//!        carrying the face it enters through

void PhotonPusher::DDMCHop(Photon *pphot, MCRandom *pran, int ip, int face) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const int axis = face/2;
  const bool up = (face & 1) != 0;
  const Real sign = up ? 1. : -1.;
  const int type = pphot->type[ip];
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  const int n1 = i1 + ((axis == 0) ? (up ? 1 : -1) : 0);
  const int n2 = i2 + ((axis == 1) ? (up ? 1 : -1) : 0);
  const int n3 = i3 + ((axis == 2) ? (up ? 1 : -1) : 0);
  pmcb->DDMCHopDeposit(type, i3, i2, i1, axis, sign, pphot->wp[ip]*pphot->ep[ip],
                       DDMCDepositExtinction(pphot, ip, i3, i2, i1));
  if (GENERAL_RELATIVITY && pmy_mc->general_pusher_flag && pmy_mc->ddmc_hop_redshift) {
    // the acceleration term of the comoving-frame energy equation over the hop,
    // d ln e = -a_i dx^i from center to center, a_i the mean of the two cells' values
    // (montecarlo.hpp); the ghost's value is in the table too
    const Real xc = (axis == 0) ? 0.5*(pcoord->x1f(i1) + pcoord->x1f(i1+1))
                    : (axis == 1) ? 0.5*(pcoord->x2f(i2) + pcoord->x2f(i2+1))
                                  : 0.5*(pcoord->x3f(i3) + pcoord->x3f(i3+1));
    const Real xn = (axis == 0) ? 0.5*(pcoord->x1f(n1) + pcoord->x1f(n1+1))
                    : (axis == 1) ? 0.5*(pcoord->x2f(n2) + pcoord->x2f(n2+1))
                                  : 0.5*(pcoord->x3f(n3) + pcoord->x3f(n3+1));
    const Real amid = 0.5*(pmcb->ddmc_rate(MonteCarloBlock::DDMC_RATE_A + axis,
                                           i3, i2, i1)
                           + pmcb->ddmc_rate(MonteCarloBlock::DDMC_RATE_A + axis,
                                             n3, n2, n1));
    pphot->ep[ip] *= std::exp(-amid*(xn - xc));
  }
  const bool ghost = (n1 < pmcb->is || n1 > pmcb->ie || n2 < pmcb->js || n2 > pmcb->je
                      || n3 < pmcb->ks || n3 > pmcb->ke);
  // the same fraction of the width from the lower face in the neighbor
  if (axis == 0) {
    const Real f = (pphot->x1p[ip] - pcoord->x1f(i1))
                   /(pcoord->x1f(i1+1) - pcoord->x1f(i1));
    pphot->x1p[ip] = pcoord->x1f(n1) + f*(pcoord->x1f(n1+1) - pcoord->x1f(n1));
  } else if (axis == 1) {
    const Real f = (pphot->x2p[ip] - pcoord->x2f(i2))
                   /(pcoord->x2f(i2+1) - pcoord->x2f(i2));
    pphot->x2p[ip] = pcoord->x2f(n2) + f*(pcoord->x2f(n2+1) - pcoord->x2f(n2));
  } else {
    const Real f = (pphot->x3p[ip] - pcoord->x3f(i3))
                   /(pcoord->x3f(i3+1) - pcoord->x3f(i3));
    pphot->x3p[ip] = pcoord->x3f(n3) + f*(pcoord->x3f(n3+1) - pcoord->x3f(n3));
  }
  pmcb->nddmc[DDMC_HOP]++;
  pmcb->lb_nstep++;
  if (!ghost) {
    pphot->i1p[ip] = n1;
    pphot->i2p[ip] = n2;
    pphot->i3p[ip] = n3;
    DDMCSetWalker(pphot, ip, true);
    pmcb->DDMCHopDeposit(type, n3, n2, n1, axis, sign, pphot->wp[ip]*pphot->ep[ip],
                         DDMCDepositExtinction(pphot, ip, n3, n2, n1));
    return;
  }
  // photon sample leaves the block through this face
  pphot->ddmcp[ip] = 2 + 2*axis + (up ? 0 : 1);
  pmcb->nddmc[DDMC_HOP_BLOCK]++;
  UpdateZone(pphot, ip);
  if (pphot->statp[ip] == EVOLVING) {
    // the face was not a block face after all; BuildDDMCRates should have made it a
    // boundary face
    pphot->PrintPhoton("Warning: walker hopped out of its block through a "
                       "face that is not a block face, destroyed", ip);
    pphot->statp[ip] = DESTROYED;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCAdvect(Photon *pphot, MCRandom *pran, int ip, int face)
//! \brief The advected walker has reached a face of its cell: into a diffusion
//!        neighbor it crosses with its energy unchanged and nothing deposited.
//!        It is placed  inside the neighbor (at the neighbor's center along
//!        the axis when that cell's flow opposes the crossing, so that a converging flow
//!        does not shuttle it across the face). Through any other face it emerges.

void PhotonPusher::DDMCAdvect(Photon *pphot, MCRandom *pran, int ip, int face) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const int axis = face/2;
  const bool up = (face & 1) != 0;
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  const int n1 = i1 + ((axis == 0) ? (up ? 1 : -1) : 0);
  const int n2 = i2 + ((axis == 1) ? (up ? 1 : -1) : 0);
  const int n3 = i3 + ((axis == 2) ? (up ? 1 : -1) : 0);
  // a core walker carries the node's flat population: its frequency uniform in the node
  if (pmy_mc->ddmc_line != DDMC_LINE_NONE
      && pmy_mc->DDMCLineBin(pphot->ep[ip]) == pmy_mc->ddmc_line_nwing + 1)
    pphot->ep[ip] = DDMCLineCoreDraw(pphot, pran, ip, -1);
  if (!DDMCIsNode(n3, n2, n1, pphot->ep[ip])) {
    DDMCEmerge(pphot, pran, ip, face, true);
    return;
  }
  const Real lo = (axis == 0) ? pcoord->x1f(n1)
                  : (axis == 1) ? pcoord->x2f(n2) : pcoord->x3f(n3);
  const Real hi = (axis == 0) ? pcoord->x1f(n1+1) : (axis == 1) ? pcoord->x2f(n2+1)
                                                  : pcoord->x3f(n3+1);
  const Real gb_n = pmcb->DDMCCellGammaBeta(n3, n2, n1, axis);
  const bool opposes = up ? (gb_n < 0.) : (gb_n > 0.);
  Real x;
  if (opposes) x = 0.5*(lo + hi);
  else x = up ? lo + kFaceNudge*(hi - lo) : hi - kFaceNudge*(hi - lo);
  if (axis == 0) pphot->x1p[ip] = x;
  else if (axis == 1) pphot->x2p[ip] = x;
  else pphot->x3p[ip] = x;
  const bool ghost = (n1 < pmcb->is || n1 > pmcb->ie || n2 < pmcb->js || n2 > pmcb->je
                      || n3 < pmcb->ks || n3 > pmcb->ke);
  pmcb->nddmc[DDMC_ADVECT]++;
  pmcb->lb_nstep++;
  if (!ghost) {
    pphot->i1p[ip] = n1;
    pphot->i2p[ip] = n2;
    pphot->i3p[ip] = n3;
    DDMCSetWalker(pphot, ip, true);
    return;
  }
  // out of the block, owed no deposit on arrival
  pphot->ddmcp[ip] = 8 + 2*axis + (up ? 0 : 1);
  pmcb->nddmc[DDMC_HOP_BLOCK]++;
  UpdateZone(pphot, ip);
  if (pphot->statp[ip] == EVOLVING) {
    pphot->PrintPhoton("Warning: walker carried out of its block through a face that "
                       "is not a block face, destroyed", ip);
    pphot->statp[ip] = DESTROYED;
  }
}

//----------------------------------------------------------------------------------------
//! \fn Real PhotonPusher::DDMCNeighborExtinction(Photon *pphot, int ip, int n3, int n2,
//!                                                int n1)
//! \brief the total extinction at the photon's energy in cell (n3,n2,n1), scattering
//!        (Thomson, or the thermally averaged Klein-Nishina value under Compton) plus
//!        absorption, in cm^-1 comoving; the opacity functions read the photon's cell,
//!        so the indices are lent to them

Real PhotonPusher::DDMCNeighborExtinction(Photon *pphot, int ip, int n3, int n2,
                                           int n1, bool photon) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  pphot->i1p[ip] = n1;
  pphot->i2p[ip] = n2;
  pphot->i3p[ip] = n3;
  const Real kabs = pmcb->AbsorptionOpacity(pmcb, pphot, ip);
  const Real ksc = (pmy_mc->ddmc_line == DDMC_LINE_NONE)
                   ? pmcb->ScatteringOpacity(pmcb, pphot, ip)
                   : photon ? pmcb->DDMCLineKPhoton(n3, n2, n1, pphot->ep[ip])
                            : pmcb->DDMCLineK(n3, n2, n1, pphot->ep[ip]);
  pphot->i1p[ip] = i1;
  pphot->i2p[ip] = i2;
  pphot->i3p[ip] = i3;
  return ksc + kabs;
}

//----------------------------------------------------------------------------------------
//! \fn bool PhotonPusher::DDMCComptonCell(int i3, int i2, int i1, Real &theta, Real &kT,
//!                                        Real &nsig, Real &lam)
//! \brief Compton: the parameters of the Kompaneets description in cell (i3,i2,i1),
//!        theta = kT / m_e c^2, kT, n_e sigma_T per comoving cm and the free-free
//!        parameter lam of the table (zero without free-free absorption), formed as
//!        MRWStep forms them.  False when the cell has no such description (theta above
//!        0.03, or no electrons), which BuildDDMCRates keeps off the DDMC lattice anyway

bool PhotonPusher::DDMCComptonCell(int i3, int i2, int i1, Real &theta, Real &kT,
                                   Real &nsig, Real &lam) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const Real T = pmcb->tgas(i3,i2,i1);
  kT = MCConstants::kb_cgs*T;
  theta = MCConstants::kmec2*T;
  nsig = pmcb->species(0,i3,i2,i1)*MCConstants::sigmat;
  lam = 0.;
  if (pmcb->absorption_opac == ABSFF && nsig > 0. && theta > 0.) {
    const Real nu1 = kT/MCConstants::h_cgs;
    const Real alpha1 = pmcb->ff_cell(0,i3,i2,i1)*(1. - std::exp(-1.))/(nu1*nu1*nu1);
    lam = alpha1/(nsig*theta);
  }
  return theta > 0. && theta <= 0.03 && nsig > 0.;
}

//----------------------------------------------------------------------------------------
//! \fn bool PhotonPusher::DDMCComptonOK(Real e, int i3, int i2, int i1)
//! \brief Compton: whether a photon of comoving energy e can be a walker in cell
//!        (i3,i2,i1): the cell has a Kompaneets description, x = e / kT lies in the
//!        table and the free-free sink is weak enough.  Unlike MRWStep there is no
//!        bound on x theta: an energy at which walkers are released and transport
//!        photons are not converted is a boundary in energy between dwells that stand
//!        for many scatterings and single scatterings, and the uneven steps across it
//!        deplete the walkers' side; the bound has to sit far out in the Wien tail,
//!        which the table's x range does for the cells theta <= 0.03 admits.  Always
//!        true under gray scattering

bool PhotonPusher::DDMCComptonOK(Real e, int i3, int i2, int i1) {
  if (pmy_mc->scattering_meth != SCATCOMP) return true;
  Real theta, kT, nsig, lam;
  if (!DDMCComptonCell(i3, i2, i1, theta, kT, nsig, lam)) return false;
  const KompaneetsTable *kg = pmy_mc->kgreens;
  const Real xi = e/kT;
  return xi >= kg->XiMin() && xi <= kg->XiMax()
         && theta*lam*KompaneetsTable::FreeFreeShape(xi) <= 0.1;
}

//----------------------------------------------------------------------------------------
//! \fn bool PhotonPusher::DDMCAlbedoOK(Photon *pphot, int ip, int i3, int i2, int i1)
//! \brief whether the photon's single-scattering albedo at its energy in cell
//!        (i3,i2,i1), scattering over scattering plus absorption, reaches <ddmc>
//!        albedo_min.  The diffusion closure describes a photon only after several
//!        scatterings; one absorbed before its first scattering streams, and as a
//!        walker it would have to diffuse out of a cell it leaves directly as a photon.
//!        Always true with the floor off.  The opacity functions read the photon's
//!        cell, so the indices are lent to them

bool PhotonPusher::DDMCAlbedoOK(Photon *pphot, int ip, int i3, int i2, int i1) {
  if (!(pmy_mc->ddmc_albedo_min > 0.)) return true;
  MonteCarloBlock *pmcb = pmy_mcb;
  const int j1 = pphot->i1p[ip], j2 = pphot->i2p[ip], j3 = pphot->i3p[ip];
  pphot->i1p[ip] = i1;
  pphot->i2p[ip] = i2;
  pphot->i3p[ip] = i3;
  const Real kabs = pmcb->AbsorptionOpacity(pmcb, pphot, ip);
  const Real ksc = pmcb->ScatteringOpacity(pmcb, pphot, ip);
  pphot->i1p[ip] = j1;
  pphot->i2p[ip] = j2;
  pphot->i3p[ip] = j3;
  return ksc > 0. && ksc >= pmy_mc->ddmc_albedo_min*(ksc + kabs);
}

//----------------------------------------------------------------------------------------
//! \fn Real PhotonPusher::DDMCRates(Photon *pphot, int ip, Real rate[6])
//! \brief Six face leakage rates of the walker's cell and their sum.  The table
//!        holds them for pure Thomson scattering; a walker that is absorbed as well, or
//!        whose scattering opacity is not the Thomson one (Klein-Nishina under
//!        Compton), diffuses with the total extinction at its energy, so its rates are
//!        formed here from that extinction in its cell and in each neighboring
//!        diffusion cell (the formulas of BuildDDMCRates)

Real PhotonPusher::DDMCRates(Photon *pphot, int ip, Real rate[6]) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  const Real chi_thomson = pmcb->species(0,i3,i2,i1)*MCConstants::sigmat;
  if (pmy_mc->ddmc_line == DDMC_LINE_NONE && !(pphot->acp[ip] > 0.)
      && std::abs(pphot->scp[ip] - chi_thomson) <= 1.e-12*chi_thomson) {
    for (int f=0; f<6; ++f) rate[f] = pmcb->ddmc_rate(f, i3, i2, i1);
    return pmcb->ddmc_rate(MonteCarloBlock::DDMC_RATE_TOT, i3, i2, i1);
  }
  // a core walker of the frequency lattice: the rates averaged over its node
  if (pmy_mc->ddmc_line != DDMC_LINE_NONE
      && pmy_mc->DDMCLineBin(pphot->ep[ip]) == pmy_mc->ddmc_line_nwing + 1)
    return DDMCLineCoreRates(pphot, ip, rate);
  const Real chi_c = pphot->scp[ip] + pphot->acp[ip];
  Real G[6];
  pmcb->DDMCFaceFactors(i3, i2, i1, G);
  Real total = 0.;
  const int wslot = pmy_mc->general_pusher_flag ? MonteCarloBlock::DDMC_RATE_WF
                                                : MonteCarloBlock::DDMC_RATE_W;
  for (int axis=0; axis<3; ++axis) {
    const Real wc = pmcb->ddmc_rate(wslot + axis, i3, i2, i1);
    for (int side=0; side<2; ++side) {
      const int f = 2*axis + side;
      if (pmcb->ddmc_rate(f, i3, i2, i1) <= 0.) {
        rate[f] = 0.;  // a direction the mesh does not resolve
        continue;
      }
      const int n1 = i1 + ((axis == 0) ? (side ? 1 : -1) : 0);
      const int n2 = i2 + ((axis == 1) ? (side ? 1 : -1) : 0);
      const int n3 = i3 + ((axis == 2) ? (side ? 1 : -1) : 0);
      if (DDMCIsNode(n3, n2, n1, pphot->ep[ip])) {
        Real Wn[3];
        pmcb->DDMCCellWidths(n3, n2, n1, Wn);
        const Real chi_n = DDMCNeighborExtinction(pphot, ip, n3, n2, n1);
        rate[f] = 2./(3.*wc*(chi_c*wc + chi_n*Wn[axis]*pmcb->l_cgs));
      } else {
        rate[f] = 2./(3.*wc*(chi_c*wc + 2.*kLambda));
      }
      rate[f] *= G[f];
      total += rate[f];
    }
  }
  return total;
}

//----------------------------------------------------------------------------------------
//! \fn void PhotonPusher::DDMCWalk(Photon *pphot, MCRandom *pran, int ip)
//! \brief the walk: dwell, deposit, hop, until it emerges as a transport
//!        photon, leaves the block, is absorbed, or runs out of the cycle's budget

void PhotonPusher::DDMCWalk(Photon *pphot, MCRandom *pran, int ip) {
  MonteCarloBlock *pmcb = pmy_mcb;
  const Real l_cgs = pmcb->l_cgs;
  const Real c_code = MCConstants::c_cgs/pmcb->vel_cgs;
  const int type = pphot->type[ip];
  const enum AbsorptionMethodFlag absm = pmy_mc->absorption_method[type];
  const bool compton = (pmy_mc->scattering_meth == SCATCOMP);
  const bool line = (pmy_mc->ddmc_line != DDMC_LINE_NONE);

  if (pphot->ddmcp[ip] >= 2) DDMCArrive(pphot, ip);

  while (pphot->statp[ip] == EVOLVING && pphot->ddmcp[ip] == 1) {
    const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
    if (!DDMCIsNode(i3, i2, i1, pphot->ep[ip])) {
      DDMCRelease(pphot, pran, ip);
      break;
    }
    // a hop or a dwell has brought the walker to a cell or an energy at which its
    // albedo is below the floor
    if (!DDMCAlbedoOK(pphot, ip, i3, i2, i1)) {
      DDMCLeave(pphot, pran, ip);
      pmcb->nddmc[DDMC_RELEASE_ALBEDO]++;
      break;
    }
    Real rate[8];
    Real ktot = DDMCRates(pphot, ip, rate);
    if (line) ktot += DDMCLineRates(pphot, ip, rate + 6);
    if (!(ktot > 0.)) {
      DDMCRelease(pphot, pran, ip);
      break;
    }
    // the fluid's velocity for the drift and the time
    Real beta[3] = {0., 0., 0.};
    Real gam = 1.;
    const bool moving = pmcb->DDMCCellVelocity(i3, i2, i1, beta, gam);
    // the walker is carried with its fluid, whose gamma beta along each axis varies
    // linearly across the cell between the neighbors' values (a lab displacement
    // gamma beta c t per comoving path c t): the comoving path at which the drift
    // reaches a face of the cell, and that face
    Real ct_drift = HUGE_NUMBER;
    int face_drift = -1;
    Real u[3] = {0., 0., 0.}, grad[3] = {0., 0., 0.}, half[3] = {0., 0., 0.};
    // cm of path per unit of coordinate along each axis, times l_cgs: 1 in Cartesian;
    // in flat spherical polar r along theta and r sin(theta) along phi, at the cell's
    // center; in general relativity the drift is the four-velocity's coordinate
    // component, per unit of coordinate, so 1 on every axis
    Real scale[3] = {l_cgs, l_cgs, l_cgs};
    bool pole[2] = {false, false};
    if (moving) {
      const Real x[3] = {pphot->x1p[ip], pphot->x2p[ip], pphot->x3p[ip]};
      const Real lo[3] = {pcoord->x1f(i1), pcoord->x2f(i2), pcoord->x3f(i3)};
      const Real hi[3] = {pcoord->x1f(i1+1), pcoord->x2f(i2+1), pcoord->x3f(i3+1)};
      if (!GENERAL_RELATIVITY && pmcb->topology == MCTOPO_SPHERICAL) {
        const Real rc = 0.5*(lo[0] + hi[0]);
        scale[1] *= rc;
        scale[2] *= rc*std::sin(0.5*(lo[1] + hi[1]));
      }
      for (int a=0; a<3; ++a) {
        if ((a == 1 && pmcb->nx2 == 1) || (a == 2 && pmcb->nx3 == 1)) continue;
        half[a] = 0.5*(hi[a] - lo[a])*scale[a];
        u[a] = (x[a] - 0.5*(lo[a] + hi[a]))*scale[a];
        const int di = (a == 0) ? 1 : 0, dj = (a == 1) ? 1 : 0, dk = (a == 2) ? 1 : 0;
        grad[a] = (pmcb->DDMCCellGammaBeta(i3+dk, i2+dj, i1+di, a)
                   - pmcb->DDMCCellGammaBeta(i3-dk, i2-dj, i1-di, a))/(4.*half[a]);
        const Real gb = gam*beta[a];
        const Real w0 = gb + grad[a]*u[a];
        if (w0 == 0.) continue;
        // a drift toward a theta face on the polar axis stops a hair inside it
        if (a == 1 && pmcb->DDMCPoleFace(i2, (w0 > 0.) ? 1 : 0)) {
          pole[(w0 > 0.) ? 1 : 0] = true;
          continue;
        }
        const Real d = DriftTime(gb, grad[a], u[a], (w0 > 0.) ? half[a] : -half[a]);
        if (d < ct_drift) {
          ct_drift = std::max(d, 0.);
          face_drift = 2*a + ((w0 > 0.) ? 1 : 0);
        }
      }
    }
    // the dwell: comoving path c t, capped by the cycle's remaining lab time and by
    // the drift reaching a face
    Real ct_b = HUGE_NUMBER;
    if (pphot->dtp[ip] < 0.5*HUGE_NUMBER) ct_b = pphot->dtp[ip]*c_code*l_cgs/gam;
    Real ct = -std::log(std::max(1. - pran->uniform(), 1.e-300))/ktot;
    bool stop = false, advect = false;
    if (ct >= ct_b) {
      ct = std::max(ct_b, 0.);
      stop = true;
    }
    if (ct >= ct_drift) {
      ct = ct_drift;
      stop = false;
      advect = true;
    }
    // energy and survival over the dwell.  Compton: the energy from the Kompaneets
    // Green's function at y = theta times the scatterings the dwell stands for (the
    // walker's scattering opacity, Klein-Nishina averaged, times c t), in chunks of the
    // table's y range (the process is Markov in y at fixed theta), the free-free
    // survival from the same table and any other absorption as exp(-kappa c t); gray:
    // the energy unchanged and the survival exp(-kappa c t)
    const Real w0 = pphot->wp[ip], e0 = pphot->ep[ip];
    Real surv = 1.;
    Real nscat = pphot->scp[ip]*ct;  // the scatterings the dwell stands for
    if (compton) {
      Real theta, kT, nsig, lam;
      DDMCComptonCell(i3, i2, i1, theta, kT, nsig, lam);
      const KompaneetsTable *kg = pmy_mc->kgreens;
      Real xi = e0/kT;
      Real yleft = theta*nscat;
      // the table's free-free parameter is per Thomson y; rescaled to the walker's y
      const Real lam_w = (nscat > 0.) ? lam*nsig*ct/nscat : lam;
      while (yleft > 0.) {
        const Real y = std::min(yleft, kg->YMax());
        surv *= kg->Survival(xi, y, lam_w);
        xi = kg->Quantile(xi, y, lam_w, pran->uniform());
        yleft -= y;
      }
      pphot->ep[ip] = xi*kT;
      if (pmcb->absorption_opac != ABSFF && pphot->acp[ip] > 0.)
        surv *= std::exp(-pphot->acp[ip]*ct);
    } else if (pphot->acp[ip] > 0.) {
      surv = std::exp(-pphot->acp[ip]*ct);
    }
    // work done on the fluid by isotropic radiation over the dwell, through the
    // divergence of the velocity (an expanding fluid cools the radiation)
    if (moving) {
      const Real div = pmcb->ddmc_rate(MonteCarloBlock::DDMC_RATE_DIV, i3, i2, i1);
      // not in the core bin of a frequency lattice: a core scattering draws the
      // frequency afresh, so no shift accumulates between the scatterings of a dwell
      const bool core = line
                        && pmy_mc->DDMCLineBin(e0) == pmy_mc->ddmc_line_nwing + 1;
      if (div != 0. && !core) pphot->ep[ip] *= std::exp(-ct*div/3.);
    }
    // On a frequency lattice this shift can carry the walker over a bin edge
    int bin_new = -1;
    bool bin_changed = false;
    if (line && moving) {
      bin_new = pmy_mc->DDMCLineBin(pphot->ep[ip]);
      bin_changed = (bin_new != pmy_mc->DDMCLineBin(e0));
    }
    // the fraction of the dwell the walker is present in expectation: the mean weight
    // along it for the time-spent estimator, and the scatterings it represents
    const Real tau_abs = (surv < 1.) ? -std::log(std::max(surv, 1.e-300)) : 0.;
    const Real fsurv = (tau_abs > 1.e-6) ? (1. - surv)/tau_abs : 1.;
    if (pmcb->call_moments) {
      // the dwell's isotropic field, seen by the normal observer
      Real bt[3] = {0., 0., 0.};
      Real gt = 1.;
      pmcb->DDMCCellTetradVelocity(i3, i2, i1, bt, gt);
      pphot->wp[ip] = w0*fsurv;
      pmcb->UpdateMomentsMRW(pphot, ct, 0.5*(e0 + pphot->ep[ip]), bt, gt, ip);
      pphot->wp[ip] = w0;
    }
    if (absm == ABSPROB) {
      if (pran->uniform() > surv) {
        pphot->wp[ip] = 0.;
        pphot->statp[ip] = ABSORBED;
      }
    } else {
      pphot->wp[ip] *= surv;
      if (pphot->wp[ip] <= pmcb->minweight) pmcb->RouletteOrAbsorb(pphot, ip);
    }
    if (pmcb->call_srcterms && pphot->wp[ip]*pphot->ep[ip] != w0*e0)
      pmcb->UpdateSourceTerms(pphot, e0, w0, 0., 0., 0., ip);
    // time (lab) and position (carried by the fluid), the scatterings the dwell stands
    // for, and what a user hook reads
    const Real dlab = gam*ct/l_cgs;
    pphot->x0p[ip] += dlab;
    pphot->dtp[ip] -= dlab/c_code;
    if (moving) {
      Real du[3];
      for (int a=0; a<3; ++a) {
        du[a] = (half[a] > 0.) ? DriftMove(gam*beta[a], grad[a], u[a], ct) - u[a] : 0.;
        // the drift is confined to the cell; an advective crossing sets the coordinate
        Real lim_hi = half[a] - u[a], lim_lo = -half[a] - u[a];
        if (a == 1 && pole[1]) lim_hi -= 2.*kFaceNudge*half[a];
        if (a == 1 && pole[0]) lim_lo += 2.*kFaceNudge*half[a];
        du[a] = std::max(std::min(du[a], lim_hi), lim_lo);
      }
      pphot->x1p[ip] += du[0]/scale[0];
      pphot->x2p[ip] += du[1]/scale[1];
      pphot->x3p[ip] += du[2]/scale[2];
    }
    // A dwell deep in a resonance line can stand for more scatterings than the column
    // holds
    const Real nsc_new = pphot->nscp[ip] + std::round(nscat*fsurv);
    pphot->nscp[ip] = static_cast<int>(std::min(static_cast<Real>(INT_MAX), nsc_new));
    pmcb->nddmc_scat += nscat*fsurv;
    pmcb->nddmc[DDMC_DWELL]++;
    pmcb->lb_nstep++;
    dl = dlab;
    if (UserWorkInMove != NULL) UserWorkInMove(pmcb, pphot, this, ip);
    if (pphot->statp[ip] != EVOLVING) break;
    if (bin_changed) {
      if (pmcb->DDMCLineNode(i3, i2, i1, pphot->ep[ip])) {
        pphot->scp[ip] = pmcb->DDMCLineK(i3, i2, i1, pphot->ep[ip]);
        pmcb->nddmc[DDMC_HOP]++;
        pmcb->nddmc[DDMC_HOP_FREQ]++;
      } else {
        DDMCLineEmerge(pphot, pran, ip, bin_new, false);
        break;
      }
    }
    if (compton) {
      // the opacities at the new energy; a walker whose energy left the table's
      // description goes back to transport
      pphot->acp[ip] = pmcb->AbsorptionOpacity(pmcb, pphot, ip);
      pphot->scp[ip] = pmcb->ScatteringOpacity(pmcb, pphot, ip);
      if (!DDMCComptonOK(pphot->ep[ip], i3, i2, i1)) {
        DDMCRelease(pphot, pran, ip, true);
        break;
      }
    }
    if (stop) {
      pmcb->nddmc[DDMC_STOP]++;
      break;
    }
    if (advect) {
      DDMCAdvect(pphot, pran, ip, face_drift);
      continue;
    }
    // the face, in proportion to the rates: six spatial, and on the frequency lattice
    // the two frequency faces after them
    const int nface = line ? 8 : 6;
    Real v = pran->uniform()*ktot;
    int face = 0;
    while (face < nface - 1 && v >= rate[face]) {
      v -= rate[face];
      ++face;
    }
    if (face >= 6) {
      DDMCLineHop(pphot, pran, ip, face - 6);
      continue;
    }
    const int axis = face/2;
    const bool up = (face & 1) != 0;
    const int n1 = i1 + ((axis == 0) ? (up ? 1 : -1) : 0);
    const int n2 = i2 + ((axis == 1) ? (up ? 1 : -1) : 0);
    const int n3 = i3 + ((axis == 2) ? (up ? 1 : -1) : 0);
    // a core walker crosses at a frequency drawn in proportion to the face's
    // per-frequency rate, which then decides whether the cell beyond holds it
    if (line && pmy_mc->DDMCLineBin(pphot->ep[ip]) == pmy_mc->ddmc_line_nwing + 1)
      pphot->ep[ip] = DDMCLineCoreDraw(pphot, pran, ip, face);
    if (DDMCIsNode(n3, n2, n1, pphot->ep[ip])) {
      DDMCHop(pphot, pran, ip, face);
    } else {
      DDMCEmerge(pphot, pran, ip, face);
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn bool PhotonPusher::DDMCBeforeFlight(Photon *pphot, MCRandom *pran, int ip,
//!                                         bool first)
//! \brief the DDMC lattice's turn before a transport flight.  On the first pass of a Move
//!        call a transport photon starting a fresh flight after a scattering in a
//!        diffusion cell is converted; a walker then walks.  Returns true when the
//!        caller should fly the photon: it is a transport photon and evolving.

bool PhotonPusher::DDMCBeforeFlight(Photon *pphot, MCRandom *pran, int ip, bool first) {
  if (pphot->statp[ip] != EVOLVING) return false;
  // A photon that has just scattered in a diffusion cell is converted; one just emitted
  // there flies its first flight first, so that a photon born in the top layer of the
  // DDMC lattice can escape directly from the position it was born at instead of from
  // the cell's center
  if (first && pphot->ddmcp[ip] == 0 && pphot->taup[ip] < 0. && pphot->nscp[ip] > 0
      && DDMCIsNode(pphot->i3p[ip], pphot->i2p[ip], pphot->i1p[ip],
                    DDMCComovingEnergy(pphot, ip))) {
    if (!DDMCComptonOK(pphot->ep[ip], pphot->i3p[ip], pphot->i2p[ip], pphot->i1p[ip]))
      pmy_mcb->nddmc[DDMC_DECLINE]++;
    else if (!DDMCAlbedoOK(pphot, ip, pphot->i3p[ip], pphot->i2p[ip], pphot->i1p[ip]))
      pmy_mcb->nddmc[DDMC_DECLINE_ALBEDO]++;
    else
      DDMCConvert(pphot, ip);
  }
  if (pphot->ddmcp[ip] != 0) DDMCWalk(pphot, pran, ip);
  return pphot->statp[ip] == EVOLVING && pphot->ddmcp[ip] == 0;
}

//----------------------------------------------------------------------------------------
//! \fn bool PhotonPusher::DDMCFaceTest(Photon *pphot, MCRandom *pran, int ip, int face,
//!                                     const bool ascend[3])
//! \brief a transport photon at a face of its cell, about to cross: when the cell beyond
//!        is a diffusion cell the photon is converted with the probability of the
//!        asymptotic boundary condition, P(mu) = 4 (1 + 3 mu / 2) / (3 chi Delta + 6
//!        lambda), or else sent back into its cell with an isotropic inward direction,
//!        keeping its flight.  Returns true when it did either (the caller does not
//!        cross), false when the face is not an interface.  A crossing through an edge
//!        or corner (face codes 3 to 6) is left alone; the loop-start conversion
//!        catches the photon at its next scattering.

bool PhotonPusher::DDMCFaceTest(Photon *pphot, MCRandom *pran, int ip, int face,
                                const bool ascend[3]) {
  if (face < 0 || face > 2) return false;
  MonteCarloBlock *pmcb = pmy_mcb;
  const int axis = face;
  // a face of a direction the mesh does not resolve (one cell, periodic or reflecting)
  // is no interface: the medium beyond it is the same cell
  if ((axis == 1 && pmcb->nx2 == 1) || (axis == 2 && pmcb->nx3 == 1)) return false;
  const bool up = ascend[axis];
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  const int n1 = i1 + ((axis == 0) ? (up ? 1 : -1) : 0);
  const int n2 = i2 + ((axis == 1) ? (up ? 1 : -1) : 0);
  const int n3 = i3 + ((axis == 2) ? (up ? 1 : -1) : 0);
  // a theta face on the polar axis is no interface either: the pusher carries the
  // photon across the axis
  if (axis == 1 && pmcb->DDMCPoleFace(i2, up ? 1 : 0)) return false;
  // no bin of the cell beyond is a node (the photon's own bin is tested in the
  // diffusion cell's frame below)
  if (pmcb->ddmc_cell(n3,n2,n1) == 0) return false;
  if (!DDMCComptonOK(pphot->ep[ip], n3, n2, n1)) {
    pmcb->nddmc[DDMC_DECLINE]++;  // crosses as a transport photon
    return false;
  }
  if (!DDMCAlbedoOK(pphot, ip, n3, n2, n1)) {
    pmcb->nddmc[DDMC_DECLINE_ALBEDO]++;
    return false;
  }

  // the boundary condition is in the frame of the diffusion cell: the photon's
  // direction and energy are taken there (the indices lent for the transform), and
  // stay there until it is converted or sent back
  const bool frames = DDMCFrames();
  const bool general = pmy_mc->general_pusher_flag;
  // the face's normal in that frame, toward the diffusion cell when sign is applied;
  // the axis under the legacy pushers
  Real nrm[3] = {0., 0., 0.};
  nrm[axis] = 1.;
  if (frames) {
    pphot->i1p[ip] = n1;
    pphot->i2p[ip] = n2;
    pphot->i3p[ip] = n3;
    TransformToComoving(pmcb, pphot, ip, ip);
    if (general) DDMCFaceNormal(pphot, ip, axis, nrm);
    pphot->i1p[ip] = i1;
    pphot->i2p[ip] = i2;
    pphot->i3p[ip] = i3;
  }
  if (pmy_mc->ddmc_line != DDMC_LINE_NONE
      && !pmcb->DDMCLineNode(n3, n2, n1, pphot->ep[ip])) {
    // the photon's bin is not a node of the cell beyond: it crosses as a transport photon
    if (frames) {
      pphot->i1p[ip] = n1;
      pphot->i2p[ip] = n2;
      pphot->i3p[ip] = n3;
      TransformToCoordinate(pmcb, pphot, ip, ip);
      pphot->i1p[ip] = i1;
      pphot->i2p[ip] = i2;
      pphot->i3p[ip] = i3;
    }
    return false;
  }
  Real k[3] = {pphot->k1p[ip], pphot->k2p[ip], pphot->k3p[ip]};
  const Real knorm = std::sqrt(SQR(k[0]) + SQR(k[1]) + SQR(k[2]));
  const Real kn = k[0]*nrm[0] + k[1]*nrm[1] + k[2]*nrm[2];
  const Real mu = (knorm > 0.) ? std::abs(kn)/knorm : 1.;
  // the cell beyond, with its absorption at the photon's (comoving) energy and, on the
  // frequency lattice, the extinction at its own frequency
  const Real chi_n = DDMCNeighborExtinction(pphot, ip, n3, n2, n1, true);
  Real Wn[3];
  pmcb->DDMCCellWidths(n3, n2, n1, Wn);
  // the W-weighted incident intensity of the boundary condition is a mean over the
  // sphere while the incident flux is over the hemisphere, hence the 4
  Real prob = 4.*(1. + 1.5*mu)/(3.*chi_n*Wn[axis]*pmcb->l_cgs + 6.*kLambda);
  if (prob > 1.) {
    prob = 1.;
    pmcb->nddmc[DDMC_PCLAMP]++;
  }
  const Real sign = up ? 1. : -1.;
  if (pran->uniform() < prob) {
    pmcb->nddmc[DDMC_CONVERT_FACE]++;
    const bool ghost = (n1 < pmcb->is || n1 > pmcb->ie || n2 < pmcb->js || n2 > pmcb->je
                        || n3 < pmcb->ks || n3 > pmcb->ke);
    {
      // the comoving energy is the photon's at the face; the walker's is referred to
      // the neighbor's center
      const Real from[3] = {pphot->x1p[ip], pphot->x2p[ip], pphot->x3p[ip]};
      const Real center[3] = {0.5*(pcoord->x1f(n1) + pcoord->x1f(n1+1)),
                              0.5*(pcoord->x2f(n2) + pcoord->x2f(n2+1)),
                              0.5*(pcoord->x3f(n3) + pcoord->x3f(n3+1))};
      DDMCShiftEnergy(pphot, ip, n3, n2, n1, from, center);
    }
    DDMCPlaceAtCenter(pphot, ip, n3, n2, n1);
    if (IsPolarized(pmy_mc->polarized)) {
      pphot->sqp[ip] = 0.;
      pphot->sup[ip] = 0.;
      pphot->svp[ip] = 0.;
    }
    if (!ghost) {
      pphot->i1p[ip] = n1;
      pphot->i2p[ip] = n2;
      pphot->i3p[ip] = n3;
      DDMCSetWalker(pphot, ip, true);
      pmcb->DDMCHopDeposit(pphot->type[ip], n3, n2, n1, axis, sign,
                           pphot->wp[ip]*pphot->ep[ip],
                           DDMCDepositExtinction(pphot, ip, n3, n2, n1));
      return true;
    }
    // into the neighbor block as a walker owed its entering deposit there, with its
    // energy in that cell's frame already, as every walker that crosses a block face
    // carries the comoving energy
    pphot->i1p[ip] = n1;
    pphot->i2p[ip] = n2;
    pphot->i3p[ip] = n3;
    DDMCSetWalker(pphot, ip, true);
    pphot->i1p[ip] = i1;
    pphot->i2p[ip] = i2;
    pphot->i3p[ip] = i3;
    pphot->ddmcp[ip] = 2 + 2*axis + (up ? 0 : 1);
    pmcb->nddmc[DDMC_HOP_BLOCK]++;
    UpdateZone(pphot, ip);
    if (pphot->statp[ip] == EVOLVING) {
      pphot->PrintPhoton("Warning: photon converted into a ghost cell that is not across "
                         "a block face, destroyed", ip);
      pphot->statp[ip] = DESTROYED;
    }
    return true;
  }
  // back into the cell it came from: an isotropic inward direction in the diffusion
  // cell's frame, a hair inside
  pmcb->nddmc[DDMC_RETURN]++;
  if (general) {
    DirectionAboutNormal(nrm, axis, -sign, std::max(pran->uniform(), 1.e-12),
                         2.*PI*pran->uniform(), k);
  } else {
    FaceDirection(axis, -sign, std::max(pran->uniform(), 1.e-12),
                  2.*PI*pran->uniform(), k);
  }
  pphot->k1p[ip] = k[0];
  pphot->k2p[ip] = k[1];
  pphot->k3p[ip] = k[2];
  if (frames) {
    pphot->i1p[ip] = n1;
    pphot->i2p[ip] = n2;
    pphot->i3p[ip] = n3;
    TransformToCoordinate(pmcb, pphot, ip, ip);
    pphot->i1p[ip] = i1;
    pphot->i2p[ip] = i2;
    pphot->i3p[ip] = i3;
  }
  const Real lo = (axis == 0) ? pcoord->x1f(i1)
                  : (axis == 1) ? pcoord->x2f(i2) : pcoord->x3f(i3);
  const Real hi = (axis == 0) ? pcoord->x1f(i1+1) : (axis == 1) ? pcoord->x2f(i2+1)
                                                  : pcoord->x3f(i3+1);
  const Real x = up ? hi - kFaceNudge*(hi - lo) : lo + kFaceNudge*(hi - lo);
  if (axis == 0) pphot->x1p[ip] = x;
  else if (axis == 1) pphot->x2p[ip] = x;
  else pphot->x3p[ip] = x;
  // the lab opacities for the new direction
  UpdateOpacities(pphot, ip);
  return true;
}
