//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file grpusher.cpp
//! \brief implementation for moving photons via integration with metric and connection

// Athena++ headers
#include <complex>

#include "montecarlo.hpp"
#include "photon.hpp"
#include "photon_frames.hpp"
#include "photonpusher.hpp"
#include "../mesh/mesh.hpp"

// SWD: remove all of these
#define NCOORD 4

// GR headers
#define tolerance 1.e-5
#define max_iteration 2

//----------------------------------------------------------------------------------------
//! GeneralPusher class constructor, derived from PhotonPusher base class

GeneralPusher::GeneralPusher(MonteCarloBlock *pmcb)
  : PhotonPusher(pmcb) {

  step_par = pmy_mcb->stepsize;
  acon_valid = false;
  metric_valid = false;
  face_axis_ = -1;
  face_up_ = false;
  polarized_ = IsPolarized(pmy_mcb->pmy_mc->polarized);
  // A coordinate system whose Connect leaves components untouched would otherwise have
  // them read as whatever was on the stack, which is silent and looks like a physics bug.
  for (int i = 0; i < NCOORD; i++)
    for (int j = 0; j < NCOORD; j++)
      for (int k = 0; k < NCOORD; k++) gamma[i][j][k] = 0.0;

}

//----------------------------------------------------------------------------------------
//! destructor

GeneralPusher::~GeneralPusher() {

}

//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::Move(Photon *pphot, int ips, int ipe)
//! \brief Moves photon using geodesic integration

void GeneralPusher::Move(Photon *pphot, int ips, int ipe) {

  MonteCarloBlock *pmcb = pmy_mcb;
  MCRandom *pran = pmy_mcb->pran;
  PhotonTrajectoryList *ptraj = pmy_mcb->ptraj;
  Real l_cgs = pmcb->l_cgs;
  Real c_cgs = 2.99792458e10;
  Real c_code = c_cgs / pmcb->vel_cgs;

    // Check if using continuous absorption (all photon use same method)
  bool abs_tau = (pmy_mc->absorption_method[pphot->type[ips]] == ABSTAU);

  for (int ip=ips; ip<=ipe; ip++) {
    // check if photon is on this block
    if (!IsOnBlock(pphot,ip)) continue;
    // Each pass of this loop is one flight, repeated only for a photon that converted
    // to diffusion during it (a walker that emerges starts a fresh flight), so with
    // ddmc off it runs once.
    Real tauremaining = 0.;
    bool first_pass = true;
    do {
    // convert and walk a photon on the DDMC lattice.  A walker moves only by hops, so
    // false (still a walker: absorbed, buffered elsewhere or out of time) means no
    // flight
    if (ddmc_ && !DDMCBeforeFlight(pphot, pran, ip, first_pass)) break;
    first_pass = false;
    // budget of mean free paths for this flight; a photon arriving from another block
    // carries what was left, which is zero when its interaction point lies on this block
    tauremaining = (pphot->taup[ip] >= 0.) ? pphot->taup[ip] : GetOpticalDepth(pran);
    Real step = StepSize(pphot,ip);
    //printf("step %g\n",step);
    // Steps already taken in this free flight, plus the ones taken here.  Counted in a
    // local so it stays in a register across a body that calls out to AdvanceStep,
    // UpdateMoments and UserWorkInMove.
    const int nmv0 = pphot->nmvp[ip];
    int iter = 0;

    // set total extinction coefficient
    Real chi = abs_tau ? pphot->scp[ip] : (pphot->scp[ip] + pphot->acp[ip]);
    // nothing cached carries over from the previous photon or flight
    acon_valid = false;
    metric_valid = false;
    // Cell the opacities were last computed for.  Starts invalid so that the first step
    // always refreshes; see the shift_unity comment below.
    int oi1 = -1, oi2 = -1, oi3 = -1;
    while ( (pphot->statp[ip] == EVOLVING) && (tauremaining > TINY_NUMBER) &&
            (pphot->dtp[ip] > 0.) ) {
      // Tested before the step is counted, so nmvp only ever counts steps actually taken.
      if (capmove > 0 && nmv0 + iter >= capmove) {
        pphot->statp[ip] = REMOVED;
        break;
      }
      iter++;

      // Update opacities at the beginning of each step.  Two regimes:
      //
      //   shift_unity false -- the comoving shift moves as the photon does, through the
      //     lapse and through the Doppler term, so the opacity has to be recomputed every
      //     step.  Any curved metric, or any moving fluid, lands here.
      //   shift_unity true  -- flat metric and fluid at rest, so the shift is identically
      //     one and the opacity depends on the cell alone.  Refreshing inside a cell is
      //     then provably a no-op; it measured exactly 0 over 1.2e7 same-cell steps in
      //     mc_snake_atm before this shortcut existed.  Only a cell change needs one.
      //
      // The first step of a Move always refreshes either way, because oi1 starts invalid.
      // Whatever left the opacities behind -- emission, or a coherent scatter that turned
      // the photon without recomputing them -- they cannot be assumed current on entry.
      if (!pmcb->shift_unity) {
        UpdateOpacities(pphot,ip);
        chi = abs_tau ? pphot->scp[ip] : (pphot->scp[ip] + pphot->acp[ip]);
      } else if (pphot->i1p[ip] != oi1 || pphot->i2p[ip] != oi2
                 || pphot->i3p[ip] != oi3) {
        UpdateOpacities(pphot,ip);
        chi = abs_tau ? pphot->scp[ip] : (pphot->scp[ip] + pphot->acp[ip]);
        oi1 = pphot->i1p[ip]; oi2 = pphot->i2p[ip]; oi3 = pphot->i3p[ip];
      }
      // multiplier of the step that ends the flight, applied once the step is known not
      // to have left the domain
      Real interact_alpha = 1.;

      // MRW acceleration for electron scattering
      if (mrw_ && !resonance && MRWTrigger(pphot,ip,chi)
          && MRWStep(pphot,pran,ip)) {
        acon_valid = false;
        metric_valid = false;
        if (pphot->statp[ip] != EVOLVING) break;
        UpdateOpacities(pphot,ip);
        chi = abs_tau ? pphot->scp[ip] : (pphot->scp[ip] + pphot->acp[ip]);
        oi1 = pphot->i1p[ip]; oi2 = pphot->i2p[ip]; oi3 = pphot->i3p[ip];
        tauremaining = GetOpticalDepth(pran);
        pphot->strp[ip] = 0.;
        step = StepSize(pphot,ip);
        if (UserWorkInMove != NULL) UserWorkInMove(pmcb,pphot,this,ip);
        if (ptraj != NULL) ptraj->AddToTrajectory(pphot,ip);
        continue;
      }
      // whether the step taken is the one to the nearest face, for the lattice's test
      // of that face
      bool face_step = false;
      {
        // Stop at the nearest cell face
        const Real fstep = FaceStep(pphot,ip);
        face_step = (fstep <= step);
        step = std::min(step, fstep);
        Real tau_step = chi * l_cgs * step * pphot->ep[ip];
        const Real alpha = StretchFactor(pphot,ip,chi,step * pphot->ep[ip]);
        if (tauremaining > alpha * tau_step) { // Photon hasn't yet reached tauremaining
          // advance photon position, momentum, and polarization
          AdvanceStep(pphot,step,ip);
          tauremaining -= alpha * tau_step; // uses ep, chi at step start
        } else { // Photon has reached end of tauremaining - step to make it 0
          step = tauremaining / (alpha * chi * l_cgs * pphot->ep[ip]);
          tau_step = chi * l_cgs * step * pphot->ep[ip];
          AdvanceStep(pphot,step,ip);
          tauremaining = 0.;
          interact_alpha = alpha;
          face_step = false;
        }
        pphot->dtp[ip] -= pphot->ep[ip] * step / c_code;
        // the lab path of the step, for the user work
        dl = step * pphot->ep[ip];
        // Update moments
        if (pmcb->call_moments) {
          Real dl_cgs = step * pphot->ep[ip] * l_cgs;
          if (abs_tau) {
            Real etaua = std::exp(-pphot->acp[ip] * dl_cgs);
            pmcb->UpdateMoments(pphot,dl_cgs,etaua,ip);
            pphot->wp[ip] *= etaua;
          } else {
            pmcb->UpdateMoments(pphot,dl_cgs,ip);
          }
        }
        ApplyStretch(pphot,ip,alpha,tau_step);
      }

      // discrete diffusion: a face into a diffusion cell converts or returns the photon
      // instead of crossing.  The face is the one the step aimed at, when the geodesic
      // did carry the photon across it; the step's user work runs first, as it does in
      // the Cartesian pusher, and a lattice event moves the photon, so the caches do
      // not survive it
      bool user_done = false;
      if (ddmc_ && face_step && pphot->statp[ip] == EVOLVING && AcrossFace(pphot,ip)) {
        acon_valid = false;
        metric_valid = false;
        if (UserWorkInMove != NULL) UserWorkInMove(pmcb,pphot,this,ip);
        if (ptraj != NULL) ptraj->AddToTrajectory(pphot,ip);
        user_done = true;
        bool ascend[3] = {false, false, false};
        ascend[face_axis_] = face_up_;
        if (pphot->statp[ip] == EVOLVING
            && DDMCFaceTest(pphot,pran,ip,face_axis_,ascend)) {
          if (pphot->ddmcp[ip] != 0 || pphot->statp[ip] != EVOLVING) break;
          // returned into its cell with new opacities for the new direction
          chi = abs_tau ? pphot->scp[ip] : (pphot->scp[ip] + pphot->acp[ip]);
          oi1 = pphot->i1p[ip]; oi2 = pphot->i2p[ip]; oi3 = pphot->i3p[ip];
          step = StepSize(pphot,ip);
          continue;
        }
      }

      // Check if photon changed cells and set flags for caching connection, metric
      const Real xb0 = pphot->x0p[ip], xb1 = pphot->x1p[ip];
      const Real xb2 = pphot->x2p[ip], xb3 = pphot->x3p[ip];
      UpdateZone(pphot,ip);
      if (pphot->x0p[ip] != xb0 || pphot->x1p[ip] != xb1 ||
          pphot->x2p[ip] != xb2 || pphot->x3p[ip] != xb3) {
        acon_valid = false;
        metric_valid = false;
      }
      if (interact_alpha != 1. &&
          (pphot->statp[ip] == EVOLVING || pphot->statp[ip] == BUFFERED))
        pphot->wp[ip] /= interact_alpha;

      // Position and wavevector only, every step; the full check including the sixteen
      // tensor columns runs once per flight below
      if (pphot->IsNanTransport(ip)) {
        pphot->statp[ip] = DESTROYED;
        pphot->PrintPhoton("Photon returned Nan in general pusher",ip);
        break;
      }
      step = StepSize(pphot,ip);

      // Perform any user work
      if (!user_done) {
        if (UserWorkInMove != NULL) UserWorkInMove(pmcb,pphot,this,ip);
        // SWD: put here for now, may need additional flag
        if (ptraj != NULL) ptraj->AddToTrajectory(pphot,ip);
      }

    } // end of photon integration
    pphot->nmvp[ip] = nmv0 + iter;
    pmy_mcb->lb_nstep += iter;
    } while (ddmc_ && pphot->ddmcp[ip] != 0 && pphot->statp[ip] == EVOLVING); // passes

    // a walker's flight state was set when it was made one
    if (!ddmc_ || pphot->ddmcp[ip] == 0) pphot->taup[ip] = tauremaining;
    // Retire a photon whose free flight has run past the cap.  nmvp carries across Move
    // calls and blocks, which is what it takes to bound a flight; it is reset at each
    // scattering, in TransferPhotonsOnBlock.
    // This photon is done with whatever cell it was in, so the scattering-moment
    // contribution held back for it becomes one squared term in the error.
    pmy_mcb->FlushPendingErrors();
    if (capmove > 0 && pphot->nmvp[ip] >= capmove &&
        (pphot->statp[ip] == EVOLVING || pphot->statp[ip] == BUFFERED))
      pphot->statp[ip] = REMOVED;
    // The full NaN check, tensor included, once per flight rather than once per step.
    if (pphot->statp[ip] != DESTROYED && pphot->IsNanPhoton(ip)) {
      pphot->statp[ip] = DESTROYED;
      pphot->PrintPhoton("Photon returned Nan in general pusher",ip);
    }
  } // end loop over ip
}

//----------------------------------------------------------------------------------------
//! \fn Real GeneralPusher::ComovingShift(Photon *pphot, int ip)
//! \brief the factor from the lab energy to the comoving one at the photon's position
//!        and direction, with the metric pair the last step ended with

Real GeneralPusher::ComovingShift(Photon *pphot, int ip) {
  Real x[4], gcov[4][4], gcon[4][4];
  x[IMC0] = pphot->x0p[ip];
  x[IMC1] = pphot->x1p[ip];
  x[IMC2] = pphot->x2p[ip];
  x[IMC3] = pphot->x3p[ip];
  MetricPairAt(x, gcov, gcon);
  return FrequencyShiftComoving(pmy_mcb, pphot, ip, gcov, gcon);
}

// Compiled only with MC_VERLET_DK (photon.hpp): the dk*p columns it advances are not
// registered otherwise.  RK4Step is the integrator in use.
#if MC_VERLET_DK
//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::VerletStep(Photon *pphot, Real step, int ip)
//! \brief performs a single verlet integration step

void GeneralPusher::VerletStep(Photon *pphot, Real step, int ip) {

  Real k_n1[NCOORD],k_n1_copy[NCOORD];
  Real dk_n1[NCOORD];
  Real error;
  Real x[NCOORD], k0[NCOORD], dk0[NCOORD];

  // SWD: Need to think about how to do this better without invoking recurssion
  // SWD: Need to rename variables and clean this up with new scheme

  x[IMC0] = pphot->x0p[ip] += (pphot->k0p[ip])*step + 0.5*(pphot->dk0p[ip])*SQR(step);
  x[IMC1] = pphot->x1p[ip] += (pphot->k1p[ip])*step + 0.5*(pphot->dk1p[ip])*SQR(step);
  x[IMC2] = pphot->x2p[ip] += (pphot->k2p[ip])*step + 0.5*(pphot->dk2p[ip])*SQR(step);
  x[IMC3] = pphot->x3p[ip] += (pphot->k3p[ip])*step + 0.5*(pphot->dk3p[ip])*SQR(step);

  k_n1[IMC0] = (pphot->k0p[ip]) + 0.5*(pphot->dk0p[ip]) * step;
  k_n1[IMC1] = (pphot->k1p[ip]) + 0.5*(pphot->dk1p[ip]) * step;
  k_n1[IMC2] = (pphot->k2p[ip]) + 0.5*(pphot->dk2p[ip]) * step;
  k_n1[IMC3] = (pphot->k3p[ip]) + 0.5*(pphot->dk3p[ip]) * step;

  k0[IMC0] = pphot->k0p[ip];
  k0[IMC1] = pphot->k1p[ip];
  k0[IMC2] = pphot->k2p[ip];
  k0[IMC3] = pphot->k3p[ip];

  dk0[IMC0] = pphot->dk0p[ip];
  dk0[IMC1] = pphot->dk1p[ip];
  dk0[IMC2] = pphot->dk2p[ip];
  dk0[IMC3] = pphot->dk3p[ip];


  // Update gamma for current location
  pcoord->Connect(x, gamma);
  int n_iteration = 0;

  // SWD: not clear this while loops is accomplishing anything
  do {
    n_iteration += 1;
    error = 0.;
    for (int i=0;i<NCOORD;i++) {
      k_n1_copy[i] = k_n1[i];
    }

    for (int k=0;k<NCOORD;k++) {
      // off diagonal elements
      dk_n1[k] =
        -2. * (k_n1_copy[IMC0] *
               (gamma[k][IMC0][IMC1] * k_n1_copy[IMC1] +
                gamma[k][IMC0][IMC2] * k_n1_copy[IMC2] +
                gamma[k][IMC0][IMC3] * k_n1_copy[IMC3])
               +
               k_n1_copy[IMC1] * (gamma[k][IMC1][IMC2] * k_n1_copy[IMC2] +
                                  gamma[k][IMC1][IMC3] * k_n1_copy[IMC3]) +
               k_n1_copy[IMC2] * gamma[k][IMC2][IMC3] * k_n1_copy[IMC3]);
      // diagonal elements
      dk_n1[k] -=
        (gamma[k][IMC0][IMC0] * k_n1_copy[IMC0] * k_n1_copy[IMC0] +
         gamma[k][IMC1][IMC1] * k_n1_copy[IMC1] * k_n1_copy[IMC1] +
         gamma[k][IMC2][IMC2] * k_n1_copy[IMC2] * k_n1_copy[IMC2] +
         gamma[k][IMC3][IMC3] * k_n1_copy[IMC3] * k_n1_copy[IMC3]);

      k_n1[k] = k0[k] + 0.5 * (dk0[k] + dk_n1[k]) * step;

      error += fabs(k_n1_copy[k] - k_n1[k]) / (k_n1[k]);
    }
  } while ((error > tolerance) && (n_iteration < max_iteration));

  // SWD probably should not do this here
  // update photon energy due to evolving k_t (coordinate frame)
  //pphot->ep[ip] *= k_n1[IMC0]/(pphot->k[IMC0]);

  pphot->k0p[ip] = k_n1[IMC0];
  pphot->k1p[ip] = k_n1[IMC1];
  pphot->k2p[ip] = k_n1[IMC2];
  pphot->k3p[ip] = k_n1[IMC3];

  pphot->dk0p[ip] = dk_n1[IMC0];
  pphot->dk1p[ip] = dk_n1[IMC1];
  pphot->dk2p[ip] = dk_n1[IMC2];
  pphot->dk3p[ip] = dk_n1[IMC3];

}
#endif  // MC_VERLET_DK

//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::RK4Step(Photon *pphot, Real step, int ip)
//! \brief performs a single RK4 integration step of Hamiltonian formalism

void GeneralPusher::RK4Step(Photon *pphot, Real step, int ip) {

  Real x0[4];
  x0[IMC0] = pphot->x0p[ip];
  x0[IMC1] = pphot->x1p[ip];
  x0[IMC2] = pphot->x2p[ip];
  x0[IMC3] = pphot->x3p[ip];

  Real kcon[4];
  kcon[IMC0] = pphot->k0p[ip];
  kcon[IMC1] = pphot->k1p[ip];
  kcon[IMC2] = pphot->k2p[ip];
  kcon[IMC3] = pphot->k3p[ip];

  // Lower k with g_{mu nu} at the start point, which is where the previous step ended.
  Real k0[4], gcov[4][4], gcon0[4][4];
  MetricPairAt(x0, gcov, gcon0);
  for (int j = 0; j < 4; j++) {
    k0[j] = 0.;
    for (int i = 0; i < 4; i++)
      k0[j] += gcov[j][i]*kcon[i];
  }
  Real dl[8], x[4], k[4], xs[4], ks[4];
  // first stubstep
  SubStep(x0,k0,dl);
  for (int i = 0; i < 4; i++) {
    x[i] = x0[i] + step / 6. * dl[i];
    k[i] = k0[i] + step / 6. * dl[i+4];
  }
  // second substep
  for (int i = 0; i < 4; i++) {
    xs[i] = x0[i] + 0.5 * step * dl[i];
    ks[i] = k0[i] + 0.5 * step * dl[i+4];
  }
  SubStep(xs,ks,dl);
  for (int i = 0; i < 4; i++) {
    x[i] += step / 3. * dl[i];
    k[i] += step / 3. * dl[i+4];
  }
  // third substep
  for (int i = 0; i < 4; i++) {
    xs[i] = x0[i] + 0.5 * step * dl[i];
    ks[i] = k0[i] + 0.5 * step * dl[i+4];
  }
  SubStep(xs,ks,dl);
  for (int i = 0; i < 4; i++) {
    x[i] += step / 3. * dl[i];
    k[i] += step / 3. * dl[i+4];
  }
  // fourth substep
  for (int i = 0; i < 4; i++) {
    xs[i] = x0[i] + step * dl[i];
    ks[i] = k0[i] + step * dl[i+4];
  }
  SubStep(xs,ks,dl);
  for (int i = 0; i < 4; i++) {
    x[i] += step / 6. * dl[i];
    k[i] += step / 6. * dl[i+4];
  }

  // Raise k with g^{mu nu} and renormalize with g_{mu nu}, both at the new point: one
  // evaluation for the pair (see MCCoord::MetricAndInverse).
  Real gcon[4][4];
  pcoord->MetricAndInverse(x, gcov, gcon);
  // Keep the pair for the next step; see metric_valid in photonpusher.hpp.
  for (int i = 0; i < 4; i++) {
    metric_x[i] = x[i];
    for (int j = 0; j < 4; j++) {
      metric_gcov[i][j] = gcov[i][j];
      metric_gcon[i][j] = gcon[i][j];
    }
  }
  metric_valid = true;
  for (int j = 0; j < 4; j++) {
    kcon[j] = 0.;
    for (int i = 0; i < 4; i++) {
      kcon[j] += gcon[j][i]*k[i];
    }
  }
  // Renormalize space components to keep k on shell
  Real a = 0.;
  for (int j = 1; j < 4; j++)
    for (int i = 1; i < 4; i++)
      a += gcov[j][i] * kcon[j] * kcon[i];
  Real b = 0.;
  for (int i = 1; i < 4; i++)
    b += 2. * gcov[0][i] * kcon[0] * kcon[i];
  Real c = gcov[0][0] * kcon[0] * kcon[0];
  Real d = std::sqrt(SQR(b) - 4.*a*c);
  // Both roots of a f^2 + b f + c = 0.  Outside the ergosphere c < 0 and exactly one
  // root is positive.  Inside it g_00 > 0, so both are: one near unity, which is this
  // photon's projection, and one equal to c/a, which belongs to the photon with the
  // opposite sign of k_t.  The larger root is formed without cancellation; the other
  // follows from the sum of the roots.
  Real f1 = b < 0. ? (d-b) / (2.*a) : -2.*c / (b+d);
  Real f2 = -b/a - f1;
  Real factor = std::abs(f1-1.) <= std::abs(f2-1.) ? f1 : f2;

  // Update photon parameters
  pphot->x0p[ip] = x[IMC0];
  pphot->x1p[ip] = x[IMC1];
  pphot->x2p[ip] = x[IMC2];
  pphot->x3p[ip] = x[IMC3];
  // k0p is the photon energy
  pphot->k0p[ip] = kcon[IMC0];
  pphot->k1p[ip] = kcon[IMC1] * factor;
  pphot->k2p[ip] = kcon[IMC2] * factor;
  pphot->k3p[ip] = kcon[IMC3] * factor;
}

//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::MetricPairAt(Real x[4], Real gcov[4][4], Real gcon[4][4])
//! \brief g_{mu nu} and g^{mu nu} at x, from the cache when x is exactly the cached point
//
// Exact comparison is the intent: the cache is only ever reused for the position the
// previous RK4 step wrote to the photon, which is the same four doubles.  Anything that
// moves the photon otherwise clears metric_valid, so a stale hit cannot happen.

void GeneralPusher::MetricPairAt(Real x[4], Real gcov[4][4], Real gcon[4][4]) {
  if (metric_valid && x[0] == metric_x[0] && x[1] == metric_x[1] &&
      x[2] == metric_x[2] && x[3] == metric_x[3]) {
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
        gcov[i][j] = metric_gcov[i][j];
        gcon[i][j] = metric_gcon[i][j];
      }
    }
    return;
  }
  pcoord->MetricAndInverse(x, gcov, gcon);
}

//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::SubStep(Real xcon[4], Real kcov[4], Real dl[9])
//! \brief performs a single verlet integration step

void GeneralPusher::SubStep(Real xcon[4], Real kcov[4], Real dl[8]) {

  for (int i = 0; i < 8; i++)
    dl[i] = 0.0;

  // One point evaluation for both: the inverse metric and its derivative share their
  // intermediates in every metric that has any (see MCCoord::InverseMetricAndDerivative).
  Real gcon[4][4];
  Real dgcon[4][4][4];
  pcoord->InverseMetricAndDerivative(xcon, gcon, dgcon);
  for (int j = 0; j < 4; j++)
    for (int i = 0; i < 4; i++)
      dl[j] += gcon[j][i] * kcov[i];

  // Every metric the module integrates is stationary, so the time derivative of g^{ab}
  // is identically zero and dk_t/dl = 0: the k = 0 slice of this contraction only ever
  // subtracted zeros.  dl[4] was zeroed above and stays so.  A time-dependent metric
  // would have to start this loop at zero again.
  //
  // d_k g^{ji} is symmetric in (j,i), and every coordinate class fills both triangles,
  // so the double sum is the diagonal plus twice the upper triangle: thirty products per
  // k instead of forty-eight.
  for (int k = 1; k < 4; k++) {
    Real sum = 0.;
    for (int j = 0; j < 4; j++) {
      const Real kj = kcov[j];
      sum += dgcon[k][j][j] * kj * kj;
      for (int i = j+1; i < 4; i++) sum += 2.0 * dgcon[k][j][i] * kj * kcov[i];
    }
    dl[k+4] = -0.5 * sum;
  }
  // proper distance
  //Real gcov[4][4];
  //pcoord->Metric(xcon, gcov);
  /*Real ku[4] = {};
  for (int j = 1; j < 4; j++)
    for (int i = 0; i < 4; i++)
      ku[j] += (gcon[j][i] - gcon[0][j] * gcon[0][i] / gcon[0][0]) * kcov[i];
  for (int j = 1; j < 4; j++)
    for (int i = 1; i < 4; i++)
      dl[8] += gcov[j][i] * ku[j] * ku[i];
      dl[8] = -std::sqrt(dl[8]);*/

}

//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::ConnectionContraction(Photon *pphot, int ip, Real acon[4][4])
//! \brief A^i_k = Gamma^i_kl k^l at the photon's current position and wavevector
//
// Contract k with connection. This is the part of the polarization transport that depends
// on where the photon is rather so AdvanceStep saves for next step

void GeneralPusher::ConnectionContraction(Photon *pphot, int ip, Real acon[4][4]) {

  Real xpol[4];
  xpol[IMC0] = pphot->x0p[ip];
  xpol[IMC1] = pphot->x1p[ip];
  xpol[IMC2] = pphot->x2p[ip];
  xpol[IMC3] = pphot->x3p[ip];
  pcoord->Connect(xpol, gamma);

  Real kp[4];
  kp[IMC0] = pphot->k0p[ip];
  kp[IMC1] = pphot->k1p[ip];
  kp[IMC2] = pphot->k2p[ip];
  kp[IMC3] = pphot->k3p[ip];

  for (int i = 0; i < 4; i++) {
    for (int k = 0; k < 4; k++) {
      Real sum = 0.;
      for (int l = 0; l < 4; l++) sum += gamma[i][k][l] * kp[l];
      acon[i][k] = sum;
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::ApplyPolarizationRate(...)
//! \brief dN/dlambda for a given coherency tensor, from a precomputed A^i_k
//
// eq. 16 of Moscibrodzka & Gammie in vacuum, written as
//
//     dN^ij/dl = -(A^i_k N^kj + A^j_k N^ik),
//
// which is the same contraction with the sum over l pulled out into A.  Done inline it
// recomputes the same sixteen numbers once for every (i,j) pair.

void GeneralPusher::ApplyPolarizationRate(const Real acon[4][4],
                                          const std::complex<Real> nin[4][4],
                                          std::complex<Real> dndl[4][4]) {

  // N is Hermitian (Photon::StoreTensor keeps it so exactly), and then the second term
  // is the conjugate transpose of the first: A^j_k N^ik = conj(A^j_k N^kj) summed over k.
  // So form M = A N once, a real-by-complex 4x4 product, and add its adjoint.  Half the
  // multiplies of the direct double sum.
  std::complex<Real> m[4][4];
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      std::complex<Real> sum(0., 0.);
      for (int k = 0; k < 4; k++) sum += acon[i][k] * nin[k][j];
      m[i][j] = sum;
    }
  }
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      dndl[i][j] = -(m[i][j] + std::conj(m[j][i]));
}

//----------------------------------------------------------------------------------------
//! \fn void GeneralPusher::AdvanceStep(Photon *pphot, Real step, int ip)
//! \brief advance the geodesic and, when it is tracked, the coherency tensor
//
// The coherency tensor is transported with the midpoint rule: a half step to estimate the
// tensor midway through the interval, then a full step from the initial value using the
// rate evaluated there.  Writing the transport as dN/dl = -A(l) N, that is
//
//   N_half = N_n + (h/2) f(A_n, N_n),    N_(n+1) = N_n + h f(A_mid, N_half),
//
// with A_mid the average of the connection contractions at the two ends of the step.
//
// ipole (ipolarray.c, push_polar) has a true midpoint to hand because its geodesic tracer
// stores Xhalf and Kconhalf for every step: it runs the geodesic to completion first and
// integrates the radiation along the stored ray.  Monte Carlo cannot work that way, since
// the path is not known ahead of time so the midpoint is approximated as in blacklight
// (polarized.cpp), by averaging the endpoints.  Averaging the contracted A rather than
// averaging Gamma and k separately differs at O(h^2) in the operator and O(h^3) in N,
// which is the scheme's own truncation error.
//
// Leaving RK4Step a single full step matters twice: the geodesic is untouched, so
// unpolarized results stay bit-identical, and the endpoint contraction is still the last
// one computed, so acon carries into the next step's predictor as it did before.

void GeneralPusher::AdvanceStep(Photon *pphot, Real step, int ip) {

  if (!polarized_) {
    RK4Step(pphot, step, ip);
    return;
  }

  std::complex<Real> n0[4][4], d1[4][4];
  pphot->LoadTensor(ip, n0);

  // Rate at the step start.  The previous step evaluated the connection at exactly this
  // position and wavevector -- only the tensor it was applied to differs -- so reuse it
  // whenever nothing has moved the photon since.
  if (!acon_valid) ConnectionContraction(pphot, ip, acon);
  Real acon_start[4][4];
  for (int i = 0; i < 4; i++)
    for (int k = 0; k < 4; k++) acon_start[i][k] = acon[i][k];
  ApplyPolarizationRate(acon_start, n0, d1);

  // Half step, giving the tensor midway through the interval
  std::complex<Real> nhalf[4][4];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      nhalf[i][j] = n0[i][j] + d1[i][j]*(0.5*step);

  RK4Step(pphot, step, ip);

  // Contraction at the step end, which is also what the next step's predictor reuses
  ConnectionContraction(pphot, ip, acon);
  acon_valid = true;

  // Rate at the midpoint, from the averaged operator applied to the half-step tensor
  Real acon_mid[4][4];
  for (int i = 0; i < 4; i++)
    for (int k = 0; k < 4; k++) acon_mid[i][k] = 0.5*(acon_start[i][k] + acon[i][k]);
  std::complex<Real> d2[4][4];
  ApplyPolarizationRate(acon_mid, nhalf, d2);

  std::complex<Real> n1[4][4];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      n1[i][j] = n0[i][j] + d2[i][j]*step;
  pphot->StoreTensor(ip, n1);
}

//----------------------------------------------------------------------------------------
//! \fn Real GeneralPusher::FaceStep(Photon *pphot, int ip)
//! \brief the affine step that attemps to carry the photon just across the nearest face
//!        of its cell along its current wavevector, in the straight-line estimate; the
//!        face is recorded in face_axis_ and face_up_

Real GeneralPusher::FaceStep(Photon *pphot, int ip) {
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  const Real k[3] = {pphot->k1p[ip], pphot->k2p[ip], pphot->k3p[ip]};
  const Real x[3] = {pphot->x1p[ip], pphot->x2p[ip], pphot->x3p[ip]};
  const Real lo[3] = {pcoord->x1f(i1), pcoord->x2f(i2), pcoord->x3f(i3)};
  const Real hi[3] = {pcoord->x1f(i1+1), pcoord->x2f(i2+1), pcoord->x3f(i3+1)};
  Real s = HUGE_NUMBER, cross = HUGE_NUMBER;
  face_axis_ = -1;
  for (int m=0; m<3; ++m) {
    if (k[m] == 0.) continue;
    const Real d = ((k[m] > 0.) ? (hi[m] - x[m]) : (lo[m] - x[m]))/k[m];
    if (d > 0. && d < s) {
      s = d;
      face_axis_ = m;
      face_up_ = (k[m] > 0.);
    }
    cross = std::min(cross, (hi[m] - lo[m])/std::fabs(k[m]));
  }
  // Just across, so that the cell update sees the crossing
  return s + 1.e-9*cross;
}

//----------------------------------------------------------------------------------------
//! \fn bool GeneralPusher::AcrossFace(Photon *pphot, int ip) const
//! \brief whether the photon lies beyond the face FaceStep last aimed at, outside its
//!        cell on that side

bool GeneralPusher::AcrossFace(Photon *pphot, int ip) const {
  if (face_axis_ < 0) return false;
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  if (face_axis_ == 0)
    return face_up_ ? (pphot->x1p[ip] >= pcoord->x1f(i1+1))
                    : (pphot->x1p[ip] < pcoord->x1f(i1));
  if (face_axis_ == 1)
    return face_up_ ? (pphot->x2p[ip] >= pcoord->x2f(i2+1))
                    : (pphot->x2p[ip] < pcoord->x2f(i2));
  return face_up_ ? (pphot->x3p[ip] >= pcoord->x3f(i3+1))
                  : (pphot->x3p[ip] < pcoord->x3f(i3));
}

//----------------------------------------------------------------------------------------
//! \fn Real GeneralPusher::StepSize(Photon *pphot, int ip)
//! \brief computes stepsize based on size of current cell

// SWD: Requires updates
// return the stepsize based on the current cell and k-vector
// this should be updated with every iteration since k continuously changes
Real GeneralPusher::StepSize(Photon *pphot, int ip) {

  if (!pmy_mcb->varystep_flag) {
    return step_par; // keep step constant
  }

  Real small = 1.e-30;
  Real kx1 = (fabs(pphot->k1p[ip]) > small) ? fabs(pphot->k1p[ip]) : small;
  Real kx2 = (fabs(pphot->k2p[ip]) > small) ? fabs(pphot->k2p[ip]) : small;
  Real kx3 = (fabs(pphot->k3p[ip]) > small) ? fabs(pphot->k3p[ip]) : small;

  // SWD: May want to store as dx1, etc.
  Real stepx1 = ((pcoord->x1f(pphot->i1p[ip]+1)-pcoord->x1f(pphot->i1p[ip]))/kx1);
  Real stepx2 = ((pcoord->x2f(pphot->i2p[ip]+1)-pcoord->x2f(pphot->i2p[ip]))/kx2);
  Real stepx3 = ((pcoord->x3f(pphot->i3p[ip]+1)-pcoord->x3f(pphot->i3p[ip]))/kx3);

  Real step = (stepx1 < stepx2) ? stepx1 : stepx2;
  step = (step < stepx3) ? step : stepx3;
  Real tol = 1.e-4;
  /*
  if ( (fabs(pcoord->x2f(pphot->i2p[ip]+1) - PI) < tol) || (fabs(pcoord->x2f(pphot->i2p[ip])) < tol) ) {
    if (step == stepx3) {
      step *= 0.01;
    }
  }*/

  //  printf("step: %g %g %g %g\n", step, stepx1, stepx2, stepx3);
  //if (pcoord->x2f(pphot->i2p[ip]) < 0.0000001)
  //  printf("step: %g %g %g %g\n", step, stepx1, stepx2, stepx3);
  return step * step_par;
}
