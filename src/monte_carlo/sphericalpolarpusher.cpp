//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file sphericalpolarpusher.cpp
//  \brief implementation for moving photons through sphericalpolar grid

// Athena++ headers
#include "photon.hpp"
#include "photonpusher.hpp"
#include "../mesh/mesh.hpp"

//----------------------------------------------------------------------------------------
//! SphericalPolarPusher class constructor, derived from PhotonPusher base class

SphericalPolarPusher::SphericalPolarPusher(MonteCarloBlock *pmcb)
  : PhotonPusher(pmcb) {

}

//----------------------------------------------------------------------------------------
//! destructor

SphericalPolarPusher::~SphericalPolarPusher() {

}

//----------------------------------------------------------------------------------------
//! \fn void SphericalPolarPusher::Move(Photon *pphot, int ips, int ipe)
//! \brief Moves photon using cell-by-cell approach through spherical polar grid

void SphericalPolarPusher::Move(Photon *pphot, int ips, int ipe) {

  MonteCarloBlock *pmcb = pmy_mcb;
  MCRandom *pran = pmy_mcb->pran;
  MCCoord *pco = pmy_mcb->pcoord;
  PhotonTrajectoryList *ptraj = pmy_mcb->ptraj;
  Real l_cgs = pmcb->l_cgs;
  Real c_cgs = 2.99792458e10;
  Real c_code = c_cgs / pmcb->vel_cgs;

  // Check if using continuous absorption (all photon use same method)
  bool abs_tau = (pmy_mc->absorption_method[pphot->type[ips]] == ABSTAU);

  for (int ip=ips; ip<=ipe; ip++) {

    // With discrete diffusion a walker hops before any flight, a photon that
    // converts at a face during its flight walks after it, and a walk that ends in
    // emergence starts a fresh flight; each pass of this loop is one flight, repeated
    // only for a photon that converted to diffusion during it, so with ddmc off the
    // runs once, representing a single flight.
    Real tauremaining = 0.;
    bool first_pass = true;
    do {
      // convert and walk a photon on the DDMC lattice.  A walker moves only by hops, so
      // false (still a walker: absorbed, buffered elsewhere or out of time) means no
      // flight
      if (ddmc_ && !DDMCBeforeFlight(pphot, pran, ip, first_pass)) break;
      first_pass = false;

      // budget of mean free paths for this flight, carried across blocks
      tauremaining = (pphot->taup[ip] >= 0.) ? pphot->taup[ip] : GetOpticalDepth(pran);
      // References for momentum vectors
      Real& kr  = pphot->k1p[ip];
      Real& kth = pphot->k2p[ip];
      Real& kph = pphot->k3p[ip];
      bool thface = false;

      Real cth = cos(pphot->x2p[ip]);
      Real sth = sin(pphot->x2p[ip]);
      Real cph = cos(pphot->x3p[ip]);
      Real sph = sin(pphot->x3p[ip]);

      // Make sure kcart is set
      Real kx = kr*sth*cph + kth*cth*cph - kph*sph;
      Real ky = kr*sth*sph + kth*cth*sph + kph*cph;
      Real kz = kr*cth - kth*sth;

      // Steps already taken in this free flight, carried over from earlier Moves and
      // blocks in nmvp, plus those taken here, counted in iter.
      const int nmv0 = pphot->nmvp[ip];
      int iter = 0;

      // Move photon until requisite # of mean free paths or escape
      while( (tauremaining > 0.) && (pphot->statp[ip] == EVOLVING) &&
             (pphot->dtp[ip] > 0.) ) {
        // Tested before the step is counted, so nmvp only ever counts steps actually
        // taken.
        if (capmove > 0 && nmv0 + iter >= capmove) {
          pphot->statp[ip] = REMOVED;
          break;
        }
        iter++;

        // Compute cartesian positions
        Real r0 = pphot->x1p[ip];
        Real x0 = r0 * sth * cph;
        Real y0 = r0 * sth * sph;
        Real z0 = r0 * cth;

        // Compute distance to all faces
        Real dlr, dlt, dlp;
        bool ascend[3];

        // r face
        if (kr > 0.0) { // Can only intersect outer sphere
          Real ri = pco->x1f(pphot->i1p[ip]+1) / r0;
          Real delta = 1. + (SQR(ri) - 1.) / SQR(kr);
          dlr = kr * r0 * (sqrt(delta) - 1.);
          ascend[0] = true;
        } else if (kr < 0.0) { // Can intersect either sphere
          Real ri = pco->x1f(pphot->i1p[ip]) / r0;
          Real delta = 1.0 + (SQR(ri)-1.)/SQR(kr);
          if (delta < 0.) {
            // ray does not intersect inner sphere so must intersect outer
            ri = pco->x1f(pphot->i1p[ip]+1) / r0;
            delta = 1. + (SQR(ri) - 1.) / SQR(kr);
            dlr = -kr * r0 * (sqrt(delta) + 1.); //positive solution
            ascend[0] = true;
          } else {
            // ray intersects inner sphere first
            // one or two solutions -- pick shorter dlr
            dlr = r0 * kr * (sqrt(delta) - 1.);
            ascend[0] = false;
          }
        } else { // kr == 0
          Real ri = pco->x1f(pphot->i1p[ip]+1) / r0;
          if (ri > 1.) {
            dlr = r0 * sqrt(SQR(ri) - 1.);
            ascend[0] = true;
          } else {
            std::cout << "Warning: kr == 0 and ri < r0, absorbing photon" << std::endl;
            pphot->PrintPhoton(ip);
            pphot->statp[ip] = DESTROYED;
            break; // break out of while loop
          }
        }

        // theta face
        Real thi;
        if (kth > 0) {
          thi = pco->x2f(pphot->i2p[ip]+1);
          ascend[1] = true;
        } else if (kth < 0) {
          thi = pco->x2f(pphot->i2p[ip]);
          ascend[1] = false;
        } else {
          if (pphot->x2p[ip] < 0.5*PI) {
            thi = pco->x2f(pphot->i2p[ip]+1);
            ascend[1] = true;
          } else {
            thi = pco->x2f(pphot->i2p[ip]);
            ascend[1] = false;
          }
        }
        Real cthi = cos(thi);

        // impact parameters
        Real b2 = SQR(r0) * (1. - SQR(kr));
        Real bz = r0 * (cth - kr * kz);
        Real th_ninf = acos(-kz);
        Real th_pinf = acos(kz);
        //Real l_ext = (kz * b2 - r0 * kr * bz) / bz; // delta l
        Real l_ext = kz * b2 / bz - r0 * kr; // delta l
        Real cth_ext2 = SQR(kz) + SQR(bz)/b2;
        Real th_ext;
        if (bz < 0) {
          th_ext = acos(-sqrt(cth_ext2));
        } else {
          th_ext = acos(sqrt(cth_ext2));
        }

        // check for turning point
        Real lp, lm, lpa, lma;
        if ((l_ext > 0) && ((thi-th_ninf) * (thi-th_ext)) > 0.) {
          dlt = HUGE_NUMBER;
        } else if ((l_ext <= 0) && ((thi-th_ext) * (thi-th_pinf)) > 0.) {
          dlt = HUGE_NUMBER;
        } else { //No turning point
          //Real delta = b2*SQR(cthi)*(cth_ext2-SQR(cthi)); //delta should be positive
          //lm = (-bz*kz - sqrt(delta)) / (SQR(kz)-SQR(cthi)) - r0*kr;
          //lp = (-bz*kz + sqrt(delta)) / (SQR(kz)-SQR(cthi)) - r0*kr;
          // user muller's method
          Real aa = SQR(kz)-SQR(cthi);
          Real bb = 2.0*bz*kz;
          Real cc = SQR(bz) - b2*SQR(cthi);
          Real delta = std::max(0.0, bb*bb - 4.0*aa*cc);
          Real xx = -0.5 * (bb + std::copysign(std::sqrt(delta), bb));
          if (aa == 0.) {
            lm = cc/xx - r0*kr;
            lp = HUGE_NUMBER;
          } else {
            lm = xx/aa - r0*kr;
            lp = cc/xx - r0*kr;
          }
          if (lm <= 0.) {
            if (lp <= 0.)
              dlt = HUGE_NUMBER;
            else
              dlt = lp;
          } else if (lp <= 0.) {
            dlt = lm;
          } else {
            if (lp >= lm)
              dlt = lm;
            else
              dlt = lp;
          }
        }

        // phi face
        Real phii;
        if (kph > 0) {
          phii = pco->x3f(pphot->i3p[ip]+1);
          ascend[2] = true;
        } else if (kph < 0.0) {
          phii = pco->x3f(pphot->i3p[ip]);
          ascend[2] = false;
        }
        Real tphii;
        if (kph != 0.) {
          tphii = tan(phii);
          if (fabs(kx * tphii - ky) < TINY_NUMBER) {
            dlp = HUGE_NUMBER;
          } else {
            dlp = r0 * sth * (sph-tphii*cph) / (kx*tphii-ky);
            if (dlp < 0.) dlp = HUGE_NUMBER;
          }
        } else {
          dlp = HUGE_NUMBER;
        }


        if ((dlr <= dlt) && (dlr <= dlp)) {
          dl = dlr;
        } else if ((dlp <= dlt) && (dlp <= dlr)) {
          dl = dlp;
        } else if ((dlt <= dlr) && (dlt <= dlp)) {
          dl = dlt;
        }

        //checking turning point for theta
        if ((dl > l_ext) && (l_ext > 0.)) {
          if (kth < 0.) {
            cthi = cos(pco->x2f(pphot->i2p[ip]+1));
          } else if (kth > 0.) {
            cthi = cos(pco->x2f(pphot->i2p[ip]));
          }
          b2 = SQR(r0) * (1. - SQR(kr));
          bz = r0 * (cth - kr * kz);
          Real delta = b2 * SQR(cthi) * (cth_ext2 - SQR(cthi)); //delta should be positive
          Real lm = (-bz*kz - sqrt(delta)) / (SQR(kz) - SQR(cthi)) - kr*r0;
          Real lp = (-bz*kz + sqrt(delta)) / (SQR(kz) - SQR(cthi)) - kr*r0;
          /*Real aa = SQR(kz)-SQR(cthi);
          Real bb = 2.0*bz*kz;
          Real cc = SQR(bz) - b2*SQR(cthi);
          Real delta = std::max(0.0, bb*bb - 4.0*aa*cc);
          Real xx = -0.5 * (bb + std::copysign(std::sqrt(delta), bb));
          if (aa == 0.) {
            lm = cc/xx - r0*kr;
            lp = HUGE_NUMBER;
          } else {
            lm = xx/aa - r0*kr;
            lp = cc/xx - r0*kr;
          }*/
          if (lm <= 0) {
            if ( (lp > 0) && !(thface) )
              dlt = lp;
            else
              dlt = HUGE_NUMBER;
          } else {
            if (lp > 0)
              dlt = (lm > lp) ? lm : lp;
            else
              dlt = lm;
          }
          if (dlt <= dl) {
            ascend[1] = !(ascend[1]);
          }
        }

        int face;
        NextFace(dlr,dlt,dlp,face,dl);
        // set total extinction coefficient
        Real chi = abs_tau ? pphot->scp[ip] : (pphot->scp[ip] + pphot->acp[ip]);
        const Real alpha = StretchFactor(pphot,ip,chi,dl);
        const Real chi_str = alpha * chi;

        bool test = false;
        // Photon remains in cell
        if ((chi > 0.) && (dl * l_cgs > tauremaining / chi_str)) {
          // Use MRW if cell is sufficient optically thick
          bool mrw_success = false;
          if (mrw_ && MRWTrigger(pphot,ip,pphot->acp[ip]+pphot->scp[ip]))
            mrw_success = MRWStep(pphot,pran,ip);
          if (mrw_success) {
            if (UserWorkInMove != NULL) UserWorkInMove(pmcb,pphot,this,ip);
            if (pphot->statp[ip] != EVOLVING) break;
            tauremaining = GetOpticalDepth(pran);
            pphot->strp[ip] = 0.;
            continue;
          }

          if (!mrw_success) {
            if (pphot->statp[ip] != EVOLVING)
              break; // break out of while loop
            // compute distance remaining in cell
            dl = tauremaining / chi_str / l_cgs;
            pphot->dtp[ip] -= dl / c_code;
            // Update moments
            if (pmcb->call_moments) {
              Real dl_cgs = dl * l_cgs;
              if (abs_tau) {
                Real etaua = std::exp(-pphot->acp[ip] * dl_cgs);
                pmcb->UpdateMoments(pphot,dl_cgs,etaua,ip);
                pphot->wp[ip] *= etaua;
              } else {
                pmcb->UpdateMoments(pphot,dl_cgs,ip);
              }
            }
            ApplyStretch(pphot,ip,alpha,chi*l_cgs*dl);
            pphot->wp[ip] /= alpha;
            tauremaining = 0.;
            // Update postions
            pphot->x1p[ip] = sqrt(SQR(r0) + 2. * dl * kr * r0 + SQR(dl));
            pphot->x2p[ip] = acos((z0 + kz * dl) / pphot->x1p[ip]);
            pphot->x3p[ip] = atan2(y0 + ky * dl,x0 + kx * dl);
            if (pphot->x3p[ip] < 0.)
              pphot->x3p[ip] += 2.*PI;
            // k0p is the photon energy, not a unit time component: the coordinate time
            // advance over a path length dl is just dl (in units where c = 1).
            pphot->x0p[ip] += dl;

            // Update k vector
            cth = cos(pphot->x2p[ip]);
            sth = sin(pphot->x2p[ip]);
            cph = cos(pphot->x3p[ip]);
            sph = sin(pphot->x3p[ip]);
            kr  = kx * sth * cph + ky * sth * sph + kz * cth;
            kth = kx * cth * cph + ky * cth * sph - kz * sth;
            kph = -kx * sph + ky * cph;
          }
          //if (ptraj != NULL) ptraj->AddToTrajectory(pphot,ip);
          // Perform any user work
          if (UserWorkInMove != NULL) UserWorkInMove(pmcb,pphot,this,ip);
          break;
        } else { // Photon moves to next cell and reduce tauremaining
          // Update moments
          pphot->dtp[ip] -= dl / c_code;

          if (pmcb->call_moments) {
            Real dl_cgs = dl * l_cgs;
            if (abs_tau) {
              Real etaua = std::exp(-pphot->acp[ip] * dl_cgs);
              pmcb->UpdateMoments(pphot,dl_cgs,etaua,ip);
              pphot->wp[ip] *= etaua;
            } else {
              pmcb->UpdateMoments(pphot,dl_cgs,ip);
            }
          }
          // Update positions
          pphot->x1p[ip] = sqrt(SQR(r0) + 2. * dl * kr * r0 + SQR(dl));
          pphot->x2p[ip] = acos((z0 + kz * dl) / pphot->x1p[ip]);
          pphot->x3p[ip] = atan2(y0 + ky * dl,x0 + kx * dl);
          if (pphot->x3p[ip] < 0.)
            pphot->x3p[ip] += 2.*PI;
          // k0p is the photon energy, not a unit time component: the coordinate time
            // advance over a path length dl is just dl (in units where c = 1).
            pphot->x0p[ip] += dl;

          tauremaining -= chi_str * l_cgs * dl;
          ApplyStretch(pphot,ip,alpha,chi*l_cgs*dl);
          // Perform any user work, at the face and before the crossing: a hook that ended
          // the photon here (an escape surface, say) has the last word, and the crossing
          // would otherwise hand it to the boundary function
          if (UserWorkInMove != NULL) UserWorkInMove(pmcb,pphot,this,ip);
          if (pphot->statp[ip] != EVOLVING) break;
          // discrete diffusion: a face into a diffusion cell converts or returns the
          // photon instead of crossing; a returned photon has a new local direction
          if (ddmc_ && DDMCFaceTest(pphot,pran,ip,face,ascend)) {
            if (pphot->ddmcp[ip] != 0 || pphot->statp[ip] != EVOLVING) break;
            cth = cos(pphot->x2p[ip]);
            sth = sin(pphot->x2p[ip]);
            cph = cos(pphot->x3p[ip]);
            sph = sin(pphot->x3p[ip]);
            kx = kr*sth*cph + kth*cth*cph - kph*sph;
            ky = kr*sth*sph + kth*cth*sph + kph*cph;
            kz = kr*cth - kth*sth;
            continue;
          }
          // A crossing out of the block hands the photon to a boundary function, which
          // acts on the spherical components: they are brought to the face first, and a
          // function that turns the photon (a reflection) leaves them changed, so the
          // Cartesian direction then follows them.  After every other crossing the
          // Cartesian direction is unchanged and the spherical components follow it at
          // the new position
          bool leaving = false;
          if ((face == 0) || (face == 3) || (face == 5) || (face == 6))
            leaving = leaving || (ascend[0] ? (pphot->i1p[ip] + 1 > pmcb->ie)
                                            : (pphot->i1p[ip] - 1 < pmcb->is));
          if ((face == 1) || (face == 3) || (face == 4) || (face == 6))
            leaving = leaving || (ascend[1] ? (pphot->i2p[ip] + 1 > pmcb->je)
                                            : (pphot->i2p[ip] - 1 < pmcb->js));
          if ((face == 2) || (face == 4) || (face == 5) || (face == 6))
            leaving = leaving || (ascend[2] ? (pphot->i3p[ip] + 1 > pmcb->ke)
                                            : (pphot->i3p[ip] - 1 < pmcb->ks));
          Real kr_in = kr, kth_in = kth, kph_in = kph;
          if (leaving) {
            cth = cos(pphot->x2p[ip]);
            sth = sin(pphot->x2p[ip]);
            cph = cos(pphot->x3p[ip]);
            sph = sin(pphot->x3p[ip]);
            kr  = kx * sth * cph + ky * sth * sph + kz * cth;
            kth = kx * cth * cph + ky * cth * sph - kz * sth;
            kph = -kx * sph + ky * cph;
            kr_in = kr;
            kth_in = kth;
            kph_in = kph;
          }
          // move photon to next cell and update angular positions
          MovePhotonToNextZone(pphot,pco,pmcb,face,ascend,ip);
          if ((face == 1) || (face == 3) || (face == 4) || (face == 6))
            thface = true;
          cth = cos(pphot->x2p[ip]);
          sth = sin(pphot->x2p[ip]);
          cph = cos(pphot->x3p[ip]);
          sph = sin(pphot->x3p[ip]);
          if (kr != kr_in || kth != kth_in || kph != kph_in) {
            kx = kr*sth*cph + kth*cth*cph - kph*sph;
            ky = kr*sth*sph + kth*cth*sph + kph*cph;
            kz = kr*cth - kth*sth;
          } else {
            kr  = kx * sth * cph + ky * sth * sph + kz * cth;
            kth = kx * cth * cph + ky * cth * sph - kz * sth;
            kph = -kx * sph + ky * cph;
          }
          //if (ptraj != NULL) ptraj->AddToTrajectory(pphot,ip);
        }

      } // end while loop
      pphot->nmvp[ip] = nmv0 + iter;
      pmy_mcb->lb_nstep += iter;
    } while (ddmc_ && pphot->ddmcp[ip] != 0 && pphot->statp[ip] == EVOLVING); // passes

    // a walker's flight state was set when it was made one
    if (!ddmc_ || pphot->ddmcp[ip] == 0) pphot->taup[ip] = tauremaining;
    // Retire a photon whose free flight has run past the cap.  nmvp carries across Move
    // calls and blocks, which is what it takes to bound a flight; it is reset at each
    // scattering, in TransferPhotonsOnBlock.
    //
    // This repeats the loop's test because the loop cannot make it on the step that
    // matters: a photon leaving the block ends that step BUFFERED, so the loop exits on
    // its own condition and never sees the final count.  Without this the photon goes
    // on to the next block, possibly through an MPI message, only to be retired on its
    // first step there.  Any other status is already terminal, REMOVED included, so this
    // cannot fire twice.
    // This photon is done with whatever cell it was in, so the scattering-moment
    // contribution held back for it becomes one squared term in the error.
    pmy_mcb->FlushPendingErrors();
    if (capmove > 0 && pphot->nmvp[ip] >= capmove &&
        (pphot->statp[ip] == EVOLVING || pphot->statp[ip] == BUFFERED))
      pphot->statp[ip] = REMOVED;

  } // loop over ip

}

//----------------------------------------------------------------------------------------
//! \fn Real SphericalPolarPusher::CellWidth(Photon *pphot, int ip)
//! \brief smallest physical width of the photon's cell

Real SphericalPolarPusher::CellWidth(Photon *pphot, int ip) {
  const int i = pphot->i1p[ip], j = pphot->i2p[ip], k = pphot->i3p[ip];
  const Real r = 0.5 * (pcoord->x1f(i) + pcoord->x1f(i+1));
  const Real th = 0.5 * (pcoord->x2f(j) + pcoord->x2f(j+1));
  const Real dr = pcoord->x1f(i+1) - pcoord->x1f(i);
  const Real dth = r * (pcoord->x2f(j+1) - pcoord->x2f(j));
  const Real dph = r * std::sin(th) * (pcoord->x3f(k+1) - pcoord->x3f(k));
  return std::min(dr, std::min(dth, dph));
}
