//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file mc_sphere_isoth.cpp
//! \brief Monte Carlo transport through a uniform isothermal sphere.  The escape
//! surface is the sphere of radius <problem> radius, applied in UserWorkInMove; the
//! list's user columns are the birth energy, the scattering count at escape and the
//! unweighted path length, which the sphere_compton tools bin against the Kompaneets
//! Green's function.
//
//========================================================================================

// C++ headers
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../parameter_input.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../monte_carlo/montecarlo.hpp"
#include "../monte_carlo/photon.hpp"
#include "../monte_carlo/photonpusher.hpp"
#include "../globals.hpp"

#if !MONTE_CARLO_ENABLED
#error "This problem requires monte carlo"
#endif

namespace {
  // Global variables
  Real rad0,time0;
  Real energy0,tsource;
  bool srcdist,tnorm,planckdist;
  Real logemin, logemax;
  Real tau_rho_; // the sphere's density
  // spherical polar coordinates: the medium fills r < radius from the inner edge of the
  // mesh, where a shell behind the reflecting inner boundary stands for the point source
  bool spherical_;

  // function headers
  void SphericalEscape(MonteCarloBlock *pmcb, Photon *phot, PhotonPusher *ppusher, int ip);
  void TimedEscape(MonteCarloBlock *pmcb, Photon *phot, PhotonPusher *ppusher, int ip);
}


//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//  \brief monte carlo test problem generator
//========================================================================================

void MeshBlock::ProblemGenerator(ParameterInput *pin) {

  // Gas constant of the default hydrogen-helium mixture, so the temperature the
  // Monte Carlo inverts from this pressure is the one written here.
  Real heabund = pin->GetOrAddReal("problem","heabund",0.09);
  Real rideal = MonteCarloBlock::GasConstant(heabund);
  Real c = 2.99792458e10;
  Real temp = pin->GetReal("problem","temp");
  Real tau = pin->GetReal("problem","tau");
  Real rad0 = pin->GetReal("problem","radius");
  Real vel = pin->GetOrAddReal("problem","velocity",0.);
  // uniform: the sphere moves along z at velocity; homologous: an expansion,
  // v = velocity c r / radius radially, velocity the value at the surface
  std::string profile = pin->GetOrAddString("problem","velocity_profile","uniform");
  if (profile != "uniform" && profile != "homologous") {
    std::stringstream msg;
    msg << "### FATAL ERROR in ProblemGenerator" << std::endl
        << "velocity_profile = " << profile << " is not uniform or homologous" << std::endl;
    ATHENA_ERROR(msg);
  }
  const bool homologous = (profile == "homologous");
  const bool spherical = (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0);
  if (spherical && GENERAL_RELATIVITY) {
    std::stringstream msg;
    msg << "### FATAL ERROR in ProblemGenerator" << std::endl
        << "mc_sphere_isoth runs in spherical polar coordinates in flat spacetime only"
        << std::endl;
    ATHENA_ERROR(msg);
  }
  Real gamma = peos->GetGamma();
  // the velocity as a fraction of c, for the four-velocity of a relativistic build
  const Real beta0 = vel;
  vel *= c;

  Real mp = 1.6726e-24;
  Real sigmat = 6.65248e-25;
  Real kappaes = sigmat * (1. + 2.*heabund) / (mp * (1.+4.*heabund) );

  Real rho = tau / (kappaes * rad0);
  // Cells whose centre lies outside the sphere get a density floor (a single cell
  // holding the whole sphere is inside) and no velocity; the escape surface at rad0
  // keeps photons out of the floor region anyway.  The floor has to stay above the
  // hydro density floor: a cell floored up in density keeps its momentum, and the
  // kinetic energy that frees up becomes heat, 3e9 K in a cell at 0.1 c
  Real floor_frac = pin->GetOrAddReal("problem","rho_floor_frac",1.e-6);
#if GENERAL_RELATIVITY
  // c = 1 in the hydro: the velocity primitive is the spatial four-velocity gamma beta
  // and the pressure is in units of rho c^2 (InitUserMonteCarloData sets tgas_cgs so
  // the Monte Carlo reads the temperature back)
  AthenaArray<Real> bb;
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        Real r = std::sqrt(SQR(pcoord->x1v(i)) + SQR(pcoord->x2v(j)) + SQR(pcoord->x3v(k)));
        const bool inside = (r < rad0);
        Real rhoc = inside ? rho : rho*floor_frac;
        Real beta[3] = {0., 0., 0.};
        if (inside) {
          if (homologous) {
            beta[0] = beta0*pcoord->x1v(i)/rad0;
            beta[1] = beta0*pcoord->x2v(j)/rad0;
            beta[2] = beta0*pcoord->x3v(k)/rad0;
          } else {
            beta[2] = beta0;
          }
        }
        const Real lorentz = 1./std::sqrt(1. - SQR(beta[0]) - SQR(beta[1]) - SQR(beta[2]));
        phydro->w(IDN,k,j,i) = phydro->w1(IDN,k,j,i) = rhoc;
        phydro->w(IPR,k,j,i) = phydro->w1(IPR,k,j,i) = rideal*rhoc*temp/(c*c);
        phydro->w(IVX,k,j,i) = phydro->w1(IVX,k,j,i) = lorentz*beta[0];
        phydro->w(IVY,k,j,i) = phydro->w1(IVY,k,j,i) = lorentz*beta[1];
        phydro->w(IVZ,k,j,i) = phydro->w1(IVZ,k,j,i) = lorentz*beta[2];
      }
    }
  }
  peos->PrimitiveToConserved(phydro->w, bb, phydro->u, pcoord, is, ie, js, je, ks, ke);
#else
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        Real r = spherical ? pcoord->x1v(i)
                 : std::sqrt(SQR(pcoord->x1v(i)) + SQR(pcoord->x2v(j))
                             + SQR(pcoord->x3v(k)));
        const bool inside = (r < rad0);
        Real rhoc = inside ? rho : rho*floor_frac;
        phydro->u(IDN,k,j,i) = rhoc;
        // in spherical polar coordinates the momenta are in the orthonormal basis: the
        // expansion is radial, the uniform flow along z has r and theta components
        if (homologous) {
          const Real f = inside ? rhoc*vel/rad0 : 0.0;
          if (spherical) {
            phydro->u(IM1,k,j,i) = f*r;
            phydro->u(IM2,k,j,i) = 0.0;
            phydro->u(IM3,k,j,i) = 0.0;
          } else {
            phydro->u(IM1,k,j,i) = f*pcoord->x1v(i);
            phydro->u(IM2,k,j,i) = f*pcoord->x2v(j);
            phydro->u(IM3,k,j,i) = f*pcoord->x3v(k);
          }
        } else if (spherical) {
          const Real th = pcoord->x2v(j);
          phydro->u(IM1,k,j,i) = inside ? rhoc*vel*std::cos(th) : 0.0;
          phydro->u(IM2,k,j,i) = inside ? -rhoc*vel*std::sin(th) : 0.0;
          phydro->u(IM3,k,j,i) = 0.0;
        } else {
          phydro->u(IM1,k,j,i) = 0.0;
          phydro->u(IM2,k,j,i) = 0.0;
          phydro->u(IM3,k,j,i) = inside ? rhoc*vel : 0.0;
        }
        phydro->u(IEN,k,j,i) = rideal*rhoc*temp/(gamma-1.0);
      }
    }
  }

  // add kinetic energy
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        phydro->u(IEN,k,j,i) += 0.5*SQR(phydro->u(IM1,k,j,i))/phydro->u(IDN,k,j,i);
        phydro->u(IEN,k,j,i) += 0.5*SQR(phydro->u(IM2,k,j,i))/phydro->u(IDN,k,j,i);
        phydro->u(IEN,k,j,i) += 0.5*SQR(phydro->u(IM3,k,j,i))/phydro->u(IDN,k,j,i);
      }
    }
  }
#endif
}

//========================================================================================
//! \fn void MonteCarlo::InitUserMonteCarloData(ParameterInput *pin)
//! \brief Initializes user data specific to MonteCarlo class
//========================================================================================

void MonteCarlo::InitUserMonteCarloData(ParameterInput *pin){

  nuser_var = 3;
#if GENERAL_RELATIVITY
  // the generator writes the pressure in units of rho c^2 with the gas constant of
  // the default composition, so the temperature is recovered with its inverse
  if (!pin->DoesParameterExist("problem","tgas_cgs")) {
    const Real c = 2.99792458e10;
    const Real heabund = pin->GetOrAddReal("problem","heabund",0.09);
    pin->SetReal("problem","tgas_cgs", c*c/MonteCarloBlock::GasConstant(heabund));
  }
#endif
  // With <problem> time set (a path length, c = 1) the photons stop there; otherwise
  // at the sphere
  Real time = pin->GetOrAddReal("problem","time",-1.);
  if (time > 0.) {
    EnrollUserWorkInMove(TimedEscape);
  } else
    EnrollUserWorkInMove(SphericalEscape);

}

//========================================================================================
//! \fn void MonteCarloBlock::MonteCarloProblemGenerator(ParameterInput *pin)
//! \brief Analogous to problem generator but used in support of InitializePhoton
//========================================================================================

void MonteCarloBlock::MonteCarloProblemGenerator(ParameterInput *pin) {

  // Set variables
  srcdist =pin->GetOrAddBoolean("problem","srcdist",false);
  rad0 = pin->GetReal("problem","radius");
  time0 = pin->GetOrAddReal("problem","time",-1.);
  spherical_ = (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0);
  if (spherical_ && (srcdist || time0 > 0.)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in MonteCarloProblemGenerator" << std::endl
        << "srcdist and time are not available in spherical polar coordinates"
        << std::endl;
    ATHENA_ERROR(msg);
  }
  {
    Real heabund = pin->GetOrAddReal("problem","heabund",0.09);
    Real mp = 1.6726e-24;
    Real sigmat = 6.65248e-25;
    Real kappaes = sigmat * (1. + 2.*heabund) / (mp * (1.+4.*heabund) );
    tau_rho_ = pin->GetReal("problem","tau") / (kappaes * rad0);
  }

  if (pmy_mc->emission_flag == EMISNONE) {
    planckdist = pin->GetOrAddBoolean("problem","planckdist",false);
    if (planckdist) {
      tsource = pin->GetReal("problem","tsource");
    } else {
      Real x0 = pin->GetReal("problem","x0");
      Real temp = pin->GetReal("problem","temp");
      Real kb = 1.380649e-16;
      energy0 = kb*temp*x0;
    }
  } else if (pmy_mc->emission_flag == EMISFF) {
    // Set the energy boundaries for free-free emission
    tnorm = pin->GetOrAddBoolean("problem","tnorm",false);
    if (tnorm) {
      // interpret as xmin/xmax with x=E/(kb*T)
      Real kb = 1.380649e-16;
      logemin = log(kb*pin->GetReal("problem", "emin"));
      logemax = log(kb*pin->GetReal("problem", "emax"));
    } else {
      // interpret as emin/emax in eV
      Real everg = 1.6021772e-12;
      logemin = log(everg*pin->GetReal("problem", "emin"));
      logemax = log(everg*pin->GetReal("problem", "emax"));
    }
  }

  // Deterime cell of initial photon, which is asssumed to include
  // the origin if more than one cell is specified for each direction
  int i1start = -1, i2start = -1, i3start = -1;
  for(int i=is; i<=ie; i++) {
    if ((0. > pcoord->x1f(i)) && (0. <= pcoord->x1f(i+1)))
      i1start = i;
  }
  for(int i=js; i<=je; i++) {
    if ((0. > pcoord->x2f(i)) && (0. <= pcoord->x2f(i+1)))
      i2start = i;
  }
  for(int i=ks; i<=ke; i++) {
    if ((0. > pcoord->x3f(i)) && (0. <= pcoord->x3f(i+1)))
      i3start = i;
  }
  bool has_origin = (i1start >= 0) && (i2start >= 0) && (i3start >= 0);
  // in spherical polar coordinates the source is the shell at the inner edge of the
  // mesh, shared among the blocks there by solid angle
  Real share = 1.;
  if (spherical_) {
    const Real r_in = pmy_block->pmy_mesh->mesh_size.x1min;
    has_origin = (pcoord->x1f(is) <= r_in + 1.e-12*std::abs(r_in));
    share = 0.5*(std::cos(pcoord->x2f(js)) - std::cos(pcoord->x2f(je+1)))
            *(pcoord->x3f(ke+1) - pcoord->x3f(ks))/(2.*PI);
  }

  // With no emission function the block has to be given its photon count; the point
  // source goes to the block holding the origin.  Free-free emission uses the standard
  // per-cell emission array, which is already zero (to the floor) outside the sphere.
  if (pmy_mc->emission_flag == EMISNONE)
    nphremain = has_origin ? static_cast<int64_t>(std::llround(
                    share*static_cast<Real>(pin->GetInteger64("montecarlo","nphot")))) : 0;

  // The random-walk step and the DDMC lattice are for cells wholly inside the
  // sphere: a cell the escape surface cuts is not the uniform medium either assumes.
  // Over the ghost cells too, so that the DDMC lattice reads the same mask for a
  // neighbour's cell as that neighbour does
  if (accel_mask.GetSize() > 0) {
    for (int k=0; k<accel_mask.GetDim3(); k++) {
      for (int j=0; j<accel_mask.GetDim2(); j++) {
        for (int i=0; i<accel_mask.GetDim1(); i++) {
          Real rmax = 0.;
          if (spherical_) {
            rmax = pcoord->x1f(i+1);
          } else {
            for (int c=0; c<8; c++) {
              Real x = (c & 1) ? pcoord->x1f(i+1) : pcoord->x1f(i);
              Real y = (c & 2) ? pcoord->x2f(j+1) : pcoord->x2f(j);
              Real z = (c & 4) ? pcoord->x3f(k+1) : pcoord->x3f(k);
              rmax = std::max(rmax, std::sqrt(x*x + y*y + z*z));
            }
          }
          accel_mask(k,j,i) = (rmax < rad0) ? 1 : 0;
        }
      }
    }
  }

  // Report the volume actually laid down inside the sphere, since the cells are in or
  // out by their centres
  Real vin = 0.;
  for (int k=ks; k<=ke; k++)
    for (int j=js; j<=je; j++)
      for (int i=is; i<=ie; i++)
        if (rho(k,j,i) > 0.5*tau_rho_) vin += pcoord->vol(k,j,i);
  if (pmy_mc->verbose && vin > 0.) {
    Real tmin = HUGE_NUMBER, tmax = 0., rmin = HUGE_NUMBER, rmax = 0.;
    for (int k=ks; k<=ke; k++)
      for (int j=js; j<=je; j++)
        for (int i=is; i<=ie; i++) {
          tmin = std::min(tmin, tgas(k,j,i)); tmax = std::max(tmax, tgas(k,j,i));
          rmin = std::min(rmin, rho(k,j,i)); rmax = std::max(rmax, rho(k,j,i));
        }
    std::cout << "sphere block " << pmy_block->gid << ": volume inside / cell volume = "
              << vin/(4./3.*PI*rad0*rad0*rad0) << (has_origin ? " (holds the origin)" : "")
              << "; rho " << rmin << " .. " << rmax << ", T " << tmin << " .. " << tmax
              << std::endl;
  }

}

//========================================================================================
//! \fn void MonteCarloBlock::InitializePhoton(Photon *pphot, int ips, int ipe, int etype)
//! \brief Initializes Photon packets before integration
//========================================================================================

void MonteCarloBlock::InitializePhoton(Photon *pphot, int ips, int ipe, int etype) {

  // Free-free photons are spread over the cells in proportion to their emission
  if (pmy_mc->emission_flag == EMISFF)
    SetEmissionCellWeight(pphot,ips,ipe);

  // The cell of this block that holds the origin, for the point source.  Found here
  // and not kept from the problem generator, which runs for every block and would
  // leave the last block's values
  int i1origin = -1, i2origin = -1, i3origin = -1;
  if (pmy_mc->emission_flag == EMISNONE && spherical_) {
    // the shell at the inner edge: the first radial cell, the angular cell per photon
    const Real r_in = pmy_block->pmy_mesh->mesh_size.x1min;
    if (pcoord->x1f(is) <= r_in + 1.e-12*std::abs(r_in)) {
      i1origin = is;
      i2origin = js;
      i3origin = ks;
    }
  } else if (pmy_mc->emission_flag == EMISNONE) {
    for (int i=is; i<=ie; i++)
      if ((0. > pcoord->x1f(i)) && (0. <= pcoord->x1f(i+1))) i1origin = i;
    for (int j=js; j<=je; j++)
      if ((0. > pcoord->x2f(j)) && (0. <= pcoord->x2f(j+1))) i2origin = j;
    for (int k=ks; k<=ke; k++)
      if ((0. > pcoord->x3f(k)) && (0. <= pcoord->x3f(k+1))) i3origin = k;
  }
  if (pmy_mc->emission_flag == EMISNONE) {
    if (ipe >= ips && (i1origin < 0 || i2origin < 0 || i3origin < 0)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in MonteCarloBlock::InitializePhoton" << std::endl
          << "point-source photons on a block that does not hold the origin" << std::endl;
      ATHENA_ERROR(msg);
    }
  }

  for (int ip=ips; ip<=ipe; ip++) {

    // user[0] birth energy (set below), user[1] scattering count at escape,
    // user[2] unweighted path length
    pphot->user[1][ip] = 0.;
    pphot->user[2][ip] = 0.;

    // Set status flag
    pphot->statp[ip] = EVOLVING;

    // Initialize Photon weights, energy, direction, polarization
    if (pmy_mc->emission_flag == EMISNONE) {
      // the point source: this block holds the origin, in the cell found below
      pphot->i1p[ip] = i1origin;
      pphot->i2p[ip] = i2origin;
      pphot->i3p[ip] = i3origin;
      pphot->wp[ip] = 1.0;
      if (planckdist)
        pphot->ep[ip] = PlanckDist(tsource,pran);
      else
        pphot->ep[ip] = energy0;

      // Initialize Stokes vector
      if (IsPolarized(pphot->polarized)) {
        pphot->sip[ip] = 1.0;
        pphot->sqp[ip] = 0.0;
        pphot->sup[ip] = 0.0;
        pphot->svp[ip] = 0.0;
      }
      // Generate initial angle parameters
      Real phi = 2. * PI * pran->uniform();
      Real cphi = cos(phi);
      Real sphi = sin(phi);

      Real cth = 2. * pran->uniform() - 1.;
      Real sth = sqrt(1. - SQR(cth));

      // Initialize wave vector with isotropic distribution
      pphot->k1p[ip] = sth*cphi;
      pphot->k2p[ip] = sth*sphi;
      pphot->k3p[ip] = cth;
      // k0p is the photon energy (set via ep); the light-travel time bookkeeping
      // below now divides by c explicitly instead of stashing 1/c in k0p.

      // Get initial position of photon
      if (spherical_) {
        // on the shell a hair inside the inner edge, uniform over the block's part of
        // it; the direction above is isotropic in the orthonormal basis, and the
        // reflecting boundary returns the inward half
        const Real cmax = std::cos(pcoord->x2f(js)), cmin = std::cos(pcoord->x2f(je+1));
        const Real th = std::acos(cmin + (cmax - cmin)*pran->uniform());
        const Real ph = pcoord->x3f(ks) + (pcoord->x3f(ke+1) - pcoord->x3f(ks))
                                          *pran->uniform();
        pphot->x1p[ip] = pcoord->x1f(is) + 1.e-6*(pcoord->x1f(is+1) - pcoord->x1f(is));
        pphot->x2p[ip] = std::min(std::max(th, pcoord->x2f(js)), pcoord->x2f(je+1));
        pphot->x3p[ip] = std::min(std::max(ph, pcoord->x3f(ks)), pcoord->x3f(ke+1));
        pphot->x0p[ip] = 0.; //time
        pphot->i2p[ip] = je;
        for (int j=js; j<=je; j++)
          if (pphot->x2p[ip] < pcoord->x2f(j+1)) { pphot->i2p[ip] = j; break; }
        pphot->i3p[ip] = ke;
        for (int k=ks; k<=ke; k++)
          if (pphot->x3p[ip] < pcoord->x3f(k+1)) { pphot->i3p[ip] = k; break; }
      } else if (srcdist) {
        // Model an exponential weight time distribuion
        Real x = pran->uniform();
        while (x <= 0.)
          x = pran->uniform();
        Real dev = pran->uniform();
        while (sin(PI*x)*x < 0.57923*dev) {
          // Yields nearly exponential escape time distribution
          //while (sin(PI*x)/(x*PI) < dev) {
          x = pran->uniform();
          while (x <= 0.)
            x = pran->uniform();
          dev = pran->uniform();
        }

        Real r0 = x*rad0;
        Real phi = 2. * PI * pran->uniform();
        Real cphi = cos(phi);
        Real sphi = sin(phi);

        Real cth = 2. * pran->uniform() - 1.;
        Real sth = sqrt(1. - SQR(cth));

        pphot->x1p[ip] = r0*sth*cphi;
        pphot->x2p[ip] = r0*sth*sphi;
        pphot->x3p[ip] = r0*cth;
        pphot->x0p[ip] = 0.; //time
      } else {
        // Initialize photon at the origin
        pphot->x1p[ip] = 0.;
        pphot->x2p[ip] = 0.;
        pphot->x3p[ip] = 0.;
        pphot->x0p[ip] = 0.; //time
      }

    } else if (pmy_mc->emission_flag == EMISFF) {
      // Cell and weight were set above; position uniform in the cell, energy from the
      // free-free emission function
      GetZonePosition(pphot,pran,pcoord,ip);
      pphot->x0p[ip] = 0.; //time
      if(tnorm) {
        Real logtg = log(tgas(pphot->i3p[ip],pphot->i2p[ip],pphot->i1p[ip]));
        PhotonEmitFreeFree(this,pphot,logemin+logtg,logemax+logtg,ip);
      } else{
        PhotonEmitFreeFree(this,pphot,logemin,logemax,ip);
      }
    }

    // Set status flag and the time budget; with no budget the pusher takes no step and
    // the block loop scatters the photon in place forever
    pphot->dtp[ip] = pmy_mc->tmax;
    if (pphot->wp[ip] < 0.0)
      pphot->statp[ip] = DESTROYED;
    else
      pphot->statp[ip] = EVOLVING;


    pphot->user[0][ip] = pphot->ep[ip];
    pphot->nscp[ip] = 0;

    // Initialize the absorption and scattering extinction coefficients
    // to the values appropriate in the emitted zone
    pphot->acp[ip] = AbsorptionOpacity(this,pphot,ip);
    pphot->scp[ip] = ScatteringOpacity(this,pphot,ip);
  } // loop over ip

}

namespace {

// Used to evalue photons time distribution as fixed spherical
// escape surface
void SphericalEscape(MonteCarloBlock *pmcb, Photon *pphot, PhotonPusher *ppusher,
                     int ip) {

  pphot->user[2][ip] += ppusher->dl;

  // First check radius condition
  Real r = spherical_ ? pphot->x1p[ip]
           : sqrt(SQR(pphot->x1p[ip])+SQR(pphot->x2p[ip])+SQR(pphot->x3p[ip]));
  if (r >= rad0) {
    // Back the photon up to the sphere along its direction; the pushers advance x0p by
    // the path length, so the correction is a length too.  The general pusher's k
    // carries the energy, so it is normalized here.  In spherical polar coordinates the
    // surface is the outer boundary of the mesh and the overshoot a hair, so the
    // photon is put on the surface
    Real dr = r-rad0;
    pphot->x0p[ip] -= dr;
    pphot->user[2][ip] -= dr;
    if (spherical_) {
      pphot->x1p[ip] = rad0;
    } else {
      Real kn = sqrt(SQR(pphot->k1p[ip])+SQR(pphot->k2p[ip])+SQR(pphot->k3p[ip]));
      pphot->x1p[ip] -= pphot->k1p[ip]/kn*dr;
      pphot->x2p[ip] -= pphot->k2p[ip]/kn*dr;
      pphot->x3p[ip] -= pphot->k3p[ip]/kn*dr;
    }

    pphot->user[1][ip] = pphot->nscp[ip];
    pphot->statp[ip] = ESCAPED;
  }

}

// Used to test photons radial distributions after a fixed travel time
void TimedEscape(MonteCarloBlock *pmcb, Photon *pphot, PhotonPusher *ppusher,
                 int ip) {

  // First check radius condition
  Real r = sqrt(SQR(pphot->x1p[ip])+SQR(pphot->x2p[ip])+SQR(pphot->x3p[ip]));
  Real kn = sqrt(SQR(pphot->k1p[ip])+SQR(pphot->k2p[ip])+SQR(pphot->k3p[ip]));
  if (r >= rad0) {
    Real dr = r-rad0;
    pphot->x0p[ip] -= dr;
    pphot->x1p[ip] -= pphot->k1p[ip]/kn*dr;
    pphot->x2p[ip] -= pphot->k2p[ip]/kn*dr;
    pphot->x3p[ip] -= pphot->k3p[ip]/kn*dr;

    pphot->user[1][ip] = pphot->nscp[ip];
    pphot->statp[ip] = ESCAPED;
  }
  // Then check the path condition (x0p is the path length) so the photon is not
  // carried past time0
  if (pphot->x0p[ip] >= time0) {
    Real dt = pphot->x0p[ip] - time0;
    pphot->x0p[ip] -= dt;
    pphot->x1p[ip] -= pphot->k1p[ip]/kn*dt;
    pphot->x2p[ip] -= pphot->k2p[ip]/kn*dt;
    pphot->x3p[ip] -= pphot->k3p[ip]/kn*dt;

    pphot->user[1][ip] = pphot->nscp[ip];
    pphot->statp[ip] = ESCAPED;
  }
}

} //namespace
