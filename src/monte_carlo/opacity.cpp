//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//!  \file opacity.cpp
//!  \brief contains functions related to setting absorption and scattering opacity

// C++ headers
#include <stdexcept>
#include <vector>

// Athena++ headers
#include "montecarlo.hpp"
#include "mcutils.hpp"
#include "../globals.hpp"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

// SWD: remove or reconfigure
// Lookup table parameters -- chosen to match GRMONTY (Dolence et al. 2009) defaults
#define MINE 1.e-12
#define MAXE 1.e6
#define MINT 1.e-4
#define MAXT 1.e4
#define NE 220
#define NT 80

// Global variable definitions
Real xsect[NE + 1][NT + 1];
Real dle, dlt, lmine, lmint;
static Real kappad = 1.;
static Real albedo = 1.;
//----------------------------------------------------------------------------------------
//! \fn Real NoOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//  \brief return zero for extinction coeffictent

Real NoOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {

  return 0.;
}


//----------------------------------------------------------------------------------------
//! \fn Real FreeFreeAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//  \brief calculation extinction coefficient for free-free absorption

Real FreeFreeAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {

  // chi_ff = [ffnrm n_e n_ion / sqrt(T)] nu^{-3} (1 - exp(-h nu / k T)).  The bracket
  // and 1/(k T) are per cell and come from ff_cell, filled by
  // MonteCarloBlock::ComputeFreeFreePrefactor.
  
  const Real energy = pphot->ep[ip];
  const int i1 = pphot->i1p[ip];
  const int i2 = pphot->i2p[ip];
  const int i3 = pphot->i3p[ip];

  const Real h = 6.62607015e-27;
  const Real nu = energy / h;
  const Real ehnu = exp(-energy * pmcb->ff_cell(1,i3,i2,i1));

  return pmcb->ff_cell(0,i3,i2,i1) * (1. - ehnu) / (nu * nu * nu);

}

//----------------------------------------------------------------------------------------
//! \fn Real DustAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//! \brief calculation extinction coefficient for dust absorption

Real DustAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {

  int &i1 = pphot->i1p[ip];
  int &i2 = pphot->i2p[ip];
  int &i3 = pphot->i3p[ip];
  Real &energy = pphot->ep[ip];
  Real kapdust = kappad*1.5e13*(1.-albedo)/albedo;
  return kapdust*pmcb->rho(i3,i2,i1);

}

//----------------------------------------------------------------------------------------
//! \fn Real ThomsonOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//  \brief calculation extinction coefficient for Thomson scattering

Real ThomsonOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {

  int &i1 = pphot->i1p[ip];
  int &i2 = pphot->i2p[ip];
  int &i3 = pphot->i3p[ip];

  Real sigmat = 6.65248e-25;
  Real nel = pmcb->species(0,i3,i2,i1);

  return nel * sigmat;
}

//----------------------------------------------------------------------------------------
//! \fn Real ComptonOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//  \brief Returns compton cross section via lookup table

Real ComptonOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {

  int &i1 = pphot->i1p[ip];
  int &i2 = pphot->i2p[ip];
  int &i3 = pphot->i3p[ip];
  Real &energy = pphot->ep[ip];

  Real kmec2 = 1.68638e-10;
  Real mec2 = 8.18711e-7;

  Real theta = pmcb->tgas(i3,i2,i1)* kmec2;
  Real edim = energy / mec2;

  if (edim >= MAXE) pphot->statp[ip] = DESTROYED;
  if ((theta > MINT) && (edim > MINE) && ((edim >= MAXE) || (theta >= MAXT))
      && pmcb->pmy_mc->verbose) {
    std::cout << "Warning: out of range parameter in Compton Opacity: "
              << edim << " " << theta << std::endl
              << "Assuming Thomson cross section." << std::endl;
  }

  Real nel = pmcb->species(0,i3,i2,i1);
  return ComptonSigma(edim, theta) * nel;

}

//----------------------------------------------------------------------------------------
//! \fn Real ComptonSigma(Real edim, Real theta)
//! \brief the thermal Compton cross section [cm^2] from the lookup table; Thomson
//! outside its range

Real ComptonSigma(Real edim, Real theta) {

  Real sigmat = 6.65248e-25;

  if (theta <= MINT) {
    if (edim <= MINE) return sigmat;
    return KleinNishina(2.*edim) * sigmat;
  }
  if (edim <= MINE) return sigmat;
  if ((edim < MAXE) && (theta < MAXT)) {
    Real le = log10(edim);
    Real lt = log10(theta);
    Real xi = (le - lmine) / dle;
    Real xj = (lt - lmint) / dlt;
    int i = static_cast<int>(xi);
    int j = static_cast<int>(xj);
    xi -= i;
    xj -= j;

    Real lxsect = (1.-xi) * ( (1.-xj) * xsect[i  ][j] + xj * xsect[i  ][j+1] )
                    + xi  * ( (1.-xj) * xsect[i+1][j] + xj * xsect[i+1][j+1] );
    return pow(10., lxsect);
  }
  return sigmat;
}
//----------------------------------------------------------------------------------------
//! \fn Real ResonanceLineOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//  \brief opacity due resonance line for thermal distribution of atoms
//
Real ResonanceLineOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {

  int &i1 = pphot->i1p[ip];
  int &i2 = pphot->i2p[ip];
  int &i3 = pphot->i3p[ip];
  Real denscatterers;
  Real &energy = pphot->ep[ip];

  Real h_cgs = MCConstants::h_cgs;
  Real tgas = pmcb->tgas(i3, i2, i1);

  Real nH = pmcb->species(0,i3,i2,i1);

  //if (pmcb->pmy_block->pmy_mesh->ncycle > 1)
  //printf("%g %g %g %g %g %g\n",nH,XsecVoigt(energy / h, tgas),tgas, energy,pmcb->rho(i3,i2,i1),pmcb->scalars(i3,i2,i1));
  
  return nH * XsecVoigt(energy / h_cgs, tgas);
}

//----------------------------------------------------------------------------------------
//! \fn Real DustScatteringOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//! \brief calculation extinction coefficient for dust scattering

Real DustScatteringOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {

  int &i1 = pphot->i1p[ip];
  int &i2 = pphot->i2p[ip];
  int &i3 = pphot->i3p[ip];
  Real &energy = pphot->ep[ip];
  Real kapdust = kappad*1.5e13;

  return kapdust*pmcb->rho(i3,i2,i1);

}

//----------------------------------------------------------------------------------------
//! \fn void GenerateComptonTable(int io)
//! \brief Generates lookup table used by ComptonOpacity()
//
// Computes look up table for integrated cross section of a Maxwellian distribution of
// electrons. Current version uses direct integration asin GRMONTY rather than
// approximate method of PSS.  Values are chosen to match GRMONTY (Dolence+ 2009) defaults
//
// Called once per process by the MonteCarlo constructor, on every rank together: with
// io > 0 each rank computes a contiguous share of the energy rows and the rows are
// gathered on all ranks, which gives the same table as a serial build.  xsect and the
// four scale factors are file-scope globals; a second call returns at once.
//
// io == 2 also writes the table to disk, from rank 0; io == 0 reads it on every rank.

void GenerateComptonTable(int io) {
  static bool table_built = false;
  if (table_built) return;

  if (io > 0) {
    // generate table from scratch
    dle = log10(MAXE / MINE) / NE;
    dlt = log10(MAXT / MINT) / NT;
    lmine = log10(MINE);
    lmint = log10(MINT);

    // the rows [row_lo, row_hi) of rank r, as offsets and counts of Reals into xsect
    const int nrank = Globals::nranks;
    std::vector<int> offset(nrank), count(nrank);
    for (int r = 0; r < nrank; ++r) {
      const int row_lo = (NE + 1)*r/nrank, row_hi = (NE + 1)*(r + 1)/nrank;
      offset[r] = row_lo*(NT + 1);
      count[r] = (row_hi - row_lo)*(NT + 1);
    }
    const int row_lo = offset[Globals::my_rank]/(NT + 1);
    const int row_hi = row_lo + count[Globals::my_rank]/(NT + 1);
    for (int i = row_lo; i < row_hi; ++i) {
      Real energy = pow(10.,lmine + i * dle);
      for (int j = 0; j <= NT; ++j) {
        Real theta = pow(10.,lmint + j * dlt);
        xsect[i][j] = log10( ComptonCrossSection(energy,theta) );
      }}
#ifdef MPI_PARALLEL
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, &xsect[0][0], count.data(),
                   offset.data(), MPI_ATHENA_REAL, MPI_COMM_WORLD);
#endif
    if (io == 2 && Globals::my_rank == 0) {
      // open file for output
      FILE *pfile;
      std::string fname;
      fname.assign("comptontable.out");
      std::stringstream msg;
      if ((pfile = fopen(fname.c_str(),"w")) == NULL) {
        msg << "### FATAL ERROR in function [GenerateComptonTable]"
            <<std::endl<< "Output file '" <<fname<< "' could not be opened" <<std::endl;
        throw std::runtime_error(msg.str().c_str());
      }

      // write table
      Real data[NT+1];
      for (int i=0; i<=NE; ++i) {
        for (int j=0; j<=NT; ++j) {
          data[j] = xsect[i][j];
        }
        fwrite(data,sizeof(Real),static_cast<size_t>(NT+1),pfile);
      }
      fclose(pfile);
    }
  } else {
    // open file for output
    FILE *pfile;
    std::string fname;
    //if (Globals::my_rank == 0)
    //  std::cout << "Reading in table for Compton cross section." << std::endl;
    fname.assign("comptontable.out");
    std::stringstream msg;
    if ((pfile = fopen(fname.c_str(),"r")) == NULL) {
      msg << "### FATAL ERROR in function [GenerateComptonTable]"
          <<std::endl<< "Input file '" <<fname<< "' could not be opened" <<std::endl;
      throw std::runtime_error(msg.str().c_str());
    }

    // set global variables
    dle = log10(MAXE / MINE) / NE;
    dlt = log10(MAXT / MINT) / NT;
    lmine = log10(MINE);
    lmint = log10(MINT);
    // read table from file
    for (int i = 0; i <= NE; ++i) {
      for (int j = 0; j <= NT; ++j) {
        Real data;
        fread(&data, sizeof(Real), 1, pfile);
        //if (i == 0) printf("%g ",data);
        xsect[i][j] = data;
      }}

    fclose(pfile);
  }

  // Only after the table is actually populated: both branches above throw on a file they
  // cannot open, and a failure must not be remembered as a success by the next block.
  table_built = true;
}
//----------------------------------------------------------------------------------------
//! \fn Real ComptonCrossSection(Real energy, Real theta)
//! \brief Computes compton cross section for GenerateComptonTable

Real ComptonCrossSection(Real energy, Real theta) {

  Real sigmat = 6.65248e-25;

  if (theta < MINT) {
    if (energy < MINE)
      return sigmat;
    else
      return KleinNishina(2.*energy) * sigmat;
  }

  Real dmu = 0.05;
  Real dgam = theta * 0.05;
  Real xsect = 0.;
  for (int i=0; i<40; ++i) {
    Real mu = (0.5 + static_cast<Real>(i)) * dmu - 1.;
    for (int j=0; j<240; ++j) {
      Real gamma = 1.0 + (0.5 + static_cast<Real>(j)) * dgam;
      Real velc = sqrt(1. - 1. / SQR(gamma));
      Real x = 2.0 * energy * gamma * (1. - mu * velc);
      xsect += dmu * dgam * Maxwell(theta,gamma) * KleinNishina(x) * (1. - mu * velc);
    }
  }
  return 0.5 * xsect * sigmat;
}

//----------------------------------------------------------------------------------------
//! \fn Real Maxwell(Real theta, Real gamma)
//! \brief Computes maxwell distribution for total_compton_xsect

Real Maxwell(Real theta, Real gamma)
{
  // K_2(z) e^z for z = 1/theta.  Below theta = 0.01 use the large-argument expansion
  // K_2(z) e^z = sqrt(pi/2z) [1 + 15/(8z) + 105/(128 z^2) + ...], accurate to 1e-5 at
  // the switch.
  Real K2exp;
  if (theta < 0.01)
    K2exp = sqrt(0.5 * PI * theta) * (1. + 1.875 * theta + 0.8203125 * SQR(theta));
  else
    K2exp = BessK(2,1. / theta) * exp(1. / theta);

  return gamma * sqrt(SQR(gamma) - 1.) * exp((1. - gamma) / theta) / (theta * K2exp);
}

//----------------------------------------------------------------------------------------
//! \fn Real KleinNishina(Real x)
//! \brief Computes Klein-Nishina correction for total_compton_xsect

Real KleinNishina(Real x)
{

  if (x < 0.001)
    return (1. - x);
  else
    return 0.75 / x * ( (1. - 4. / x * (1. + 2. / x) ) * log(1. + x) +
                        0.5 + 8. / x - 0.5 / SQR(1. + x) );

}

//----------------------------------------------------------------------------
//! \fn Real ResLinePre()
//! \brief Species dependent prefactor
// SWD: no longer need -- remove?
Real ResLinePre() {

  Real charge = MCConstants::ec;
  Real melectron = MCConstants::me_cgs;
  Real c_cgs = MCConstants::c_cgs;
  Real osc_strength = 0.4164;

  return PI*charge*charge / (melectron*c_cgs) * osc_strength;
}

//----------------------------------------------------------------------------
//! \fn Real xsec_lorentzian(Real nu)
//! \brief lorentzian cross section, used for testing

Real XsecLorentzian(Real nu) {

  Real lorwidth = MCConstants::lorwidth_lya;
  Real nu0 = MCConstants::nu_lya;

  Real lineprofile = lorwidth/ PI / ( SQR(nu-nu0) + SQR(lorwidth) );

  Real pre = MCConstants::res_osc * MCConstants::oscf_lya;
  Real sigmatot = pre * lineprofile;

  return sigmatot;
}

//-------------------------------------------------------------------------
//! \fn Real XsecDoppler(Real nu, Real tgas)
//! \brief Doppler cross section, used for testing

Real XsecDoppler(Real nu, Real tgas) {


  Real kb = MCConstants::kb_cgs;
  Real mass = MCConstants::mH_cgs;
  Real vth = sqrt(2.0 * kb * tgas / mass);

  Real c_cgs= MCConstants::c_cgs;
  Real lorwidth = MCConstants::lorwidth_lya;
  Real nu0 = MCConstants::nu_lya;

  Real doppwidth = nu0 * vth / c_cgs;
  Real x = (nu-nu0)/doppwidth;
  Real lineprofile = exp(-x*x) / sqrt(PI) / doppwidth;

  Real pre = MCConstants::res_osc * MCConstants::oscf_lya;
  Real sigmatot = pre * lineprofile;

  return sigmatot;

}

//------------------------------------------------------------
//! \fn Real XsecVoigt(Real nu, Real tgas)
//! \brief Voigt cross section

Real XsecVoigt(Real nu, Real tgas) {

  Real kb = MCConstants::kb_cgs;
  Real mass = MCConstants::mH_cgs;
  Real vth = sqrt(2.0 * kb * tgas / mass);

  Real c_cgs = MCConstants::c_cgs;
  Real lorwidth = MCConstants::lorwidth_lya;
  Real nu0 = MCConstants::nu_lya;

  Real doppwidth = nu0 * vth / c_cgs;
  Real a = lorwidth / doppwidth;
  Real x = (nu-nu0)/doppwidth;

  std::complex<double> z(x, a);
  std::complex<double> f = ZetaVoigt(z);

  Real H = f.imag() / sqrt(PI);
  Real lineprofile = H / sqrt(PI) / doppwidth;
  Real pre = MCConstants::res_osc * MCConstants::oscf_lya;

  Real sigmatot = pre * lineprofile;
  return sigmatot;
}

//----------------------------------------------------------------------------------------
//! \fn Real TableAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip)
//! \brief the tabulated absorption extinction [1/cm] at the photon's energy
//
// Mean reading: the value of the group holding the energy, or with two_band the value
// of the photon's band in it; below the bottom edge the first group's, above the top
// edge (extension groups included) what table_above says: the last group's, the analytic
// free-free at the energy, or nothing.  Edge reading: linear in log E between the two
// nodes that bracket the energy, clamped to the ends.

Real TableAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip) {
  const OpacityTable *tab = pmcb->pmy_mc->optab;
  const int i1 = pphot->i1p[ip], i2 = pphot->i2p[ip], i3 = pphot->i3p[ip];
  const Real energy = pphot->ep[ip];
  if (tab->groups == TABLE_GROUPS_EDGE) {
    int k;
    Real xk;
    tab->EnergyNode(energy, k, xk);
    return (1.-xk) * pmcb->TableExtinction(i3,i2,i1,k)
           + xk * pmcb->TableExtinction(i3,i2,i1,k+1);
  }
  const int g = tab->GroupIndex(energy);
  if (g >= 0) {
    if (!pmcb->table_two_band) return pmcb->TableExtinction(i3,i2,i1,g);
    // Two bands.  A change of group since the band was last used means other lines,
    // so the rank is redrawn; then the band's value.  Where the high band is
    // thermalized its value is also what absorbs a photon on the spot, the band being
    // thick across the cell by definition.
    if (pphot->grpp[ip] != g) {
      pphot->ubp[ip] = pmcb->pran->uniform();
      pphot->grpp[ip] = g;
    }
    Real chi, chi_h, chi_l, w;
    bool thick;
    pmcb->TableBands(i3,i2,i1,g,chi,chi_h,chi_l,w,thick);
    if (w >= 1.) return chi;
    return (pphot->ubp[ip] < w) ? chi_h : chi_l;
  }
  if (g == -1) return pmcb->TableExtinction(i3,i2,i1,0);
  switch (tab->above) {
    case TABLE_ABOVE_CLAMP:
      return pmcb->TableExtinction(i3,i2,i1,tab->ngroups-1);
    case TABLE_ABOVE_FREEFREE: {
      const int kt = i3-pmcb->ks, jt = i2-pmcb->js, it = i1-pmcb->is;
      if (pmcb->tab_cell[pmcb->TableIndex(kt,jt,it)].source == TABLE_SRC_CUT)
        return TABLE_CUT_VALUE;
      return tab->FreeFree(pmcb->tgas(i3,i2,i1), pmcb->rho(i3,i2,i1), energy);
    }
    default:
      return 0.;
  }
}
