#ifndef PHOTONPUSHER_HPP
#define PHOTONPUSHER_HPP
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file photonpusher.hpp
//! \brief defines abstract base derived classes for moving photons

// C++ headers
#include <cmath>
#include <vector>

// Athena++ headers
#include "../athena.hpp"
#include "../mesh/mesh.hpp"
#include "../coordinates/coordinates.hpp"
#include "photon.hpp"
#include "montecarlo.hpp"
#include "mcutils.hpp"

class MeshBlock;
class ParameterInput;
class MonteCarloBlock;
class MRWTables;

//! \struct MRWCellFrame
//! \brief the photon's cell as the random-walk step sees it: a box in the lab
//!        (Eulerian) frame, with the fluid velocity relative to that frame
struct MRWCellFrame {
  Real W[3];         // widths along the box axes, code length (lab frame)
  Real wc[3];        // the same edges in coordinate units (the cell's widths)
  Real x[3];         // the photon's offsets from the lower faces, code length
  Real beta[3];      // the fluid's drift relative to the cell along the box axes, in
                     // box lengths per unit lab time (units of c); under the general
                     // pusher this is the whole coordinate drift u^i/gamma, shift included
  Real beta_tet[3];  // the fluid's velocity in the lab tetrad, for the moments
  Real gam;          // its Lorentz factor against the lab (normal) observer
  Real lapse;        // lab proper time per coordinate time (1 for the legacy pushers)
  bool general;      // built by the general pusher
};
class Photon;
class Coordinate;

//---------------------- prototypes for photon moving ------------------------------------
Real GetOpticalDepth(MCRandom *pran);

//! the extrapolation distance of the asymptotic diffusion-limit boundary condition of
//! discrete diffusion, in mean free paths (Habetler & Matkowsky 1975)
constexpr Real kDDMCLambda = 0.7104;

//----------------------------------------------------------------------------------------
//! \class PhotonPusher
//! \brief abstract base class for all derived classes

class PhotonPusher {
public:
  PhotonPusher(MonteCarloBlock *pmcb);
  ~PhotonPusher();
  // data

  Real dl; // current displacement
  //! bound on the number of steps in a single free flight, accumulated in Photon::nmvp
  int capmove;

  MonteCarlo *pmy_mc;
  MonteCarloBlock *pmy_mcb;
  MCCoord *pcoord;

  // function pointers
  UserMoveFunc_t UserWorkInMove;

  const MRWTables *mrw_tables_; // MRW tables (see mrw.hpp)
  Real mrw_s_pmax_; // sphere time at MRW fraction is mrw_pmax

  bool mrw_;
  bool ddmc_; // discrete diffusion on (pmy_mc->ddmc)
  bool boosts;
  bool resonance;
  bool compton;

  // Path stretching (see MonteCarlo::stretch); stretching_ is false when it is off
  bool stretching_;
  Real stretch_, stretch_lnbound_, stretch_taucell_;

  // functions
  virtual void Move(Photon *pphot, int ips, int ipe);
  virtual Real GetOpticalDepth(MCRandom *pran);
  //! compute or apply strech factor
  Real StretchFactor(Photon *pphot, int ip, Real chi, Real dl_seg);
  void ApplyStretch(Photon *pphot, int ip, Real alpha, Real tau) {
    if (alpha != 1.) {
      const Real d = (alpha - 1.) * tau;
      pphot->strp[ip] += d;
      pphot->wp[ip] *= std::exp(d);
    }
  }
  //! smallest width of the photon's current cell, in code length
  virtual Real CellWidth(Photon *pphot, int ip);
  virtual Real GetExtinctionCoefficient(Real ac, Real sc, bool abs_tau);
  virtual Real ExpTauAbsorption(Real ac, Real dl, bool abs_tau);
  virtual void NextFace(Real dx1, Real dx2, Real dx3, int &face, Real &dx);
  virtual void MovePhotonToNextZone(Photon *pphot, MCCoord *pco,
               MonteCarloBlock *pmcb, int face, bool ascend[3], int ip);
  virtual bool UpdateZone(Photon *pphot, int ip);
  //! the lab-frame opacities of the photon's cell at its energy and direction
  void UpdateOpacities(Photon *pphot, int ip);
  //! the factor from the lab energy to the comoving one at the photon's position and
  //! direction; the general pusher evaluates it with the metric pair it carries
  virtual Real ComovingShift(Photon *pphot, int ip);
  virtual bool IsOnBlock(Photon *pphot, int ip);
//  virtual bool UpdateSingleZone(Photon *pphot, int ip, bool *multizone);
  // Modified random walk (mrw.cpp)
  //! the photon's cell as a box in the local orthonormal basis: widths and the photon's
  //! distances from the lower faces, code length
  void CellGeometry(Photon *pphot, int ip, Real W[3], Real x[3]);
  //! distance to the nearest face of the photon's cell, in code length
  Real FaceDistance(Photon *pphot, int ip);
  //! whether a step is to be tried here; chi the lab extinction in cm^-1
  bool MRWTrigger(Photon *pphot, int ip, Real chi);
  //! the cell's box and the fluid velocity in the lab frame; false when there is no
  //! usable frame (inside a horizon, say)
  virtual bool MRWFrame(Photon *pphot, int ip, MRWCellFrame &fr);
  //! one step; false when it declines and leaves the photon untouched
  bool MRWStep(Photon *pphot, MCRandom *pran, int ip);
  // DDMC functions (ddmc.cpp)
  //! convert a photon starting a flight in a diffusion cell, then walk it;
  bool DDMCBeforeFlight(Photon *pphot, MCRandom *pran, int ip, bool first);
  //! convert or return a photon whose next cell is a diffusion cell
  bool DDMCFaceTest(Photon *pphot, MCRandom *pran, int ip, int face,
                    const bool ascend[3]);
  //! whether a photon's lab storage differs from its comoving one (a moving fluid, or
  //! the general pusher's coordinate components), so that the lattice transforms it
  bool DDMCFrames() const;
  void DDMCWalk(Photon *pphot, MCRandom *pran, int ip);
  void DDMCConvert(Photon *pphot, int ip);
  void DDMCRelease(Photon *pphot, MCRandom *pran, int ip, bool energy = false);
  void DDMCEmerge(Photon *pphot, MCRandom *pran, int ip, int face, bool advective = false);
  void DDMCArrive(Photon *pphot, int ip);
  void DDMCHop(Photon *pphot, MCRandom *pran, int ip, int face);
  //! the redshift of a walker's energy over a displacement inside its cell (ddmc.cpp)
  void DDMCShiftEnergy(Photon *pphot, int ip, int i3, int i2, int i1,
                       const Real from[3], const Real to[3]);
  void DDMCAdvect(Photon *pphot, MCRandom *pran, int ip, int face);
  //! whether a photon of comoving energy e can be a walker in cell (i3,i2,i1)
  bool DDMCIsNode(int i3, int i2, int i1, Real e);
  void DDMCPlaceAtCentre(Photon *pphot, int ip, int i3, int i2, int i1);
  void DDMCSetWalker(Photon *pphot, int ip, bool comoving = false);
  //! the walker's six face rates and their sum
  Real DDMCRates(Photon *pphot, int ip, Real rate[6]);
  //! the total extinction of cell (n3,n2,n1) at the photon's energy: the walker's bin
  //! value, or with photon = true the value at its own frequency
  Real DDMCNeighbourExtinction(Photon *pphot, int ip, int n3, int n2, int n1,
                               bool photon = false);
  //! the extinction that weights a face crossing's force deposit in cell (i3,i2,i1)
  Real DDMCDepositExtinction(Photon *pphot, int ip, int i3, int i2, int i1);
  //! Compton: the cell's theta, kT, n_e sigma_T and free-free parameter
  bool DDMCComptonCell(int i3, int i2, int i1, Real &theta, Real &kT, Real &nsig,
                       Real &lam);
  //! Compton: whether a photon of comoving energy e can walk in cell (i3,i2,i1)
  bool DDMCComptonOK(Real e, int i3, int i2, int i1);
  //! whether the photon's albedo in cell (i3,i2,i1) reaches <ddmc> albedo_min
  bool DDMCAlbedoOK(Photon *pphot, int ip, int i3, int i2, int i1);
  //! the photon's energy in the frame of its cell's fluid, the photon untouched
  Real DDMCComovingEnergy(Photon *pphot, int ip);
  //! convert walker to a transport photon
  void DDMCLeave(Photon *pphot, MCRandom *pran, int ip);
  //! the unit normal of a face of constant x^axis in the comoving frame at the photon
  void DDMCFaceNormal(Photon *pphot, int ip, int axis, Real n[3]);
  // the frequency lattice (ddmc_line.cpp)
  //! the walker's two frequency-face rates and their sum
  Real DDMCLineRates(Photon *pphot, int ip, Real rate[2]);
  //! a hop through frequency face side (0 down, 1 up)
  void DDMCLineHop(Photon *pphot, MCRandom *pran, int ip, int side);
  //! emergence through a frequency face into bin b, the energy drawn in it or kept
  void DDMCLineEmerge(Photon *pphot, MCRandom *pran, int ip, int b, bool draw);
  //! the six face rates of a core walker, averaged over its cell's core node
  Real DDMCLineCoreRates(Photon *pphot, int ip, Real rate[6]);
  //! the frequency at which a core walker crosses face f, in proportion to the
  //! per-frequency rate of that face (face < 0: uniform over the node)
  Real DDMCLineCoreDraw(Photon *pphot, MCRandom *pran, int ip, int face);
  //! the per-frequency rate of face f of cell (i3,i2,i1) at reference offset x
  Real DDMCLineFaceRate(int i3, int i2, int i1, int face, Real x, Real kcx,
                        Real kabsn);

};

//----------------------------------------------------------------------------------------
//! \class CartesianPusher
//! \brief derived class for moving in Cartesian coordinates

class CartesianPusher : public PhotonPusher {
public:
  CartesianPusher(MonteCarloBlock *pmcb);
  ~CartesianPusher();

  // functions
  void Move(Photon *pphot, int ips, int ipe);

};

//----------------------------------------------------------------------------------------
//! \class SphericalPolarPusher
//! \brief derived class for moving in spherical-polar coordinates

class SphericalPolarPusher : public PhotonPusher {
public:
  SphericalPolarPusher(MonteCarloBlock *pmcb);
  ~SphericalPolarPusher();

  // functions
  void Move(Photon *pphot, int ips, int ipe);
  Real CellWidth(Photon *pphot, int ip);

};

//----------------------------------------------------------------------------------------
//! \class GeneralPusher
//! \brief derived class for moving in general coordinates

class GeneralPusher : public PhotonPusher {
public:
  GeneralPusher(MonteCarloBlock *pmcb);
  ~GeneralPusher();

  Real step_par;
  Real gamma[NCOORD][NCOORD][NCOORD];

  // functions
  void Move(Photon *pphot, int ips, int ipe);
  Real ComovingShift(Photon *pphot, int ip) override;
  //! the cell in the normal observer's tetrad at the photon, with the fluid's velocity
  //! relative to that observer (mrw.cpp)
  bool MRWFrame(Photon *pphot, int ip, MRWCellFrame &fr);
#if MC_VERLET_DK
  void VerletStep(Photon *pphot, Real step, int ip);
#endif
  void RK4Step(Photon *pphot, Real step, int ip);
  void SubStep(Real xcon[4], Real kcov[4], Real dl[8]);
  void AdvanceStep(Photon *pphot, Real step, int ip);
  void ConnectionContraction(Photon *pphot, int ip, Real acon[4][4]);
  void ApplyPolarizationRate(const Real acon[4][4], const std::complex<Real> nin[4][4],
                             std::complex<Real> dndl[4][4]);

  // A^i_k = Gamma^i_kl k^l carried from one step's corrector into the next step's
  // predictor, and a flag saying whether the photon is still where it was computed.
  Real acon[4][4];
  bool acon_valid;
  Real StepSize(Photon *pphot, int ip);
  //! the step to the nearest cell face along k, straight-line estimate
  Real FaceStep(Photon *pphot, int ip);
  // the face FaceStep aimed at: its axis and whether it is the upper one
  int face_axis_;
  bool face_up_;
  //! whether the photon lies across that face of its cell
  bool AcrossFace(Photon *pphot, int ip) const;

  // The metric pair at the point the last RK4 step ended
  Real metric_x[4];
  Real metric_gcov[4][4];
  Real metric_gcon[4][4];
  bool metric_valid;
  //! g_{mu nu} and g^{mu nu} at x, from the cache when x is the cached point
  void MetricPairAt(Real x[4], Real gcov[4][4], Real gcon[4][4]);
  //! whether the coherency tensor is transported; constant for the run, read every step
  bool polarized_;

};

#endif // PHOTONPUSHER_HPP
