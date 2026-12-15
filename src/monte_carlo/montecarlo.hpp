#ifndef MONTECARLO_HPP
#define MONTECARLO_HPP
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file montecarlo.hpp
//  \brief definitions for MonteCarlo class
//
// Current design focusses on implementing static post-processing so these class
// implementations will evolve.

#include <cmath>    // isnan, isinf
#include <sstream>
#include <complex>
#include <random>
#include <vector>
#ifdef MPI_PARALLEL
#include <mpi.h>
#endif
// Athena++ classes headers
#include "../athena.hpp"
#include "../coordinates/coordinates.hpp"
#include "../outputs/outputs.hpp"
#include "../field/field.hpp"
#include "photon.hpp"
#include "mcbvals.hpp"
#include "mcoutput.hpp"
#include "mccoord.hpp"
#include "photon_frames.hpp"
#include "polarization.hpp"
#include "tetrad.hpp"
#include "opacity_table.hpp"

// GSL library
#if GSL
#include <gsl/gsl_randist.h>

#endif

class Mesh;
class MeshBlock;
class MonteCarloBlock;
class MCRankExchange;
class ParameterInput;
class Photon;
class PhotonPusher;
class MCRandom;
class KompaneetsTable;
class MRWTables;

//! diffusion domain of the MRW step: the cell itself, or the largest sphere
//! around the photon that fits in it
enum MRWDomain {MRW_DOMAIN_CELL = 0, MRW_DOMAIN_SPHERE = 1};
//! direction distribution at emergence on DDMC step
enum DDMCEmergence {DDMC_EMERGE_ASYMPTOTIC = 0, DDMC_EMERGE_ISOTROPIC = 1};
//! the resonance line whose frequency lattice the DDMC lattice carries 
enum DDMCLine {DDMC_LINE_NONE = 0, DDMC_LINE_LYA = 1};
//! DDMC counters, per transport: photons converted at a face and at the start of a
//! flight, returned at a face, walkers emerged, released (cell no longer a diffusion
//! cell), dwells, hops, hops through block faces, budget stops, conversion
//! probabilities clamped at 1, conversions declined by the Kompaneets guards (Compton),
//! walkers released because a dwell took their energy outside the table (Compton),
//! emergences through a face to a block at another refinement level (a subset of the
//! emergences), advective crossings and emergences, on the frequency lattice the
//! hops between bins and the emergences through a frequency face (subsets of the hops
//! and of the emergences), and conversions declined and walkers released by the albedo
//! floor
enum DDMCCount {DDMC_CONVERT_FACE = 0, DDMC_CONVERT_BIRTH = 1, DDMC_RETURN = 2,
                DDMC_EMERGED = 3, DDMC_RELEASE = 4, DDMC_DWELL = 5, DDMC_HOP = 6,
                DDMC_HOP_BLOCK = 7, DDMC_STOP = 8, DDMC_PCLAMP = 9, DDMC_DECLINE = 10,
                DDMC_RELEASE_ENERGY = 11, DDMC_EMERGED_JUMP = 12, DDMC_ADVECT = 13,
                DDMC_EMERGED_ADVECT = 14, DDMC_HOP_FREQ = 15, DDMC_EMERGED_FREQ = 16,
                DDMC_RETURN_FREQ = 17, DDMC_DECLINE_ALBEDO = 18,
                DDMC_RELEASE_ALBEDO = 19, NDDMCCOUNT = 20};
//! why a MRW step declined: no usable frame; the domain too thin once the
//! comoving extinction and the advection room are known; outside the Kompaneets
//! description (theta, x theta, absorption, the table's x range); no time budget left
enum MRWDecline {MRW_DECLINE_FRAME = 0, MRW_DECLINE_THIN = 1, MRW_DECLINE_COMPTON = 2,
                 MRW_DECLINE_BUDGET = 3, MRW_DECLINE_OTHER = 4};
class MCBoundaryValues;
class MCOutoupt;
class MCCoord;

//! \brief Physical constants defined in c.g.s.
namespace MCConstants {

static const Real kb_cgs = 1.380649e-16; // Boltzmann constant
static const Real c_cgs = 2.99792458e+10; //  speed of light
static const Real h_cgs = 6.62607015e-27; // Planck's constant
static const Real ec = 4.80320425e-10; // elementary charge in esu
static const Real mp_cgs = 1.67262192595e-24; // proton mass
static const Real me_cgs = 9.1093837139e-28; // electron mass
static const Real amu_cgs = 1.660538782e-24; // atomic mass unit
static const Real mH_cgs = 1.007825 * amu_cgs; // mass of hydrogen
static const Real mec2 = me_cgs * c_cgs * c_cgs;
static const Real kmec2 = kb_cgs / (me_cgs * c_cgs * c_cgs); 
static const Real ev_to_erg = 1.602176634e-12; 
static const Real sigmat = 6.652487051e-25; // Thomson cross section
static const Real res_osc = PI*ec*ec / (me_cgs*c_cgs); // classic oscillator
static const Real lambda_lya = 1215.6701; // Lya wavelength in angstroms
static const Real nu_lya = 1.e8 * c_cgs / lambda_lya;  // frequency of Lya
static const Real lambda_ly_edge = 912.0; // ionization edge wavelength in angstroms
static const Real energy_ly_edge = h_cgs * 1.e8 * c_cgs / lambda_ly_edge; // energy of Lyman edge
static const Real lorwidth_lya = 6.265e8/(4.*PI); // natural line width of Lya
static const Real oscf_lya = 0.4164; // oscilator strength for Lya

} // namespace MCConstants

// Flags for controlling monte carlo emission, scattering, absorption, bcs
enum EmissionFlag {EMISUSER = 0, EMISNONE = 1, EMISFF = 2, EMISBB = 3, MULTI = 4,
                   EMISTABLE = 5};
enum EmissionGeometry {EMISVOL = 0, EMISAREA = 1, EMISGNONE = 2};
enum AbsorptionOpacityFlag {ABSUSER = 0, ABSNONE = 1, ABSFF = 2, ABSDUST = 3,
                            ABSTABLE = 4};
enum AbsorptionMethodFlag {ABSWEIGHT = 0, ABSPROB = 1, ABSTAU = 2};
// How samples are allocated to cells and weighted, <sampling>/weights:
//   emission  cells are drawn uniformly and the cell's emission goes into the weight
//   equal     cells are drawn in proportion to their emission and every sample carries
//             the same weight em_tot/nphot
//   biased    cells are drawn in proportion to emission times a per-cell importance
//             (an escape estimate the problem generator supplies) and the weight is
//             divided by the importance; with an escape table the energy is drawn
//             the same way within the cell.  Unbiased for any positive importance.
enum WeightScheme {WEIGHTS_EMISSION = 0, WEIGHTS_EQUAL = 1, WEIGHTS_BIASED = 2};
enum ScatteringFlag {SCATUSER = 0, SCATNONE =1, SCATISO = 2, SCATTHOM = 3, SCATCOMP =4,
                     SCATRES = 5, SCATDUST = 6};
enum MCBoundaryFlag {MC_PERIODIC_BNDRY = 0, MC_ESCAPE_BNDRY = 1, MC_ABSORB_BNDRY = 2,
                     MC_DESTROY_BNDRY = 3, MC_POLAR_BNDRY = 4, MC_REFLECT_BNDRY = 5,
                     MC_USER_BNDRY = 6, MC_BLOCK_BNDRY = 7};
// Array indices for monte carlo radiation moments
enum {MCIER=0, MCIFR1=1, MCIFR2=2, MCIFR3=3, MCIPR11=4, MCIPR22=5, MCIPR33=6,
      MCIPR12=7, MCIPR13=8, MCIPR23=9, MCIPR21=10, MCIPR31=11, MCIPR32=12};

//----------------------------------------------------------------------------------------
//! \brief storage slot for each component of the moment tensor.
//!
//! The moment arrays hold Er = T^00, Frmc_i = c T^0i and Prmc_ij = T^ij.  Keeping that
//! mapping in one table is what stops the accumulation and the frame transform, which are
//! inverses of each other, from drifting apart.  The 0i entries carry the extra factor of
//! c; MomentNeedsC() says which those are.
constexpr int MomentSlot[4][4] = {{MCIER, MCIFR1, MCIFR2, MCIFR3},
                              {MCIFR1, MCIPR11, MCIPR12, MCIPR13},
                              {MCIFR2, MCIPR12, MCIPR22, MCIPR23},
                              {MCIFR3, MCIPR13, MCIPR23, MCIPR33}};

constexpr bool MomentNeedsC(int a, int b) { return (a == 0) != (b == 0); }
enum SourceTermFlag {MCRS0 = 0, MCRS1=1, MCRS2=2, MCRS3=3, MCRF0=4, MCRF1=5,
                     MCRF2=6, MCRF3=7, MCNABS=8};
//----------------------------------------------------------------------------------------
// function pointer prototypes for user-defined modules set at runtime
typedef Real (*EmisFunc_t)(MonteCarloBlock *pmcb, int k, int j, int i, int etype);
typedef void (*DensFunc_t)(MonteCarloBlock *pmcb);
typedef void (*TempFunc_t)(MonteCarloBlock *pmcb);
typedef void (*NumbFunc_t)(MonteCarloBlock *pmcb);
typedef void (*MCBValFunc_t)(MonteCarloBlock *pmcb, MCCoord *pco, Photon *pphot, int ip);
typedef Real (*OpacFunc_t)(MonteCarloBlock *pmcb,  Photon *pphot, int ip);
typedef void (*ScatFunc_t)(MonteCarloBlock *pmcb, Photon *phot, int ips, int ipe);
typedef void (*UserMoveFunc_t)(MonteCarloBlock *pmcb, Photon *phot, PhotonPusher *ppusher,
                               int ip);
typedef void (*GetZonePos_t)(Photon *phot, MCRandom *pran, MCCoord *pco, int ip);
//! User moment functions receive the photon already projected into the frame they were
//! enrolled with, so they never have to reimplement a tetrad projection.  pphot is still
//! passed for weight, type and anything else photon-specific; anything frame-dependent
//! should come from the PhotonFrameState, including the path length.
typedef void (*UserMomentFunc_t)(MonteCarloBlock *pmcb, Photon *pphot, int ip, int imom,
                                 const PhotonFrameState &s);
// returns true when it handled the sample; false hands it to the default update
typedef bool (*UserSourcetermFunc_t)(MonteCarloBlock *pmcb, Photon *pphot,
                                    Real energy0, Real weight0, Real k1p0,
                                    Real k2p0, Real k3p0, int ip);
//--------------------- prototypes for opacity.cpp functions -----------------------------
Real NoOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip);
Real FreeFreeAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip);
Real DustAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip);
Real ThomsonOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip);
Real ComptonOpacity(MonteCarloBlock *pmcb,  Photon *pphot, int ip);
Real ResonanceLineOpacity(MonteCarloBlock *pmcb,  Photon *pphot, int ip);
Real DustScatteringOpacity(MonteCarloBlock *pmcb,  Photon *pphot, int ip);
//! the tabulated absorption (absorption = table), see opacity_table.hpp
Real TableAbsorptionOpacity(MonteCarloBlock *pmcb, Photon *pphot, int ip);
void GenerateComptonTable(int io);
Real ComptonCrossSection(Real energy, Real theta);
//! the thermal Compton cross section [cm^2] at photon energy edim = E/(m_e c^2) and
//! electron temperature theta = kT/(m_e c^2), from the table GenerateComptonTable built
Real ComptonSigma(Real edim, Real theta);
Real Maxwell(Real theta, Real gamma);
Real KleinNishina(Real x);
Real ResLinePre();
Real XsecLorentzian(Real nu);
Real XsecDoppler(Real nu, Real tgas);
Real XsecVoigt(Real nu, Real tgas);
//--------------------- prototypes for scatter.cpp functions -----------------------------
void NoScatter(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
void ScatterIsotropic(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
void ScatterThomsonPolarized(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
void ScatterThomsonUnpolarized(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
void ScatterComptonUnpolarized(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
void ScatterComptonPolarized(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
void ScatterResonanceLine(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
void ScatterDust(MonteCarloBlock *pmcb, Photon *pphot, int ips, int ipe);
Real Bigy(Real x, Real xp);
Real SigmaHat(Real x);
Real ElectronDistPozdnyakov(Real tgas, MCRandom *pran);
Real ElectronDist(Real tgas, MCRandom *pran);
void SampleDipole(Real theta_in, Real phi_in, Real &theta_out, Real &phi_out,
                  MCRandom *pran);
//! which construction SampleVelocityParallel uses: the ratio-of-uniforms scheme of
//! Seon & Kim (2020), the default, or the rejection scheme of Zheng & Miralda-Escude
//! (2002), <montecarlo> upar_sampler = zheng
enum VelocityParallelSampler {UPAR_ZHENG = 0, UPAR_SEON = 1};
void SetVelocityParallelSampler(enum VelocityParallelSampler flag);
Real SampleVelocityParallel(Real a, Real x_in, MCRandom *pran);
Real SampleVelocityParallelZheng(Real a, Real x_in, MCRandom *pran);
Real SampleVelocityParallelSeon(Real a, Real x_in, MCRandom *pran);
//--------------------- prototypes for emission.cpp functions ----------------------------
Real GetEmissionFreeFree(MonteCarloBlock *pmcb, int k, int j, int i, int etype);
void PhotonEmitFreeFree(MonteCarloBlock *pmcb, Photon *pphot, Real lemin, Real lemax,
                        int ip);
Real GetEmissionBlackbody(MonteCarloBlock *pmcb, int k, int j, int i, int etype);
//! emission = table: the cell's tabulated emission, and a photon drawn from it
Real GetEmissionTable(MonteCarloBlock *pmcb, int k, int j, int i, int etype);
void PhotonEmitTable(MonteCarloBlock *pmcb, Photon *pphot, int ip);
void PhotonEmitBlackbody(MonteCarloBlock *pmcb, Photon *pphot, BoundaryFace face, int ip);
Real PlanckDist(Real temp, MCRandom *pran);
void GetZonePositionCartesian(Photon *pphot, MCRandom *pran, MCCoord *pco, int ip);
void GetZonePositionSphericalPolar(Photon *pphot, MCRandom *pran, MCCoord *pco, int ip);
void GetZonePositionCylindrical(Photon *pphot, MCRandom *pran, MCCoord *pco, int ip);
void GetZonePositionCartesianFace(Photon *pphot, MCRandom *pran, MCCoord *pcoord,
                                  BoundaryFace face, int ip);
//---------------------- prototypes for setting flags ------------------------------------
enum MCBoundaryFlag GetMCBoundaryFlag(std::string input_string);
enum EmissionFlag GetEmissionFlag(std::string input_string);
enum WeightScheme GetWeightScheme(ParameterInput *pin);
enum EmissionGeometry GetEmissionGeometry(std::string input_string);
enum BoundaryFace SetEmissionSurface(std::string input_face);
enum AbsorptionOpacityFlag GetAbsorptionOpacityFlag(std::string input_string);
enum AbsorptionMethodFlag GetAbsorptionMethodFlag(std::string input_string);
enum ScatteringFlag GetScatteringFlag(std::string input_string);
enum MCPolarization GetMCPolarizationFlag(std::string input_string);

//----------------------------------------------------------------------------------------
//! \struct MCBlockSize
//! \brief physical size of monte carlo block

typedef struct MCBlockSize {
  int nx1,nx2,nx3;
  int is,ie,js,je,ks,ke;

} MCBlockSize;

//----------------------------------------------------------------------------------------
//! \class MCRandom
//! \brief monte carlo random number generator

class MCRandom {
public:
  MCRandom(int iseed);
  ~MCRandom();

  Real uniform();
  Real chisquare(Real nu);
  int binomial(unsigned int n, Real p);
  void SampleMultinomial(int n, int m, Real *prob, int *counts);
  //! 64-bit version
  void SampleMultinomial(std::int64_t n, int m, const Real *prob, std::int64_t *counts);
  //! the generator's state as bytes, and back, so a block's stream survives a move
  std::string SaveState() const;
  void RestoreState(const std::string &state);
  //! bytes each block's generator takes in a restart file: an 8-byte length, then the
  //! state from SaveState padded with zeros.  The std::mt19937 text form is at most
  //! about 6900 characters and the GSL state 2504 bytes.
  static const std::size_t kRestartBytes = 8192;
  void PackForRestart(char *dst) const;
  void UnpackFromRestart(const char *src);

private:

#if GSL
  gsl_rng *dev;
#endif
  std::mt19937 gen;
  std::uniform_real_distribution<Real> uniform_dist;

};

//----------------------------------------------------------------------------------------
//! \class MonteCarlo
//! \brief monte carlo functions and data

class MonteCarlo {
  friend class MCBoundaryValues;

public:
  MonteCarlo(ParameterInput *pin, Mesh *pmesh);
  ~MonteCarlo();

  // data
  Mesh *pmy_mesh;
  MCOutput *pmcout;
  AthenaArray<MonteCarloBlock*> my_blocks;

  Real tint;   // Monte Carlo timestep
  Real tmax;   // Maximum evolution time
  int cadence; // default cycle cadence of every emission type in dynamic runs
  Real cadence_frac; // energy fraction threshold for cadence > 1
  int last_transport_cycle; // -1 until the first transport (of any type)
  Real last_transport_time; // mesh time at the start of the last transport's step
  Real last_transport_end; // mesh time at the end of the last transport's step
  Real ttransport; // simulation time the transport has covered, in code units
  // Per emission type, so that the types of a multi run can transport at their own
  // cadences in a dynamic run
  int *cadence_type; // cadence of each type
  int *last_transport_cycle_type; // cycle of each type's last transport
  Real *tint_type; // code time each type's next transport has to cover
  Real *tint_last_type; // cgs tint of each type's last transport
  bool *due_type; // whether each type is due this cycle
  //! the tint an emission type's moments are normalized by (tint before any transport)
  Real TintOfType(int etype) const {
    return (tint_last_type[etype] > 0.) ? tint_last_type[etype] : tint;
  }
  Real weightratio; // used for setting minimum weight for absorption
  Real roulette; // determines if low weight samples are absorbed or survive
  // Path stretching paramters
  Real stretch, stretch_bound, stretch_taucell;

  int ntype; // number of emission types
  int64_t nsamp;  // total number of photons to integrate per timestep/output
  int64_t *nsamptype; // number of sample per type
  //! Counts of actual photons run and scatterings performed, globally
  int64_t nphot_run, nscat_run;
  int nblocal; // number of montecarloblocks on this process
  int nbtotal; // total number of montecarloblocks
  int nout;  // number of outputs
  int64_t ncells; // total number of cells in mesh
  int iseed;  // seed to initialized random number generator(s)
 
  int list_size_init; // maximum number of photons run per output on any process
  int max_phots_init; // maximum number of photon elements
  int nuser_var, nuser_mom;
  int checkscat,capmove;
  int emission_method;
  int *emission_geometry;
  BoundaryFace *emission_face;

  enum EmissionFlag emission_flag;

  enum MCBoundaryFlag mc_bcs[6];
  enum ScatteringFlag scattering_meth;

  bool dynamic; // is monte carlo evolving with time
  bool coupled; // is monte carlo evolution coupled to hydro
  bool boosts;  // Compute lorentz transformations
  bool using_bfield; // set magnetic fields
  bool tetrads; // convert from coordinate frame
  bool emission_array;  // Compute and save cell emissivities
  // Escape table for weights = biased: nescape energy groups with edges escape_lne in
  // ln(energy/erg), set by the problem generator in InitUserMonteCarloData; 0 means the
  // energy draw is not biased.
  int nescape;
  AthenaArray<Real> escape_lne;
  bool bias_energy; // biased version of PhotonEmitFreeFree
  Real bias_mix; // xi parameter for composite biasing
  Real bias_energy_mix; // the same for the energy-group draw of a biased emission
  Real bias_scale; // xi E/S, the factor on the escape probability in the mixed importance
  // The importance is mixed in place once, at the first initialization; later outputs
  // reuse the mixed array and the importance-only reference weight recorded then
  bool bias_mixed_;
  Real weight_ref_bias_;
  // Weight window (weights = biased): at each interaction a sample heavier than wwin_top
  // times the cell's window center is split into up to wwin_max_split copies, one lighter
  // than wwin_bottom times it survives roulette at the center or is absorbed.  The center
  // is the weight the biased emission gives that cell at that energy.  0 disables a side.
  Real wwin_top, wwin_bottom;
  int wwin_max_split;
  bool wwin_energy; // take the center from the escape table at the sample's energy group
  bool wwin_interp; // interpolate the table between cell centers to the sample's position
  WeightScheme *weight_scheme; // sample allocation and weighting, per emission type
  bool *initialize_comoving; // Transform from comoving frame for emission
  enum AbsorptionMethodFlag *absorption_method; // absorption method for each emission type

  MCPolarization polarized;// how much of the polarization state is tracked
  bool mrw;  // use MRW acceleration
  bool compute_dmin;
  Real mrw_tau;
  Real mrw_pmax; // cap steps time
  std::string kgreens_file; // green's function table file
  KompaneetsTable *kgreens;
  MRWDomain mrw_domain; // cell (default) or sphere
  Real mrw_face_tau; // cell depth that triggers MRW
  MRWTables *mrw_tables; // MRW table link
  //! the multigroup opacity table of emission = table / absorption = table, else null
  OpacityTable *optab;
  bool mrw_report; // report on MRW usage and success
  bool ddmc; // use DDMC acceleration
  Real ddmc_tau; // least Thomson depth across the smallest width of a diffusion cell
  // least single-scattering albedo, scattering over scattering plus absorption at the
  // photon's energy in the cell, at which a photon is a walker; below it a photon is
  // absorbed before it has scattered enough for the diffusion closure to hold (0: off)
  Real ddmc_albedo_min;
  // the cells within this many cells of an escape mesh boundary are transport cells: a
  // photon that scatters near such a face would otherwise be moved to the cell's center
  // at its conversion and dwell at the diffusion rate, an excess path on which it is
  // absorbed before it escapes
  int ddmc_margin;
  // under the general pusher in general relativity a hop carries the walker's comoving
  // energy through the acceleration term of the comoving-frame energy equation,
  // d ln e = -a_i dx^i over the hop's displacement, a_i the four-acceleration of the
  // frame the walk reads (the gradient of ln(lapse) for a static fluid, zero for a
  // fluid on geodesics); off, a hop keeps the energy
  bool ddmc_hop_redshift;
  DDMCEmergence ddmc_emergence;
  bool ddmc_report;
  // The frequency lattice of a resonance line (ddmc_line.cpp): one grid of comoving
  // frequencies for the whole mesh, its bin edges in the Doppler units of
  // ddmc_line_temp: a core bin of half-width ddmc_line_core about the line center and
  // ddmc_line_nwing wing bins of width ddmc_line_dx on each side out to ddmc_line_xmax,
  // 2 nwing + 1 bins in all, plus a virtual bin of the same width beyond each end that
  // is never a node but gives the edge bins their outer leakage rate.  Bins are
  // indexed 0 .. nbin + 1 over the extended grid, the core at nwing + 1.
  DDMCLine ddmc_line;
  Real ddmc_line_temp, ddmc_line_xmax, ddmc_line_dx, ddmc_line_core;
  int ddmc_line_nwing, ddmc_line_nbin;
  Real ddmc_line_dnu; // the Doppler width at ddmc_line_temp
  std::vector<Real> ddmc_line_xedge; // the nbin + 3 bin edges in reference Doppler units
  // The core node of a cell is the band |x| < x_c of the core bin, x_c the cell's own
  // edge (ddmc_line_core at most, where the cell is thick at the core's edge, and
  // inside the Doppler core where it is not).  The kinetic visit to that band is
  // tabulated over its half-width in the cell's own Doppler units, x_loc = x_c s with
  // s = sqrt(line_temp / T) the Doppler scale (which sets a s too), and over log10 s:
  // the scatterings of a visit (ddmc_line_visit, interpolated bilinearly in its log)
  // and the quantiles of the exit overshoot, the frequency beyond the edge of the
  // scattering that leaves (ddmc_line_over, NVQ levels denser toward the tail), both
  // over the grid
  // ddmc_line_vx of x_loc from ddmc_line_core_min to ddmc_line_core times the largest
  // s of ddmc_line_vlogs; a point above the edge reachable at its s is left unfilled
  // (visit 0) and the lookup clamps to the filled range.  The table is built at setup
  // with the same seed on every rank, or read from ddmc_line_visit_file when that
  // file's header matches
  static const int NVQ = 65;
  Real ddmc_line_core_min;
  std::string ddmc_line_visit_file;
  std::vector<Real> ddmc_line_vlogs, ddmc_line_vx, ddmc_line_visit, ddmc_line_over;
  //! the scatterings of a kinetic visit to the core band of local half-width xloc
  Real DDMCLineCoreVisit(Real xloc, Real s) const;
  //! the exit overshoot of such a visit, local Doppler units
  Real DDMCLineCoreExit(Real xloc, Real s, MCRandom *pran) const;
  void BuildDDMCLineVisitTable();
  bool ReadDDMCLineVisitTable();
  void WriteDDMCLineVisitTable() const;
  std::vector<Real> ddmc_line_eedge; // the same as energies
  void SetupDDMCLine(ParameterInput *pin);
  //! the bin holding comoving energy e, -1 outside the extended grid
  int DDMCLineBin(Real e) const;
  //! an energy uniform in bin b
  Real DDMCLineDraw(int b, MCRandom *pran) const;
  bool raytrace_flag; // Will trace photons rather than scatter
  bool general_pusher_flag; // Use integration for photon movement
  bool verbose; // print out more information during run
  //! print the per-rank and per-block transport cost after each emission type
  bool lb_report;

  //! which metric the module integrates on; see SetCoordinateSystem
  MCCoordSystem coord_system;
  //! shape of (x1,x2,x3); derived from coord_system, cached because it is read per photon
  MCTopology topology;
  //! true when coord_system is a curved spacetime; derived from coord_system
  bool curved_metric;

  // canonical geometry/wavevector tag written to output headers; see SetGeometryTag
  std::string geometry_tag;
  // parameters of the metric, as "key=value,key=value"
  std::string metric_params;
  // frame tag for outputs
  std::string frame_tag;
  // true when geometry_tag denotes a curved (or at least GR-integrated) spacetime,
  // in which case list output reports the conserved energy -k_t rather than k^t
  bool relativistic_output;

  // function pointers
  UserMoveFunc_t UserWorkInMove;
  EmisFunc_t *GetEmission; // array of function pointers
  DensFunc_t UserGetDensity;
  TempFunc_t UserGetTemperature;
  NumbFunc_t UserGetNumberDensity;
  ScatFunc_t UserScattering;
  OpacFunc_t UserScatteringOpacity;
  OpacFunc_t UserAbsorptionOpacity;
  std::string *user_moment_names;
  UserMomentFunc_t *user_moment_func;
  MCFrame *user_moment_frame; // frame each user moment is accumulated in
  UserSourcetermFunc_t UserSourcetermFunc;

  // functions
  // SWD: some of these functions could/should be private
  void RunMonteCarlo(Outputs *pouts, Mesh *pmesh, ParameterInput *pinput);
  //! whether a dynamic run transports this cycle (see cadence)
  bool TransportDue();
  bool CheckAndBroadCastPhotonsRemaining();
  //! move photons between blocks on this rank; true when something landed here
  bool ExchangeLocal();
  //! flush receive buffers into their blocks; true when any block received something
  bool DrainArrivals();
  // send what was staged for other ranks, take delivery, and test for completion
  bool FinishRound();
  // transport every photon of this emission type to completion using photon counters
  void TransportAsync(int etype, ParameterInput *pin);
  //! one block's transport sweep, with timing for load balancing
  void TransportBlock(int nb, int etype);
  //! gather every block's window cost and counters and print the balance on rank 0
  void ReportLoadBalance(int etype);
  //! this rank's own sweep time prior to move
  double lb_rank_time;
  //! wall-clock seconds of the current emission type's transport
  double lb_transport_wall;
  //! this rank's wall time inside the asynchronous loop spent in passes with no
  //! work to sweep, and in the exchange
  double lb_idle_time, lb_exchange_time;
  //! exchange time split by call: completing the previous sends, taking delivery
  //! from other ranks, flushing receive buffers into blocks, the same-rank hand-off
  //! sweep, and posting the staged sends
  double lb_t_complete, lb_t_drain_in, lb_t_drain_arr, lb_t_local, lb_t_send;
  long lb_passes;

  //! the fluid-derived arrays of one block, from its MeshBlock's primitives: density,
  //! temperature, number density, free-free prefactor, frame, scalars, field.
  void SetupBlockFromFluid(MonteCarloBlock *pmcb);
  //! per-block cap on resident photons for the current nblocal (see Initialize)
  int ComputeLoopMax() const;

  // mesh's RedistributeAndRefineMeshBlocks calls the two hooks:
  // PackDeparting before it deletes the old MeshBlocks, with its new-rank and old/new gid
  // maps, and RebuildAfterRedistribution after Initialize(2) has refilled the new ones.
  void PackDeparting(const int *newrank, const int *newtoold, const int *oldtonew,
                     int ntot_new);
  void RebuildAfterRedistribution(ParameterInput *pin);
  //! problem-generator hook, run last: rebuild anything indexed by lid or sized to nblocal
  void UserWorkAfterRebalance(ParameterInput *pin);
  //! how many redistributions the module has followed
  int lb_epoch;

  //! One block's movable state. ib: photon integer properties, counters, the emission
  //! cursor and counts; rb: photon real properties, moments, source terms, emission,
  //! weights; sb: the random generator's state.
  struct BlockPayload {
    std::vector<int> ib;
    std::vector<Real> rb;
    std::vector<char> sb;
  };
  //! <loadbalancing> test_repack: none; local -- at the top of every RunMonteCarlo pack,
  //! destroy and rebuild every block in place, no mesh call, which must be bitwise
  //! neutral; mesh -- run the mesh's redistribution with unchanged costs and treat every
  //! block as departing and arriving, which exercises the hooks end to end.
  enum LbTestMode {LBTEST_NONE = 0, LBTEST_LOCAL = 1, LBTEST_MESH = 2};
  LbTestMode lb_test_repack;
  //! <loadbalancing> test_costs: measured (the default) or alternate -- synthetic block
  //! costs of 3 and 1 on the two halves of the gid range, swapped every balance, so that
  //! a known set of blocks changes rank each time.  Needs <loadbalancing> balancer =
  //! manual, whose cost path reads MeshBlock::cost_ as given.
  enum LbCostMode {LBCOST_MEASURED = 0, LBCOST_ALTERNATE = 1};
  LbCostMode lb_test_costs;
  //! the static run's balance point: between transports, on the previous transport's
  //! measured cost, through the mesh's own balancer and hooks
  void BalanceStatic(ParameterInput *pin);
  //! test costs if requested, the prediction guard, then the mesh's balancer with its
  //! cycle counter satisfied. Returnsrue if blocks were redistributed.
  bool BalanceNow(ParameterInput *pin);
  //! Mid-transport balancing in the synchronous round loop
  int lb_check_interval, lb_max_per_transport, lb_min_window;
  //! check for load balance fraction for asynchronous
  Real lb_check_fraction;
  void AssignTestCosts();
  //! <loadbalancing> cost_file: per-block transport costs written after every transport
  //! and read back at startup, so a run on the same mesh starts balanced
  std::string lb_cost_file;
  bool lb_costs_loaded;
  //! <loadbalancing> min_gain: a redistribution is taken only if the busiest rank of the
  //! partition the mesh would choose is at least this fraction below the current one.
  //! The mesh tests whether the current layout is imbalanced, not whether its greedy
  //! contiguous partition improves on it, and with few blocks per rank it can be worse.
  Real lb_min_gain;
  //! move every block's pending hand-off time into its cost, its window time and this
  //! rank's time.  Called before any of them is read.
  void FoldPendingCosts();
  //! this rank's blocks' costs as the balancer will see them (aged as it ages them),
  //! written into a gid-indexed list that a gather then completes
  void FillLocalBalancerCosts(std::vector<double> &cost);
  //! the same, gathered (blocking collective)
  void GatherBalancerCosts(std::vector<double> &cost);
  //! would the new partition improve on current layout
  bool WorthwhileFromCosts(const std::vector<double> &cost) const;
  //! gather and judge, in one blocking step
  bool RedistributionWorthwhile();
  //! the partition of a cost list the mesh will use when it redistributes: the
  //! module's optimal contiguous one under <loadbalancing> partition = optimal (the
  //! default), the mesh's greedy CalculateLoadBalance under greedy.  Called by the mesh
  //! from RedistributeAndRefineMeshBlocks and by the prediction guard, so the two agree.
  void Partition(double *cost, int nb, int *rlist, int *slist, int *nlist) const;
  bool lb_partition_optimal;
  //! <loadbalancing> cost_decay: after every balance check the accumulated block costs
  //! are scaled by this, so what the next check sees leans toward the recent window.
  //! 1 (the default) keeps everything since the last redistribution.
  Real lb_cost_decay;
  void DecayCosts();
  //! <loadbalancing> initial = none|photons: with photons and no cost file, the first
  //! transport is balanced on each block's share of the photons to emit before any is
  //! moved.  Informative for equal-weight emission, where that share follows the
  //! emissivity; uniform, and so useless, for the variable-weight scheme.
  bool lb_initial_photons;
  void WriteCostFile();
  bool ReadCostFile();

 private:
  MonteCarloBlock *RebuildArrival(MeshBlock *pmb, ParameterInput *pin,
                                  const BlockPayload &payload);
  void RepackAllLocal(ParameterInput *pin);
  void RelinkAll();
  std::vector<MonteCarloBlock*> lb_kept_;      //!> by new lid; null where a block arrives
  std::vector<int> lb_src_;                    //!> by new lid; source rank, -1 if kept
  std::vector<MonteCarloBlock*> lb_departed_;  //!> old blocks to delete after the rebuild
  std::vector<BlockPayload> lb_send_;          //!> payloads in flight to other ranks
  std::vector<BlockPayload> lb_local_;         //!> by new lid; test-mode payloads kept here
#ifdef MPI_PARALLEL
  std::vector<MPI_Request> lb_req_;
  MPI_Comm lb_comm_;                           //!> block transfers, apart from the mesh's
#endif
  int per_block_cap_, photon_budget_;          //!> inputs to ComputeLoopMax

 public:
  //! clock in the units MeshBlock::StartTimeMeasurement uses, so the costs add
  static double LoadBalanceClock();
  static double LoadBalanceSeconds(double clock_units);
  //! use the counter-based termination test instead of a collective every round
  bool async_term;
  // ceiling on consecutive same-rank transport sweeps before taking the global step,
  // so two blocks trading a photon cannot hold the other ranks at the barrier
  int local_max_sweeps;
  // Blocks taking part in the current transfer round. see CheckAndBroadCastPhotonsRemaining
  // for what puts a block in each.
  std::vector<int> send_list_, recv_list_;
  // moves photons between ranks a rank at a time; null when <montecarlo>/rank_exchange is off,
  // inactive on a single rank
  MCRankExchange *pexch;
  void InitUserMonteCarloData(ParameterInput *pin);
  // Enroll User functions
  void EnrollUserMCBoundaryFunction(enum BoundaryFace dir, MCBValFunc_t my_bc);
  void EnrollUserEmissionFunction(EmisFunc_t emissfunc);
  void EnrollUserEmissionFunction(EmisFunc_t emissfunc, int etype);
  void EnrollUserGetDensity(DensFunc_t densfunc);
  void EnrollUserGetTemperature(TempFunc_t tempfunc);
  void EnrollUserGetNumberDensity(NumbFunc_t numbunc);
  void EnrollUserWorkInMove(UserMoveFunc_t userfunc);
  void EnrollUserOpacityFunction(OpacFunc_t opacfunc, bool abs);
  void AllocateUserMoments(int n);
  void EnrollUserMoment(int i, UserMomentFunc_t my_func, const char *name,
                        MCFrame frame = MCFRAME_LAB);
  void EnrollUserSourcetermUpdate(UserSourcetermFunc_t my_func);
  void EnrollUserScatteringFunction(ScatFunc_t scatfunc);
  void Initialize(ParameterInput *pinput);
  void InitializeEmission(ParameterInput *pin);
  void SetCoordinateSystem(ParameterInput *pin);
  void SetGeometryTag(ParameterInput *pin);
  void SetMetricParams(ParameterInput *pin);
  void DistributeSamples(int etype);
  void NormalizeDomainOutputs(bool normalize);
private:

  // functions
  MCBValFunc_t BoundaryFunction_[6];

};

//----------------------------------------------------------------------------------------
//! \class MonteCarloBlock
//! \brief monte carlo functions and data contained on each mesh block

class MonteCarloBlock {
public:
  MonteCarloBlock(MeshBlock *pmb, MCBlockSize *pblsize, MonteCarlo *pmc,
                  ParameterInput *pin);
  ~MonteCarloBlock();

  // data
  MonteCarlo* pmy_mc; // MonteCarlo
  MeshBlock* pmy_block;    // MeshBlock corresponding to this MonteCarloBlock
  MonteCarloBlock *next;
  MCCoord *pcoord;

  Photon* pphot; // ptr to photon packet
  PhotonPusher* ppusher; // ptr to photon pusher
  MCRandom *pran; // ptr to random number generator
  MCBoundaryValues *pbval; // ptr to MC boundary values

  // ouput pointers
  Spectrum *pspec; // ptr to spectrum
  PhotonList *pphlist; // ptr to photon list
  PhotonTrajectoryList *ptraj; // ptr to traj list

  enum MCBoundaryFlag mcb_bcs[6];

  // function pointers
  GetZonePos_t GetZonePosition;
  OpacFunc_t AbsorptionOpacity;
  OpacFunc_t ScatteringOpacity;
  ScatFunc_t Scatter;

  int64_t nphrun; // Photons initialized thus far
  int64_t nphremain; // total number of photons to integrate
  double lb_time; // transport cost for this block
  int64_t lb_nstep;
  //! hand-off time charged by Photon's exchange functions since the last fold; see
  //! MonteCarlo::FoldPendingCosts
  double lb_pending;
  //! everything of this block that has to move with it and cannot be rebuilt from the
  //! fluid: resident photons, the accumulated moments and source terms, the emission
  //! array and cursor, counters, weights, the random generator
  void PackForTransfer(std::vector<int> &ib, std::vector<Real> &rb,
                       std::vector<char> &sb) const;
  void UnpackFromTransfer(const std::vector<int> &ib, const std::vector<Real> &rb,
                          const std::vector<char> &sb);
  int64_t nabs, nesc, ndes, nscat, nrem; // counters
  int64_t nsplit, nroul; // copies made and samples rouletted by the weight window
  Real wesc_sum, wesc_sq; // escaped weight and its square, for the effective count
  int loop_max_size;
  int nx1,nx2,nx3;
  int is,ie,js,je,ks,ke;
  int nsrc, nmom; // # of elements in sourcterm, moments arrays
  int nspec;
  int nf_scat;

  bool mom_flag_lab; // Compute/output moments
  bool mom_flag_com; // Compute moments in comoving frame
  bool mom_flag_coord; // Compute moments in the coordinate basis
  bool accumulate_com; // accumulate comoving moments directly rather than deriving them
  // The lab moments have to exist and be accumulated whenever the comoving ones are
  // derived from them, even if the lab moments are not themselves being output.
  bool need_lab_moments;
  bool mom_flag_src; // Compute source terms for output
  bool mom_flag_usr; // Compute user defined monte carlo moments
  bool mom_flag_scat; // Compute scattering source terms
  bool call_moments;
  bool call_srcterms;

  bool boosts;  // Compute lorentz transformations
  bool tetrads; // Compute tetrads
  //! are boost_cmv/boost_lab allocated and filled?  They serve the moment deposition
  //! and, outside GR, the legacy frame transforms; see the constructor for the condition.
  bool cache_tetrads;
  bool coupled; // Whether time dependent code is coupled to hydro
  bool coherent_scattering; // photon does notchange energy after scattering
  bool mrw;  // use MRW acceleration
  AthenaArray<int> accel_mask; // cells a generator keeps off the walk and the lattice
  int64_t nmrw, nmrw_decline; // MRW steps taken and declined
  Real nmrw_scat;
  static const int NMRWDECLINE = 5;
  int64_t nmrw_declined[NMRWDECLINE]; // the declines by reason (MRWDecline)
  // Discrete diffusion (pmy_mc->ddmc; ddmc.cpp).  ddmc_cell is 1 where a cell is a
  // diffusion cell, ghosts included (a ghost is tested only across a same-level block
  // face); ddmc_rate holds, for the active cells, the six face leakage rates per cm of
  // comoving path, their sum and the three widths in cm.  Both rebuilt by
  // BuildDDMCRates from the fluid.
  AthenaArray<int> ddmc_cell;
  AthenaArray<Real> ddmc_rate;
  // Slots 0..10 are the rates, widths and divergence of the comment of BuildDDMCRates.
  // Under the general pusher the table holds the cell's geometry and frame as well, over
  // the ghosts too (DDMC_NRATE slots; the legacy pushers allocate DDMC_NRATE_LEGACY):
  // 11..14 the fluid's coordinate four-velocity at the cell's center and 15 sqrt(-g)
  // there (in general relativity only), 16..21 the face factors (the face's proper area
  // times the cell's depth along its axis over the cell's proper volume), 22 the fluid's
  // Lorentz factor against the normal observer at the center, 23..25 its velocity on
  // that observer's tetrad basis, and 26..28 the cell's depth along each axis in the
  // fluid's frame, which the leakage rates and the face conversion take (slots 7..9
  // hold the normal observer's depth, which the hop deposit takes with the coordinate
  // volume), and in general relativity 29..32 the covariant four-velocity of the frame
  // the walk reads (the fluid's, or the normal observer's without boosts) and 33..35
  // the covariant spatial components of that frame's four-acceleration
  // (DDMCBuildAcceleration), which the hop's redshift takes
  enum {DDMC_RATE_TOT = 6, DDMC_RATE_W = 7, DDMC_RATE_DIV = 10, DDMC_RATE_U = 11,
        DDMC_RATE_SQRTG = 15, DDMC_RATE_G = 16, DDMC_RATE_GT = 22, DDMC_RATE_BT = 23,
        DDMC_RATE_WF = 26, DDMC_RATE_UCOV = 29, DDMC_RATE_A = 33, DDMC_NRATE = 36,
        DDMC_NRATE_LEGACY = 11};
  int64_t nddmc[NDDMCCOUNT];
  Real nddmc_scat; // scatterings the dwells stood for
  int64_t nddmc_cells; // diffusion cells on the block at the last build
  // ddmc_jump: for each active cell, the bits of its faces (0..5) that lead to a block
  // at another refinement level, where the lattice has a boundary face; nddmc_cells_jump
  // counts the diffusion cells with any such face.  Both are built with the mask, also
  // when only the report is on, so a run can count what the lattice would reach
  AthenaArray<int> ddmc_jump;
  int64_t nddmc_cells_jump;
  // The frequency lattice (pmy_mc->ddmc_line; ddmc_line.cpp): ddmc_line_k holds the
  // bin-averaged extinction of every bin of the extended grid in every cell, ghosts
  // included, and ddmc_line_edge the outermost bin on each side of the core that is a
  // diffusion node of the cell (-1: none, and the cell is not a diffusion cell);
  // nddmc_nodes the nodes of the active cells at the last build
  // ddmc_line_xc is the half-width of the cell's core node in reference Doppler units
  // (0 where the core is not a node, ddmc_line_core where the whole core bin is one),
  // and the core entry of ddmc_line_k is the mean extinction over that band;
  // nddmc_core_partial counts the active cells whose edge lies inside the core bin and
  // ddmc_core_edge_sum adds their edges, for the report
  AthenaArray<Real> ddmc_line_k;
  AthenaArray<int> ddmc_line_edge;
  AthenaArray<Real> ddmc_line_xc;
  int64_t nddmc_nodes, nddmc_core_partial;
  Real ddmc_core_edge_sum;
  //! the bin extinctions of a cell and its outermost node bin, wmin its smallest width
  //! in cm
  int DDMCLineCell(int i3, int i2, int i1, Real wmin);
  //! whether the bin holding comoving energy e is a node of cell (i3,i2,i1), the core
  //! bin by the cell's own edge; whether bin b holds nodes of the cell at all
  bool DDMCLineNode(int i3, int i2, int i1, Real e) const;
  bool DDMCLineNodeBin(int i3, int i2, int i1, int b) const;
  //! the walker's extinction in the bin holding e in cell (i3,i2,i1): the bin's mean,
  //! for the core bin the mean over the cell's core node; zero outside the grid
  Real DDMCLineK(int i3, int i2, int i1, Real e) const;
  //! the extinction at the frequency of e itself (the Voigt value in the core bin, the
  //! bin's mean in a wing bin), scattering only
  Real DDMCLineKPhoton(int i3, int i2, int i1, Real e) const;
  //! the Voigt extinction of the cell at reference Doppler offset x, and the cell's
  //! Doppler scale s = line_temp Doppler width over the cell's
  Real DDMCLineKx(int i3, int i2, int i1, Real x) const;
  Real DDMCLineScale(int i3, int i2, int i1) const;
  //! the frequency interface: a photon that has just scattered in a diffusion cell,
  //! from comoving energy e0, admitted to a wing node or reflected about its edge
  void DDMCLineEntry(Photon *pphot, int ip, Real e0);
  void BuildDDMCRates();
  //! the four-acceleration of the walk's frame in every cell of the table, from the
  //! covariant four-velocities the table holds and the metric's derivatives
  void DDMCBuildAcceleration();
  //! widths of a cell along its coordinate directions at its center, code length
  void DDMCCellWidths(int i3, int i2, int i1, Real W[3]) const;
  void DDMCFaceFactors(int i3, int i2, int i1, Real g[6]) const;
  //! the general pusher's cell geometry and frame from the metric: the proper depth
  //! along each axis (proper volume over the mean proper area of the two faces, code
  //! length), the six face factors, the fluid's four-velocity in coordinate components
  //! and its Lorentz factor and velocity on the normal observer's tetrad at the center
  void DDMCCellGeometry(int i3, int i2, int i1, Real W[3], Real WF[3], Real G[6],
                        Real ucon[4],
                        Real &gam_tet, Real beta_tet[3]) const;
  //! the fluid's velocity in the normal observer's tetrad and its Lorentz factor
  //! there, for the moments; false, and nothing written, when the medium is at rest
  bool DDMCCellTetradVelocity(int i3, int i2, int i1, Real beta[3], Real &gam) const;
  bool DDMCPoleFace(int i2, int side) const;
  //! whether cell (i3,i2,i1) of the table holds fluid: an active cell or a ghost across
  //! a same-level block face; false beyond the table
  bool DDMCRealCell(int i3, int i2, int i1) const;
  //! the two cells a difference along axis is taken over at (i3,i2,i1) and the distance
  //! between their centers, one-sided where a neighbor holds no fluid
  bool DDMCDifferenceCells(int i3, int i2, int i1, int axis, int &lo3, int &lo2, int &lo1,
                           int &hi3, int &hi2, int &hi1, Real &dx) const;
  //! whether cell (i3,i2,i1), a ghost included, lies within <ddmc> margin cells of a
  //! mesh boundary through which photons leave
  bool DDMCMarginCell(int i3, int i2, int i1) const;
  //! the fluid's velocity in cell (i3,i2,i1) as the walk reads it: beta in the lab tetrad
  //! and the Lorentz factor (in general relativity the coordinate drift u^i / u^t and
  //! u^t); false, and nothing written, when the medium is at rest
  bool DDMCCellVelocity(int i3, int i2, int i1, Real beta[3], Real &gam) const;
  //! gamma beta along axis in cell (i3,i2,i1): the drift per unit comoving path
  Real DDMCCellGammaBeta(int i3, int i2, int i1, int axis) const;
  //! what a face crossing of energy we in the direction sign along axis leaves in
  //! the cell: its flux, and the radiation force
  void DDMCHopDeposit(int type, int i3, int i2, int i1, int axis, Real sign, Real we,
                      Real chi);
  //! scatterings by cell optical half-width, bin k holding [2^(k-4), 2^(k-3))
  static const int NSCATBINS = 20;
  int64_t scat_tau_hist[NSCATBINS];
  void BinScatteringDepth(Photon *pphot, int ip);

  // Tabulated opacities (pmy_mc->optab != nullptr), active cells only; see
  // opacity_table.hpp and BuildOpacityTables
  //! 1 where the table applies, 0 where a problem generator masks a cell out (ghost
  //! inclusive, indexed like rho)
  AthenaArray<int> tab_mask;
  //! each active cell's place on the (T, rho) grid, [TableIndex(kt,jt,it)]
  std::vector<TableCell> tab_cell;
  //! the cell's total emission [photons/cm^3/s], (kt,jt,it)
  AthenaArray<Real> tab_emis_tot;
  //! cell storage only: the nabs extinctions [1/cm] and the ngroups+1 values of the
  //! normalized cumulative emission of each cell, (kt,jt,it,l)
  AthenaArray<Real> tab_abs, tab_emis_cum;
  //! cell storage with two_band: the high and low band extinctions, the high-band
  //! fraction (1 where the group is one band) and whether the high band is thermalized
  AthenaArray<Real> tab_abs_hi, tab_abs_lo, tab_w;
  AthenaArray<int> tab_thick;
  bool table_two_band;  // optab->two_band, read per interaction
  Real table_decorrelate;  // optab->tb_decorrelate, read per cell crossing
  //! global storage scratch: 5 nabs values then ngroups+1 cumulative values
  std::vector<Real> tab_scratch_;
  //! samples absorbed in their first step, before any scattering: with two_band the
  //! cost of the high band's emission in cells where it is not thermalized
  int64_t nabs_first;
  //! cells by source over the last build: table, free-free fallback, masked; and the
  //! off-grid counts by axis (a cell can be off both)
  enum {TABCOUNT_TABLE = 0, TABCOUNT_FREEFREE = 1, TABCOUNT_CUT = 2, TABCOUNT_OFF_RHO = 3,
        TABCOUNT_OFF_TEMP = 4, NTABCOUNT = 5};
  int64_t tab_count[NTABCOUNT];
  int TableIndex(int kt, int jt, int it) const { return (kt*nx2 + jt)*nx1 + it; }
  void BuildOpacityTables();
  //! extinction l of cell (i3,i2,i1) [1/cm]: group l (mean reading) or node l (edge)
  Real TableExtinction(int i3, int i2, int i1, int l) const;
  //! the cell's normalized cumulative emission over its groups; returns the total
  Real TableEmissionCumulative(int i3, int i2, int i1, const Real *&cum);
  //! the bands of group l of cell (i3,i2,i1): the Planck extinction, the high and low
  //! band extinctions, the high-band fraction, and whether the high band is thermalized
  void TableBands(int i3, int i2, int i1, int l, Real &chi, Real &chi_h, Real &chi_l,
                  Real &w, bool &thick);
  //! the cell's scattering per gram for group g: Thomson or thermal Compton on
  //! species(0), zero for other scattering choices
  Real TableScatteringPerGram(int g, int i3, int i2, int i1) const;
  //! the cell's size [cm], the cube root of its volume
  Real TableCellWidth(int i3, int i2, int i1) const;

  // Set flags

  enum AbsorptionOpacityFlag absorption_opac;
  enum ScatteringFlag scattering_meth;

  //! mirrors of MonteCarlo::coord_system and friends, copied in so the hot paths do not
  //! chase a pointer per photon
  MCCoordSystem coord_system;
  MCTopology topology;
  bool curved_metric;

  //! true when the comoving frequency shift is identically one everywhere, so that an
  //! opacity depends on the cell alone and cannot change while a photon crosses it.
  //! Requires a flat metric (so the lapse is one) and a fluid at rest (so there is no
  //! Doppler term).  Set by ComputeTransformations, which is where the velocity is known.
  //! GeneralPusher uses it to skip the per-step opacity refresh, which is then provably a
  //! no-op; see the comment there.
  bool shift_unity;

  // Associated with general pusher
  // SWD some of these should be eliminated others moved to MonteCarlo?
  bool orthotet_flag; // use orthonormal tetrad for TransferPhotons()
  bool varystep_flag; // use variable (true) or constant (false) step

  Real rho_cgs, vel_cgs, tgas_cgs, tfloor_cgs, tceiling_cgs, l_cgs, time_cgs;
  // Helium abund and derived gas constant
  Real heabund, rgas;
  static Real GasConstant(Real heabund);
  Real betamax;
  Real stepsize;
  Real minweight;
  Real emiss_to_weight; // used relate weight to emission array
  Real emin_scat, emax_scat, dloge_scat; // min/max energy for scattering moments

  AthenaArray<Real> emission;
  // weights = biased: per-cell importance (ghost-inclusive, 1 where not set) and the
  // escape probability per energy group on active cells, (k-ks, j-js, i-is, l)
  AthenaArray<Real> importance;
  AthenaArray<Real> escape_prob;
  AthenaArray<Real> moments;
  AthenaArray<Real> moments_com;
  AthenaArray<Real> moments_coord;
  AthenaArray<Real> moments_user;
  AthenaArray<Real> moments_scat;
  AthenaArray<Real> moments_scat_error;
  //! Contribution the photon currently being pushed has made to one (frequency bin, cell)
  //! pair so far, held back until the photon leaves that pair.
  Real scat_pend_sum_;
  int scat_pend_n_, scat_pend_i1_, scat_pend_i2_, scat_pend_i3_;
  AthenaArray<Real> energy_scat;
  AthenaArray<Real> freq_scat_mid;
  AthenaArray<Real> sourceterms;
  AthenaArray<Real> sourceterms_error;
  //! Dynamic runs only: the source terms, scattering moments and user moments are
  //! accumulated over all types in the arrays above; when types run at their own cadence
  //! contributions are converted to a rate at the end of its transport
  AthenaArray<Real> srcrate, srcrate_error, scatrate, scatrate_error, userrate;
  Real force_pend_sum_[3];
  int force_pend_i1_, force_pend_i2_, force_pend_i3_;
  AthenaArray<Real> scalars;
  AthenaArray<Real> rho;
  AthenaArray<Real> species;
  AthenaArray<Real> tgas;
  // Free-free prefactor
  AthenaArray<Real> ff_cell;
  // Flat spacetime only: (gamma, gamma*beta^i) in the orthonormal frame, so consumers
  // divide by vel(...,0) to get beta^i. Unallocated in GR.
  AthenaArray<Real> vel;
  // General relativity only: the coordinate spatial four-velocity u^i, at the cell's
  // center, of the frame the comoving tetrad is built on (FluidFourVelocity completes
  // it with u^t at the point of use).
  AthenaArray<Real> uprim;
  AthenaArray<Real> bcc;
  AthenaArray<Real> boost_cmv;
  AthenaArray<Real> boost_lab;

  // functions
  void InitUserMonteCarloBlockData(ParameterInput *pin);
  void MonteCarloProblemGenerator(ParameterInput *pin);
  void RayTracePhotonsOnBlock(int etype); // Ray trace photon on this block
  void TransferPhotonsOnBlock(int etype); // Transfer photons on this block
  void CoupleMonteCarloToFluid(Real dt);  // couple monte carlo to mesh
  //! largest fractional change of internal energy the held energy source term makes
  //! over elapsed (code time) on this block
  Real HeldEnergyFraction(Real elapsed);
  void LorentzTransform(Photon *pphot, const Real sign, int ips, int ipe);
  Real LorentzTransformFrequencyShift(Photon *pphot, int ip);
  void InitializePhoton(Photon *pphot, int ips, int ipe, int etype);
  void FinalizePhoton(Photon *pphot, int ip);
  void UpdateMoments(Photon *pphot, Real dl, Real etau, int ip);
  void UpdateMoments(Photon *pphot, Real dl, int ip);
  //! the random-walk step: the whole path, isotropic, at one energy
  void UpdateMomentsMRW(Photon *pphot, Real ct, Real energy, const Real beta[3], Real gam,
                        int ip);
  void NormalizeMoments(bool normalize);
  //! Fold the scattering-moment contribution into moments_scat_error
  void FlushScatError();
  //! Fold the flux-force contribution into sourceterms_error
  void FlushForceError();
  //! Both of the above, at the end of a photon's flight
  void FlushPendingErrors() { FlushScatError(); FlushForceError(); }
  void AccumulateMoments(AthenaArray<Real> &mom, int type, int i3, int i2, int i1,
                         const PhotonFrameState &s, Real wp);
  void ComovingFrameMatrix(int k, int j, int i, const AthenaArray<Real> &g,
                           const AthenaArray<Real> &gi, Real lam[4][4]);
  void DeriveComovingMoments();
  //! etype < 0: every moment array; etype >= 0: that type's slot
  void ResetMoments(int etype = -1);
  //! Dynamic runs: hold the type's accumulated source terms
  void StoreTypeRates(int etype);
  void UpdateSourceTerms(Photon *pphot, Real energy0, Real weight0,
                         Real k1p0, Real k2p0, Real k3p0, int ip);
  void NormalizeSourceTerms(bool normalize);
  void ResetSourceTerms();
  // Functions for handling distributed emission over cells
  void ComputeEmissionArray(int etype, Real &emm_min, Real &emm_max, Real &emm_tot);
  void ComputeEmissionSampleArray();
  // emission times importance when biased, emission otherwise: what samples are drawn on
  Real SampleDensity(int k, int j, int i) const;
  void RouletteOrAbsorb(Photon *pphot, int ip);
  //! the weight the biased emission gives the sample's cell at its energy
  Real WindowCenter(Photon *pphot, int ip) const;
  //! split or roulette a sample outside the weight window; copies are appended
  void WeightWindow(Photon *pphot, int ip);
  Real SampleDensityTotal() const;
  //void ComputeEmissionSampleArray(BoundaryFace face);
  void SetEmissionCellWeight(Photon *pphot, int ips, int ipe);
  void SetEmissionCellWeightArea(Photon *pphot, BoundaryFace face, int ips, int ipe);
  // Index range the fluid-derived arrays are filled over: active cells plus ghosts.
  // Photons legitimately occupy a ghost cell while they wait to be handed to the
  // neighboring block, and the pusher reads rho, tgas, vel and the boost matrices at
  // whatever cell the photon is in, so filling active cells alone leaves those reads
  // returning zero.
  void FillBounds(int &il, int &iu, int &jl, int &ju, int &kl, int &ku) const;

  // Four-velocity of cell (i3,i2,i1)'s frame, rebuilt at the position x rather than read
  // from the cell center, so that u.u = -1 holds where the vector is actually used.
  // General relativity only.
  // x is not const because MCCoord::Metric and InverseMetric take a mutable Real[4].
  void FluidFourVelocity(Real x[4], int i3, int i2, int i1, Real ucon[4]) const;
  // The same, given the metric pair at x by a caller that already has it (the general
  // pusher carries the pair from step to step).  The first overload evaluates the pair
  // and calls this one.
  void FluidFourVelocity(const Real gcov[4][4], const Real gcon[4][4], int i3, int i2,
                         int i1, Real ucon[4]) const;

  // The fluid-derived arrays: each Get function calls the user function enrolled for
  // that quantity, else the Default one, which holds the module's own conversion and
  // is public so that a user function can call it and modify the result.  Velocity,
  // scalars and the magnetic field have no user function.
  void GetDensity();
  void DefaultDensity();
  void GetTemperature();
  void DefaultTemperature();
  void GetNumberDensity();
  void DefaultNumberDensity();
  void GetVelocity();
  void GetScalars();
  void GetBField();
  void ComputeFreeFreePrefactor();
  void SetNormalObserver();
  void ComputeTransformations();
  void UserWorkAfterTransfer(int etype);

private:
  int i1_, i2_, i3_; // used for emission
  AthenaArray<int> emit_count_; // used for emission
  void SetBoundaryValues(enum MCBoundaryFlag *input_bcs);
};

//----------------------------------------------------------------------------------------
//! \fn void MonteCarloBlock::AccumulateMoments(...)
//! \brief add one photon's contribution to a moment array in a given frame
//!
//! The covariant estimator T^(a)(b) = sum w p^(a) p^(b) dlambda, written in terms of the
//! energy and unit direction PhotonFrames returns.  Every basis goes through here, so the
//! three cannot drift apart the way the lab and comoving paths once did, and it shares the
//! MomentSlot table with DeriveComovingMoments, which is its inverse.
//!
//! Defined here rather than in photon_frames.cpp because it runs once per cell crossing -- a few
//! hundred thousand times in even a small run -- and measurably loses about a percent when
//! it cannot inline into UpdateMoments across a translation unit boundary.

inline void MonteCarloBlock::AccumulateMoments(AthenaArray<Real> &mom, int type,
                                               int i3, int i2, int i1,
                                               const PhotonFrameState &s, Real wp) {
  const Real c_cgs = MCConstants::c_cgs;
  Real weight = wp * s.e * s.dl / c_cgs;
  const Real *n = s.n;
  // All ten components share (type,i3,i2,i1) and differ only in the moment slot, which is
  // the second index, so resolve the address once and step by the slot stride.  The
  // five-dimensional index arithmetic was 2.7% of total instructions when it was repeated
  // per component.  Layout is pdata_[i + nx1*(j + nx2*(k + nx3*(n + nx4*m)))], so
  // consecutive slots sit nx1*nx2*nx3 apart.
  Real *base = &mom(type,0,i3,i2,i1);
  const int stride = mom.GetDim1()*mom.GetDim2()*mom.GetDim3();
#ifdef DEBUG
  // This is the one place that depends on AthenaArray's internal layout.  If that ever
  // changes the arithmetic below goes silently wrong, so assert the stride rather than
  // trusting it.
  if (&mom(type,1,i3,i2,i1) - base != stride) {
    std::stringstream msg;
    msg << "### FATAL ERROR in AccumulateMoments" << std::endl
        << "moment slot stride is " << (&mom(type,1,i3,i2,i1) - base)
        << " but the layout assumption gives " << stride << std::endl;
    ATHENA_ERROR(msg);
  }
#endif
  // Split by whether the component carries the extra factor of c rather than testing it
  // per component; the branch inside the loop costs about a percent of total runtime.
  base[MomentSlot[0][0]*stride] += weight;
  Real wc = weight * c_cgs;
  for (int b=1; b<4; ++b)
    base[MomentSlot[0][b]*stride] += wc * n[b-1];
  for (int a=1; a<4; ++a)
    for (int b=a; b<4; ++b)
      base[MomentSlot[a][b]*stride] += weight * n[a-1] * n[b-1];
}


//----------------------------------------------------------------------------------------
//! \fn Real MonteCarloBlock::TableExtinction(int i3, int i2, int i1, int l) const
//! \brief extinction l of an active cell: stored in cell storage, interpolated from the
//! rank's table in global storage.  Inline because the absorption opacity calls it per
//! interaction, and per step under the general pusher.

inline Real MonteCarloBlock::TableExtinction(int i3, int i2, int i1, int l) const {
  const int kt = i3-ks, jt = i2-js, it = i1-is;
#ifdef DEBUG
  // The tables are dimensioned on active cells, so a photon in a ghost cell would read
  // past its block's slice.  UpdateZone changes a photon's status the moment it leaves
  // the active range, so this cannot fire; the failure it guards is a silent overread.
  if (i1 < is || i1 > ie || i2 < js || i2 > je || i3 < ks || i3 > ke) {
    std::stringstream msg;
    msg << "### FATAL ERROR in MonteCarloBlock::TableExtinction" << std::endl
        << "cell (" << i3 << "," << i2 << "," << i1 << ") is outside the active range on "
        << "gid " << pmy_block->gid << std::endl;
    ATHENA_ERROR(msg);
  }
#endif
  const OpacityTable *tab = pmy_mc->optab;
  if (tab->cell_storage) return tab_abs(kt,jt,it,l);
  return tab->Extinction(l, tab_cell[TableIndex(kt,jt,it)], tgas(i3,i2,i1),
                       rho(i3,i2,i1));
}

#endif // MONTECARLO_HPP
