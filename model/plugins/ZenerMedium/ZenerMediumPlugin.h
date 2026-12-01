#ifndef ZENERMEDIUMPLUGIN_H
#define ZENERMEDIUMPLUGIN_H

#include <CompuCell3D/CC3D.h>

#include "ZenerMediumDLLSpecifier.h"

class CC3DXMLElement;

namespace CompuCell3D {

    class Simulator;
    class Potts3D;
    class Automaton;
    class BoundaryStrategy;
    class ParallelUtilsOpenMP;

    template <class T> class Field3D;
    template <class T> class WatchableField3D;

    class ZENERMEDIUM_EXPORT ZenerMediumPlugin : public Plugin, public EnergyFunction, public CellGChangeWatcher {

    private:
        // Accumulated sums for gyration tensor (Same as Maxwell)
        long long N;
        double sumX, sumY, sumZ;
        double sumX2, sumY2, sumZ2;
        double sumXY, sumXZ, sumYZ;

        // Relaxation state (per-MCS exact update)
        long long lastRelaxationMCS;
        double theta_snapshot; // Snapshot of theta at the start of relaxation step

        // --- Zener Parameters ---
        double lambdaPerm;    // Elasticity of the permanent branch (G1)
        double lambdaTrans;   // Elasticity of the transient branch (G2)
        
        double theta_init;    // Fixed reference (Shape at t=0 or ideal shape) -> Branch 1 target
        double theta_sliding; // Sliding reference (Relaxes over time) -> Branch 2 target
        
        double tau_ret;       // Retardation time (controls sliding speed of theta_sliding)
        
        double refArea;       // Kept from original code structure
        double refVolume;     // Kept from original code structure
        bool is2D;

        // COM anchoring (harmonic potential to system center)
        double lambdaCOM;
        double centerX, centerY, centerZ;

        // Internal utility functions
        inline double _get_non_nan_energy(double energy);
        double computeThetaGlobal(long long n, double sx, double sy, double sz, double sxx, double syy, double szz, double sxy, double sxz, double syz);
        double computeCOMEnergy(long long n, double sx, double sy, double sz) const;
        
        // Updates theta_sliding based on tau_ret
        void advanceRelaxationIfNewMCS();

        CC3DXMLElement *xmlData;
        Potts3D *potts;
        Simulator *sim;
        ParallelUtilsOpenMP *pUtils;
        ParallelUtilsOpenMP::OpenMPLock_t *lockPtr;
        Automaton *automaton;
        BoundaryStrategy *boundaryStrategy;
        WatchableField3D<CellG *> *cellFieldG;

    public:
        ZenerMediumPlugin();
        virtual ~ZenerMediumPlugin();

        // Energy function interface
        virtual double changeEnergy(const Point3D &pt, const CellG *newCell, const CellG *oldCell);

        // Lattice change watcher
        virtual void field3DChange(const Point3D &pt, CellG *newCell, CellG *oldCell) override;

        virtual void init(Simulator *simulator, CC3DXMLElement *_xmlData = 0);
        
        virtual void update(CC3DXMLElement *_xmlData, bool _fullInitFlag = false);
        virtual std::string steerableName();
        virtual std::string toString();

        // Python accessors
        virtual void setLambdaPerm(double val) { this->lambdaPerm = val; }
        virtual double getLambdaPerm() { return this->lambdaPerm; }
        
        virtual void setLambdaTrans(double val) { this->lambdaTrans = val; }
        virtual double getLambdaTrans() { return this->lambdaTrans; }

        virtual void setThetaInit(double val) { this->theta_init = val; }
        virtual double getThetaInit() { return this->theta_init; }

        virtual double getTauRet() { return this->tau_ret; }
        virtual double getThetaSliding() { return this->theta_sliding; }
        
        virtual double getThetaGlobal();

    };

};

#endif