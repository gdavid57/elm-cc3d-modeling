

#ifndef MEDIUMELASTICITYPLUGIN_H
#define MEDIUMELASTICITYPLUGIN_H

#include <CompuCell3D/CC3D.h>


#include "MediumElasticityDLLSpecifier.h"

class CC3DXMLElement;

namespace CompuCell3D {

    class Simulator;
    class Potts3D;
    class Automaton;
    class BoundaryStrategy;
    class ParallelUtilsOpenMP;

    template <class T> class Field3D;
    template <class T> class WatchableField3D;

    class MEDIUMELASTICITY_EXPORT  MediumElasticityPlugin : public Plugin ,public EnergyFunction, public CellGChangeWatcher  {

    private:
        // Accumulated sums for gyration tensor
        long long N;                 // number of voxels in the colony
        double sumX, sumY, sumZ;     // first moments
        double sumX2, sumY2, sumZ2;  // second moments
        double sumXY, sumXZ, sumYZ;  // cross products

        // Physical and reference parameters
        double lambdaElastic;   // elastic modulus parameter
        double refArea;         // reference area (2D)
        double refVolume;       // reference volume (3D)
        bool   is2D;            // dimension flag

        // Internal utility functions
        inline double _get_non_nan_energy(double energy);
        double energyFromSums2D(long long n, double sx, double sy, double sxx, double syy, double sxy);
        double energyFromSums3D(long long n,
                               double sx, double sy, double sz,
                               double sxx, double syy, double szz,
                               double sxy, double sxz, double syz);

                        
        CC3DXMLElement *xmlData;        
        Potts3D *potts;
        Simulator *sim;
        ParallelUtilsOpenMP *pUtils;            
        ParallelUtilsOpenMP::OpenMPLock_t *lockPtr;        
        Automaton *automaton;
        BoundaryStrategy *boundaryStrategy;
        WatchableField3D<CellG *> *cellFieldG;

    public:
        MediumElasticityPlugin();
        virtual ~MediumElasticityPlugin();
                        
        //Energy function interface
        virtual double changeEnergy(const Point3D &pt, const CellG *newCell, const CellG *oldCell);        
        
        // Lattice change watcher – appelé après acceptation d'un flip
        virtual void field3DChange(const Point3D &pt, CellG *newCell, CellG *oldCell) override;
                

        virtual void init(Simulator *simulator, CC3DXMLElement *_xmlData=0);
        virtual void extraInit(Simulator *simulator);
        //Steerrable interface

        virtual void update(CC3DXMLElement *_xmlData, bool _fullInitFlag=false);
        virtual std::string steerableName();

        virtual std::string toString();

        // Python accessors (optional – for future extension)
        virtual void setLambdaElastic(double lambdaElasticParam) { this->lambdaElastic = lambdaElasticParam; }
        virtual double getLambdaElastic() { return this->lambdaElastic; }
        virtual double getRefArea() { return this->refArea; }
        virtual double getRefVolume() { return this->refVolume; }

    };

};

#endif
