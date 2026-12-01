

#ifndef MEDIUMVISCOELASTICITYPLUGIN_H
#define MEDIUMVISCOELASTICITYPLUGIN_H

#include <CompuCell3D/CC3D.h>


#include "MediumViscoElasticityDLLSpecifier.h"

class CC3DXMLElement;

namespace CompuCell3D {

    class Simulator;
    class Potts3D;
    class Automaton;
    class BoundaryStrategy;
    class ParallelUtilsOpenMP;

    template <class T> class Field3D;
    template <class T> class WatchableField3D;

    class MEDIUMVISCOELASTICITY_EXPORT  MediumViscoElasticityPlugin : public Plugin ,public EnergyFunction  {

    private:    

                        
        CC3DXMLElement *xmlData;        
        Potts3D *potts;
        Simulator *sim;
        ParallelUtilsOpenMP *pUtils;            
        ParallelUtilsOpenMP::OpenMPLock_t *lockPtr;        
        Automaton *automaton;
        BoundaryStrategy *boundaryStrategy;
        WatchableField3D<CellG *> *cellFieldG;

    public:
        MediumViscoElasticityPlugin();
        virtual ~MediumViscoElasticityPlugin();

        double colonyVolume;

        double lambdaElastic;
        double lambdaVisco;

        double relaxationTime;
        double dissipationTime;
                        
        //Energy function interface
        virtual double changeEnergy(const Point3D &pt, const CellG *newCell, const CellG *oldCell);        
        
        // Python wrapper functions
        virtual void setColonyVolume(double colonyVolumeParam);
        virtual double getRelaxationTime();
        virtual double getDissipationTime();
        virtual double getLambdaElastic();
        virtual double getLambdaVisco();

        virtual void init(Simulator *simulator, CC3DXMLElement *_xmlData=0);
        virtual void extraInit(Simulator *simulator);
        //Steerrable interface

        virtual void update(CC3DXMLElement *_xmlData, bool _fullInitFlag=false);
        virtual std::string steerableName();

        virtual std::string toString();

    };

};

#endif
