

#ifndef MINORLENGTHPLUGIN_H
#define MINORLENGTHPLUGIN_H

#include <CompuCell3D/CC3D.h>


#include "MinorLengthDLLSpecifier.h"

class CC3DXMLElement;

namespace CompuCell3D {

    class Simulator;
    class Potts3D;
    class Automaton;
    class BoundaryStrategy;
    class ParallelUtilsOpenMP;

    template <class T> class Field3D;
    template <class T> class WatchableField3D;

    class MINORLENGTH_EXPORT  MinorLengthPlugin : public Plugin ,public EnergyFunction  {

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
        MinorLengthPlugin();
        virtual ~MinorLengthPlugin();
                        
        //Energy function interface
        virtual double changeEnergy(const Point3D &pt, const CellG *newCell, const CellG *oldCell);  

        double changeEnergy_xz(const Point3D &pt, const CellG *newCell, const CellG *oldCell);

        double changeEnergy_xy(const Point3D &pt, const CellG *newCell, const CellG *oldCell);

        double changeEnergy_yz(const Point3D &pt, const CellG *newCell, const CellG *oldCell);      
        
        double lambdaMinorLength;
        double targetMinorLength;

        typedef double (MinorLengthPlugin::*changeEnergyFcnPtr_t)(const Point3D &pt, const CellG *newCell,
                                                                       const CellG *oldCell);
        changeEnergyFcnPtr_t changeEnergyFcnPtr;

        virtual void init(Simulator *simulator, CC3DXMLElement *_xmlData=0);
        virtual void extraInit(Simulator *simulator);
        //Steerrable interface

        virtual void update(CC3DXMLElement *_xmlData, bool _fullInitFlag=false);
        virtual std::string steerableName();

        virtual std::string toString();

        double _get_non_nan_energy(double energy);

        virtual void setTargetMinorLength(double targetMinorLengthParam);
        virtual void setLambdaMinorLength(double lambdaMinorLengthParam);

    };

};

#endif
