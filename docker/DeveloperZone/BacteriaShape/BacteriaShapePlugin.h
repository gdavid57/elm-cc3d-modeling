

#ifndef BACTERIASHAPEPLUGIN_H
#define BACTERIASHAPEPLUGIN_H

#include <CompuCell3D/CC3D.h>


#include "BacteriaShapeDLLSpecifier.h"

class CC3DXMLElement;

namespace CompuCell3D {

    class Simulator;
    class Potts3D;
    class Automaton;
    class BoundaryStrategy;
    class ParallelUtilsOpenMP;

    template <class T> class Field3D;
    template <class T> class WatchableField3D;

    class BACTERIASHAPE_EXPORT  BacteriaShapePlugin : public Plugin ,public EnergyFunction  {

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
        BacteriaShapePlugin();
        virtual ~BacteriaShapePlugin();

        double energyPenalty;
        double majorAxisLength;
        double minorAxisLength;

        double alphaTheta;
        double exThetaValue;        
                        
        //Energy function interface
        virtual double changeEnergy(const Point3D &pt, const CellG *newCell, const CellG *oldCell);        
        
        void setMajorAxisLength(double majorAxisLengthParam);
        void setMinorAxisLength(double minorAxisLengthParam);

        virtual double distanceToBacillus(double xCOM, double yCOM, double px, double py, double L, double l, double theta);

        virtual void init(Simulator *simulator, CC3DXMLElement *_xmlData=0);
        virtual void extraInit(Simulator *simulator);
        //Steerrable interface

        virtual void update(CC3DXMLElement *_xmlData, bool _fullInitFlag=false);
        virtual std::string steerableName();

        virtual std::string toString();

    };

};

#endif
