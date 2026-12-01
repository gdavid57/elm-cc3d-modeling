

#include <CompuCell3D/CC3D.h>        

using namespace CompuCell3D;

#include "MinorLengthPlugin.h"

MinorLengthPlugin::MinorLengthPlugin():
pUtils(0),
lockPtr(0),
xmlData(0) ,
cellFieldG(0),
boundaryStrategy(0)
{}

MinorLengthPlugin::~MinorLengthPlugin() {

    pUtils->destroyLock(lockPtr);

    delete lockPtr;

    lockPtr=0;

}

void MinorLengthPlugin::init(Simulator *simulator, CC3DXMLElement *_xmlData) {

    xmlData=_xmlData;
    sim=simulator;
    potts=simulator->getPotts();
    cellFieldG = (WatchableField3D<CellG *> *)potts->getCellFieldG();

    pUtils=sim->getParallelUtils();

    lockPtr=new ParallelUtilsOpenMP::OpenMPLock_t;

    pUtils->initLock(lockPtr); 

    update(xmlData,true);

    potts->registerEnergyFunctionWithName(this,"MinorLength");

    
    simulator->registerSteerableObject(this);

    Dim3D fieldDim = potts->getCellFieldG()->getDim();
    if (fieldDim.x == 1) {
        changeEnergyFcnPtr = &MinorLengthPlugin::changeEnergy_yz;

    } else if (fieldDim.y == 1) {
        changeEnergyFcnPtr = &MinorLengthPlugin::changeEnergy_xz;

    } else if (fieldDim.z == 1) {
        changeEnergyFcnPtr = &MinorLengthPlugin::changeEnergy_xy;

    }
}

void MinorLengthPlugin::extraInit(Simulator *simulator){
    update(xmlData, true);
}


double MinorLengthPlugin::changeEnergy(const Point3D &pt, const CellG *newCell, const CellG *oldCell) {


    /// E = lambda * (length - targetLength) ^ 2
    if (oldCell == newCell) return 0.0;
    double energy = (this->*changeEnergyFcnPtr)(pt, newCell, oldCell);

    return _get_non_nan_energy(energy);

}          

double MinorLengthPlugin::changeEnergy_xz(const Point3D &pt, const CellG *newCell, const CellG *oldCell) {


    // Assumption: COM and Volume has not been updated.

    /// E = lambda * (length - targetLength) ^ 2

    //Center of mass, length constraints calculations are done withou checking whether cell volume reaches 0 or not
    // when cell is about to disappear this results in Nan values of energy - because division by 0 is involved or
    // sqrt(expression involving compoinents of inertia tensor) is NaN
    //in all such cases we set energy to 0 i.e. if energy=Nan we set it to energy=0.0

    double energy = 0.0;

    Coordinates3D<double> ptTrans = boundaryStrategy->calculatePointCoordinates(pt);
    //as in the original version
    if (newCell) {

        double xcm = (newCell->xCM / (double) newCell->volume);
        double zcm = (newCell->zCM / (double) newCell->volume);
        double newXCM = (newCell->xCM + ptTrans.x) / ((double) newCell->volume + 1);
        double newZCM = (newCell->zCM + ptTrans.z) / ((double) newCell->volume + 1);

        double newIxx = newCell->iXX + (newCell->volume) * zcm * zcm - (newCell->volume + 1) * (newZCM * newZCM) +
                        ptTrans.z * ptTrans.z;
        double newIzz = newCell->iZZ + (newCell->volume) * xcm * xcm - (newCell->volume + 1) * (newXCM * newXCM) +
                        ptTrans.x * ptTrans.x;
        double newIxz = newCell->iXZ - (newCell->volume) * xcm * zcm + (newCell->volume + 1) * newXCM * newZCM -
                        ptTrans.x * ptTrans.z;

        double currLength = 4.0 * sqrt(((double) ((0.5 * (newCell->iXX + newCell->iZZ)) - .5 * sqrt((double) (
                (newCell->iXX - newCell->iZZ) * (newCell->iXX - newCell->iZZ) +
                4 * (newCell->iXZ) * (newCell->iXZ))))) / (double) (newCell->volume));

        double currEnergy = lambdaMinorLength * (currLength - targetMinorLength) * (currLength - targetMinorLength);
        double newLength = 4.0 * sqrt(((double) ((0.5 * (newIxx + newIzz)) - .5 * sqrt((double) (
                (newIxx - newIzz) * (newIxx - newIzz) + 4 * newIxz * newIxz)))) / (double) (newCell->volume + 1));
        double newEnergy = lambdaMinorLength * (newLength - targetMinorLength) * (newLength - targetMinorLength);
        energy += newEnergy - currEnergy;
    }
    if (oldCell) {

        double xcm = (oldCell->xCM / (double) oldCell->volume);
        double zcm = (oldCell->zCM / (double) oldCell->volume);
        double newXCM = (oldCell->xCM - ptTrans.x) / ((double) oldCell->volume - 1);
        double newZCM = (oldCell->zCM - ptTrans.z) / ((double) oldCell->volume - 1);

        double newIxx = oldCell->iXX + (oldCell->volume) * (zcm * zcm) - (oldCell->volume - 1) * (newZCM * newZCM) -
                        ptTrans.z * ptTrans.z;
        double newIzz = oldCell->iZZ + (oldCell->volume) * (xcm * xcm) - (oldCell->volume - 1) * (newXCM * newXCM) -
                        ptTrans.x * ptTrans.x;
        double newIxz = oldCell->iXZ - (oldCell->volume) * (xcm * zcm) + (oldCell->volume - 1) * newXCM * newZCM +
                        ptTrans.x * ptTrans.z;

        double currLength = 4.0 * sqrt(((double) ((0.5 * (oldCell->iXX + oldCell->iZZ)) - .5 * sqrt((double) (
                (oldCell->iXX - oldCell->iZZ) * (oldCell->iXX - oldCell->iZZ) +
                4 * (oldCell->iXZ) * (oldCell->iXZ))))) / (double) (oldCell->volume));
        double currEnergy = lambdaMinorLength * (currLength - targetMinorLength) * (currLength - targetMinorLength);
        double newLength;
        if (oldCell->volume <= 1) {
            newLength = 0.0;
        } else {
            newLength = 4.0 * sqrt(((double) ((0.5 * (newIxx + newIzz)) - .5 * sqrt((double) (
                    (newIxx - newIzz) * (newIxx - newIzz) + 4 * newIxz * newIxz)))) / (double) (oldCell->volume - 1));
        }

        double newEnergy = lambdaMinorLength * (newLength - targetMinorLength) * (newLength - targetMinorLength);
        energy += newEnergy - currEnergy;
    }
    return energy;
}


double MinorLengthPlugin::changeEnergy_xy(const Point3D &pt, const CellG *newCell, const CellG *oldCell) {

    // Assumption: COM and Volume has not been updated.

    /// E = lambda * (length - targetLength) ^ 2

    //Center of mass, length constraints calculations are done withou checking whether cell volume reaches 0 or not
    // when cell is about to disappear this results in Nan values of energy - because division by 0 is involved or
    // sqrt(expression involving compoinents of inertia tensor) is NaN
    //in all such cases we set energy to 0 i.e. if energy=Nan we set it to energy=0.0

    double energy = 0.0;

    Coordinates3D<double> ptTrans = boundaryStrategy->calculatePointCoordinates(pt);

    //as in the original version
    if (newCell) {

        double xcm = (newCell->xCM / (double) newCell->volume);
        double ycm = (newCell->yCM / (double) newCell->volume);
        double newXCM = (newCell->xCM + ptTrans.x) / ((double) newCell->volume + 1);
        double newYCM = (newCell->yCM + ptTrans.y) / ((double) newCell->volume + 1);

        double newIxx = newCell->iXX + (newCell->volume) * ycm * ycm - (newCell->volume + 1) * (newYCM * newYCM) +
                        ptTrans.y * ptTrans.y;
        double newIyy = newCell->iYY + (newCell->volume) * xcm * xcm - (newCell->volume + 1) * (newXCM * newXCM) +
                        ptTrans.x * ptTrans.x;
        double newIxy = newCell->iXY - (newCell->volume) * xcm * ycm + (newCell->volume + 1) * newXCM * newYCM -
                        ptTrans.x * ptTrans.y;

        double currLength = 4.0 * sqrt(((double) ((0.5 * (newCell->iXX + newCell->iYY)) - .5 * sqrt((double) (
                (newCell->iXX - newCell->iYY) * (newCell->iXX - newCell->iYY) +
                4 * (newCell->iXY) * (newCell->iXY))))) / (double) (newCell->volume));

        double currEnergy = lambdaMinorLength * (currLength - targetMinorLength) * (currLength - targetMinorLength);
        double newLength = 4.0 * sqrt(((double) ((0.5 * (newIxx + newIyy)) - .5 * sqrt((double) (
                (newIxx - newIyy) * (newIxx - newIyy) + 4 * newIxy * newIxy)))) / (double) (newCell->volume + 1));
        double newEnergy = lambdaMinorLength * (newLength - targetMinorLength) * (newLength - targetMinorLength);
        energy += newEnergy - currEnergy;
    }
    if (oldCell) {

        double xcm = (oldCell->xCM / (double) oldCell->volume);
        double ycm = (oldCell->yCM / (double) oldCell->volume);
        double newXCM = (oldCell->xCM - ptTrans.x) / ((double) oldCell->volume - 1);
        double newYCM = (oldCell->yCM - ptTrans.y) / ((double) oldCell->volume - 1);

        double newIxx = oldCell->iXX + (oldCell->volume) * (ycm * ycm) - (oldCell->volume - 1) * (newYCM * newYCM) -
                        ptTrans.y * ptTrans.y;
        double newIyy = oldCell->iYY + (oldCell->volume) * (xcm * xcm) - (oldCell->volume - 1) * (newXCM * newXCM) -
                        ptTrans.x * ptTrans.x;
        double newIxy = oldCell->iXY - (oldCell->volume) * (xcm * ycm) + (oldCell->volume - 1) * newXCM * newYCM +
                        ptTrans.x * ptTrans.y;

        double currLength = 4.0 * sqrt(((double) ((0.5 * (oldCell->iXX + oldCell->iYY)) - .5 * sqrt((double) (
                (oldCell->iXX - oldCell->iYY) * (oldCell->iXX - oldCell->iYY) +
                4 * (oldCell->iXY) * (oldCell->iXY))))) / (double) (oldCell->volume));
        double currEnergy = lambdaMinorLength * (currLength - targetMinorLength) * (currLength - targetMinorLength);

        double newLength;
        if (oldCell->volume <= 1) {
            newLength = 0.0;
        } else {
            newLength = 4.0 * sqrt(((double) ((0.5 * (newIxx + newIyy)) - .5 * sqrt((double) (
                    (newIxx - newIyy) * (newIxx - newIyy) + 4 * newIxy * newIxy)))) / (double) (oldCell->volume - 1));
        }

        double newEnergy = lambdaMinorLength * (newLength - targetMinorLength) * (newLength - targetMinorLength);

        energy += newEnergy - currEnergy;
    }

    return energy;
}


double MinorLengthPlugin::changeEnergy_yz(const Point3D &pt, const CellG *newCell, const CellG *oldCell) {

    // Assumption: COM and Volume has not been updated.

    /// E = lambda * (length - targetLength) ^ 2

    //Center of mass, length constraints calculations are done withou checking whether cell volume reaches 0 or not
    // when cell is about to disappear this results in Nan values of energy - because division by 0 is involved or
    // sqrt(expression involving compoinents of inertia tensor) is NaN
    //in all such cases we set energy to 0 i.e. if energy=Nan we set it to energy=0.0

    double energy = 0.0;

    Coordinates3D<double> ptTrans = boundaryStrategy->calculatePointCoordinates(pt);
    //as in the original version
    if (newCell) {

        double ycm = (newCell->yCM / (double) newCell->volume);
        double zcm = (newCell->zCM / (double) newCell->volume);
        double newYCM = (newCell->yCM + ptTrans.y) / ((double) newCell->volume + 1);
        double newZCM = (newCell->zCM + ptTrans.z) / ((double) newCell->volume + 1);

        double newIyy = newCell->iYY + (newCell->volume) * zcm * zcm - (newCell->volume + 1) * (newZCM * newZCM) +
                        ptTrans.z * ptTrans.z;
        double newIzz = newCell->iZZ + (newCell->volume) * ycm * ycm - (newCell->volume + 1) * (newYCM * newYCM) +
                        ptTrans.y * ptTrans.y;
        double newIyz = newCell->iYZ - (newCell->volume) * ycm * zcm + (newCell->volume + 1) * newYCM * newZCM -
                        ptTrans.y * ptTrans.z;


        double currLength = 4.0 * sqrt(((double) ((0.5 * (newCell->iYY + newCell->iZZ)) - .5 * sqrt((double) (
                (newCell->iYY - newCell->iZZ) * (newCell->iYY - newCell->iZZ) +
                4 * (newCell->iYZ) * (newCell->iYZ))))) / (double) (newCell->volume));

        double currEnergy = lambdaMinorLength * (currLength - targetMinorLength) * (currLength - targetMinorLength);
        double newLength = 4.0 * sqrt(((double) ((0.5 * (newIyy + newIzz)) - .5 * sqrt((double) (
                (newIyy - newIzz) * (newIyy - newIzz) + 4 * newIyz * newIyz)))) / (double) (newCell->volume + 1));
        double newEnergy = lambdaMinorLength * (newLength - targetMinorLength) * (newLength - targetMinorLength);
        energy += newEnergy - currEnergy;
    }
    if (oldCell) {

        double ycm = (oldCell->yCM / (double) oldCell->volume);
        double zcm = (oldCell->zCM / (double) oldCell->volume);
        double newYCM = (oldCell->yCM - ptTrans.y) / ((double) oldCell->volume - 1);
        double newZCM = (oldCell->zCM - ptTrans.z) / ((double) oldCell->volume - 1);

        double newIyy = oldCell->iYY + (oldCell->volume) * (zcm * zcm) - (oldCell->volume - 1) * (newZCM * newZCM) -
                        ptTrans.z * ptTrans.z;
        double newIzz = oldCell->iZZ + (oldCell->volume) * (ycm * ycm) - (oldCell->volume - 1) * (newYCM * newYCM) -
                        ptTrans.y * ptTrans.y;
        double newIyz = oldCell->iYZ - (oldCell->volume) * (ycm * zcm) + (oldCell->volume - 1) * newYCM * newZCM +
                        ptTrans.y * ptTrans.z;


        double currLength = 4.0 * sqrt(((double) ((0.5 * (oldCell->iYY + oldCell->iZZ)) - .5 * sqrt((double) (
                (oldCell->iYY - oldCell->iZZ) * (oldCell->iYY - oldCell->iZZ) +
                4 * (oldCell->iYZ) * (oldCell->iYZ))))) / (double) (oldCell->volume));

        double currEnergy = lambdaMinorLength * (currLength - targetMinorLength) * (currLength - targetMinorLength);

        double newLength;
        if (oldCell->volume <= 1) {
            newLength = 0.0;
        } else {
            newLength = 4.0 * sqrt(((double) ((0.5 * (newIyy + newIzz)) - .5 * sqrt((double) (
                    (newIyy - newIzz) * (newIyy - newIzz) + 4 * newIyz * newIyz)))) / (double) (oldCell->volume - 1));
        }


        double newEnergy = lambdaMinorLength * (newLength - targetMinorLength) * (newLength - targetMinorLength);
        energy += newEnergy - currEnergy;
    }

    return energy;

}



void MinorLengthPlugin::update(CC3DXMLElement *_xmlData, bool _fullInitFlag){

    //PARSE XML IN THIS FUNCTION

    //For more information on XML parser function please see CC3D code or lookup XML utils API

    automaton = potts->getAutomaton();

    ASSERT_OR_THROW("CELL TYPE PLUGIN WAS NOT PROPERLY INITIALIZED YET. MAKE SURE THIS IS THE FIRST PLUGIN THAT YOU SET", automaton)

    set<unsigned char> cellTypesSet;

    //boundaryStrategy has information aobut pixel neighbors 

    boundaryStrategy=BoundaryStrategy::getInstance();

}

std::string MinorLengthPlugin::toString(){
    return "MinorLength";
}

std::string MinorLengthPlugin::steerableName(){
    return toString();
}

double MinorLengthPlugin::_get_non_nan_energy(double energy) {
    if (energy != energy)
        return 0.0;
    else
        return energy;
}

void MinorLengthPlugin::setTargetMinorLength(double targetMinorLengthParam){
    this->targetMinorLength = targetMinorLengthParam;
}

void MinorLengthPlugin::setLambdaMinorLength(double lambdaMinorLengthParam){
    this->lambdaMinorLength = lambdaMinorLengthParam;
}
