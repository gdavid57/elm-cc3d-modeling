

#include <CompuCell3D/CC3D.h>      

using namespace CompuCell3D;

#include "BacteriaShapePlugin.h"

BacteriaShapePlugin::BacteriaShapePlugin():
pUtils(0),
lockPtr(0),
xmlData(0) ,
cellFieldG(0),
boundaryStrategy(0)
{}

BacteriaShapePlugin::~BacteriaShapePlugin() {

    pUtils->destroyLock(lockPtr);

    delete lockPtr;

    lockPtr=0;

}

void BacteriaShapePlugin::init(Simulator *simulator, CC3DXMLElement *_xmlData) {

    xmlData=_xmlData;
    sim=simulator;
    potts=simulator->getPotts();
    cellFieldG = (WatchableField3D<CellG *> *)potts->getCellFieldG();

    pUtils=sim->getParallelUtils();

    lockPtr=new ParallelUtilsOpenMP::OpenMPLock_t;

    pUtils->initLock(lockPtr); 

    update(xmlData,true);

    

    potts->registerEnergyFunctionWithName(this,"BacteriaShape");

        

    exThetaValue = 0;

    simulator->registerSteerableObject(this);

}

void BacteriaShapePlugin::extraInit(Simulator *simulator){
}



double BacteriaShapePlugin::changeEnergy(const Point3D &pt,const CellG *newCell,const CellG *oldCell) {	


    double energy = 0;
    if (oldCell){

        double Ixx = oldCell->iXX;
        double Iyy = oldCell->iYY;
        double Ixy = oldCell->iXY;

        double thetaDefault = 0.5 * atan2(2.0 * Ixy, Ixx - Iyy);
        double thetaValue = (1 - alphaTheta) * thetaDefault + alphaTheta * exThetaValue;

        std::cout << "Cell ID: " << oldCell->id << " Volume: " << oldCell->volume << std::endl;
        std::cout << "Ixx: " << oldCell->iXX << " Iyy: " << oldCell->iYY << " Ixy: " << oldCell->iXY << std::endl;
        std::cout << "thetaDefault: " << thetaDefault << "thetaValue: " << thetaValue << std::endl;

        double dist = distanceToBacillus(oldCell->xCOM, oldCell->yCOM, pt.x, pt.y, majorAxisLength, minorAxisLength, thetaValue);

        if (dist > 0) {
            energy -= energyPenalty; // À l'intérieur, favorisé
        } else {
            energy += energyPenalty; // À l'extérieur, pénalisé
        }

        exThetaValue = thetaValue;
    }

    if(newCell){

        double Ixx = newCell->iXX;
        double Iyy = newCell->iYY;
        double Ixy = newCell->iXY;

        double thetaDefault = 0.5 * atan2(2.0 * Ixy, Ixx - Iyy);
        double thetaValue = (1 - alphaTheta) * thetaDefault + alphaTheta * exThetaValue;
        std::cout << "Cell ID: " << newCell->id << " Volume: " << newCell->volume << std::endl;
        std::cout << "Ixx: " << newCell->iXX << " Iyy: " << newCell->iYY << " Ixy: " << newCell->iXY << std::endl;
        std::cout << "thetaDefault: " << thetaDefault << "thetaValue: " << thetaValue << std::endl;

        double dist = distanceToBacillus(newCell->xCOM, newCell->yCOM, pt.x, pt.y, majorAxisLength, minorAxisLength, thetaValue);

        if (dist > 0) {
            energy += energyPenalty; // À l'intérieur, pénalisé
        } else {
            energy -= energyPenalty; // À l'extérieur, favorisé
        }

        exThetaValue = thetaValue;
    }

    return energy;    
}            

double BacteriaShapePlugin::distanceToBacillus(double xCOM, double yCOM, double px, double py, double L, double l, double theta) {
    // Rotation inverse du point dans le repère du bacille
    double x_rel = (px - xCOM) * cos(-theta) - (py - yCOM) * sin(-theta);
    double y_rel = (px - xCOM) * sin(-theta) + (py - yCOM) * cos(-theta);

    // Vérification de l'intérieur du rectangle central
    if (x_rel >= -L/2 + l/2 && x_rel <= L/2 - l/2 && y_rel >= -l/2 && y_rel <= l/2) {
        return 1; // Dans la forme → favorisé
    }

    // Vérification des demi-sphères
    double dx_right = x_rel - (L/2 - l/2);
    double dy_right = y_rel;
    if (dx_right * dx_right + dy_right * dy_right <= (l/2) * (l/2)) {
        return 1; // Dans la demi-sphère droite → favorisé
    }

    double dx_left = x_rel + (L/2 - l/2);
    double dy_left = y_rel;
    if (dx_left * dx_left + dy_left * dy_left <= (l/2) * (l/2)) {
        return 1; // Dans la demi-sphère gauche → favorisé
    }

    return -1; // Hors de la forme → pénalisé
}

void BacteriaShapePlugin::update(CC3DXMLElement *_xmlData, bool _fullInitFlag){

    //PARSE XML IN THIS FUNCTION

    //For more information on XML parser function please see CC3D code or lookup XML utils API

    automaton = potts->getAutomaton();

    ASSERT_OR_THROW("CELL TYPE PLUGIN WAS NOT PROPERLY INITIALIZED YET. MAKE SURE THIS IS THE FIRST PLUGIN THAT YOU SET", automaton)

   set<unsigned char> cellTypesSet;

    CC3DXMLElement * myElementOne = xmlData->getFirstElement("Penalty");
    if(myElementOne){
        energyPenalty = myElementOne->getDouble();
    }else{
        energyPenalty = 0;
    }

    CC3DXMLElement * myElementTwo = xmlData->getFirstElement("alphaTheta");
    if(myElementTwo){
        alphaTheta = myElementTwo->getDouble();
    }else{
        alphaTheta = 0.95;
    }

    // CC3DXMLElement * myElementTwo = xmlData->getFirstElement("Theta");
    // if(myElementTwo){
    //     thetaValue = myElementTwo->getDouble();
    // }else{
    //     thetaValue = 0;
    // }

    //boundaryStrategy has information aobut pixel neighbors 

    boundaryStrategy=BoundaryStrategy::getInstance();

}

std::string BacteriaShapePlugin::toString(){
    return "BacteriaShape";
}

std::string BacteriaShapePlugin::steerableName(){
    return toString();
}

void BacteriaShapePlugin::setMajorAxisLength(double majorAxisLengthParam){
    this->majorAxisLength = majorAxisLengthParam;
}

void BacteriaShapePlugin::setMinorAxisLength(double minorAxisLengthParam){
    this->minorAxisLength = minorAxisLengthParam;
}