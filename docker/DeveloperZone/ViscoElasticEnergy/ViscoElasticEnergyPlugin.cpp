

#include <CompuCell3D/CC3D.h>        

using namespace CompuCell3D;

#include "ViscoElasticEnergyPlugin.h"

ViscoElasticEnergyPlugin::ViscoElasticEnergyPlugin():
pUtils(0),
lockPtr(0),
xmlData(0) ,
cellFieldG(0),
boundaryStrategy(0)
{}

ViscoElasticEnergyPlugin::~ViscoElasticEnergyPlugin() {

    pUtils->destroyLock(lockPtr);

    delete lockPtr;

    lockPtr=0;

}

void ViscoElasticEnergyPlugin::init(Simulator *simulator, CC3DXMLElement *_xmlData) {

    xmlData=_xmlData;
    sim=simulator;
    potts=simulator->getPotts();
    cellFieldG = (WatchableField3D<CellG *> *)potts->getCellFieldG();

    pUtils=sim->getParallelUtils();

    lockPtr=new ParallelUtilsOpenMP::OpenMPLock_t;

    pUtils->initLock(lockPtr); 

    update(xmlData,true);

    

    potts->registerEnergyFunctionWithName(this,"ViscoElasticEnergy");

        

    

    simulator->registerSteerableObject(this);

}

void ViscoElasticEnergyPlugin::extraInit(Simulator *simulator){
}

double ViscoElasticEnergyPlugin::changeEnergy(const Point3D &pt,const CellG *newCell,const CellG *oldCell) {	

    double energy = 0;
    
    if (oldCell){
        energy += lambdaElastic * (1 - 2 * (colonyVolume - relaxationVolume)) / bacteriaNumber;
    }

    if(newCell){
        energy += lambdaElastic * (1 + 2 * (colonyVolume - relaxationVolume)) / bacteriaNumber;
    }

    return energy;     
}            



void ViscoElasticEnergyPlugin::update(CC3DXMLElement *_xmlData, bool _fullInitFlag){

    //PARSE XML IN THIS FUNCTION

    //For more information on XML parser function please see CC3D code or lookup XML utils API

    automaton = potts->getAutomaton();

    ASSERT_OR_THROW("CELL TYPE PLUGIN WAS NOT PROPERLY INITIALIZED YET. MAKE SURE THIS IS THE FIRST PLUGIN THAT YOU SET", automaton)

   set<unsigned char> cellTypesSet;

    CC3DXMLElement * myElementOne =_xmlData->getFirstElement("LambdaElastic");
    if (myElementOne){
        this->lambdaElastic = myElementOne->getDouble();
    }else{
        this->lambdaElastic = 0.0;
    }

    CC3DXMLElement * myElementTwo =_xmlData->getFirstElement("RelaxationTime");
    if (myElementTwo){
        this->relaxationTime = myElementTwo->getDouble();
    }else{
        this->relaxationTime = 0.0;
    }

    CC3DXMLElement * myElementThree =_xmlData->getFirstElement("RelaxationRate");
    if (myElementThree){
        this->relaxationRate = myElementThree->getDouble();
    }else{
        this->relaxationRate = 1.0;
    }

    //boundaryStrategy has information aobut pixel neighbors 

    boundaryStrategy=BoundaryStrategy::getInstance();

}

std::string ViscoElasticEnergyPlugin::toString(){
    return "ViscoElasticEnergy";
}

std::string ViscoElasticEnergyPlugin::steerableName(){
    return toString();
}

void ViscoElasticEnergyPlugin::setColonyVolume(double colonyVolumeParam){
    this->colonyVolume = colonyVolumeParam;
}

void ViscoElasticEnergyPlugin::setBacteriaNumber(double bacteriaNumberParam){
    this->bacteriaNumber = bacteriaNumberParam;
}

void ViscoElasticEnergyPlugin::setRelaxationVolume(double relaxationVolumeParam){
    this->relaxationVolume = relaxationVolumeParam;
}

double ViscoElasticEnergyPlugin::getRelaxationTime(){
    return this->relaxationTime;
}

double ViscoElasticEnergyPlugin::getRelaxationRate(){
    return this->relaxationRate;
}