

#include <CompuCell3D/CC3D.h>        

using namespace CompuCell3D;

#include "ElasticEnergyPlugin.h"

ElasticEnergyPlugin::ElasticEnergyPlugin():
pUtils(0),
lockPtr(0),
xmlData(0) ,
cellFieldG(0),
boundaryStrategy(0)
{}

ElasticEnergyPlugin::~ElasticEnergyPlugin() {

    pUtils->destroyLock(lockPtr);

    delete lockPtr;

    lockPtr=0;

}

void ElasticEnergyPlugin::init(Simulator *simulator, CC3DXMLElement *_xmlData) {

    xmlData=_xmlData;
    sim=simulator;
    potts=simulator->getPotts();
    cellFieldG = (WatchableField3D<CellG *> *)potts->getCellFieldG();

    pUtils=sim->getParallelUtils();

    lockPtr=new ParallelUtilsOpenMP::OpenMPLock_t;

    pUtils->initLock(lockPtr); 

    update(xmlData,true);

    

    potts->registerEnergyFunctionWithName(this,"ElasticEnergy");

        

    

    simulator->registerSteerableObject(this);

}

void ElasticEnergyPlugin::extraInit(Simulator *simulator){
}


double ElasticEnergyPlugin::changeEnergy(const Point3D &pt,const CellG *newCell,const CellG *oldCell) {	

    double energy = 0;
    
    if (oldCell){
        energy += lambdaElastic * (1 - 2 * colonyVolume) / bacteriaNumber;
    }

    if(newCell){
        energy += lambdaElastic * (1 + 2 * colonyVolume) / bacteriaNumber;
    }

    return energy;    
}            



void ElasticEnergyPlugin::update(CC3DXMLElement *_xmlData, bool _fullInitFlag){

    //PARSE XML IN THIS FUNCTION

    //For more information on XML parser function please see CC3D code or lookup XML utils API

    automaton = potts->getAutomaton();

    ASSERT_OR_THROW("CELL TYPE PLUGIN WAS NOT PROPERLY INITIALIZED YET. MAKE SURE THIS IS THE FIRST PLUGIN THAT YOU SET", automaton)

   set<unsigned char> cellTypesSet;

    CC3DXMLElement * elasticElem =_xmlData->getFirstElement("LambdaElastic");

    if (elasticElem){

        this->lambdaElastic = elasticElem->getDouble();

    }

    //boundaryStrategy has information aobut pixel neighbors 

    boundaryStrategy=BoundaryStrategy::getInstance();

}

std::string ElasticEnergyPlugin::toString(){
    return "ElasticEnergy";
}

std::string ElasticEnergyPlugin::steerableName(){
    return toString();
}

void ElasticEnergyPlugin::setColonyVolume(double colonyVolumeParam){
    this->colonyVolume = colonyVolumeParam;
}

void ElasticEnergyPlugin::setBacteriaNumber(double bacteriaNumberParam){
    this->bacteriaNumber = bacteriaNumberParam;
}
