

#include <CompuCell3D/CC3D.h>        

using namespace CompuCell3D;

#include "MediumViscoElasticityPlugin.h"

MediumViscoElasticityPlugin::MediumViscoElasticityPlugin():
pUtils(0),
lockPtr(0),
xmlData(0) ,
cellFieldG(0),
boundaryStrategy(0)
{}

MediumViscoElasticityPlugin::~MediumViscoElasticityPlugin() {

    pUtils->destroyLock(lockPtr);

    delete lockPtr;

    lockPtr=0;

}

void MediumViscoElasticityPlugin::init(Simulator *simulator, CC3DXMLElement *_xmlData) {

    xmlData=_xmlData;
    sim=simulator;
    potts=simulator->getPotts();
    cellFieldG = (WatchableField3D<CellG *> *)potts->getCellFieldG();

    pUtils=sim->getParallelUtils();

    lockPtr=new ParallelUtilsOpenMP::OpenMPLock_t;

    pUtils->initLock(lockPtr); 

    update(xmlData,true);

    

    potts->registerEnergyFunctionWithName(this,"MediumViscoElasticity");

        

    

    simulator->registerSteerableObject(this);

}

void MediumViscoElasticityPlugin::extraInit(Simulator *simulator){
}

double MediumViscoElasticityPlugin::changeEnergy(const Point3D &pt,const CellG *newCell,const CellG *oldCell) {	


    double energy = 0;
    
    if (oldCell){
        energy += lambdaElastic * (1 - 2 * colonyVolume) + lambdaVisco;
    }

    if(newCell){
        energy += lambdaElastic * (1 + 2 * colonyVolume) + lambdaVisco;
    }

    return energy;     
}          



void MediumViscoElasticityPlugin::update(CC3DXMLElement *_xmlData, bool _fullInitFlag){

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

    CC3DXMLElement * myElementTwo =_xmlData->getFirstElement("LambdaVisco");
    if (myElementTwo){
        this->lambdaVisco = myElementTwo->getDouble();
    }else{
        this->lambdaVisco = 0.0;
    }

    CC3DXMLElement * myElementThree =_xmlData->getFirstElement("RelaxationTime");
    if (myElementThree){
        this->relaxationTime = myElementThree->getDouble();
    }else{
        this->relaxationTime = 0.0;
    }

    CC3DXMLElement * myElementFour =_xmlData->getFirstElement("DissipationTime");
    if (myElementFour){
        this->dissipationTime = myElementFour->getDouble();
    }else{
        this->dissipationTime = 0.0;
    }

    //boundaryStrategy has information aobut pixel neighbors 

    boundaryStrategy=BoundaryStrategy::getInstance();

}

std::string MediumViscoElasticityPlugin::toString(){
    return "MediumViscoElasticity";
}

std::string MediumViscoElasticityPlugin::steerableName(){
    return toString();
}

void MediumViscoElasticityPlugin::setColonyVolume(double colonyVolumeParam){
    this->colonyVolume = colonyVolumeParam;
}

double MediumViscoElasticityPlugin::getRelaxationTime(){
    return this->relaxationTime;
}

double MediumViscoElasticityPlugin::getDissipationTime(){
    return this->dissipationTime;
}

double MediumViscoElasticityPlugin::getLambdaElastic(){
    return this->lambdaElastic;
}

double MediumViscoElasticityPlugin::getLambdaVisco(){
    return this->lambdaVisco;
}
