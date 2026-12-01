

#include <CompuCell3D/CC3D.h>        

using namespace CompuCell3D;

#include "MediumElasticityPlugin.h"
#include <cmath>
#include <algorithm>

MediumElasticityPlugin::MediumElasticityPlugin():
 pUtils(0),
 lockPtr(0),
 xmlData(0) ,
 cellFieldG(0),
 boundaryStrategy(0),
 N(0), sumX(0.0), sumY(0.0), sumZ(0.0), sumX2(0.0), sumY2(0.0), sumZ2(0.0), sumXY(0.0), sumXZ(0.0), sumYZ(0.0),
 lambdaElastic(0.0), refArea(1.0), refVolume(1.0), is2D(true)
{}

MediumElasticityPlugin::~MediumElasticityPlugin() {

    pUtils->destroyLock(lockPtr);

    delete lockPtr;

    lockPtr=0;

}

void MediumElasticityPlugin::init(Simulator *simulator, CC3DXMLElement *_xmlData) {

    xmlData=_xmlData;
    sim=simulator;
    potts=simulator->getPotts();
    cellFieldG = (WatchableField3D<CellG *> *)potts->getCellFieldG();

    pUtils=sim->getParallelUtils();

    lockPtr=new ParallelUtilsOpenMP::OpenMPLock_t;

    pUtils->initLock(lockPtr);

    // parse parameters & register plugin
    update(xmlData,true);

    potts->registerEnergyFunctionWithName(this,"MediumElasticity");

    simulator->registerSteerableObject(this);

    // Register this plugin as a lattice change watcher
    // The following call registers this class to receive notifications after successful pixel copies
    // CC3D will select the proper overloaded method.
    potts->registerCellGChangeWatcher(this);

    // Determine simulation dimensionality and initialise accumulators
    N = 0;
    sumX = sumY = sumZ = 0.0;
    sumX2 = sumY2 = sumZ2 = 0.0;
    sumXY = sumXZ = sumYZ = 0.0;

    Dim3D fieldDim = cellFieldG->getDim();
    is2D = (fieldDim.x == 1 || fieldDim.y == 1 || fieldDim.z == 1);
    if(is2D){
        refArea = (refArea<=0.0)? static_cast<double>(fieldDim.x*fieldDim.y*fieldDim.z)/std::max({fieldDim.x,fieldDim.y,fieldDim.z}): refArea;
    }else{
        refVolume = static_cast<double>(fieldDim.x * fieldDim.y * fieldDim.z);
    }
    for(int x=0;x<fieldDim.x;++x){
        for(int y=0;y<fieldDim.y;++y){
            for(int z=0;z<fieldDim.z;++z){
                Point3D pt(x,y,z);
                CellG * cell = cellFieldG->get(pt);
                if(!cell) continue; // ignore medium
                Coordinates3D<double> coord = BoundaryStrategy::getInstance()->calculatePointCoordinates(pt);
                N += 1;
                sumX += coord.x;
                sumY += coord.y;
                sumZ += coord.z;
                sumX2 += coord.x*coord.x;
                sumY2 += coord.y*coord.y;
                sumZ2 += coord.z*coord.z;
                sumXY += coord.x*coord.y;
                sumXZ += coord.x*coord.z;
                sumYZ += coord.y*coord.z;
            }
        }
    }
}

void MediumElasticityPlugin::extraInit(Simulator *simulator){
    // Nothing to do at the moment
}

// -----------------------------------------------------------------------------------
// Utility: energy from accumulated sums (2D)
double MediumElasticityPlugin::energyFromSums2D(long long n, double sx, double sy, double sxx, double syy, double sxy){
    if(n<=1) return 0.0; // no strain if the colony contains 0 or 1 voxel

    double cx = sx/static_cast<double>(n);
    double cy = sy/static_cast<double>(n);

    double Gxx = (sxx/static_cast<double>(n)) - cx*cx;
    double Gyy = (syy/static_cast<double>(n)) - cy*cy;
    double Gxy = (sxy/static_cast<double>(n)) - cx*cy;

    // Eigenvalues of 2x2 symmetric matrix
    double trace = Gxx + Gyy;
    double diff  = Gxx - Gyy;
    double term  = std::sqrt(std::max(0.0, diff*diff + 4.0*Gxy*Gxy));
    double lambda1 = 0.5*(trace + term);
    double lambda2 = 0.5*(trace - term);
    lambda1 = std::max(0.0, lambda1);
    lambda2 = std::max(0.0, lambda2);

    double R1 = std::sqrt(lambda1);
    double R2 = std::sqrt(lambda2);

    double energy = 0.5 * lambdaElastic * 16 * M_PI * M_PI * R1 * R1 * R2 * R2 / refArea;
    return energy;
}

// -----------------------------------------------------------------------------------
// Utility: energy from accumulated sums (3D)

double MediumElasticityPlugin::energyFromSums3D(long long n,
                               double sx, double sy, double sz,
                               double sxx, double syy, double szz,
                               double sxy, double sxz, double syz){
    if(n<=1) return 0.0;

    double cx = sx/static_cast<double>(n);
    double cy = sy/static_cast<double>(n);
    double cz = sz/static_cast<double>(n);

    double Gxx = (sxx/static_cast<double>(n)) - cx*cx;
    double Gyy = (syy/static_cast<double>(n)) - cy*cy;
    double Gzz = (szz/static_cast<double>(n)) - cz*cz;
    double Gxy = (sxy/static_cast<double>(n)) - cx*cy;
    double Gxz = (sxz/static_cast<double>(n)) - cx*cz;
    double Gyz = (syz/static_cast<double>(n)) - cy*cz;

    // Determinant of symmetric matrix
    double detG = Gxx*(Gyy*Gzz - Gyz*Gyz) - Gxy*(Gxy*Gzz - Gxz*Gyz) + Gxz*(Gxy*Gyz - Gyy*Gxz);
    if(detG < 0.0) detG = 0.0;

    double Rprod = std::sqrt(detG); // R1*R2*R3

    double volumeGyr = (32.0/3.0) * M_PI * Rprod;

    double energy = 0.5 * lambdaElastic * (volumeGyr*volumeGyr) / refVolume;
    return energy;
}

inline double MediumElasticityPlugin::_get_non_nan_energy(double energy){
    if(energy != energy) return 0.0; // NaN check
    return energy;
}

// -----------------------------------------------------------------------------------
double MediumElasticityPlugin::changeEnergy(const Point3D &pt,const CellG *newCell,const CellG *oldCell) {

    // No energy change needed if cell identity does not change
    if(newCell == oldCell) return 0.0;

    Coordinates3D<double> coord = boundaryStrategy->calculatePointCoordinates(pt);

    double Hinit;
    long long nTrial = N;
    double sxTrial = sumX;
    double syTrial = sumY;
    double szTrial = sumZ;
    double sxxTrial = sumX2;
    double syyTrial = sumY2;
    double szzTrial = sumZ2;
    double sxyTrial = sumXY;
    double sxzTrial = sumXZ;
    double syzTrial = sumYZ;

    if(is2D){
        Hinit = energyFromSums2D(N, sumX, sumY, sumX2, sumY2, sumXY);
    }else{
        Hinit = energyFromSums3D(N, sumX, sumY, sumZ, sumX2, sumY2, sumZ2, sumXY, sumXZ, sumYZ);
    }

    // Remove voxel from the old cell (if not medium)
    if(oldCell){
        nTrial -= 1;
        sxTrial -= coord.x;
        syTrial -= coord.y;
        szTrial -= coord.z;
        szzTrial -= coord.z*coord.z;
        sxxTrial -= coord.x*coord.x;
        syyTrial -= coord.y*coord.y;
        sxyTrial -= coord.x*coord.y;
        sxzTrial -= coord.x*coord.z;
        syzTrial -= coord.y*coord.z;
    }
    // Add voxel to the new cell (if not medium)
    if(newCell){
        nTrial += 1;
        sxTrial += coord.x;
        syTrial += coord.y;
        szTrial += coord.z;
        sxxTrial += coord.x*coord.x;
        syyTrial += coord.y*coord.y;
        szzTrial += coord.z*coord.z;
        sxyTrial += coord.x*coord.y;
        sxzTrial += coord.x*coord.z;
        syzTrial += coord.y*coord.z;
    }

    double Hfinal;
    if(is2D){
        Hfinal = energyFromSums2D(nTrial, sxTrial, syTrial, sxxTrial, syyTrial, sxyTrial);
    }else{
        Hfinal = energyFromSums3D(nTrial, sxTrial, syTrial, szTrial, sxxTrial, syyTrial, szzTrial, sxyTrial, sxzTrial, syzTrial);
    }

    double deltaH = Hfinal - Hinit;
    return _get_non_nan_energy(deltaH);
}             

// -----------------------------------------------------------------------------------
void MediumElasticityPlugin::update(CC3DXMLElement *_xmlData, bool _fullInitFlag){

    automaton = potts->getAutomaton();

    ASSERT_OR_THROW("CELL TYPE PLUGIN WAS NOT PROPERLY INITIALIZED YET. MAKE SURE THIS IS THE FIRST PLUGIN THAT YOU SET", automaton)

    // Read XML parameters
    if(_xmlData){
        CC3DXMLElement *lambdaElem = _xmlData->getFirstElement("LambdaElastic");
        if(lambdaElem){
            lambdaElastic = lambdaElem->getDouble();
        }
        CC3DXMLElement *areaElem = _xmlData->getFirstElement("ReferenceArea");
        if(areaElem){
            refArea = areaElem->getDouble();
        }
    }

    Dim3D fieldDimLocal = potts->getCellFieldG()->getDim();
    bool local2D = (fieldDimLocal.x==1 || fieldDimLocal.y==1 || fieldDimLocal.z==1);
    if(local2D){
        if(refArea<=0.0){
            refArea = static_cast<double>(fieldDimLocal.x * fieldDimLocal.y * fieldDimLocal.z) /
                       static_cast<double>(std::max({fieldDimLocal.x,fieldDimLocal.y,fieldDimLocal.z}));
        }
    }else{
        if(refVolume<=0.0){
            refVolume = static_cast<double>(fieldDimLocal.x * fieldDimLocal.y * fieldDimLocal.z);
        }
    }

    // boundary strategy
    boundaryStrategy = BoundaryStrategy::getInstance();
}

std::string MediumElasticityPlugin::toString(){
    return "MediumElasticity";
}

std::string MediumElasticityPlugin::steerableName(){
    return toString();
}

// -----------------------------------------------------------------------------------

// -----------------------------------------------------------------------------------
// Callback invoked by the CC3D core after a pixel copy is accepted
void MediumElasticityPlugin::field3DChange(const Point3D &pt, CellG *newCell, CellG *oldCell){
    // Incremental update of accumulated sums
    Coordinates3D<double> coord = boundaryStrategy->calculatePointCoordinates(pt);

    if(oldCell){
        --N;
        sumX  -= coord.x;
        sumY  -= coord.y;
        sumZ  -= coord.z;
        sumX2 -= coord.x*coord.x;
        sumY2 -= coord.y*coord.y;
        sumZ2 -= coord.z*coord.z;
        sumXY -= coord.x*coord.y;
        sumXZ -= coord.x*coord.z;
        sumYZ -= coord.y*coord.z;
    }

    if(newCell){
        ++N;
        sumX  += coord.x;
        sumY  += coord.y;
        sumZ  += coord.z;
        sumX2 += coord.x*coord.x;
        sumY2 += coord.y*coord.y;
        sumZ2 += coord.z*coord.z;
        sumXY += coord.x*coord.y;
        sumXZ += coord.x*coord.z;
        sumYZ += coord.y*coord.z;
    }
}

// -----------------------------------------------------------------------------------

