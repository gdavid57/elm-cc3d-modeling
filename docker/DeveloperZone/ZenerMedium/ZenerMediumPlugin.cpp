#include <CompuCell3D/CC3D.h>

using namespace CompuCell3D;

#include "ZenerMediumPlugin.h"
#include <cmath>
#include <algorithm>

ZenerMediumPlugin::ZenerMediumPlugin() :
    pUtils(0),
    lockPtr(0),
    xmlData(0),
    cellFieldG(0),
    boundaryStrategy(0),
    N(0), sumX(0.0), sumY(0.0), sumZ(0.0),
    sumX2(0.0), sumY2(0.0), sumZ2(0.0),
    sumXY(0.0), sumXZ(0.0), sumYZ(0.0),
    lastRelaxationMCS(0),
    theta_snapshot(0.0),
    lambdaPerm(0.0), lambdaTrans(0.0),
    theta_init(0.0), theta_sliding(0.0),
    tau_ret(0.0),
    refArea(1.0), refVolume(1.0),
    is2D(true),
    lambdaCOM(0.0),
    centerX(0.0), centerY(0.0), centerZ(0.0) {}

ZenerMediumPlugin::~ZenerMediumPlugin() {
    pUtils->destroyLock(lockPtr);
    delete lockPtr;
    lockPtr = 0;
}

void ZenerMediumPlugin::init(Simulator *simulator, CC3DXMLElement *_xmlData) {
    xmlData = _xmlData;
    sim = simulator;
    potts = simulator->getPotts();
    cellFieldG = (WatchableField3D<CellG *> *)potts->getCellFieldG();
    pUtils = sim->getParallelUtils();
    lockPtr = new ParallelUtilsOpenMP::OpenMPLock_t;
    pUtils->initLock(lockPtr);
    
    boundaryStrategy = BoundaryStrategy::getInstance();

    update(xmlData, true);
    
    // Force registration (same as MaxwellMedium)
    potts->registerEnergyFunctionWithName(this, "ZenerMedium");
    simulator->registerSteerableObject(this);
    potts->registerCellGChangeWatcher(this);

    // Initialize accumulators (same as MaxwellMedium)
    N = 0;
    sumX = sumY = sumZ = 0.0;
    sumX2 = sumY2 = sumZ2 = 0.0;
    sumXY = sumXZ = sumYZ = 0.0;

    // Detect dimensionality (same as MaxwellMedium)
    Dim3D fieldDim = cellFieldG->getDim();
    is2D = (fieldDim.x == 1 || fieldDim.y == 1 || fieldDim.z == 1);

    // System center for COM anchoring
    centerX = 0.5 * (fieldDim.x - 1);
    centerY = 0.5 * (fieldDim.y - 1);
    centerZ = 0.5 * (fieldDim.z - 1);
    
    // Set default reference values if not specified in XML (same as MaxwellMedium)
    if (is2D) {
        if (refArea <= 0.0)
            refArea = static_cast<double>(fieldDim.x * fieldDim.y * fieldDim.z) /
                      static_cast<double>(std::max({(long)fieldDim.x, (long)fieldDim.y, (long)fieldDim.z}));
    } else {
        if (refVolume <= 0.0)
            refVolume = static_cast<double>(fieldDim.x * fieldDim.y * fieldDim.z);
    }

    // Scan initial cell field to populate accumulators (same as MaxwellMedium)
    for (int x = 0; x < fieldDim.x; ++x) {
        for (int y = 0; y < fieldDim.y; ++y) {
            for (int z = 0; z < fieldDim.z; ++z) {
                Point3D pt(x, y, z);
                CellG *cell = cellFieldG->get(pt);
                if (!cell) continue;
                Coordinates3D<double> coord = BoundaryStrategy::getInstance()->calculatePointCoordinates(pt);
                N += 1;
                sumX += coord.x;
                sumY += coord.y;
                sumZ += coord.z;
                sumX2 += coord.x * coord.x;
                sumY2 += coord.y * coord.y;
                sumZ2 += coord.z * coord.z;
                sumXY += coord.x * coord.y;
                sumXZ += coord.x * coord.z;
                sumYZ += coord.y * coord.z;
            }
        }
    }

    // Initialize relaxation state (similar to MaxwellMedium)
    lastRelaxationMCS = sim->getStep();
    theta_snapshot = getThetaGlobal();
    
    // Auto-initialize theta_init to the actual initial state of the lattice
    // This avoids requiring the user to guess the correct value in XML
    double currentTheta = getThetaGlobal();
    theta_init = currentTheta;
    theta_sliding = currentTheta;
}

void ZenerMediumPlugin::update(CC3DXMLElement *_xmlData, bool _fullInitFlag) {
    automaton = potts->getAutomaton();
    ASSERT_OR_THROW("CELL TYPE PLUGIN WAS NOT PROPERLY INITIALIZED", automaton);

    if (_xmlData) {
        if (_xmlData->findElement("LambdaPerm"))
            lambdaPerm = _xmlData->getFirstElement("LambdaPerm")->getDouble();
        
        if (_xmlData->findElement("LambdaTrans"))
            lambdaTrans = _xmlData->getFirstElement("LambdaTrans")->getDouble();

        if (_xmlData->findElement("TauRet"))
            tau_ret = _xmlData->getFirstElement("TauRet")->getDouble();

        // Note: theta_init is auto-initialized in init() to the actual lattice state
        // No need to read it from XML

        if (_xmlData->findElement("RefArea"))
            refArea = _xmlData->getFirstElement("RefArea")->getDouble();
        if (_xmlData->findElement("RefVolume"))
            refVolume = _xmlData->getFirstElement("RefVolume")->getDouble();

        if (_xmlData->findElement("LambdaCOM"))
            lambdaCOM = _xmlData->getFirstElement("LambdaCOM")->getDouble();
    }
}

double ZenerMediumPlugin::computeThetaGlobal(long long n, double sx, double sy, double sz,
                                        double sxx, double syy, double szz,
                                        double sxy, double sxz, double syz) {
    if (n <= 1) return 0.0;

    // Compute gyration tensor with INSTANTANEOUS center of mass (not fixed)
    // This avoids the displacement contribution that inflates the gyration volume
    // Gyration tensor = covariance matrix: G_ij = <r_i r_j> - <r_i><r_j>
    double invn = 1.0 / static_cast<double>(n);
    double cx = sx * invn;  // instantaneous COM
    double cy = sy * invn;
    double cz = sz * invn;

    if (is2D) {
        // Gyration tensor components (covariance)
        double Gxx = (sxx * invn) - cx * cx;
        double Gyy = (syy * invn) - cy * cy;
        double Gxy = (sxy * invn) - cx * cy;
        
        double trace = Gxx + Gyy;
        double diff = Gxx - Gyy;
        double term = std::sqrt(std::max(0.0, diff * diff + 4.0 * Gxy * Gxy));
        double lambda1 = 0.5 * (trace + term);
        double lambda2 = 0.5 * (trace - term);
        lambda1 = std::max(0.0, lambda1);
        lambda2 = std::max(0.0, lambda2);
        double R1 = std::sqrt(lambda1);
        double R2 = std::sqrt(lambda2);
        double areaGyr = 4.0 * M_PI * R1 * R2;
        return areaGyr / refArea;
    } else {
        // Gyration tensor components (covariance)
        double Gxx = (sxx * invn) - cx * cx;
        double Gyy = (syy * invn) - cy * cy;
        double Gzz = (szz * invn) - cz * cz;
        double Gxy = (sxy * invn) - cx * cy;
        double Gxz = (sxz * invn) - cx * cz;
        double Gyz = (syz * invn) - cy * cz;
        
        double detG = Gxx * (Gyy * Gzz - Gyz * Gyz) - Gxy * (Gxy * Gzz - Gxz * Gyz) + Gxz * (Gxy * Gyz - Gyy * Gxz);
        if (detG < 0.0) detG = 0.0;
        double Rprod = std::sqrt(detG);
        // 3D: map gyration tensor to an equivalent uniform ellipsoid.
        // For a uniform ellipsoid with semi-axes a,b,c: <x^2>=a^2/5 etc, so det(G)=a^2 b^2 c^2 / 125
        // and V = 4/3*pi*a*b*c = (20*sqrt(5)/3)*pi*sqrt(det(G)).
        double volumeGyr = (20.0 * std::sqrt(5.0) / 3.0) * M_PI * Rprod;
        return volumeGyr / refVolume;
    }
}

double ZenerMediumPlugin::computeCOMEnergy(long long n, double sx, double sy, double sz) const {
    if (lambdaCOM <= 0.0 || n <= 0) return 0.0;
    double invn = 1.0 / static_cast<double>(n);
    double cx = sx * invn;
    double cy = sy * invn;
    double cz = sz * invn;
    double dx = cx - centerX;
    double dy = cy - centerY;
    double dz = cz - centerZ;
    double dist2 = dx * dx + dy * dy + dz * dz;
    return 0.5 * lambdaCOM * static_cast<double>(n) * dist2;
}

double ZenerMediumPlugin::changeEnergy(const Point3D &pt, const CellG *newCell, const CellG *oldCell) {
    
    // Early exit if no change (same as MaxwellMedium)
    if (newCell == oldCell) return 0.0;
    
    // 1. Advance relaxation if time has passed
    // Crucial: Only the Transient branch (theta_sliding) relaxes.
    advanceRelaxationIfNewMCS();

    // 2. Calculate Theta BEFORE the flip
    double theta_old = computeThetaGlobal(N, sumX, sumY, sumZ, sumX2, sumY2, sumZ2, sumXY, sumXZ, sumYZ);

    // 3. Calculate Theta AFTER the flip (Virtual update)
    long long n_new = N;
    double sx_new = sumX, sy_new = sumY, sz_new = sumZ;
    double sxx_new = sumX2, syy_new = sumY2, szz_new = sumZ2;
    double sxy_new = sumXY, sxz_new = sumXZ, syz_new = sumYZ;

    Coordinates3D<double> coord = boundaryStrategy->calculatePointCoordinates(pt);
    
    // Logic: If newCell is non-null (medium gaining a pixel? or cell gaining?), 
    // Usually in Medium plugins, we track the "Medium" as a pseudo-cell or the aggregate of cells.
    // Adapting the logic from Maxwell:
    
    if (newCell) {
        // Adding a pixel to the tracked object
        ++n_new;
        sx_new += coord.x; sy_new += coord.y; sz_new += coord.z;
        sxx_new += coord.x*coord.x; syy_new += coord.y*coord.y; szz_new += coord.z*coord.z;
        sxy_new += coord.x*coord.y; sxz_new += coord.x*coord.z; syz_new += coord.y*coord.z;
    }
    if (oldCell) {
        // Removing a pixel
        --n_new;
        sx_new -= coord.x; sy_new -= coord.y; sz_new -= coord.z;
        sxx_new -= coord.x*coord.x; syy_new -= coord.y*coord.y; szz_new -= coord.z*coord.z;
        sxy_new -= coord.x*coord.y; sxz_new -= coord.x*coord.z; syz_new -= coord.y*coord.z;
    }

    double theta_new = computeThetaGlobal(n_new, sx_new, sy_new, sz_new, sxx_new, syy_new, szz_new, sxy_new, sxz_new, syz_new);

    // 4. Calculate Zener Energy Difference
    // H = 0.5 * RefVol * [ lambdaPerm * (theta - theta_init)^2 + lambdaTrans * (theta - theta_sliding)^2 ]
    
    double ref = is2D ? refArea : refVolume;
    
    double E_old_Perm = lambdaPerm * (theta_old - theta_init) * (theta_old - theta_init);
    double E_old_Trans = lambdaTrans * (theta_old - theta_sliding) * (theta_old - theta_sliding);
    double E_old = _get_non_nan_energy(0.5 * ref * (E_old_Perm + E_old_Trans));
    E_old += computeCOMEnergy(N, sumX, sumY, sumZ);

    double E_new_Perm = lambdaPerm * (theta_new - theta_init) * (theta_new - theta_init);
    double E_new_Trans = lambdaTrans * (theta_new - theta_sliding) * (theta_new - theta_sliding);
    double E_new = _get_non_nan_energy(0.5 * ref * (E_new_Perm + E_new_Trans));
    E_new += computeCOMEnergy(n_new, sx_new, sy_new, sz_new);

    return E_new - E_old;
}

void ZenerMediumPlugin::field3DChange(const Point3D &pt, CellG *newCell, CellG *oldCell) {
    // Exact same logic as Maxwell to update the moments
    Coordinates3D<double> coord = boundaryStrategy->calculatePointCoordinates(pt);

    if (oldCell) {
        --N;
        sumX -= coord.x; sumY -= coord.y; sumZ -= coord.z;
        sumX2 -= coord.x * coord.x; sumY2 -= coord.y * coord.y; sumZ2 -= coord.z * coord.z;
        sumXY -= coord.x * coord.y; sumXZ -= coord.x * coord.z; sumYZ -= coord.y * coord.z;
    }

    if (newCell) {
        ++N;
        sumX += coord.x; sumY += coord.y; sumZ += coord.z;
        sumX2 += coord.x * coord.x; sumY2 += coord.y * coord.y; sumZ2 += coord.z * coord.z;
        sumXY += coord.x * coord.y; sumXZ += coord.x * coord.z; sumYZ += coord.y * coord.z;
    }
}

void ZenerMediumPlugin::advanceRelaxationIfNewMCS() {
    if (tau_ret <= 0.0) return;
    long long currentMCS = sim->getStep();
    if (currentMCS <= lastRelaxationMCS) return;

    long long deltaMCS = currentMCS - lastRelaxationMCS;
    double dt = static_cast<double>(deltaMCS); 

    // Current state
    double theta_current = computeThetaGlobal(N, sumX, sumY, sumZ, sumX2, sumY2, sumZ2, sumXY, sumXZ, sumYZ);

    // Update only the Sliding Reference (Transient Branch)
    // theta_sliding evolves towards theta_current
    // Explicit Euler or exact integration for first order ODE: d(ref)/dt = (curr - ref) / tau
    // Using the exact exponential decay formula for stability:
    double decay = exp(-dt / tau_ret);
    theta_sliding = theta_current + (theta_sliding - theta_current) * decay;

    // The Permanent Reference (theta_init) NEVER changes here.

    lastRelaxationMCS = currentMCS;
    theta_snapshot = theta_current; 
}

inline double ZenerMediumPlugin::_get_non_nan_energy(double energy) {
    if (std::isnan(energy)) return 0.0;
    return energy;
}

double ZenerMediumPlugin::getThetaGlobal() {
    return computeThetaGlobal(N, sumX, sumY, sumZ, sumX2, sumY2, sumZ2, sumXY, sumXZ, sumYZ);
}

std::string ZenerMediumPlugin::steerableName() {
    return "ZenerMedium";
}

std::string ZenerMediumPlugin::toString() {
    return "ZenerMedium";
}