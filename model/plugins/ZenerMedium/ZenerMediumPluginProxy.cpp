#include "ZenerMediumPlugin.h"

#include <CompuCell3D/Simulator.h>
#include <CompuCell3D/PluginManager.h>

using namespace CompuCell3D;

auto zenerMediumProxy = registerPlugin<Plugin, ZenerMediumPlugin>(
	"ZenerMedium", 
	"Implements Standard Linear Solid (Zener) viscoelasticity for medium interactions.", 
	&Simulator::pluginManager
);