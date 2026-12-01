

#ifndef MEDIUMVISCOELASTICITY_EXPORT_H

#define MEDIUMVISCOELASTICITY_EXPORT_H

    #if defined(_WIN32)

      #ifdef MediumViscoElasticityShared_EXPORTS

          #define MEDIUMVISCOELASTICITY_EXPORT __declspec(dllexport)

          #define MEDIUMVISCOELASTICITY_EXPIMP_TEMPLATE

      #else

          #define MEDIUMVISCOELASTICITY_EXPORT __declspec(dllimport)

          #define MEDIUMVISCOELASTICITY_EXPIMP_TEMPLATE extern

      #endif

    #else

         #define MEDIUMVISCOELASTICITY_EXPORT

         #define MEDIUMVISCOELASTICITY_EXPIMP_TEMPLATE

    #endif

#endif

