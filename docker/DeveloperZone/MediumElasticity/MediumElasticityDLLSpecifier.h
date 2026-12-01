

#ifndef MEDIUMELASTICITY_EXPORT_H

#define MEDIUMELASTICITY_EXPORT_H

    #if defined(_WIN32)

      #ifdef MediumElasticityShared_EXPORTS

          #define MEDIUMELASTICITY_EXPORT __declspec(dllexport)

          #define MEDIUMELASTICITY_EXPIMP_TEMPLATE

      #else

          #define MEDIUMELASTICITY_EXPORT __declspec(dllimport)

          #define MEDIUMELASTICITY_EXPIMP_TEMPLATE extern

      #endif

    #else

         #define MEDIUMELASTICITY_EXPORT

         #define MEDIUMELASTICITY_EXPIMP_TEMPLATE

    #endif

#endif

