

#ifndef VISCOELASTICENERGY_EXPORT_H

#define VISCOELASTICENERGY_EXPORT_H

    #if defined(_WIN32)

      #ifdef ViscoElasticEnergyShared_EXPORTS

          #define VISCOELASTICENERGY_EXPORT __declspec(dllexport)

          #define VISCOELASTICENERGY_EXPIMP_TEMPLATE

      #else

          #define VISCOELASTICENERGY_EXPORT __declspec(dllimport)

          #define VISCOELASTICENERGY_EXPIMP_TEMPLATE extern

      #endif

    #else

         #define VISCOELASTICENERGY_EXPORT

         #define VISCOELASTICENERGY_EXPIMP_TEMPLATE

    #endif

#endif

