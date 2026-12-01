

#ifndef ELASTICENERGY_EXPORT_H

#define ELASTICENERGY_EXPORT_H

    #if defined(_WIN32)

      #ifdef ElasticEnergyShared_EXPORTS

          #define ELASTICENERGY_EXPORT __declspec(dllexport)

          #define ELASTICENERGY_EXPIMP_TEMPLATE

      #else

          #define ELASTICENERGY_EXPORT __declspec(dllimport)

          #define ELASTICENERGY_EXPIMP_TEMPLATE extern

      #endif

    #else

         #define ELASTICENERGY_EXPORT

         #define ELASTICENERGY_EXPIMP_TEMPLATE

    #endif

#endif

