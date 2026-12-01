

#ifndef ZENERMEDIUM_EXPORT_H

#define ZENERMEDIUM_EXPORT_H

    #if defined(_WIN32)

      #ifdef ZenerMediumShared_EXPORTS

          #define ZENERMEDIUM_EXPORT __declspec(dllexport)

          #define ZENERMEDIUM_EXPIMP_TEMPLATE

      #else

          #define ZENERMEDIUM_EXPORT __declspec(dllimport)

          #define ZENERMEDIUM_EXPIMP_TEMPLATE extern

      #endif

    #else

         #define ZENERMEDIUM_EXPORT

         #define ZENERMEDIUM_EXPIMP_TEMPLATE

    #endif

#endif

