

#ifndef MINORLENGTH_EXPORT_H

#define MINORLENGTH_EXPORT_H

    #if defined(_WIN32)

      #ifdef MinorLengthShared_EXPORTS

          #define MINORLENGTH_EXPORT __declspec(dllexport)

          #define MINORLENGTH_EXPIMP_TEMPLATE

      #else

          #define MINORLENGTH_EXPORT __declspec(dllimport)

          #define MINORLENGTH_EXPIMP_TEMPLATE extern

      #endif

    #else

         #define MINORLENGTH_EXPORT

         #define MINORLENGTH_EXPIMP_TEMPLATE

    #endif

#endif

