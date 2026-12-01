

#ifndef BACTERIASHAPE_EXPORT_H

#define BACTERIASHAPE_EXPORT_H

    #if defined(_WIN32)

      #ifdef BacteriaShapeShared_EXPORTS

          #define BACTERIASHAPE_EXPORT __declspec(dllexport)

          #define BACTERIASHAPE_EXPIMP_TEMPLATE

      #else

          #define BACTERIASHAPE_EXPORT __declspec(dllimport)

          #define BACTERIASHAPE_EXPIMP_TEMPLATE extern

      #endif

    #else

         #define BACTERIASHAPE_EXPORT

         #define BACTERIASHAPE_EXPIMP_TEMPLATE

    #endif

#endif

