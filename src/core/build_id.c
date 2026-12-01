/* build_id.c — the library's build id (nmz_build_id): nmz_build_id.h is
 * written at every build by cmake/build_id.cmake (the git short SHA of the
 * source and the build date), so a program names the library it was
 * linked with, not the one its header came from. */
#include "neuromz.h"
#include "nmz_build_id.h"

const char *nmz_build_id(void) { return NMZ_BUILD_ID; }
