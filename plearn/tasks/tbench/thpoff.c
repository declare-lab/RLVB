/* thpoff.c: switch transparent 2 MB pages off for this process, then exec the command. The flag passes to all child processes (fork + exec). Needs no root. */
#include <sys/prctl.h>
#include <unistd.h>
#ifndef PR_SET_THP_DISABLE
#define PR_SET_THP_DISABLE 41
#endif
int main(int c, char **v) { if (c < 2) return 2; prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0); execvp(v[1], v + 1); return 127; }
