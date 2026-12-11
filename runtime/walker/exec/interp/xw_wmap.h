/* xw_wmap.h -- (hw-suite K1 walkcmd, 2026-12-04; opt-in) weight blobs mapped read-only from their files, for the K1 plan
 * interpreter (k3ir.h layout: k3_graph.wblob / wbytes, k3_op.w[] offsets and wp[] pointers), without changing its loader:
 * after the normal load (read into an anonymous buffer), the graph is re-pointed at a read-only MAP_PRIVATE mapping of the same
 * file (identical bytes) and the buffer is freed; once prepare has built the packed copies the raw pages are dropped
 * (madvise MADV_DONTNEED) and any later reader of a raw weight faults the same bytes back from the file. The form of
 * ModelBlaster suite-ports 1200f444 (--wmap of mb-interp llm). Usable by the walker and by the ROS 2 harness (header only).
 *   xw_wmap_graph(g, WBLOB_PATH)   after k3x_load_graph: 0 = mapped, -1 = left as loaded (message on stderr)
 *   xw_wmap_release(g)             after the graph's prepare(s) */
#ifndef XW_WMAP_H
#define XW_WMAP_H
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int xw_wmap_graph(k3_graph *g, const char *path)
{
    if (!g->wbytes) return -1;
    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || (int64_t)st.st_size != g->wbytes) {
        fprintf(stderr, "wmap: %s: %s\n", path, fd < 0 ? strerror(errno) : "size differs from the loaded blob");
        if (fd >= 0) close(fd);
        return -1;
    }
    /* an anonymous read-only reservation one page longer than the file, the file mapped over its start: reads past the end
     * (read_file's buffer had 64 B of padding) see zeros instead of SIGBUS */
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE), len = ((size_t)st.st_size + pg - 1) / pg * pg + pg;
    uint8_t *p = mmap(NULL, len, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) p = mmap(p, (size_t)st.st_size, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { fprintf(stderr, "wmap: mmap %s: %s\n", path, strerror(errno)); return -1; }
    if (memcmp(p, g->wblob, (size_t)g->wbytes)) {          /* the same bytes, or nothing changes */
        fprintf(stderr, "wmap: %s differs from the loaded blob\n", path);
        munmap(p, len);
        return -1;
    }
    madvise(p, (size_t)g->wbytes, MADV_DONTNEED);          /* the check paged the file in: drop it until prepare reads it */
    uint8_t *old = g->wblob;
    for (int i = 0; i < g->n_ops; i++)
        for (int j = 0; j < K3_NW; j++)
            if (g->ops[i].wp[j]) {
                const uint8_t *q = g->ops[i].wp[j];
                if (q >= old && q < old + g->wbytes) g->ops[i].wp[j] = p + (q - old);
            }
    g->wblob = p;
    free(old);
    return 0;
}
static inline void xw_wmap_release(k3_graph *g)
{
    if (g->wbytes) madvise(g->wblob, (size_t)g->wbytes, MADV_DONTNEED);
}
#endif
