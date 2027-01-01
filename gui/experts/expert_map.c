// Read the router's output once, before the expert matrix products. No logits or text.
#include <ggml.h>
#include <ggml-backend.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    pthread_mutex_t lock;
    _Atomic int phase;
    int layers, experts, k;
    uint32_t rejected;
    void (*routed)(int, int, const uint16_t *, int, const uint16_t *, int, const uint32_t *);
    // [phase][layer][expert counts, last k IDs]
    uint32_t values[];
} router_map;

static size_t words(const router_map *m) {
    return 2u * m->layers * (m->experts + m->k);
}

router_map *orbit_map_new(int layers, int experts, int k) {
    if (layers < 1 || layers > 256 || experts < 1 || experts > 512 || k < 1 || k > experts) return NULL;
    router_map *m = calloc(1, sizeof(*m) + 2u * layers * (experts + k) * sizeof(uint32_t));
    if (!m || pthread_mutex_init(&m->lock, NULL)) { free(m); return NULL; }
    m->layers = layers;
    m->experts = experts;
    m->k = k;
    atomic_init(&m->phase, 0);
    return m;
}

void orbit_map_free(router_map *m) {
    pthread_mutex_destroy(&m->lock);
    free(m);
}

void orbit_map_reset(router_map *m) {
    pthread_mutex_lock(&m->lock);
    m->rejected = 0;
    memset(m->values, 0, words(m) * sizeof(uint32_t));
    pthread_mutex_unlock(&m->lock);
}

// Installed once, before llama_init_from_model. Only called for an active
// residency profile, with the validated set of routed IDs for this batch.
void orbit_map_listener_v4(router_map *m, void (*callback)(int, int, const uint16_t *, int, const uint16_t *, int, const uint32_t *)) {
    m->routed = callback;
}

void orbit_map_phase(router_map *m, int phase) {
    atomic_store(&m->phase, phase);
}

int orbit_map_copy(router_map *m, uint32_t *dst, size_t count) {
    if (count != words(m)) return -1;
    pthread_mutex_lock(&m->lock);
    memcpy(dst, m->values, count * sizeof(uint32_t));
    int rejected = m->rejected;
    pthread_mutex_unlock(&m->lock);
    return rejected;
}

bool orbit_map_eval(struct ggml_tensor *t, bool ask, void *data) {
    router_map *m = data;
    int flags = atomic_load_explicit(&m->phase, memory_order_relaxed);
    int phase = flags & 3;  // 1 prefill, 2 decode
    bool count = flags & 4;
    bool stream = flags & 8;
    const char prefix[] = "ffn_moe_topk-";
    if (phase < 1 || phase > 2 || strncmp(t->name, prefix, sizeof(prefix)-1)) return !ask;
    if (ask) return true;
    const char *suffix = t->name + sizeof(prefix)-1;
    char *end;
    long layer = strtol(suffix, &end, 10);
    uint16_t ids_used[512];
    int n = 0;
    uint32_t hits[512] = {0};
    pthread_mutex_lock(&m->lock);
    if (suffix == end || *end || layer < 0 || layer >= m->layers ||
        t->type != GGML_TYPE_I32 || t->ne[0] != m->k || t->ne[1] < 1 ||
        t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(int32_t) ||
        !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
        if (count) m->rejected++;
    } else {
        uint32_t *row = m->values + ((phase - 1) * m->layers + layer) * (m->experts + m->k);
        for (int64_t j = 0; j < t->ne[1]; ++j) {
            // top-k is a view into argsort, so nb[1] may span the full expert vocabulary.
            const int32_t *ids = (const int32_t *)((const char *)t->data + j * t->nb[1]);
            uint64_t seen[8] = {0};
            bool valid = true;
            for (int i = 0; i < m->k; ++i) {
                unsigned id = (unsigned)ids[i];
                if (id >= (unsigned)m->experts || (seen[id/64] & (UINT64_C(1) << (id%64)))) {
                    valid = false;
                    break;
                }
                seen[id/64] |= UINT64_C(1) << (id%64);
            }
            if (!valid) { if (count) m->rejected++; continue; }
            for (int i = 0; i < m->k; ++i) {
                unsigned id = (unsigned)ids[i];
                if (count) {
                    row[id]++;
                    row[m->experts + i] = id;
                }
                if (stream && hits[id]++ == 0) {
                    ids_used[n++] = id;
                }
            }
        }
    }
    pthread_mutex_unlock(&m->lock);
    // The histogram remains readable while disk hints are issued.
    if (n && m->routed) {
        // The last row predicts the next token, including across the
        // prefill/decode boundary. Never count the runners-up as hits.
        const int32_t *last = (const int32_t *)((const char *)t->data + (t->ne[1]-1)*t->nb[1]);
        const struct ggml_tensor *order = t->view_src;
        int limit = m->k;
        if (t->op == GGML_OP_VIEW && order && order->op == GGML_OP_ARGSORT &&
            order->type == GGML_TYPE_I32 && order->ne[0] == m->experts &&
            order->ne[1] == t->ne[1] && order->nb[0] == sizeof(int32_t) &&
            order->nb[1] == t->nb[1] && order->nb[1] >= (size_t)m->experts*sizeof(int32_t) &&
            order->data == t->data && t->view_offs == 0) {
            limit = m->k + 4 < m->experts ? m->k + 4 : m->experts;
        }
        uint16_t ranks[512];
        uint64_t seen[8] = {0};
        int nr = 0;
        for (; nr < limit; nr++) {
            unsigned id = (unsigned)last[nr];
            if (id >= (unsigned)m->experts || (seen[id/64] & (UINT64_C(1) << (id%64)))) break;
            seen[id/64] |= UINT64_C(1) << (id%64);
            ranks[nr] = id;
        }
        m->routed((int)layer, phase, ids_used, n, ranks, nr >= m->k ? nr : 0, hits);
    }
    return true;
}
