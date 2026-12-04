// xs_speech.cpp: speech front end for the XPU-RT walker (vq-integ); the arithmetic and parameters of
// tools/speech_bench.cpp (vad: whisper_vad_detect_speech_no_reset per 512 samples; asr: greedy whisper_full,
// no timestamps, single segment, en, no temperature fallback, no context, suppress blank).
#define _GNU_SOURCE 1
#include <sched.h>
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "whisper.h"
#include "xs_speech.h"

static bool read_wav(const char *p, std::vector<float> &x)
{
    FILE *f = fopen(p, "rb");
    if (!f) return false;
    char h[12];
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) { fclose(f); return false; }
    char id[4]; uint32_t sz;
    while (fread(id, 1, 4, f) == 4 && fread(&sz, 4, 1, f) == 1) {
        if (!memcmp(id, "data", 4)) {
            std::vector<int16_t> s(sz / 2);
            size_t n = fread(s.data(), 2, s.size(), f);
            s.resize(n);
            x.resize(n);
            for (size_t i = 0; i < n; i++) x[i] = s[i] / 32768.0f;
            fclose(f);
            return true;
        }
        fseek(f, sz, SEEK_CUR);
    }
    fclose(f);
    return false;
}

struct xs_vad { whisper_vad_context *v; std::vector<float> x, probs; int n, k; };
struct xs_asr { whisper_context *ctx; whisper_full_params p; std::vector<float> x; std::string text; double enc; };

static void quiet() { whisper_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr); }

extern "C" xs_vad *xs_vad_open(const char *model, const char *wav, int threads)
{
    quiet();
    xs_vad *v = new xs_vad();
    if (!read_wav(wav, v->x)) { fprintf(stderr, "xs_vad: cannot read %s\n", wav); delete v; return nullptr; }
    whisper_vad_context_params cp = whisper_vad_default_context_params();
    cp.n_threads = threads; cp.use_gpu = false;
    v->v = whisper_vad_init_from_file_with_params(model, cp);
    if (!v->v) { fprintf(stderr, "xs_vad: init failed (%s)\n", model); delete v; return nullptr; }
    v->n = (int)(v->x.size() / 512);
    v->k = 0;
    v->probs.assign(v->n, 0.0f);
    whisper_vad_reset_state(v->v);
    return v;
}
extern "C" float xs_vad_step(xs_vad *v, int *chunk)
{
    const int i = v->k % v->n;
    if (i == 0 && v->k) whisper_vad_reset_state(v->v);
    whisper_vad_detect_speech_no_reset(v->v, v->x.data() + (size_t)i * 512, 512);
    const float p = whisper_vad_n_probs(v->v) > 0 ? whisper_vad_probs(v->v)[whisper_vad_n_probs(v->v) - 1] : 0.0f;
    if (v->k < v->n) v->probs[i] = p;
    v->k++;
    if (chunk) *chunk = i;
    return p;
}
extern "C" int xs_vad_nchunks(const xs_vad *v) { return v->n; }
extern "C" const float *xs_vad_probs(const xs_vad *v) { return v->probs.data(); }
extern "C" void xs_vad_close(xs_vad *v) { if (v) { whisper_vad_free(v->v); delete v; } }

extern "C" xs_asr *xs_asr_open(const char *model, const char *wav, int audio_ctx)
{
    quiet();
    xs_asr *a = new xs_asr();
    if (!read_wav(wav, a->x)) { fprintf(stderr, "xs_asr: cannot read %s\n", wav); delete a; return nullptr; }
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    cp.flash_attn = false;
    a->ctx = whisper_init_from_file_with_params(model, cp);
    if (!a->ctx) { fprintf(stderr, "xs_asr: init failed (%s)\n", model); delete a; return nullptr; }
    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.no_timestamps = true; p.single_segment = true; p.print_progress = false; p.print_realtime = false;
    p.print_timestamps = false; p.print_special = false; p.language = "en"; p.temperature_inc = 0.0f; p.no_context = true;
    p.suppress_blank = true;
    p.audio_ctx = audio_ctx;
    a->p = p;
    a->enc = 0;
    return a;
}
extern "C" int xs_asr_run(xs_asr *a, int n_threads, const int *cpus, int n_cpus)
{
    cpu_set_t old, cs;
    const bool pin = cpus && n_cpus > 0;
    if (pin) {
        pthread_getaffinity_np(pthread_self(), sizeof old, &old);
        CPU_ZERO(&cs);
        for (int i = 0; i < n_cpus; i++) CPU_SET(cpus[i], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    a->p.n_threads = n_threads;
    whisper_reset_timings(a->ctx);
    const int rc = whisper_full(a->ctx, a->p, a->x.data(), (int)a->x.size());
    if (pin) pthread_setaffinity_np(pthread_self(), sizeof old, &old);
    a->text.clear();
    for (int i = 0; i < whisper_full_n_segments(a->ctx); i++) a->text += whisper_full_get_segment_text(a->ctx, i);
    whisper_timings *tm = whisper_get_timings(a->ctx);
    a->enc = tm ? tm->encode_ms : 0;
    return rc;
}
extern "C" const char *xs_asr_text(const xs_asr *a) { return a->text.c_str(); }
extern "C" double xs_asr_encode_ms(const xs_asr *a) { return a->enc; }
extern "C" void xs_asr_close(xs_asr *a) { if (a) { whisper_free(a->ctx); delete a; } }
