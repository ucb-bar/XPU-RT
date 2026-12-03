// speech_bench: speech front end for language events on the VENTUNO CPU (whisper.cpp, pinned external; libfvad).
//   speech_bench vad LIST VAD_MODEL [--threads T]     Silero VAD (whisper.cpp ggml port) streamed in 512-sample
//        (32 ms) chunks with LSTM state kept (whisper_vad_detect_speech_no_reset), and WebRTC VAD (libfvad, mode 3,
//        10 / 30 ms frames): per-frame cost, onset (first frame >= thr) and end-of-utterance detection
//        (first frame after which hangover_ms of non-speech) against the clip's true utterance times.
//        vq-integ: --dump OUT.bin writes the Silero probabilities of the first clip's stream (float32 per chunk).
//   speech_bench asr LIST MODEL [--threads T --audio-ctx A --reps R --fa 0|1]
//        whisper_full on the utterance (greedy, no timestamps, single segment, no temperature fallback, en):
//        latency from the call (= end of utterance, audio buffered) to the text; CPU time of the process over the
//        call (getrusage, all threads) = core-seconds; RTF = latency / utterance length.
//   whisper-npu (C677): speech_bench encin LIST MODEL --audio-ctx T --out DIR [--threads N]
//        per clip k (list order): whisper.cpp's log-mel of the utterance and the encoder input window [80][2 T] at offset 0
//        (whisper_encoder_input, the patched whisper.cpp) -> DIR/in_<k>.bin (float32); MELCLIP lines with the mel time.
//   speech_bench asr ... --enc-dir DIR: the encoder runs outside whisper.cpp: per clip the mel (timed), its window must
//        equal DIR/in_<k>.bin byte for byte, DIR/out_<k>.bin ([T][384] float32, e.g. the NPU plan's output) is handed to
//        whisper.cpp's external-encoder hook, whisper_full decodes on the stored mel (timed); lat = mel + decode.
//        --mel-threads N (default 4): the mel's thread count (whisper.cpp's mel differs between thread counts on the board;
//        4 = the CPU path's 4 A78C), whatever --threads the decode uses.
//        --dump-text FILE writes every clip's text (one line per clip).
// LIST: TSV lines  stream.wav  utterance.wav  utt_start_s  utt_end_s  text   (16 kHz mono int16 WAV)
// Output: one line per clip (VADCLIP / ASRCLIP) and a RESULT line.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <ctime>
#include <sys/resource.h>
#include "whisper.h"
extern "C" {
#include "fvad.h"
}

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static double cpu_ms()
{
    rusage r; getrusage(RUSAGE_SELF, &r);
    return (r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1e3 + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) * 1e-3;
}
static const char *arg(int argc, char **argv, const char *k, const char *d)
{
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static double pct(std::vector<double> v, double q)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[(size_t)(q * (v.size() - 1) + 0.5)];
}
static bool read_wav(const std::string &p, std::vector<int16_t> &s)
{
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) return false;
    char h[12];
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) { fclose(f); return false; }
    char id[4]; uint32_t sz;
    while (fread(id, 1, 4, f) == 4 && fread(&sz, 4, 1, f) == 1) {
        if (!memcmp(id, "data", 4)) { s.resize(sz / 2); size_t n = fread(s.data(), 2, s.size(), f); s.resize(n); fclose(f); return true; }
        fseek(f, sz, SEEK_CUR);
    }
    fclose(f);
    return false;
}
struct Clip { std::string stream, utt, text; double t0, t1; };
static std::vector<Clip> read_list(const char *p)
{
    std::vector<Clip> v;
    FILE *f = fopen(p, "r");
    if (!f) { perror(p); exit(2); }
    char line[4096];
    while (fgets(line, sizeof line, f)) {
        Clip c; char a[1024], b[1024], t[2048];
        if (sscanf(line, "%1023[^\t]\t%1023[^\t]\t%lf\t%lf\t%2047[^\n]", a, b, &c.t0, &c.t1, t) == 5) { c.stream = a; c.utt = b; c.text = t; v.push_back(c); }
    }
    fclose(f);
    return v;
}

static int run_vad(int argc, char **argv)
{
    auto clips = read_list(argv[2]);
    whisper_vad_context_params cp = whisper_vad_default_context_params();
    cp.n_threads = atoi(arg(argc, argv, "--threads", "1"));
    cp.use_gpu = false;
    whisper_vad_context *v = whisper_vad_init_from_file_with_params(argv[3], cp);
    if (!v) { fprintf(stderr, "vad init failed\n"); return 1; }
    const float thr = atof(arg(argc, argv, "--thr", "0.5"));
    const double hang = atof(arg(argc, argv, "--hangover-ms", "300"));
    std::vector<double> ts, tw10, tw30, on_s, off_s, on_w, off_w;
    int nf = 0, nerr30 = 0;
    Fvad *fv10 = fvad_new(), *fv30 = fvad_new();
    fvad_set_mode(fv10, 3); fvad_set_mode(fv30, 3);
    fvad_set_sample_rate(fv10, 16000); fvad_set_sample_rate(fv30, 16000);
    const char *dump = arg(argc, argv, "--dump", nullptr);
    std::vector<float> dprobs;
    for (auto &c : clips) {
        std::vector<int16_t> s;
        if (!read_wav(c.stream, s)) { fprintf(stderr, "cannot read %s\n", c.stream.c_str()); return 2; }
        std::vector<float> x(s.size());
        for (size_t i = 0; i < s.size(); i++) x[i] = s[i] / 32768.0f;
        // Silero: 512-sample chunks, state kept
        whisper_vad_reset_state(v);
        double on = -1, last_sp = -1, off = -1;
        for (size_t i = 0; i + 512 <= x.size(); i += 512) {
            double a = now_ms();
            whisper_vad_detect_speech_no_reset(v, x.data() + i, 512);
            double b = now_ms();
            float p = whisper_vad_n_probs(v) > 0 ? whisper_vad_probs(v)[whisper_vad_n_probs(v) - 1] : 0.0f;
            if (&c == &clips[0]) dprobs.push_back(p);
            if (i >= 512 * 3) ts.push_back(b - a);
            nf++;
            double t_end = (i + 512) / 16000.0;          // the chunk is known at its end
            if (p >= thr) { if (on < 0) on = t_end; last_sp = t_end; }
            else if (on >= 0 && off < 0 && (t_end - last_sp) * 1e3 >= hang) off = t_end;
        }
        on_s.push_back(on - c.t0); off_s.push_back(off - c.t1);
        // WebRTC VAD (libfvad) at 10 ms and 30 ms frames
        double onw = -1, lastw = -1, offw = -1;
        fvad_reset(fv10); fvad_reset(fv30);            // reset also restores mode 0 / 8 kHz
        fvad_set_mode(fv10, 3); fvad_set_mode(fv30, 3); fvad_set_sample_rate(fv10, 16000); fvad_set_sample_rate(fv30, 16000);
        for (size_t i = 0; i + 160 <= s.size(); i += 160) {
            double a = now_ms();
            int r = fvad_process(fv10, s.data() + i, 160);
            tw10.push_back(now_ms() - a);
            double t_end = (i + 160) / 16000.0;
            if (r == 1) { if (onw < 0 && t_end > 0.05) onw = t_end; lastw = t_end; }
            else if (onw >= 0 && offw < 0 && (t_end - lastw) * 1e3 >= hang) offw = t_end;
        }
        for (size_t i = 0; i + 480 <= s.size(); i += 480) {
            double a = now_ms();
            int r = fvad_process(fv30, s.data() + i, 480);
            tw30.push_back(now_ms() - a);
            if (r < 0) nerr30++;
        }
        on_w.push_back(onw - c.t0); off_w.push_back(offw - c.t1);
        printf("VADCLIP %s silero_on %.3f silero_eou %.3f webrtc_on %.3f webrtc_eou %.3f (s after true onset / end)\n",
               c.stream.c_str(), on - c.t0, off - c.t1, onw - c.t0, offw - c.t1);
    }
    printf("RESULT vad clips=%zu silero_frames=%d silero_frame_ms_p50=%.4f p99=%.4f max=%.4f silero_onset_s_p50=%.3f p90=%.3f "
           "silero_eou_s_p50=%.3f p90=%.3f webrtc10_frame_us_p50=%.2f p99=%.2f webrtc30_frame_us_p50=%.2f webrtc_onset_s_p50=%.3f "
           "webrtc_eou_s_p50=%.3f p90=%.3f hangover_ms=%.0f thr=%.2f webrtc30_errors=%d\n",
           clips.size(), nf, pct(ts, .5), pct(ts, .99), pct(ts, 1), pct(on_s, .5), pct(on_s, .9), pct(off_s, .5), pct(off_s, .9),
           1e3 * pct(tw10, .5), 1e3 * pct(tw10, .99), 1e3 * pct(tw30, .5), pct(on_w, .5), pct(off_w, .5), pct(off_w, .9), hang, thr, nerr30);
    if (dump) { FILE *f = fopen(dump, "wb"); if (f) { fwrite(dprobs.data(), 4, dprobs.size(), f); fclose(f); } }
    whisper_vad_free(v);
    fvad_free(fv10); fvad_free(fv30);
    return 0;
}

static bool read_bin(const std::string &p, std::vector<float> &v)
{
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    v.resize(n / 4);
    bool ok = fread(v.data(), 4, v.size(), f) == v.size();
    fclose(f);
    return ok;
}
struct ExtEnc { const std::vector<float> *in, *out; int bad; };
static bool ext_enc(const float *mel, int n_frames, int n_mels, float *out, int n_ctx, int n_state, void *ud)
{
    ExtEnc *e = (ExtEnc *)ud;
    if ((size_t)n_frames * n_mels != e->in->size() || (size_t)n_ctx * n_state != e->out->size() ||
        memcmp(mel, e->in->data(), e->in->size() * 4)) { e->bad++; return false; }
    memcpy(out, e->out->data(), e->out->size() * 4);
    return true;
}
static int run_encin(int argc, char **argv)
{
    auto clips = read_list(argv[2]);
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context *ctx = whisper_init_from_file_with_params(argv[3], cp);
    if (!ctx) { fprintf(stderr, "init failed\n"); return 1; }
    const int T = atoi(arg(argc, argv, "--audio-ctx", "750")), NT = atoi(arg(argc, argv, "--threads", "4"));
    const std::string out = arg(argc, argv, "--out", ".");
    std::vector<float> w((size_t)80 * 2 * T);
    std::vector<double> ms;
    for (size_t k = 0; k < clips.size(); k++) {
        std::vector<int16_t> s;
        if (!read_wav(clips[k].utt, s)) { fprintf(stderr, "cannot read %s\n", clips[k].utt.c_str()); return 2; }
        std::vector<float> x(s.size());
        for (size_t i = 0; i < s.size(); i++) x[i] = s[i] / 32768.0f;
        double a = now_ms();
        if (whisper_pcm_to_mel(ctx, x.data(), (int)x.size(), NT) || whisper_encoder_input(ctx, 0, T, w.data()) != 2 * T) { fprintf(stderr, "mel failed\n"); return 1; }
        ms.push_back(now_ms() - a);
        FILE *f = fopen((out + "/in_" + std::to_string(k) + ".bin").c_str(), "wb");
        if (!f || fwrite(w.data(), 4, w.size(), f) != w.size()) { fprintf(stderr, "write failed\n"); return 1; }
        fclose(f);
        printf("MELCLIP %zu %s mel_ms %.2f\n", k, clips[k].utt.c_str(), ms.back());
    }
    printf("RESULT encin n=%zu T=%d threads=%d mel_ms_p50=%.2f max=%.2f\n", clips.size(), T, NT, pct(ms, .5), pct(ms, 1));
    whisper_free(ctx);
    return 0;
}

static int run_asr(int argc, char **argv)
{
    auto clips = read_list(argv[2]);
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    cp.flash_attn = atoi(arg(argc, argv, "--fa", "0"));
    double t0 = now_ms();
    whisper_context *ctx = whisper_init_from_file_with_params(argv[3], cp);
    if (!ctx) { fprintf(stderr, "init failed\n"); return 1; }
    double tload = now_ms() - t0;
    const int T = atoi(arg(argc, argv, "--threads", "4")), AC = atoi(arg(argc, argv, "--audio-ctx", "0")), R = atoi(arg(argc, argv, "--reps", "2"));
    const double period = atof(arg(argc, argv, "--gap-ms", "0"));
    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = T; p.no_timestamps = true; p.single_segment = true; p.print_progress = false; p.print_realtime = false;
    p.print_timestamps = false; p.print_special = false; p.language = "en"; p.temperature_inc = 0.0f; p.no_context = true;
    p.suppress_blank = true;
    std::vector<double> lat, rtf, cpu, enc, melv, decv;
    const char *encdir = arg(argc, argv, "--enc-dir", nullptr);
    const char *dtext = arg(argc, argv, "--dump-text", nullptr);
    FILE *ftext = dtext ? fopen(dtext, "w") : nullptr;
    int nbad = 0;
    // warm-up on the first clip
    if (!encdir) {
        std::vector<int16_t> s; read_wav(clips[0].utt, s);
        std::vector<float> x(s.size()); for (size_t i = 0; i < s.size(); i++) x[i] = s[i] / 32768.0f;
        int ac = AC < 0 ? std::min(1500, (int)std::ceil(x.size() / 320.0) + 32) : AC;
        p.audio_ctx = ac;
        whisper_full(ctx, p, x.data(), (int)x.size());
    }
    if (encdir) {                       // whisper-npu: external encoder output per clip (warm-up: the first clip once)
        if (AC <= 0) { fprintf(stderr, "--enc-dir needs --audio-ctx T > 0\n"); return 2; }
        p.audio_ctx = AC;
        // the mel with the CPU path's thread count (default 4): whisper.cpp's mel depends on its thread count on the board
        const int MT = atoi(arg(argc, argv, "--mel-threads", "4"));
        std::vector<float> win((size_t)80 * 2 * AC), ein, eout;
        for (size_t k = 0, warm = 1; k < clips.size(); k += (warm ? 0 : 1), warm = 0) {
            auto &c = clips[k];
            std::vector<int16_t> s;
            if (!read_wav(c.utt, s)) { fprintf(stderr, "cannot read %s\n", c.utt.c_str()); return 2; }
            std::vector<float> x(s.size());
            for (size_t i = 0; i < s.size(); i++) x[i] = s[i] / 32768.0f;
            const double dur = x.size() / 16000.0;
            const std::string kk = std::to_string(k);
            if (!read_bin(std::string(encdir) + "/in_" + kk + ".bin", ein) || !read_bin(std::string(encdir) + "/out_" + kk + ".bin", eout)) {
                fprintf(stderr, "missing %s/{in,out}_%s.bin\n", encdir, kk.c_str()); return 2;
            }
            std::string text;
            for (int r = 0; r < (warm ? 1 : R); r++) {
                whisper_reset_timings(ctx);
                double c0 = cpu_ms(), a = now_ms();
                if (whisper_pcm_to_mel(ctx, x.data(), (int)x.size(), MT)) { fprintf(stderr, "mel failed\n"); return 1; }
                double am = now_ms();
                whisper_encoder_input(ctx, 0, AC, win.data());
                if (win.size() != ein.size() || memcmp(win.data(), ein.data(), win.size() * 4)) { fprintf(stderr, "clip %s: mel window != %s/in_%s.bin\n", kk.c_str(), encdir, kk.c_str()); nbad++; }
                ExtEnc E = {&win, &eout, 0};
                whisper_set_external_encoder(ctx, ext_enc, &E);
                double ad = now_ms();
                if (whisper_full(ctx, p, nullptr, 0)) { fprintf(stderr, "whisper_full (external encoder) failed\n"); return 1; }
                double b = now_ms(), c1 = cpu_ms();
                whisper_set_external_encoder(ctx, nullptr, nullptr);
                nbad += E.bad;
                text.clear();
                for (int i = 0; i < whisper_full_n_segments(ctx); i++) text += whisper_full_get_segment_text(ctx, i);
                if (warm) break;
                lat.push_back((am - a) + (b - ad)); melv.push_back(am - a); decv.push_back(b - ad);
                rtf.push_back(lat.back() / 1e3 / dur); cpu.push_back(c1 - c0);
            }
            if (warm) continue;
            if (ftext) fprintf(ftext, "%s\n", text.c_str());
            printf("ASRCLIP %s dur %.3f lat_ms %.1f mel_ms %.1f dec_ms %.1f cpu_ms %.1f ac %d text |%s| ref |%s|\n", c.utt.c_str(), dur, lat.back(),
                   melv.back(), decv.back(), cpu.back(), AC, text.c_str(), c.text.c_str());
        }
        printf("RESULT asr_ext model=%s threads=%d audio_ctx=%d n=%zu load_ms=%.0f lat_ms_p50=%.1f p90=%.1f p99=%.1f max=%.1f mel_ms_p50=%.1f "
               "dec_ms_p50=%.1f p90=%.1f max=%.1f cpu_ms_p50=%.1f window_mismatch=%d\n", argv[3], T, AC, lat.size(), tload, pct(lat, .5), pct(lat, .9),
               pct(lat, .99), pct(lat, 1), pct(melv, .5), pct(decv, .5), pct(decv, .9), pct(decv, 1), pct(cpu, .5), nbad);
        if (ftext) fclose(ftext);
        whisper_free(ctx);
        return nbad ? 3 : 0;
    }
    for (auto &c : clips) {
        std::vector<int16_t> s;
        if (!read_wav(c.utt, s)) { fprintf(stderr, "cannot read %s\n", c.utt.c_str()); return 2; }
        std::vector<float> x(s.size());
        for (size_t i = 0; i < s.size(); i++) x[i] = s[i] / 32768.0f;
        const double dur = x.size() / 16000.0;
        // --audio-ctx -1: the utterance length in encoder frames (20 ms each) + 32 frames, rounded up
        int ac = AC < 0 ? std::min(1500, (int)std::ceil(x.size() / 320.0) + 32) : AC;
        p.audio_ctx = ac;
        std::string text;
        for (int r = 0; r < R; r++) {
            if (period > 0) { double a = now_ms(); while (now_ms() - a < period) { struct timespec ts = {0, 1000000}; nanosleep(&ts, nullptr); } }
            whisper_reset_timings(ctx);
            double c0 = cpu_ms(), a = now_ms();
            if (whisper_full(ctx, p, x.data(), (int)x.size())) { fprintf(stderr, "whisper_full failed\n"); return 1; }
            double b = now_ms(), c1 = cpu_ms();
            text.clear();
            for (int i = 0; i < whisper_full_n_segments(ctx); i++) text += whisper_full_get_segment_text(ctx, i);
            whisper_timings *tm = whisper_get_timings(ctx);
            lat.push_back(b - a); rtf.push_back((b - a) / 1e3 / dur); cpu.push_back(c1 - c0);
            if (tm) enc.push_back(tm->encode_ms);
        }
        if (&c == &clips[0] && arg(argc, argv, "--dump", nullptr)) {   // vq-integ: the first clip's text
            FILE *f = fopen(arg(argc, argv, "--dump", nullptr), "wb"); if (f) { fputs(text.c_str(), f); fclose(f); }
        }
        if (ftext) fprintf(ftext, "%s\n", text.c_str());
        printf("ASRCLIP %s dur %.3f lat_ms %.1f cpu_ms %.1f ac %d text |%s| ref |%s|\n", c.utt.c_str(), dur, lat.back(), cpu.back(), ac, text.c_str(), c.text.c_str());
    }
    printf("RESULT asr model=%s threads=%d audio_ctx=%d fa=%d n=%zu load_ms=%.0f lat_ms_p50=%.1f p90=%.1f max=%.1f rtf_p50=%.3f p90=%.3f "
           "cpu_ms_p50=%.1f cores_p50=%.2f enc_ms_p50=%.1f\n", argv[3], T, AC, (int)cp.flash_attn, lat.size(), tload, pct(lat, .5), pct(lat, .9), pct(lat, 1),
           pct(rtf, .5), pct(rtf, .9), pct(cpu, .5), pct(cpu, .5) / std::max(1e-9, pct(lat, .5)), pct(enc, .5));
    if (ftext) fclose(ftext);
    whisper_free(ctx);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: speech_bench vad|asr|encin LIST MODEL [...]\n"); return 2; }
    whisper_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    if (!strcmp(argv[1], "vad")) return run_vad(argc, argv);
    if (!strcmp(argv[1], "asr")) return run_asr(argc, argv);
    if (!strcmp(argv[1], "encin")) return run_encin(argc, argv);
    return 2;
}
