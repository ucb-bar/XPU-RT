/* xs_speech.h: C API of the speech front end for the XPU-RT walker (vq-integ): Silero VAD (whisper.cpp's ggml port)
 * streamed in 512-sample (32 ms) chunks with its LSTM state kept, and Whisper greedy ASR (whisper_full, the
 * speech_bench asr parameters). Implementation xs_speech.cpp (C++, links whisper.cpp / ggml, pinned external). */
#ifndef XS_SPEECH_H
#define XS_SPEECH_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct xs_vad xs_vad;
typedef struct xs_asr xs_asr;
/* VAD over a 16 kHz mono int16 WAV stream, one 512-sample chunk per step (wraps at the end, state reset at the wrap) */
xs_vad *xs_vad_open(const char *model, const char *wav, int threads);
float xs_vad_step(xs_vad *v, int *chunk);           /* speech probability of the next chunk; *chunk = its index */
int xs_vad_nchunks(const xs_vad *v);
const float *xs_vad_probs(const xs_vad *v);         /* probabilities of the first pass (nchunks), filled as it runs */
void xs_vad_close(xs_vad *v);
/* ASR of one utterance WAV: audio_ctx 0 = full (1500), > 0 shortened (750 = 15 s) */
xs_asr *xs_asr_open(const char *model, const char *wav, int audio_ctx);
/* one whisper_full with n_threads threads; cpus (n_cpus) != NULL: the calling thread's affinity is set to them for the
 * call (ggml's threads inherit it) and restored after; returns 0 on success */
int xs_asr_run(xs_asr *a, int n_threads, const int *cpus, int n_cpus);
const char *xs_asr_text(const xs_asr *a);
double xs_asr_encode_ms(const xs_asr *a);
void xs_asr_close(xs_asr *a);
/* NPU encoder path (whisper-npu, C677): the Whisper encoder (conv stem + transformer) runs outside whisper.cpp (the
 * ModelBlaster plan on the NPU) through whisper.cpp's external-encoder hook (patches/whisper_external_encoder.patch).
 * Per command: xs_asr_mel (CPU: log-mel of the utterance, as whisper_full computes it, and the encoder input window
 * [80][2 T] at offset 0, T = the handle's audio_ctx, 0 -> 1500) -> the encoder writes [T][384] into xs_asr_enc_out ->
 * xs_asr_run_ext (CPU: whisper_full on that mel with the external encoder output; the cross-attention K / V projections
 * and the decoder stay on whisper.cpp). The hook checks that whisper.cpp hands it the window xs_asr_mel exported. */
int xs_asr_enc_ctx(const xs_asr *a);                /* T (encoder frames) */
int xs_asr_mel(xs_asr *a, int n_threads, const int *cpus, int n_cpus);
float *xs_asr_enc_in(xs_asr *a);                    /* [80 * 2 T] float32 (row j of the mel at j * 2 T) */
float *xs_asr_enc_out(xs_asr *a);                   /* [T * 384] float32 */
int xs_asr_run_ext(xs_asr *a, int n_threads, const int *cpus, int n_cpus);
double xs_asr_mel_ms(const xs_asr *a);              /* wall time of the last xs_asr_mel */
#ifdef __cplusplus
}
#endif
#endif
