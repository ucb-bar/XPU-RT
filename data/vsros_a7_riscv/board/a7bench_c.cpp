// PREDECLARE A7 candidate bench in C++ (for boards whose python has no ORT binding, e.g. the K1):
//   a7bench_c <onnx> <cpu|ep|ep_vendor> <k1|k3> <held.bin> <nheld> <calib.bin> <out.bin>
// Runs the nheld held-out inputs (float32, concatenated) and writes the concatenated outputs (float32) to out.bin
// (accuracy computed on the host against the fp32 PyTorch reference); then median of 20 runs on the calibration
// input after 5 warm-ups (steady_clock). No affinity set; ORT session options untouched for "cpu".
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <dirent.h>
#include <unistd.h>
#include "onnxruntime_cxx_api.h"
#include "spacemit_ort_env_c_api.h"

static std::vector<float> readf(const char *p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate); std::vector<float> v; if (!f) return v;
  size_t n = (size_t)f.tellg(); f.seekg(0); v.resize(n / 4); f.read((char *)v.data(), n); return v;
}

int main(int argc, char **argv) {
  if (argc < 8) { fprintf(stderr, "usage\n"); return 2; }
  std::string rt = argv[2], board = argv[3]; int nheld = atoi(argv[5]);
  std::vector<float> held = readf(argv[4]), calib = readf(argv[6]);
  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "a7b");
    Ort::SessionOptions so;
    if (rt != "cpu") {
      const char *k[] = {"SPACEMIT_EP_INTRA_THREAD_NUM", "SPACEMIT_EP_INTER_THREAD_NUM", "SPACEMIT_EP_INTRA_THREAD_AFFINITY"};
      const char *v3[] = {"8", "1", "8;9;10;11;12;13;14;15"}, *v1[] = {"4", "1", "0;1;2;3"};
      OrtStatus *st = OrtSessionOptionsSpaceMITEnvInit(so, k, board == "k1" ? v1 : v3, rt == "ep_vendor" ? 3 : 0);
      if (st) { printf("A7C status=FAILED ep_init:%s\n", Ort::GetApi().GetErrorMessage(st)); return 1; }
    }
    auto t0 = std::chrono::steady_clock::now();
    Ort::Session s(env, argv[1], so);
    double load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Ort::AllocatorWithDefaultOptions al;
    std::string in = s.GetInputNameAllocated(0, al).get();
    auto shp = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    size_t isz = 1; for (auto d : shp) isz *= d;
    std::vector<std::string> on; std::vector<const char *> onp;
    for (size_t i = 0; i < s.GetOutputCount(); i++) on.push_back(s.GetOutputNameAllocated(i, al).get());
    for (auto &x : on) onp.push_back(x.c_str());
    const char *inp[1] = {in.c_str()};
    Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto run = [&](float *p) {
      Ort::Value x = Ort::Value::CreateTensor<float>(mi, p, isz, shp.data(), shp.size());
      return s.Run(Ort::RunOptions{nullptr}, inp, &x, 1, onp.data(), onp.size());
    };
    FILE *fo = fopen(argv[7], "wb"); bool nan = false;
    for (int i = 0; i < nheld; i++) {
      auto o = run(held.data() + (size_t)i * isz);
      for (auto &v : o) { size_t c = v.GetTensorTypeAndShapeInfo().GetElementCount(); const float *p = v.GetTensorData<float>();
        for (size_t j = 0; j < c; j++) if (!(p[j] == p[j]) || p[j] - p[j] != 0) nan = true;
        fwrite(p, 4, c, fo); }
    }
    fclose(fo);
    for (int i = 0; i < 5; i++) run(calib.data());
    std::vector<double> ts;
    for (int i = 0; i < 20; i++) { auto a = std::chrono::steady_clock::now(); run(calib.data());
      ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(ts.begin(), ts.end());
    int nth = 0; std::string aff;
    if (DIR *d = opendir("/proc/self/task")) { while (dirent *e = readdir(d)) if (e->d_name[0] != '.') {
        nth++; char p[96], l[256]; snprintf(p, sizeof p, "/proc/self/task/%s/status", e->d_name);
        FILE *f = fopen(p, "r"); while (f && fgets(l, sizeof l, f)) if (!strncmp(l, "Cpus_allowed_list:", 18)) {
          l[strcspn(l, "\n")] = 0; aff += std::string(l + 19) + ","; }
        if (f) fclose(f); } closedir(d); }
    printf("A7C status=ok median_ms=%.6f p10_ms=%.6f p90_ms=%.6f load_s=%.3f nan=%d threads=%d affinity=%s\n",
           (ts[9] + ts[10]) / 2, ts[2], ts[17], load, nan ? 1 : 0, nth, aff.c_str());
  } catch (const std::exception &e) { printf("A7C status=FAILED %s\n", e.what()); return 1; }
  return 0;
}
