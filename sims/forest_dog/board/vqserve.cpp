// vqserve: persistent QNN HTP inference server for the forest_dog board-in-the-loop run (VENTUNO Q, QAIRT 2.45, v75).
// Built from vqrun.cpp (same backend / power / context setup). Loads every context binary once, then serves requests
// over stdin/stdout so one SSH session carries the whole episode.
//
//   vqserve [--perf burst|high|default] NAME=CTX.bin [NAME=CTX.bin ...]
//
// Startup: one text line per model on stdout,
//   "MODEL <idx> <name> in <n> <name>:<d0>x<d1>.. ... out <m> <name>:<dims> ..."   then "READY\n".
// Request  (binary, little endian): u32 magic 0x32525156 'VQR2', u32 request id, u32 model (0xFFFFFFFF = ping), u32 flags
//          (bit 0: last request of its group), then for each graph input its elements as fp16 in graph order.
// GROUPS: requests are held until the group's last one has arrived, then all are dispatched at once, so the link's
// transfer time never delays one model of a group behind another (as on a robot, where the frame is there for all).
// Response: u32 magic, u32 request id, u32 status (0 ok), f32 exec_ms (graphExecute), f64 t_start_ms, f64 t_end_ms
//          (board CLOCK_MONOTONIC around graphExecute), then for each graph output its elements as fp16.
// CONCURRENT: one worker thread per model; requests for different models execute at the same time (their graphExecute
// calls overlap on the HTP), responses come back in completion order (match them by request id). At most one request
// per model is expected in flight; more queue behind it.
// Graph inputs / outputs must be fp32 (the contexts are built with --preserve_io_datatype).
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
#define CHK(x, msg) do { Qnn_ErrorHandle_t _e = (x); if (_e != QNN_SUCCESS) { fprintf(stderr, "ERR %s: %lu\n", msg, (unsigned long)_e); exit(2); } } while (0)

static size_t numel(const Qnn_Tensor_t& t) { size_t n = 1; for (uint32_t i = 0; i < t.v1.rank; i++) n *= t.v1.dimensions[i]; return n; }
static Qnn_Tensor_t clone(const Qnn_Tensor_t& s) {
  Qnn_Tensor_t t = s;
  t.v1.dimensions = new uint32_t[s.v1.rank];
  memcpy(t.v1.dimensions, s.v1.dimensions, s.v1.rank * sizeof(uint32_t));
  if (t.version == QNN_TENSOR_VERSION_2) { t.v2.isDynamicDimensions = nullptr; t.v2.sparseParams = QNN_SPARSE_PARAMS_INIT; }
  return t;
}
static bool rd(void* p, size_t n) { char* c = (char*)p; while (n) { ssize_t k = read(0, c, n); if (k <= 0) return false; c += k; n -= k; } return true; }
static void wr(const void* p, size_t n) { const char* c = (const char*)p; while (n) { ssize_t k = write(1, c, n); if (k <= 0) exit(3); c += k; n -= k; } }

struct Model {
  std::string name; Qnn_ContextHandle_t ctx; Qnn_GraphHandle_t g;
  std::vector<Qnn_Tensor_t> ins, outs; std::vector<float*> ib, ob;
};

int main(int argc, char** argv) {
  std::string perf = "burst"; std::vector<std::pair<std::string, std::string>> specs;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--perf") { perf = argv[++i]; continue; }
    auto p = a.find('='); if (p == std::string::npos) { fprintf(stderr, "bad arg %s\n", a.c_str()); return 1; }
    specs.push_back({a.substr(0, p), a.substr(p + 1)});
  }
  void* hb = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL); if (!hb) { fprintf(stderr, "%s\n", dlerror()); return 2; }
  void* hs = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL); if (!hs) { fprintf(stderr, "%s\n", dlerror()); return 2; }
  auto getp = (Qnn_ErrorHandle_t(*)(const QnnInterface_t***, uint32_t*))dlsym(hb, "QnnInterface_getProviders");
  auto gets = (Qnn_ErrorHandle_t(*)(const QnnSystemInterface_t***, uint32_t*))dlsym(hs, "QnnSystemInterface_getProviders");
  const QnnInterface_t** pl; uint32_t np; CHK(getp(&pl, &np), "getProviders");
  QNN_INTERFACE_VER_TYPE q = pl[0]->QNN_INTERFACE_VER_NAME;
  const QnnSystemInterface_t** sl; uint32_t ns; CHK(gets(&sl, &ns), "sys getProviders");
  QNN_SYSTEM_INTERFACE_VER_TYPE sq = sl[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  Qnn_BackendHandle_t bk; CHK(q.backendCreate(nullptr, nullptr, &bk), "backendCreate");
  Qnn_DeviceHandle_t dev = nullptr;
  if (q.deviceCreate) { if (q.deviceCreate(nullptr, nullptr, &dev) != QNN_SUCCESS) dev = nullptr; }
  if (perf != "default") {   // identical to vqrun: DCVS off, max (burst) or turbo corners, 40 us sleep latency, RPC polling
    QnnDevice_Infrastructure_t inf = nullptr; CHK(q.deviceGetInfrastructure(&inf), "getInfrastructure");
    auto& pf = ((QnnHtpDevice_Infrastructure_t*)inf)->perfInfra; uint32_t pcid = 0;
    CHK(pf.createPowerConfigId(0, 0, &pcid), "createPowerConfigId");
    QnnHtpPerfInfrastructure_PowerConfig_t c = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    c.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    auto& d = c.dcvsV3Config;
    d.contextId = pcid; d.setDcvsEnable = 1; d.dcvsEnable = 0;
    d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    d.setSleepLatency = 1; d.sleepLatency = 40; d.setSleepDisable = 1; d.sleepDisable = 1;
    d.setBusParams = 1; d.setCoreParams = 1;
    auto vc = perf == "burst" ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_TURBO;
    d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax = vc;
    d.coreVoltageCornerMin = d.coreVoltageCornerTarget = d.coreVoltageCornerMax = vc;
    QnnHtpPerfInfrastructure_PowerConfig_t r = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    r.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY; r.rpcControlLatencyConfig = 100;
    QnnHtpPerfInfrastructure_PowerConfig_t p = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    p.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME; p.rpcPollingTimeConfig = 9999;
    const QnnHtpPerfInfrastructure_PowerConfig_t* cs[] = {&c, &r, &p, nullptr};
    CHK(pf.setPowerConfig(pcid, cs), "setPowerConfig");
  }
  std::vector<Model> M;
  for (auto& s : specs) {
    std::ifstream f(s.second, std::ios::binary); if (!f) { fprintf(stderr, "cannot read %s\n", s.second.c_str()); return 2; }
    std::vector<char> bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    QnnSystemContext_Handle_t sc; CHK(sq.systemContextCreate(&sc), "sysctx");
    const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
    CHK(sq.systemContextGetBinaryInfo(sc, bin.data(), bin.size(), &bi, &bis), "getBinaryInfo");
    QnnSystemContext_GraphInfo_t* gs = bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 ? bi->contextBinaryInfoV1.graphs
                                     : bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 ? bi->contextBinaryInfoV2.graphs
                                     : bi->contextBinaryInfoV3.graphs;
    auto& g0 = gs[0].graphInfoV1;
    Model m; m.name = s.first;
    for (uint32_t i = 0; i < g0.numGraphInputs; i++) m.ins.push_back(clone(g0.graphInputs[i]));
    for (uint32_t i = 0; i < g0.numGraphOutputs; i++) m.outs.push_back(clone(g0.graphOutputs[i]));
    std::string gname = g0.graphName;
    CHK(q.contextCreateFromBinary(bk, dev, nullptr, bin.data(), bin.size(), &m.ctx, nullptr), "contextCreateFromBinary");
    CHK(q.graphRetrieve(m.ctx, gname.c_str(), &m.g), "graphRetrieve");
    for (auto* v : {&m.ins, &m.outs})
      for (auto& t : *v) {
        if (t.v1.dataType != QNN_DATATYPE_FLOAT_32) { fprintf(stderr, "%s: tensor %s is not fp32 (0x%x)\n", m.name.c_str(), t.v1.name, t.v1.dataType); return 2; }
        float* b = (float*)calloc(numel(t), 4);
        t.v1.memType = QNN_TENSORMEMTYPE_RAW; t.v1.clientBuf.data = b; t.v1.clientBuf.dataSize = numel(t) * 4;
        (v == &m.ins ? m.ib : m.ob).push_back(b);
      }
    CHK(q.graphExecute(m.g, m.ins.data(), m.ins.size(), m.outs.data(), m.outs.size(), nullptr, nullptr), "warmup");
    M.push_back(m);
  }
  for (size_t k = 0; k < M.size(); k++) {
    std::string l = "MODEL " + std::to_string(k) + " " + M[k].name;
    for (auto* v : {&M[k].ins, &M[k].outs}) {
      l += (v == &M[k].ins ? " in " : " out ") + std::to_string(v->size());
      for (auto& t : *v) {
        l += std::string(" ") + t.v1.name + ":";
        for (uint32_t i = 0; i < t.v1.rank; i++) l += (i ? "x" : "") + std::to_string(t.v1.dimensions[i]);
      }
    }
    l += "\n"; wr(l.data(), l.size());
  }
  wr("READY\n", 6);
  std::mutex wmu;     // one response written at a time
  struct Req { uint32_t id; std::vector<std::vector<__fp16>> in; };
  struct Q { std::mutex mu; std::condition_variable cv; std::deque<Req> d; bool stop = false; };
  std::vector<Q> qs(M.size());
  std::vector<std::thread> th;
  for (size_t k = 0; k < M.size(); k++)
    th.emplace_back([&, k]() {
      Model& m = M[k];
      for (;;) {
        Req r;
        { std::unique_lock<std::mutex> l(qs[k].mu); qs[k].cv.wait(l, [&] { return qs[k].stop || !qs[k].d.empty(); });
          if (qs[k].d.empty()) return; r = std::move(qs[k].d.front()); qs[k].d.pop_front(); }
        for (size_t j = 0; j < m.ins.size(); j++) { size_t n = numel(m.ins[j]); for (size_t e = 0; e < n; e++) m.ib[j][e] = (float)r.in[j][e]; }
        double t1 = now_ms();
        Qnn_ErrorHandle_t e = q.graphExecute(m.g, m.ins.data(), m.ins.size(), m.outs.data(), m.outs.size(), nullptr, nullptr);
        double t2 = now_ms();
        uint32_t status = e == QNN_SUCCESS ? 0 : (uint32_t)e;
        if (status) fprintf(stderr, "graphExecute %s: %lu\n", m.name.c_str(), (unsigned long)e);
        std::vector<std::vector<__fp16>> oh(m.outs.size());
        for (size_t j = 0; j < m.outs.size(); j++) { size_t n = numel(m.outs[j]); oh[j].resize(n); for (size_t x = 0; x < n; x++) oh[j][x] = (__fp16)m.ob[j][x]; }
        float ex = (float)(t2 - t1);
        std::lock_guard<std::mutex> l(wmu);
        uint32_t h3[3] = {0x32525156u, r.id, status}; wr(h3, 12); wr(&ex, 4); wr(&t1, 8); wr(&t2, 8);
        for (auto& o : oh) wr(o.data(), o.size() * 2);
      }
    });
  std::vector<std::pair<uint32_t, Req>> held;
  for (;;) {
    uint32_t hdr[4]; if (!rd(hdr, 16)) break;
    if (hdr[0] != 0x32525156u) { fprintf(stderr, "bad magic\n"); return 3; }
    if (hdr[2] == 0xFFFFFFFFu) { std::lock_guard<std::mutex> l(wmu); uint32_t h3[3] = {hdr[0], hdr[1], 0}; float ex = 0; double t = now_ms();
      wr(h3, 12); wr(&ex, 4); wr(&t, 8); wr(&t, 8); continue; }
    if (hdr[2] >= M.size()) { fprintf(stderr, "bad model %u\n", hdr[2]); return 3; }
    { Req r; r.id = hdr[1]; Model& m = M[hdr[2]];
      for (size_t j = 0; j < m.ins.size(); j++) { r.in.emplace_back(numel(m.ins[j])); if (!rd(r.in.back().data(), r.in.back().size() * 2)) goto done; }
      held.emplace_back(hdr[2], std::move(r)); }
    if (hdr[3] & 1u) {      // group complete: dispatch every held request together
      for (auto& h : held) { { std::lock_guard<std::mutex> l(qs[h.first].mu); qs[h.first].d.push_back(std::move(h.second)); } qs[h.first].cv.notify_one(); }
      held.clear();
    }
  }
done:
  for (auto& x : qs) { { std::lock_guard<std::mutex> l(x.mu); x.stop = true; } x.cv.notify_all(); }
  for (auto& t : th) t.join();
  for (auto& m : M) q.contextFree(m.ctx, nullptr);
  if (dev && q.deviceFree) q.deviceFree(dev);
  q.backendFree(bk);
  return 0;
}
