#!/usr/bin/env python3
"""Rebuild a ModelBlaster K1 profile (results.csv + profile_k1.csv) from an arbiter job log, i.e. from the board stdout
that k1_runner re-emits between MODELBLASTER_RAW_K1_BEGIN/END, with k1_runner's own report_run (no board access).
  profile_from_log.py <log> <mb_root> --io .. --quant .. --profile-csv .. --model-name .. --gen-dir .. --cpu .. \
      [--profile-cores ..] [--profile-hw-name ..] --profile-out-root .. --profile-backend rvv_x60"""
import argparse, re, sys
ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("mb")
for a in ("io", "quant", "profile-csv", "model-name", "gen-dir", "cpu", "profile-cores", "profile-hw-name",
          "profile-out-root", "profile-backend"):
    ap.add_argument("--" + a, default=None)
a = ap.parse_args()
sys.path.insert(0, a.mb + "/src"); sys.path.insert(0, a.mb)
from modelblaster.validation import k1_runner as K
txt = open(a.log, errors="replace").read()
m = re.search(r"=== MODELBLASTER_RAW_K1_BEGIN ===\n(.*?)=== MODELBLASTER_RAW_K1_END ===", txt, re.S)
if not m:
    sys.exit("no raw K1 block in " + a.log)
out = m.group(1)
cfg = K.board_config.resolve()
ia = K.IREEProfileArgs(profile_out_root=a.profile_out_root, profile_source=cfg.name, profile_cpu=cfg.profile_cpu,
                       profile_cores=a.profile_cores if a.profile_cores is not None else (a.cpu or "0"),
                       profile_clock_mhz=cfg.clock_mhz, quant=a.quant, gen_dir=a.gen_dir)
ok = K.report_run(out, models=None, io_path=a.io, quant=a.quant, atol=None, rtol=None, profile_csv=a.profile_csv,
                  iree_args=ia, backend_tag=a.profile_hw_name or a.profile_backend, repo_root=a.mb, model_name=a.model_name)
sys.exit(0 if ok else 1)
