#!/usr/bin/env python3
"""<m>.calib.bin (float32 calibration input, the input the ROS 2 arm feeds every inference, as the ModelBlaster
binaries use their baked io.npz input) and <m>.ref_calib.bin (fp32 PyTorch output on it) for the A7 harness."""
import sys, numpy as np
D = sys.argv[1]
for m in sys.argv[2:]:
    z = np.load(f"{D}/{m}.data.npz")
    z["calib"].astype(np.float32).tofile(f"{D}/{m}.calib.bin"); z["ref_calib"].astype(np.float32).tofile(f"{D}/{m}.ref_calib.bin")
