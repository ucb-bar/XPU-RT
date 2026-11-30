"""a8_extract.py with RoSE int8_fast.patch() (vectorised conv primitives, bit-identical to extract_graph's golden
simulator per RoSE verify_fast_sim.py) so the 200-frame replay runs at a usable speed. Same argv as a8_extract.py."""
import runpy, sys
sys.path.insert(0, "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts")
import int8_fast
int8_fast.patch()
sys.argv = ["a8_extract.py"] + sys.argv[1:]
runpy.run_path("/scratch2/dima/vsros_sweep/a8_recal/scripts/a8_extract.py", run_name="__main__")
