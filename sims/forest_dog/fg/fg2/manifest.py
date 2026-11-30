"""results/md5_v2.txt: md5 of every forest_ground_v2 code file and per-trail cache (layout JSON, colliders, rasters,
trunk samples), plus per-trail clearance / collider statistics (results/trails_v2.tsv)."""
import glob, hashlib, json, os
import numpy as np
from .common import CACHE, FG_ROOT

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
code = sorted(glob.glob(os.path.join(FG_ROOT, "code", "fg2", "*.py")) + [os.path.join(FG_ROOT, "code", f) for f in
              ("fgcl.py", "make_fgcl.py", "people_f2.py", "avoid.py", "planner.py", "meshcoll.py", "geo_dog.py")])
with open(os.path.join(FG_ROOT, "results", "md5_v2.txt"), "w") as f:
    f.write("# forest_ground_v2 md5 manifest\n## code\n")
    for p in code:
        f.write(f"{md5(p)}  {p}\n")
    f.write("## caches (per trail)\n")
    for d in ("layouts_v2", "colliders_v2", "raster_v2", "trunk_v2"):
        for p in sorted(glob.glob(os.path.join(CACHE, d, "*"))):
            f.write(f"{md5(p)}  {p}\n")
    f.write(f"## meshes (rendered samples, C167)\n{md5(os.path.join(CACHE, 'meshes_md5.txt'))}  {os.path.join(CACHE, 'meshes_md5.txt')}\n")
rows = ["seed\tsplit\tlen_m\tn_moved\tn_removed\tmoved_kinds\tmax_move_m\tmin_corridor_dist_m\tcoll_objs\tcoll_tris\tfit_p95_med_m\tfit_max_m"]
for p in sorted(glob.glob(os.path.join(CACHE, "layouts_v2", "*.json"))):
    L = json.load(open(p)); g = L["ground_v2"]
    cp = os.path.join(CACHE, "colliders_v2", os.path.basename(p).replace(".json", ".npz"))
    if os.path.exists(cp):
        B = np.load(cp); fit = B["fit"]; no, nt = len(B["obj_i"]), len(B["faces"]); fm, fx = float(np.median(fit[:, 1])), float(fit[:, 2].max())
    else:
        no = nt = 0; fm = fx = float("nan")
    kinds = {}
    for m in g["moves"]:
        kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
    rows.append(f"{L['seed']}\t{L['split']}\t{L['trail']['s'][-1]:.1f}\t{g['n_moved']}\t{g['n_removed']}\t{json.dumps(kinds)}\t"
                f"{max([m['moved_m'] for m in g['moves']] or [0]):.2f}\t{g['min_corridor_dist']}\t{no}\t{nt}\t{fm:.3f}\t{fx:.3f}")
open(os.path.join(FG_ROOT, "results", "trails_v2.tsv"), "w").write("\n".join(rows) + "\n")
print("wrote md5_v2.txt and trails_v2.tsv")
