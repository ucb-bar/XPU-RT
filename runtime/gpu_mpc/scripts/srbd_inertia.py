"""SRBD parameters of the Go1 at the home pose: total mass, CoM in the trunk frame, composite rotational inertia about the
CoM in the trunk frame (MuJoCo mj_crb / subtree quantities). Usage: srbd_inertia.py GO1.xml"""
import sys
import numpy as np
import mujoco
m = mujoco.MjModel.from_xml_path(sys.argv[1]); d = mujoco.MjData(m)
d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
com = d.subtree_com[t]; R = d.xmat[t].reshape(3, 3)
I = np.zeros((3, 3))
for b in range(1, m.nbody):
    Rb = d.ximat[b].reshape(3, 3); Ib = Rb @ np.diag(m.body_inertia[b]) @ Rb.T
    r = d.xipos[b] - com
    I += Ib + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
Ib = R.T @ I @ R
print("mass", m.body_mass.sum(), "com (trunk frame)", R.T @ (com - d.xpos[t]))
print("I xx yy zz xy xz yz", Ib[0, 0], Ib[1, 1], Ib[2, 2], Ib[0, 1], Ib[0, 2], Ib[1, 2])
