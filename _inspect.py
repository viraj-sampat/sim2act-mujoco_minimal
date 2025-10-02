from sim.gen_dataset import sample_objects, jitter_camera, jitter_light, build_scene, collect_bbox_info, compute_intrinsics
from sim2act.random import rng
import mujoco
import numpy as np

r = rng(0)
objects = sample_objects(r, max_objs=6)
cam_pose = jitter_camera(r, 8.0)
light = jitter_light(r, 0.3)
xml = build_scene(objects, cam_pose, light)
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
cam_pos = data.cam_xpos[0]
cam_rot = data.cam_xmat[0].reshape(3,3)
rot_world_cam = cam_rot.T
K = compute_intrinsics(model, 128)
for geom_id in range(model.ngeom):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    if not name or not name.startswith('obj_'):
        continue
    size = model.geom_size[geom_id]
    xpos = data.geom_xpos[geom_id]
    xmat = data.geom_xmat[geom_id].reshape(3,3)
    # simple corners for debug for first 4
    corners = np.array([
        [0,0,0],
        [0.02,0,0],
        [0,0.02,0],
        [0,0,0.02]
    ])
    world_pts = xpos + corners @ xmat.T
    cam_pts = (rot_world_cam @ (world_pts - cam_pos).T).T
    print(name, 'z', cam_pts[:,2], 'xy', cam_pts[:,0:2])
    proj = K @ cam_pts.T
    proj[:2] /= proj[2:3]
    print('projected', proj[:2].T)
