import sys
import mujoco
import mujoco.viewer

if __name__ == "__main__":
    scene_path = sys.argv[1] if len(sys.argv) > 1 else "scenes/scene.xml"
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)
