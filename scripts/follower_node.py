import torch
import numpy as np
import pyarrow as pa
import os
from dora import Node
import genesis as gs

# 仿真环境配置
WIDTH = 640
HEIGHT = 480
MJCF_PATH = "/workspace/mujoco_menagerie-main/trs_so_arm100/scene.xml"
CUP_STL_PATH = "/workspace/Dorobot/slobot/src/slobot/config/assets/cup.stl"
TABLE_H = 0.05
TABLE_W = 0.8
TABLE_D = 0.6

def main():
    node = Node()
    # 使用 GPU 进行物理仿真和渲染
    gs.init(backend=gs.gpu)

    # --- 构建 Genesis 场景 ---
    scene = gs.Scene(
        show_viewer=True,
        viewer_options=gs.options.ViewerOptions(
            res=(800, 600),
            camera_pos=(1.0, 0.0, 0.8),
            camera_lookat=(0.3, 0.0, 0.1),
            camera_fov=45,
            max_FPS=30,
        ),
        renderer=gs.renderers.Rasterizer(),
        sim_options=gs.options.SimOptions(dt=0.01, substeps=2),
    )

    # 添加静态实体
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.Box(size=(TABLE_W, TABLE_D, TABLE_H), pos=(0.3, 0.0, TABLE_H / 2), fixed=True),
        material=gs.materials.Rigid(friction=1.0),
        surface=gs.surfaces.Rough(color=(0.8, 0.6, 0.4)), 
    )

    print(f"FOLLOWER: 加载机械臂模型 -> {MJCF_PATH}")
    robot = scene.add_entity(
        gs.morphs.MJCF(file=MJCF_PATH, pos=(0, 0, TABLE_H), euler=(0, 0, 90)),
    )

    # 添加交互物体 (球体和杯子)
    target_x = 0.35
    offset_y = 0.15
    ball = scene.add_entity(
        gs.morphs.Cylinder(radius=0.02, height=0.06, pos=(target_x, offset_y, 0.21)),
        material=gs.materials.Rigid(rho=1000, friction=1.0),
        surface=gs.surfaces.Rough(color=(1.0, 0.2, 0.2)), 
    )

    cup_pos = (target_x, -offset_y, TABLE_H)
    cup_material = gs.materials.Rigid(rho=1000, friction=1.0)
    
    # 尝试加载自定义 Mesh，如果不存在则退化为圆柱体
    if os.path.exists(CUP_STL_PATH):
        print(f"FOLLOWER: 加载自定义 Mesh -> {cup_pos}")
        cup = scene.add_entity(
            gs.morphs.Mesh(file=CUP_STL_PATH, scale=1.0, pos=cup_pos),
            material=cup_material,
            surface=gs.surfaces.Rough(color=(0.2, 0.2, 0.2)),
        )
    else:
        cup = scene.add_entity(
            gs.morphs.Cylinder(height=0.08, radius=0.04, pos=(target_x, -offset_y, TABLE_H + 0.04)),
            material=cup_material,
            surface=gs.surfaces.Rough(color=(0.2, 0.2, 0.2)),
        )

    cam = scene.add_camera(
        res=(WIDTH, HEIGHT), pos=(0.8, 0.0, 0.7), lookat=(0.3, 0.0, 0.1), fov=52, GUI=False
    )

    scene.build()
    
    dof_lower, dof_upper = robot.get_dofs_limit()
    
    # --- 物理参数 ---
    n_dofs = robot.n_dofs
    # 稍微降低 Kp，避免机械臂像液压机一样把球按进桌子
    kp = np.array([3000, 3000, 2500, 2000, 1500, 1500]) 
    kv = np.array([300,  300,  250,  200,  150,  150])
    
    if len(kp) != n_dofs:
        kp = np.full(n_dofs, 2500)
        kv = np.full(n_dofs, 250)

    robot.set_dofs_kp(kp)
    robot.set_dofs_kv(kv)
    robot.set_dofs_force_range(np.array([-150]*n_dofs), np.array([150]*n_dofs))
    
    print("FOLLOWER: 物理参数已优化 (Anti-Tunneling Mode)")

    current_action = torch.zeros(robot.n_dofs, device="cuda")
    current_action[1] = -0.5 
    current_action[2] = 0.5
    
    current_action = torch.clamp(current_action, min=dof_lower, max=dof_upper)
    robot.control_dofs_position(current_action)
    
    for _ in range(50):
        scene.step()

    print("FOLLOWER: 仿真循环启动")

    for event in node:
        if event["type"] == "INPUT":
            event_id = event["id"]
            
            if event_id == "action_qpos" or event_id == "qpos":
                val = event["value"].to_numpy()
                target_tensor = torch.tensor(val, dtype=torch.float32, device="cuda")
                current_action = torch.clamp(target_tensor, min=dof_lower, max=dof_upper)

            if event_id in ["action_qpos", "qpos", "tick"]:
                robot.control_dofs_position(current_action)
                scene.step()

                try:
                    sim_qpos = robot.get_qpos().cpu().numpy()
                    rgb_image = cam.render(rgb=True)[0]
                    node.send_output("image", pa.array(rgb_image.flatten()))
                    node.send_output("sim_qpos", pa.array(sim_qpos))
                    node.send_output("action_qpos", pa.array(current_action.cpu().numpy()))
                except Exception:
                    pass

if __name__ == "__main__":
    main()