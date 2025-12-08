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

# 关闭命令行输出
os.environ["GENESIS_DISABLE_CLI_FPS"] = "1"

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
    cylinder = scene.add_entity(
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

    # 保存初始状态
    init_robot_qpos = torch.zeros(robot.n_dofs, device="cuda")
    init_robot_qpos[1] = -0.5 
    init_robot_qpos[2] = 0.5
    init_robot_qpos = torch.clamp(init_robot_qpos, min=dof_lower, max=dof_upper)
    
    init_ball_pos = (target_x, offset_y, 0.21)
    init_cup_pos = cup_pos
    # 初始旋转：单位四元数 (w, x, y, z) = (1, 0, 0, 0) 表示无旋转（垂直方向）
    init_rot_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    current_action = init_robot_qpos.clone()
    robot.control_dofs_position(current_action)
    
    for _ in range(50):
        scene.step()

    print("FOLLOWER: 仿真循环启动")
    
    def reset_simulation():
        """重置整个仿真环境到初始状态"""
        print("FOLLOWER: 重置仿真环境...")
        
        # 重置机械臂位置到初始角度
        reset_qpos = init_robot_qpos.clone()
        reset_qpos = torch.clamp(reset_qpos, min=dof_lower, max=dof_upper)
        # 先直接设置位置（立即重置）
        robot.set_qpos(reset_qpos)
        # 然后设置控制目标（让机械臂平滑回到初始位置）
        robot.control_dofs_position(reset_qpos)
        reset_action = reset_qpos.clone()
        
        # 重置圆柱体和杯子位置（如果 API 支持）
        # 关键：需要同时重置位置、旋转、线速度、角速度，确保物体像初始状态一样垂直下落
        try:
            zero_vel = torch.zeros(3, dtype=torch.float32, device="cuda")
            zero_ang_vel = torch.zeros(3, dtype=torch.float32, device="cuda")
            
            # 重置圆柱体
            # 设置旋转（单位四元数表示无旋转，垂直方向）
            cylinder.set_quat(init_rot_quat)
            # 尝试 tensor 格式
            init_ball_pos_tensor = torch.tensor(init_ball_pos, dtype=torch.float32, device="cuda")
            cylinder.set_pos(init_ball_pos_tensor)
            
            # 重置杯子
            cup.set_quat(init_rot_quat)
            init_cup_pos_tensor = torch.tensor(init_cup_pos, dtype=torch.float32, device="cuda")
            cup.set_pos(init_cup_pos_tensor)
                
        except Exception as e:
            print(f"FOLLOWER: 重置物体时发生异常: {e}")
            import traceback
            traceback.print_exc()
        
        # 运行几步让物理稳定
        for _ in range(20):
            scene.step()
        
        print("FOLLOWER: 环境重置完成，机械臂已回到初始角度")
        return reset_action

    for event in node:
        if event["type"] == "INPUT":
            event_id = event["id"]
            
            # 处理重置信号
            if event_id == "reset":
                print("FOLLOWER: 收到重置信号")
                current_action = reset_simulation()
                # 重置后继续执行后续步骤，所以不在这里 return
            
            if event_id == "action_qpos" or event_id == "qpos":
                val = event["value"].to_numpy()
                target_tensor = torch.tensor(val, dtype=torch.float32, device="cuda")
                current_action = torch.clamp(target_tensor, min=dof_lower, max=dof_upper)

            if event_id in ["action_qpos", "qpos", "tick", "reset"]:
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