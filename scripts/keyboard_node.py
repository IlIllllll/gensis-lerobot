import numpy as np
import pyarrow as pa
import genesis as gs
import torch
from dora import Node
from pynput import keyboard
import time

# --- 1. 配置部分 ---
MJCF_PATH = "/workspace/mujoco_menagerie-main/trs_so_arm100/scene.xml"

# 步长设置
POS_STEP = 0.002    # 移动步长
ROT_STEP = 0.05     # 旋转步长
GRIPPER_STEP = 0.1  # 夹爪速度

# 关节物理限制 [Min, Max]
# 对应: [Waist, Shoulder, Elbow, Wrist_Pitch, Wrist_Roll, Gripper]
JOINT_LIMITS = [
    [-2.1, 2.1],   
    [-3.1, 0.0],   
    [-0.0, 3.1],   
    [-1.4, 1.475], 
    [-1.57, 3.1],  
    [-0.15, 1.5]   
]

# 机械臂本体的自由度数量 (不包含夹爪)
# SO_ARM100 是 6 轴机械臂，其中前 5 个轴负责位姿，第 6 个是夹爪
ARM_DOF = 5 

# --- 2. 安全按键映射 ---
KEY_MAPPING = {
    # 平面移动 (X/Y)
    keyboard.Key.up:    {'axis': 'x', 'dir': 1},   
    keyboard.Key.down:  {'axis': 'x', 'dir': -1},  
    keyboard.Key.left:  {'axis': 'y', 'dir': 1},   
    keyboard.Key.right: {'axis': 'y', 'dir': -1},  
    
    # 高度控制 (Z)
    'q': {'axis': 'z', 'dir': 1},   
    'e': {'axis': 'z', 'dir': -1},  
    
    # 腕部旋转 (Roll)
    'n': {'axis': 'roll', 'dir': 1}, 
    'm': {'axis': 'roll', 'dir': -1},
    
    # 夹爪 (Gripper)
    'u': {'axis': 'gripper', 'dir': -1}, # 闭合
    'j': {'axis': 'gripper', 'dir': 1},  # 张开
    
    # 复位
    '0': {'axis': 'reset', 'dir': 0}
}

def euler_to_quat(roll, pitch, yaw):
    cx = np.cos(roll * 0.5); sx = np.sin(roll * 0.5)
    cy = np.cos(pitch * 0.5); sy = np.sin(pitch * 0.5)
    cz = np.cos(yaw * 0.5); sz = np.sin(yaw * 0.5)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return np.array([w, x, y, z], dtype=np.float32)

class KeyboardController:
    def __init__(self):
        gs.init(backend=gs.cpu)
        self.scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=0.01))
        
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file=MJCF_PATH, pos=(0, 0, 0.05), euler=(0, 0, 90))
        )
        self.scene.build()
        
        # 初始目标位置
        self.init_pos = np.array([0.35, 0.0, 0.25]) 
        self.init_euler = np.array([0.0, 0.0, 0.0]) 
        self.init_gripper = 0.0
        
        self.target_pos = self.init_pos.copy()
        self.target_euler = self.init_euler.copy()
        self.gripper_pos = self.init_gripper
        
        self.last_valid_qpos = None
        
        self.pressed_keys = set()
        self.recorder_action_queue = []
        self.reset_queue = []  # 重置信号队列
        self.delete_queue = []  # 删除信号队列
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.start()
        
        self._solve_ik_and_update(init=True)

    def on_press(self, key):
        try: k = key.char.lower()
        except AttributeError: k = key
        was_pressed = k in self.pressed_keys
        self.pressed_keys.add(k)

        # 数字键 1/2 控制录制，仅在按下瞬间触发
        if not was_pressed and isinstance(k, str) and k in ("1", "2"):
            self.recorder_action_queue.append(int(k))
        
        # 数字键 0 触发重置信号，仅在按下瞬间触发
        if not was_pressed and isinstance(k, str) and k == "0":
            self.reset_queue.append(1)  # 发送重置信号
            self.reset_to_initial()  # 重置键盘控制器到初始状态
            print("[KEYBOARD] 重置信号已触发")
        
        # 数字键 3 触发删除信号，仅在按下瞬间触发
        if not was_pressed and isinstance(k, str) and k == "3":
            self.delete_queue.append(1)  # 发送删除信号
            print("[KEYBOARD] 删除信号已触发")

    def on_release(self, key):
        try: k = key.char.lower()
        except AttributeError: k = key
        if k in self.pressed_keys:
            self.pressed_keys.remove(k)

    def consume_recorder_actions(self):
        if not self.recorder_action_queue:
            return []
        actions = self.recorder_action_queue
        self.recorder_action_queue = []
        return actions
    
    def consume_reset_actions(self):
        if not self.reset_queue:
            return []
        resets = self.reset_queue
        self.reset_queue = []
        return resets
    
    def consume_delete_actions(self):
        if not self.delete_queue:
            return []
        deletes = self.delete_queue
        self.delete_queue = []
        return deletes
    
    def reset_to_initial(self):
        """重置键盘控制器到初始状态"""
        self.target_pos = self.init_pos.copy()
        self.target_euler = self.init_euler.copy()
        self.gripper_pos = self.init_gripper
        # 重新计算初始 qpos
        time.sleep(2)
        self._solve_ik_and_update(init=True)
        print("[KEYBOARD] 键盘控制器已重置到初始状态")

    def _solve_ik_and_update(self, init=False):
        """
        核心 IK 逻辑 (修复版):
        只取 IK 算出的前 5 个关节，第 6 个关节直接使用手动控制的 gripper_pos。
        """
        target_quat = euler_to_quat(*self.target_euler)
        
        try:
            q = self.robot.inverse_kinematics(
                link=self.robot.links[-1], 
                pos=self.target_pos, 
                quat=target_quat
            )
            
            if q is not None:
                if isinstance(q, torch.Tensor):
                    q_np = q.cpu().numpy().flatten()
                else:
                    q_np = q
                
                # --- 关键修改开始 ---
                # 1. 截取前 5 个关节 (Arm DoFs)
                # 无论 IK 返回多少个，我们只信前 5 个
                if len(q_np) >= ARM_DOF:
                    q_arm = q_np[:ARM_DOF]
                else:
                    return False # 数据异常
                
                # 2. 拼接手动控制的夹爪值
                # 这样夹爪完全听键盘的，不受 IK 影响
                q_full = np.concatenate([q_arm, [self.gripper_pos]])
                # --- 关键修改结束 ---
                
                # 同步影子机器人状态
                self.robot.set_qpos(torch.from_numpy(q_full).float())
                
                self.last_valid_qpos = q_full.astype(np.float32)
                return True
            else:
                return False

        except Exception:
            return False

    def get_action(self):
        if not self.pressed_keys:
            return self.last_valid_qpos

        backup_pos = self.target_pos.copy()
        backup_euler = self.target_euler.copy()
        backup_gripper = self.gripper_pos
        
        moved = False

        for k in list(self.pressed_keys):
            if k in KEY_MAPPING:
                action = KEY_MAPPING[k]
                axis = action['axis']
                direction = action['dir']
                
                if axis == 'x': self.target_pos[0] += POS_STEP * direction; moved = True
                elif axis == 'y': self.target_pos[1] += POS_STEP * direction; moved = True
                elif axis == 'z': self.target_pos[2] += POS_STEP * direction; moved = True
                elif axis == 'roll': self.target_euler[0] += ROT_STEP * direction; moved = True
                elif axis == 'gripper': self.gripper_pos += GRIPPER_STEP * direction; moved = True
                elif axis == 'reset': 
                    # 重置信号已在 on_press 中处理，这里不需要做任何操作
                    # 保持当前状态，不更新 qpos
                    pass

        if not moved:
            return self.last_valid_qpos

        # Clamping
        self.target_pos[0] = np.clip(self.target_pos[0], 0.15, 0.55)
        self.target_pos[1] = np.clip(self.target_pos[1], -0.40, 0.40)
        self.target_pos[2] = np.clip(self.target_pos[2], 0.05, 0.55)
        self.gripper_pos = np.clip(self.gripper_pos, JOINT_LIMITS[-1][0], JOINT_LIMITS[-1][1])

        ik_success = self._solve_ik_and_update()
        
        if ik_success:
            print(f"\r[CMD] Pos: {self.target_pos.round(3)} | Grip: {self.gripper_pos:.2f}", end="")
            return self.last_valid_qpos
        else:
            self.target_pos = backup_pos
            self.target_euler = backup_euler
            self.gripper_pos = backup_gripper
            return self.last_valid_qpos

def main():
    node = Node()
    controller = KeyboardController()
    
    print("------------------------------------------------")
    print(" 🎮 Keyboard Teleop (Fix: Independent Gripper) ")
    print("------------------------------------------------")
    print("  [↑/↓] 前后 (X轴)")
    print("  [←/→] 左右 (Y轴)")
    print("  [Q/E] 升降 (Z轴)")
    print("  [N/M] 旋转 (Roll)")
    print("  [U/J] 夹爪 (Grip) - 独立控制")
    print("  [1/2] 开始录制/结束录制")
    print("  [ 0 ] 复位")
    print("  [ 3 ] 删除当前/上一次录制")
    print("------------------------------------------------")
    
    if controller.last_valid_qpos is not None:
         node.send_output("qpos", pa.array(controller.last_valid_qpos))

    for event in node:
        if event["type"] == "INPUT" and event["id"] == "tick":
            # 先检查是否有重置信号，如果有则先处理重置
            reset_count = len(controller.consume_reset_actions())
            if reset_count > 0:
                print(f"[KEYBOARD] 发送重置信号 (count: {reset_count})")
                for _ in range(reset_count):
                    node.send_output("reset", pa.array([1], type=pa.int64()))
                # 重置后立即发送新的初始 qpos（reset_to_initial 已经更新了 last_valid_qpos）
                if controller.last_valid_qpos is not None:
                    node.send_output("qpos", pa.array(controller.last_valid_qpos))
                    print(f"[KEYBOARD] 已发送重置后的初始 qpos: {controller.last_valid_qpos}")
            
            # 正常获取并发送 qpos（如果已经重置，会返回重置后的 qpos）
            qpos = controller.get_action()
            if qpos is not None:
                node.send_output("qpos", pa.array(qpos))
            for action in controller.consume_recorder_actions():
                node.send_output("recorder_action", pa.array([action], type=pa.int64()))
            
            # 检查是否有删除信号
            delete_count = len(controller.consume_delete_actions())
            if delete_count > 0:
                print(f"[KEYBOARD] 发送删除信号 (count: {delete_count})")
                for _ in range(delete_count):
                    node.send_output("delete_action", pa.array([1], type=pa.int64()))

if __name__ == "__main__":
    main()
