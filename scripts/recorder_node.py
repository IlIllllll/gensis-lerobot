import numpy as np
import shutil
import os
import time
from pathlib import Path
from dora import Node
from lerobot.datasets.lerobot_dataset import LeRobotDataset

class LeRobotRecorder:
    def __init__(self, root="/workspace/Dorobot/data", repo_id="slobot/dora_collection_01"):
        """
        初始化录制器。
        root: 数据集存储根目录 (默认为项目下的 data 目录)
        """
        self.root = Path(root).resolve()
        self.repo_id = repo_id
        self.fps = 30
        self.task = "teleoperation"
        self.frame_count = 0

        # 定义 LeRobot 数据集特征结构
        features = {
            "observation.images.phone": {
                "dtype": "video",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (6,),
                "names": ["motor_axis"],
            },
            "action": {
                "dtype": "float32",
                "shape": (6,),
                "names": ["motor_axis"],
            },
        }

        # 数据集加载逻辑：
        # 如果目录存在，尝试加载并追加数据；否则创建新数据集。
        if self.root.exists():
            print(f"RECORDER: 检测到已有数据: {self.root}")
            print(f"RECORDER: 准备追加新 Episode...")
            try:
                self.dataset = LeRobotDataset(self.repo_id, root=self.root)
            except Exception as e:
                print(f"RECORDER: 加载失败 ({e})，正在重新初始化...")
                self.dataset = LeRobotDataset.create(
                    repo_id=self.repo_id,
                    fps=self.fps,
                    root=self.root,
                    robot_type="slobot",
                    features=features,
                    use_videos=True, 
                )
        else:
            print(f"RECORDER: 初始化新数据集: {self.root}")
            self.dataset = LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=self.fps,
                root=self.root,
                robot_type="slobot",
                features=features,
                use_videos=True, 
            )

    def add_frame(self, image, state, action):
        frame = {
            "observation.images.phone": image,
            "observation.state": state,
            "action": action,
        }
        self.dataset.add_frame(frame, self.task)
        self.frame_count += 1

    def save(self):
        if self.frame_count == 0:
            print("RECORDER: 无数据，跳过保存。")
            return
        
        print(f"RECORDER: 正在将 {self.frame_count} 帧写入磁盘...")
        self.dataset.save_episode()
        print(f"RECORDER: 保存完成 (总 Episode 数: {self.dataset.num_episodes})")
        print(f"RECORDER: 存储路径 -> {self.root}")
        self.frame_count = 0

def main():
    node = Node()
    recorder = LeRobotRecorder(repo_id="slobot/dora_collection_01")
    buffer = {}
    is_recording = False

    print("RECORDER: 等待数据流...")

    for event in node:
        if event["type"] == "INPUT":
            key = event["id"]
            value = event["value"].to_numpy()

            if key == "recorder_action":
                action_value = int(np.ravel(value)[0])
                if action_value == 1:
                    if not is_recording:
                        is_recording = True
                        buffer = {}
                        print("RECORDER: 开始录制 ...")
                    else:
                        print("RECORDER: 已在录制中，忽略开始信号。")
                elif action_value == 2:
                    if is_recording:
                        print("RECORDER: 停止录制，保存当前 Episode ...")
                        recorder.save()
                        is_recording = False
                        buffer = {}
                    else:
                        print("RECORDER: 未在录制状态，忽略停止信号。")
                continue

            # 数据缓冲：等待同一帧的所有数据（图像、状态、动作）到齐
            if key == "image":
                buffer["image"] = value.reshape((480, 640, 3)).astype(np.uint8)
            elif key == "sim_qpos":
                buffer["state"] = value
            elif key == "action_qpos":
                buffer["action"] = value

            # 当三个数据源都就绪时，写入一帧
            if "image" in buffer and "state" in buffer and "action" in buffer:
                if is_recording:
                    recorder.add_frame(buffer["image"], buffer["state"], buffer["action"])
                buffer = {}

        # 收到停止信号 (Ctrl+C) 时触发保存
        elif event["type"] == "STOP":
            print("RECORDER: 收到停止信号...")
            if is_recording:
                recorder.save()
                is_recording = False
            break

if __name__ == "__main__":
    main()
