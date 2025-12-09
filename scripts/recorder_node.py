import numpy as np
import shutil
import os
import time
import json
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
        self.features = {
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
        self.init_dataset()

    def init_dataset(self):
        """初始化或重新加载数据集"""
        if self.root.exists():
            data_dir = self.root / "data/chunk-000"
            # 检查 data 目录是否存在，并且是否包含至少一个文件
            if not data_dir.exists() or not any(data_dir.iterdir()):
                print(f"RECORDER: 目录 {self.root} 缺少 'data' 文件夹或 'data' 为空，将被清理")
                shutil.rmtree(self.root)

        if self.root.exists():
            print(f"RECORDER: 检测到已有数据: {self.root}")
            print(f"RECORDER: 准备加载数据集...")
            try:
                self.dataset = LeRobotDataset(self.repo_id, root=self.root)
                print(f"RECORDER: 加载成功 (Total Episodes: {self.dataset.num_episodes})")
            except Exception as e:
                print(f"RECORDER: 加载失败 ({e})")
                # 如果加载失败，不尝试自动重建，避免 FileExistsError
                # 但如果目录为空或者不包含关键元数据，可能可以尝试重建，这里简单处理：
                if not any(self.root.iterdir()):
                     print("RECORDER: 目录为空，尝试初始化新数据集...")
                     self.dataset = LeRobotDataset.create(
                        repo_id=self.repo_id,
                        fps=self.fps,
                        root=self.root,
                        robot_type="slobot",
                        features=self.features,
                        use_videos=True, 
                    )
                else:
                    print("RECORDER: 请手动检查数据完整性或清理目录。")
        else:
            print(f"RECORDER: 初始化新数据集: {self.root}")
            self.dataset = LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=self.fps,
                root=self.root,
                robot_type="slobot",
                features=self.features,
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
    
    def clear_buffer(self):
        """清空当前正在录制的buffer（未保存的数据）"""
        if self.dataset.episode_buffer is not None:
            self.dataset.clear_episode_buffer()
            self.frame_count = 0
            print("RECORDER: 已清空当前录制buffer")
        else:
            print("RECORDER: 没有正在录制的buffer需要清空")
    
    def delete_last_episode(self):
        """删除最后一个已保存的episode"""
        if self.dataset.meta.total_episodes == 0:
            print("RECORDER: 没有已保存的episode可以删除")
            return
        
        last_episode_index = self.dataset.meta.total_episodes - 1
        
        # 获取episode信息
        if last_episode_index not in self.dataset.meta.episodes:
            print(f"RECORDER: Episode {last_episode_index} 不在metadata中，可能已被删除")
            return
        
        episode_info = self.dataset.meta.episodes[last_episode_index]
        episode_length = episode_info.get("length", 0)
        
        print(f"RECORDER: 正在删除最后一个episode (索引: {last_episode_index}, 长度: {episode_length} 帧)...")
        
        # 删除parquet文件
        parquet_path = self.root / self.dataset.meta.get_data_file_path(last_episode_index)
        if parquet_path.exists():
            parquet_path.unlink()
            print(f"RECORDER: 已删除parquet文件: {parquet_path}")
        
        # 删除视频文件
        for vid_key in self.dataset.meta.video_keys:
            video_path = self.root / self.dataset.meta.get_video_file_path(last_episode_index, vid_key)
            if video_path.exists():
                video_path.unlink()
                print(f"RECORDER: 已删除视频文件: {video_path}")
        
        # 更新metadata
        # 从episodes字典中删除
        if last_episode_index in self.dataset.meta.episodes:
            del self.dataset.meta.episodes[last_episode_index]
        
        # 从episodes_stats中删除
        if last_episode_index in self.dataset.meta.episodes_stats:
            del self.dataset.meta.episodes_stats[last_episode_index]
        
        # 更新统计信息
        self.dataset.meta.info["total_episodes"] = max(0, self.dataset.meta.info["total_episodes"] - 1)
        self.dataset.meta.info["total_frames"] = max(0, self.dataset.meta.info["total_frames"] - episode_length)
        
        # 更新视频数量（每个episode有len(video_keys)个视频）
        if "total_videos" in self.dataset.meta.info:
            video_count = len(self.dataset.meta.video_keys)
            self.dataset.meta.info["total_videos"] = max(0, self.dataset.meta.info["total_videos"] - video_count)
        
        # 更新splits
        if self.dataset.meta.info["total_episodes"] > 0:
            self.dataset.meta.info["splits"] = {"train": f"0:{self.dataset.meta.info['total_episodes']}"}
        else:
            self.dataset.meta.info["splits"] = {"train": "0:0"}
        
        # 重新计算stats（从剩余的episodes_stats聚合）
        if len(self.dataset.meta.episodes_stats) > 0:
            from lerobot.datasets.compute_stats import aggregate_stats
            self.dataset.meta.stats = aggregate_stats(list(self.dataset.meta.episodes_stats.values()))
        else:
            self.dataset.meta.stats = {}
        
        # 写入更新后的info
        from lerobot.datasets.utils import write_info, write_episode_stats
        write_info(self.dataset.meta.info, self.dataset.meta.root)
        
        # 手动清理 jsonl 文件
        # 注意：需要从 meta/episodes.jsonl 和 meta/episodes_stats.jsonl 中删除对应的行
        episodes_path = self.dataset.meta.root / "meta/episodes.jsonl"
        episodes_stats_path = self.dataset.meta.root / "meta/episodes_stats.jsonl"
        
        self._remove_last_line_from_jsonl(episodes_path, last_episode_index)
        self._remove_last_line_from_jsonl(episodes_stats_path, last_episode_index)
        
        print(f"RECORDER: 删除完成 (剩余 Episode 数: {self.dataset.meta.info['total_episodes']})")
        
        # 重新加载数据集以重置状态（episode_buffer, hf_dataset等）
        print("RECORDER: 正在重新加载数据集状态...")
        self.init_dataset()

    def _remove_last_line_from_jsonl(self, file_path, episode_index):
        """从 jsonl 文件中删除指定 episode_index 的行（通常是最后一行）"""
        if not file_path.exists():
            return

        lines = []
        with open(file_path, "r") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # 如果这一行的 episode_index 不是我们要删除的，则保留
                    if data.get("episode_index") != episode_index:
                        lines.append(line)
                except json.JSONDecodeError:
                    pass
        
        with open(file_path, "w") as f:
            f.writelines(lines)
        print(f"RECORDER: 已从 {file_path.name} 更新条目")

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
            
            if key == "delete_action":
                delete_value = int(np.ravel(value)[0])
                if delete_value == 1:
                    if is_recording:
                        # 正在录制：清空当前buffer
                        print("RECORDER: 收到删除信号，清空当前录制buffer...")
                        recorder.clear_buffer()
                        buffer = {}
                    else:
                        # 不在录制：删除最后一个已保存的episode
                        print("RECORDER: 收到删除信号，删除最后一个episode...")
                        recorder.delete_last_episode()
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
