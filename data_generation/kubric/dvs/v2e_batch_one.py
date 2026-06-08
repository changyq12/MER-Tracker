#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os, sys, glob, shutil, subprocess
from pathlib import Path
import numpy as np

def safe_mkdir(p: Path, clean=False):
    if p.exists() and clean:
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

def make_temp_input(view_dir: Path, src_pattern="rgba_*.png", tmp_name=".v2e_input"):
    """在 view_dir 下创建临时输入目录，软链(失败则复制)成 img_0001.png 序列。"""
    tmp_dir = view_dir / tmp_name
    safe_mkdir(tmp_dir, clean=True)

    srcs = sorted(view_dir.glob(src_pattern))
    if not srcs:
        raise FileNotFoundError(f"No frames matched {src_pattern} in {view_dir}")
    for i, src in enumerate(srcs, start=1):
        dst = tmp_dir / f"img_{i:04d}.png"
        try:
            os.symlink(os.path.relpath(src, tmp_dir), dst)
        except Exception:
            shutil.copy2(src, dst)
    return tmp_dir, len(srcs)

def run_v2e(v2e_py: Path, input_folder: Path, output_folder: Path,
            fps: float, pos_thres: float, neg_thres: float, refractory: float,
            slomo_ckpt: Path, timestamp_resolution: float, overwrite: bool):
    """
    调用 v2e.py 生成 AEDAT-2 到 output_folder（无GUI预览，跳过视频输出，启用SloMo）。
    """
    # 记录调用前已有的 txt 文件
    before = set(str(p) for p in output_folder.glob("events.txt"))

    cmd = [
        sys.executable, str(v2e_py),
        "-i", str(input_folder),                         # 传入"图像文件夹"作为输入
        "--input_frame_rate", str(fps),                  # 使用帧序列时必须指定 fps
        "--output_folder", str(output_folder),
        "--overwrite" if overwrite else "",              # 允许覆盖
        "--dvs_text", "events.txt",                      # 输出文本格式
        "--pos_thres", str(pos_thres),
        "--neg_thres", str(neg_thres),
        "--refractory_period", str(refractory),
        "--timestamp_resolution", str(timestamp_resolution),
        "--slomo_model", str(slomo_ckpt),               # 明确给出 SloMo 模型路径 -> 启用 SloMo
        "--no_preview",                                  # 头less：禁止任何窗口
        "--dvs640",
    ]
    # 去掉空串（当 overwrite=False 时）
    cmd = [c for c in cmd if c != ""]

    print("  v2e cmd:", " ".join(cmd))

    # 无需 DISPLAY；明确禁用图形输出
    env = os.environ.copy()
    env.pop("DISPLAY", None)      # 防止某些环境误用宿主 DISPLAY
    env["MPLBACKEND"] = "Agg"     # 避免 matplotlib 触发 X backend（v2e 可选会绘图）
    subprocess.run(cmd, check=True, env=env)

    # 找新生成的 events.txt
    after = set(str(p) for p in output_folder.glob("events.txt"))
    new_files = sorted(list(after - before))
    if not new_files:
        # 兜底再扫一次（某些版本会放在同目录，文件名已知）
        candidates = sorted(output_folder.glob("**/events.txt"))
        if candidates:
            new_files = [str(candidates[-1])]
    if not new_files:
        raise RuntimeError("v2e finished but no events.txt found.")
    return Path(new_files[-1])

def convert_txt_to_npz(txt_file: Path):
    """将events.txt文件转换为兼容训练代码的 npz 格式。"""
    legacy_npz_file = txt_file.parent / "event.npz"
    canonical_npz_file = txt_file.parent / "events.npz"
    
    try:
        print(f"  🔄 转换 {txt_file.name} 为 {canonical_npz_file.name}...")
        
        # 读取txt文件
        events_data = []
        with open(txt_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):  # 跳过空行和注释
                    parts = line.split()
                    if len(parts) >= 4:
                        # 通常格式: timestamp x y polarity
                        # 或者: x y timestamp polarity
                        # 我们需要确定格式
                        try:
                            # 尝试解析为数字
                            values = [float(x) for x in parts[:4]]
                            
                            # 根据v2e的events.txt格式：time (float s), x, y, polarity
                            # 时间戳是浮点数，坐标是整数
                            t, x, y, p = values
                            
                            # 转换极性：0表示负事件，1表示正事件
                            if p < 0:
                                p = 0
                            elif p > 0:
                                p = 1
                            
                            # 将时间戳从秒转换为微秒（保持整数精度）
                            t_us = int(t * 1e6)
                            
                            # 调整顺序为: [时间戳, x坐标, y坐标, 极性]
                            events_data.append([t_us, int(x), int(y), int(p)])
                        except ValueError:
                            continue  # 跳过无法解析的行
        
        if not events_data:
            print(f"  ⚠️ {txt_file.name} 中没有有效的事件数据")
            return
        
        # 转换为numpy数组
        events = np.array(events_data, dtype=np.int64)
        
        # 按时间戳排序（时间戳现在是第一列）
        events = events[events[:, 0].argsort()]
        
        # 保存为npz
        np.savez_compressed(canonical_npz_file, events=events)
        np.savez_compressed(legacy_npz_file, events=events)
        print(f"  ✔ 已转换为 {canonical_npz_file.name}，事件数: {events.shape[0]}")
        
        # 显示一些统计信息
        print(f"    - 时间范围: {events[:, 0].min()} - {events[:, 0].max()}")
        print(f"    - 坐标范围: x({events[:, 1].min()}-{events[:, 1].max()}), y({events[:, 2].min()}-{events[:, 2].max()})")
        print(f"    - 正事件: {np.sum(events[:, 3] == 1)}, 负事件: {np.sum(events[:, 3] == 0)}")
        
    except Exception as e:
        print(f"  ❌ 转换失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view_dir", required=True, help="例如 /dataset/1/view_5")
    ap.add_argument("--v2e_py", required=True, help="v2e 仓库中的 v2e.py 路径")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--pos", dest="pos_thres", type=float, default=0.20, help="正事件阈值（--pos_thres）")
    ap.add_argument("--neg", dest="neg_thres", type=float, default=0.20, help="负事件阈值（--neg_thres）")
    ap.add_argument("--refractory", type=float, default=0.001, help="不应期（秒）")
    ap.add_argument("--timestamp_resolution", type=float, default=0.003,
                    help="DVS 时间分辨率（秒），与 SloMo 一起决定插帧倍率，默认 3ms")
    ap.add_argument("--slomo_ckpt", type=Path, default=None,
                    help="SuperSloMo39.ckpt 的路径；若省略则默认在 view_dir 下寻找")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的 dvs.aedat")
    args = ap.parse_args()

    view_dir = Path(args.view_dir).resolve()
    v2e_py = Path(args.v2e_py).resolve()

    if not view_dir.is_dir():
        raise SystemExit(f"view_dir not found: {view_dir}")
    if not v2e_py.is_file():
        raise SystemExit(f"v2e.py not found: {v2e_py}")

    # SloMo ckpt 路径处理：默认在该视角目录查找
    slomo_ckpt = args.slomo_ckpt or (view_dir / "SuperSloMo39.ckpt")
    if not slomo_ckpt.is_file():
        raise SystemExit(
            f"未找到 SloMo 模型文件：{slomo_ckpt}\n"
            f"请下载官方提供的 SuperSloMo39.ckpt 并放到此处，或用 --slomo_ckpt 指定完整路径。"
        )

    target_txt = view_dir / "events.txt"
    target_npz = view_dir / "events.npz"
    
    if target_npz.exists() and not args.overwrite:
        print(f"  ✅ 已存在 {target_npz}, 跳过。用 --overwrite 可重跑。")
        return

    print(f"  ▶ 准备帧序列：{view_dir}")
    tmp_input, n = make_temp_input(view_dir, src_pattern="rgba_*.png", tmp_name=".v2e_input")
    print(f"  ✔ 收集到 {n} 张帧，临时输入：{tmp_input}")

    try:
        new_txt = run_v2e(
            v2e_py=v2e_py,
            input_folder=tmp_input,
            output_folder=view_dir,
            fps=args.fps,
            pos_thres=args.pos_thres,
            neg_thres=args.neg_thres,
            refractory=args.refractory,
            slomo_ckpt=slomo_ckpt,
            timestamp_resolution=args.timestamp_resolution,
            overwrite=args.overwrite,
        )
        
        # 统一命名为 events.txt
        if new_txt != target_txt:
            if target_txt.exists():
                target_txt.unlink()
            shutil.move(str(new_txt), str(target_txt))
        print(f"  ✔ 已生成 {target_txt}")
        
        # 转换为 events.npz，并保留兼容旧脚本的 event.npz
        convert_txt_to_npz(target_txt)
        
    finally:
        # 清理临时目录
        if tmp_input.exists():
            shutil.rmtree(tmp_input, ignore_errors=True)

if __name__ == "__main__":
    main()
