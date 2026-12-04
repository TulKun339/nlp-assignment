"""通用工具：配置加载、随机种子、分布式（DDP）辅助函数、checkpoint 读写。"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml


# ---------------------------------------------------------------- 配置
def load_config(path: str, overrides: list[str] | None = None) -> dict:
    """读取 YAML 配置，再应用命令行覆盖项 `a.b.c=value`（value 按 YAML 解析，所以 2.0 / true / [1,2] 都可以）。

    例：--set train.max_updates=2000 model.N=3
    """
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        if last not in node:  # 多半是拼写错误（如 model.prenorm），这个覆盖项不会起作用
            print(f"WARNING: --set {key}：配置文件 {path} 中没有这个字段，请检查拼写", flush=True)
        node[last] = yaml.safe_load(val)
    return cfg


def set_seed(seed: int):
    """设置 python / numpy / torch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- 分布式
def init_distributed():
    """初始化设备与进程组，返回 (rank, world_size, device)。

    用 torchrun 启动时，环境变量 RANK / LOCAL_RANK / WORLD_SIZE 由 torchrun 设置；
    只有一个进程时不初始化进程组，按 cuda > mps > cpu 的顺序选择设备。
    """
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        return dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank)
    if torch.cuda.is_available():
        return 0, 1, torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return 0, 1, torch.device("mps")
    return 0, 1, torch.device("cpu")


def is_dist():
    return dist.is_available() and dist.is_initialized()


def all_reduce_sum(*xs: float, device) -> list[float]:
    """在所有 rank 间对若干标量求和（单进程时原样返回），用于统计全局 token 数和损失。"""
    # MPS（Apple 芯片）不支持 float64
    t = torch.tensor(xs, dtype=torch.float32 if device.type == "mps" else torch.float64, device=device)
    if is_dist():
        dist.all_reduce(t)
    return t.tolist()


def barrier():
    if is_dist():
        dist.barrier()


def cleanup_distributed():
    if is_dist():
        dist.destroy_process_group()


# ---------------------------------------------------------------- checkpoint
def unwrap(model):
    """去掉 DDP / torch.compile 的包装，取出原始模型（保存参数时 key 不带 module. 前缀）。"""
    model = getattr(model, "module", model)  # DDP
    return getattr(model, "_orig_mod", model)  # torch.compile


def save_checkpoint(path, model, optimizer, scheduler, state: dict, cfg: dict, meta: dict, scaler=None):
    """保存 checkpoint。其中包含 config 和 meta，解码时只需要这一个文件（以及分词器目录）。

    先写临时文件再原子地 rename，避免训练中途被杀时留下不完整的文件。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        # fp16 GradScaler 的放大倍数等状态；续训时恢复，否则会从初始倍数 65536 重新开始，前几步又因溢出被跳过
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "state": state, "config": cfg, "meta": meta,
    }, tmp)
    tmp.replace(path)


def load_checkpoint(path, map_location="cpu"):
    # weights_only=False：checkpoint 中除张量外还有 dict 等 python 对象（只加载自己训练的文件）
    return torch.load(path, map_location=map_location, weights_only=False)


_CKPT_RE = re.compile(r"checkpoint_(\d+)\.pt")


def checkpoint_steps(ckpt_dir: Path) -> list[int]:
    """目录中所有 checkpoint_<step>.pt 的步数（从小到大）；checkpoint_best.pt、checkpoint_avg5.pt 等不算在内。"""
    steps = []
    for p in Path(ckpt_dir).glob("checkpoint_*.pt"):
        m = _CKPT_RE.fullmatch(p.name)
        if m:
            steps.append(int(m.group(1)))
    return sorted(steps)


def prune_checkpoints(ckpt_dir: Path, keep_last: int, upto: int):
    """在步数不超过 upto（当前步）的 checkpoint_<step>.pt 中只保留最新的 keep_last 个
    （不影响 checkpoint_best.pt / _last.pt）。步数更大的文件来自之前的训练，不在这里删除。"""
    steps = [s for s in checkpoint_steps(ckpt_dir) if s <= upto]
    for s in steps[:-keep_last] if keep_last > 0 else []:
        (Path(ckpt_dir) / f"checkpoint_{s}.pt").unlink()


def read_lines(path) -> list[str]:
    """读取文本文件的各行（换行符 \\n、\\r\\n、\\r 都算，与 binarize.py 中的 open() 相同）。

    不用 str.splitlines()：它还会在 U+2028 等字符处断行，使行数与对应的参考译文对不上。"""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines
