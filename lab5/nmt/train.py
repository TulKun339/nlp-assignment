"""训练循环（替代原版 notebook 中的 run_epoch / train_worker / mp.spawn）。

单卡 / CPU：     python -m nmt.train --config configs/base.yaml
多卡（DDP）：    torchrun --nproc_per_node=2 -m nmt.train --config configs/base.yaml
覆盖配置项：     ... --set train.max_updates=2000 model.N=3
断点续训：       ... --resume runs/base/checkpoint_last.pt

每次参数更新（update / step）的流程：
  1. 累积 update_freq 个 micro-batch 的梯度（梯度累积，用小显存模拟大 batch）；
  2. 把梯度除以全局（所有 GPU、所有 micro-batch）的目标 token 数，即按 token 平均损失；
  3. 梯度裁剪 → Adam 更新 → Noam 学习率调度。
每 valid_every 步在 rank 0 上做一次验证（valid 损失 / ppl + 前 valid_bleu_n 句的 greedy BLEU）并保存 checkpoint。
训练曲线写入 SwanLab（见 nmt/tracking.py 与配置中的 swanlab 段）；训练日志（stdout）中也打印了同样的主要数值，
SwanLab 不可用时可以从日志中解析出曲线。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from .evaluate import score
from .losses import LossCompute, rate
from .model import build_model_from_config
from .data import make_loader
from .tokenizer import decode, load_meta, load_tokenizers
from .tracking import SwanLabTracker
from .translate import translate_ids
from .utils import (all_reduce_sum, barrier, checkpoint_steps, cleanup_distributed, init_distributed,
                    load_checkpoint, load_config, prune_checkpoints, read_lines, save_checkpoint, set_seed,
                    unwrap)


def _mem(device):
    """日志中显示的显存峰值。"""
    if device.type != "cuda":
        return ""
    return f" | mem {torch.cuda.max_memory_allocated(device) / 2**30:.1f}G"


def _fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# 只影响日志、保存与数据读取速度、不影响训练结果的配置项，续训时不必与原来一致
_IGNORED_ON_RESUME = {"swanlab", "train.out_dir", "data.num_workers", "train.log_every", "train.valid_every",
                      "train.valid_bleu_n", "train.keep_last"}


def _config_diff(old: dict, new: dict, prefix: str = ""):
    """逐项比较两份嵌套配置，返回 [(键, 旧值, 新值)]；_IGNORED_ON_RESUME 中的项不比较。"""
    out = []
    for k in sorted(set(old) | set(new)):
        key = f"{prefix}{k}"
        if key in _IGNORED_ON_RESUME:
            continue
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += _config_diff(a, b, key + ".")
        elif a != b:
            out.append((key, a, b))
    return out


def log(rank, *a):
    """只在 rank 0 打印，避免多卡时日志重复。"""
    if rank == 0:
        print(*a, flush=True)


@torch.no_grad()
def validate(model, loader, loss_compute, device, amp_ctx):
    """在整个验证集上做 teacher forcing，返回 (每 token 平均损失, 每 token 平均 NLL)；ppl = exp(NLL)。"""
    model.eval()
    loss_sum = nll_sum = ntok = 0.0
    for batch in loader:
        batch.to(device)
        with amp_ctx():
            out = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
            loss, nll = loss_compute(out, batch.tgt_y)
        loss_sum += loss.item()
        nll_sum += nll.item()
        ntok += batch.ntokens
    model.train()
    return loss_sum / ntok, nll_sum / ntok


def quick_bleu(model, valid_ds, refs, tgt_tok, meta, device, n, amp_dtype):
    """用 greedy 解码翻译验证集前 n 句并计算 BLEU，用来快速观察训练进展（正式评测请用 nmt.translate）。

    返回 (BLEU, 前 3 句译文)。
    """
    n = min(n, len(valid_ds))
    src_lists = [valid_ds[i][0].tolist() for i in range(n)]
    hyp_ids = translate_ids(model, src_lists, meta, device, beam=1, amp_dtype=amp_dtype)
    hyps = [h.strip() for h in decode(tgt_tok, hyp_ids)]
    model.train()
    return score(hyps, refs[:n])["BLEU"], hyps[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="覆盖配置项，如 train.lr_factor=2.0")
    ap.add_argument("--resume", help="从该 checkpoint 续训")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]
    rank, world, device = init_distributed()
    set_seed(tcfg.get("seed", 1) + rank)  # 各 rank 种子不同，dropout 的随机性互不相同
    out_dir = Path(tcfg["out_dir"])
    old_steps = checkpoint_steps(out_dir) if out_dir.exists() else []
    if old_steps and not args.resume:
        # 否则新的 checkpoint 会和旧的混在一起：按步数清理时可能删掉刚保存的文件，平均时也会用到旧的
        raise SystemExit(f"{out_dir} 中已有 checkpoint_{old_steps[-1]}.pt 等 {len(old_steps)} 个 checkpoint。"
                         f"续训请加 --resume {out_dir}/checkpoint_last.pt；重新训练请换一个 train.out_dir，或先删除旧的 checkpoint。")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        # 保存最终生效的配置（含 --set 覆盖项），方便事后核对实验设置
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------ 数据
    bin_dir = Path(dcfg["bin_dir"])
    meta = load_meta(bin_dir)
    train_ds, train_sampler, train_loader = make_loader(
        bin_dir, "train", meta, dcfg["max_tokens"], shuffle=True, seed=tcfg.get("seed", 1),
        num_replicas=world, rank=rank, num_workers=dcfg.get("num_workers", 4))
    log(rank, f"train: {len(train_ds):,} pairs, {len(train_sampler):,} batches/epoch/rank, world={world}")
    if rank == 0:  # 验证只在 rank 0 上做
        valid_ds, _, valid_loader = make_loader(bin_dir, "valid", meta, dcfg["max_tokens"],
                                                shuffle=False, num_workers=0)
        valid_refs = read_lines(bin_dir / "valid.ref.en")
        _, tgt_tok = load_tokenizers(bin_dir / "tokenizers")

    # ------------------------------------------------------------ 模型与优化器
    model = build_model_from_config(mcfg, meta).to(device)
    n_params = sum(p.numel() for p in model.parameters())  # 共享的权重只统计一次
    log(rank, f"model: {n_params / 1e6:.1f}M parameters")
    loss_compute = LossCompute(model.generator, meta["tgt_pad"], tcfg.get("label_smoothing", 0.1),
                               impl=tcfg.get("loss_impl", "torch"), vocab_size=meta["tgt_vocab_size"])

    # 与原版 notebook 相同：Adam(lr=1.0, betas=(0.9, 0.98), eps=1e-9) + LambdaLR(rate)，
    # 基础 lr 为 1.0，实际学习率完全由 rate() 给出
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=tuple(tcfg.get("betas", (0.9, 0.98))),
                                 eps=float(tcfg.get("eps", 1e-9)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: rate(step, mcfg["d_model"], tcfg["lr_factor"], tcfg["warmup"]))

    # 需要随 checkpoint 保存的训练状态
    state = {"step": 0, "epoch": 0, "best_bleu": -1.0, "best_valid_nll": math.inf}
    if args.resume:
        ck = load_checkpoint(args.resume)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        state.update(ck["state"])
        resume_scaler = ck.get("scaler")  # GradScaler 在下面创建后再恢复；旧的 checkpoint 中没有这一项
        log(rank, f"resumed from {args.resume} @ step {state['step']}")
        later = [s for s in old_steps if s > state["step"]]
        if old_steps and Path(args.resume).resolve().parent != out_dir.resolve():
            log(rank, f"WARNING: 从另一个目录续训，而 {out_dir} 中已有 checkpoint（{old_steps}）；"
                      f"它们会和这次训练的 checkpoint 混在一起，建议换一个空的 train.out_dir")
        elif later:
            log(rank, f"WARNING: {out_dir} 中还有步数更大的 checkpoint（{later}），来自之前的训练；"
                      f"训练到这些步数时会被覆盖，在此之前平均 checkpoint 会用到它们")
        # checkpoint 中保存了当时的配置，但训练总是按这次的 YAML + --set 进行；不一致时提醒（例如漏写了 --set）
        for key, old, new in _config_diff(ck.get("config") or {}, cfg):
            log(rank, f"WARNING: config differs from checkpoint: {key}: {old!r} -> {new!r}")
        # 注意：续训从中断时所在 epoch 的开头重新遍历数据，该 epoch 已训练过的部分会再训练一遍

    train_model = model
    if tcfg.get("compile", False):
        train_model = torch.compile(train_model, dynamic=True)
    if world > 1:
        train_model = DDP(train_model, device_ids=[device.index])
    model_for_eval = unwrap(model)

    # 混合精度：bf16 需要 Ampere 及以上（sm80）；Turing（2080 Ti，sm75）只能用 fp16 + GradScaler。
    # fp16 动态范围小，梯度容易下溢成 0，GradScaler 先把损失放大再反传，更新前再缩放回来。
    amp = tcfg.get("amp", "auto") if device.type == "cuda" else "none"
    if amp == "auto":
        amp = "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    log(rank, f"amp: {amp}")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[amp]
    amp_ctx = (lambda: torch.autocast("cuda", dtype=amp_dtype)) if amp_dtype else nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")
    if args.resume and scaler.is_enabled():
        if resume_scaler:
            scaler.load_state_dict(resume_scaler)
            log(rank, f"restored GradScaler (scale {scaler.get_scale():.0f})")
        else:
            log(rank, "checkpoint has no GradScaler state; starting from the default scale")

    tracker = None
    if rank == 0:
        tracker = SwanLabTracker(cfg.get("swanlab"), cfg, out_dir, resume=bool(args.resume))
        tracker.log({"model/params_M": n_params / 1e6}, step=state["step"])

    # ------------------------------------------------------------ 训练循环
    update_freq = tcfg.get("update_freq", 1)
    max_updates, max_epochs = tcfg["max_updates"], tcfg.get("max_epochs", 10**9)
    log_every, valid_every = tcfg.get("log_every", 100), tcfg.get("valid_every", 2000)
    clip = tcfg.get("clip_norm", 0.0)
    train_model.train()
    t0, win_tok, win_loss, win_nll = time.time(), 0, 0.0, 0.0  # 日志窗口内的统计量
    micro, step_tok = 0, 0  # micro：已处理的 micro-batch 数；step_tok：本次更新累积的 token 数
    done = state["step"] >= max_updates
    train_start, last_saved = time.time(), state["step"]  # 续训时从本次启动开始计时

    try:
        while not done and state["epoch"] < max_epochs:
            train_sampler.set_epoch(state["epoch"])
            for batch in train_loader:
                batch.to(device)
                sync = (micro + 1) % update_freq == 0  # 是否为本次更新的最后一个 micro-batch
                # 梯度累积的中间步用 no_sync() 跳过 DDP 的梯度 all-reduce，只在最后一步通信一次
                no_sync = train_model.no_sync if (world > 1 and not sync) else nullcontext
                with no_sync():
                    with amp_ctx():
                        out = train_model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
                        loss, nll = loss_compute(out, batch.tgt_y)
                    # 反传的是 token 损失之"和"；下面再按全局 token 数统一归一化，
                    # 这样无论 batch 怎么切分、用几张卡，每个 token 的权重都相同
                    scaler.scale(loss).backward()
                win_tok += batch.ntokens
                step_tok += batch.ntokens
                win_loss += loss.item()
                win_nll += nll.item()
                micro += 1
                if not sync:
                    continue

                # -------- 参数更新（梯度除以全局目标 token 数）
                ntok_global = all_reduce_sum(float(step_tok), device=device)[0]
                step_tok = 0
                scaler.unscale_(optimizer)  # 先撤销 GradScaler 的放大，后面的归一化和裁剪才作用在真实梯度上
                # DDP 的 all-reduce 求的是各 rank 梯度的平均（已经除以 world），
                # 乘以 world 还原成"和"，再除以全局 token 数
                factor = world / max(ntok_global, 1.0)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(factor)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip > 0 else float("inf"))
                # 若梯度中有 inf/nan（fp16 溢出），scaler.step 会跳过本次更新并调小放大倍数。
                # 训练刚开始时出现的 "lr_scheduler.step() before optimizer.step()" 警告就是这个原因，可以忽略。
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                state["step"] += 1
                step = state["step"]

                if step % log_every == 0:
                    tok, ls, nl = all_reduce_sum(win_tok, win_loss, win_nll, device=device)
                    dt = time.time() - t0
                    if rank == 0:
                        lr = scheduler.get_last_lr()[0]
                        print(f"ep {state['epoch']} step {step} | loss {ls / tok:.3f} ppl {math.exp(nl / tok):.1f} "
                              f"| lr {lr:.2e} gnorm {gnorm:.2f} | {tok / dt / 1e3:.1f}k tgt-tok/s{_mem(device)}", flush=True)
                        metrics = {"train/loss": ls / tok, "train/ppl": math.exp(nl / tok), "train/lr": lr,
                                   "train/gnorm": float(gnorm), "train/tgt_tok_per_s": tok / dt, "train/epoch": state["epoch"]}
                        if device.type == "cuda":
                            metrics["train/mem_GB"] = torch.cuda.max_memory_allocated(device) / 2**30
                        tracker.log(metrics, step)
                        tracker.log_gpus(step)  # 只采集本次训练使用的 GPU（见 nmt/tracking.py）
                    t0, win_tok, win_loss, win_nll = time.time(), 0, 0.0, 0.0

                if step % valid_every == 0 or step >= max_updates:
                    _validate_and_save(rank, model_for_eval, optimizer, scheduler, scaler, state, cfg, meta, out_dir,
                                       loss_compute, device, amp_ctx, amp_dtype, tracker, tcfg,
                                       valid_ds if rank == 0 else None, valid_loader if rank == 0 else None,
                                       valid_refs if rank == 0 else None, tgt_tok if rank == 0 else None)
                    barrier()  # 其它 rank 等待 rank 0 完成验证和保存
                    last_saved = step
                    elapsed = time.time() - train_start
                    log(rank, f"   elapsed {_fmt_time(elapsed)}")
                    if tracker:
                        tracker.log({"time/elapsed_min": elapsed / 60}, step)
                    train_model.train()
                    t0 = time.time()  # 验证耗时不计入下一个日志窗口的吞吐
                if step >= max_updates:
                    done = True
                    break
            else:
                # for 循环正常结束（没有 break）才说明遍历完了一个 epoch
                state["epoch"] += 1
                log(rank, f"=== epoch {state['epoch']} done (step {state['step']})")
        if state["step"] > last_saved:  # 因达到 max_epochs 而结束：最后一段还没有保存
            _validate_and_save(rank, model_for_eval, optimizer, scheduler, scaler, state, cfg, meta, out_dir,
                               loss_compute, device, amp_ctx, amp_dtype, tracker, tcfg,
                               valid_ds if rank == 0 else None, valid_loader if rank == 0 else None,
                               valid_refs if rank == 0 else None, tgt_tok if rank == 0 else None)
            barrier()
        log(rank, f"training finished at step {state['step']}, elapsed {_fmt_time(time.time() - train_start)}")
    except BaseException as e:
        # 让 SwanLab 中的实验状态与实际一致：Ctrl-C / kill 记为 aborted，其它异常记为 crashed
        if tracker:
            tracker.finish("aborted" if isinstance(e, (KeyboardInterrupt, SystemExit)) else "crashed")
        raise

    if tracker:
        tracker.finish("success")
    cleanup_distributed()


def _validate_and_save(rank, model, optimizer, scheduler, scaler, state, cfg, meta, out_dir, loss_compute,
                       device, amp_ctx, amp_dtype, tracker, tcfg, valid_ds, valid_loader, valid_refs, tgt_tok):
    """（仅 rank 0）验证、记录到 SwanLab，并保存 checkpoint：

    checkpoint_<step>.pt   每次验证都保存，只保留最近 keep_last 个（用于 average_checkpoints.py）
    checkpoint_last.pt     软链接，指向最新的 checkpoint_<step>.pt（用于续训）
    checkpoint_best.pt     greedy BLEU 最高的模型（不含优化器状态，体积较小）
    """
    if rank != 0:
        return
    step = state["step"]
    vloss, vnll = validate(model, valid_loader, loss_compute, device, amp_ctx)
    bleu, samples = quick_bleu(model, valid_ds, valid_refs, tgt_tok, meta, device,
                               tcfg.get("valid_bleu_n", 500), amp_dtype)
    print(f"[valid] step {step} | loss {vloss:.3f} ppl {math.exp(vnll):.1f} | greedy BLEU@{tcfg.get('valid_bleu_n', 500)} "
          f"{bleu:.2f}", flush=True)
    for s in samples:
        print("   >", s, flush=True)
    tracker.log({"valid/loss": vloss, "valid/ppl": math.exp(vnll), "valid/bleu_greedy": bleu}, step)
    tracker.log_texts("valid/samples", samples, step)

    is_best = bleu > state["best_bleu"]
    state["best_bleu"] = max(state["best_bleu"], bleu)
    state["best_valid_nll"] = min(state["best_valid_nll"], vnll)
    save_checkpoint(out_dir / f"checkpoint_{step}.pt", model, optimizer, scheduler, state, cfg, meta, scaler)
    last = out_dir / "checkpoint_last.pt"
    last.unlink(missing_ok=True)
    try:
        last.symlink_to(f"checkpoint_{step}.pt")
    except OSError:  # Windows 上创建软链接需要管理员权限或开发者模式，退而复制一份
        shutil.copyfile(out_dir / f"checkpoint_{step}.pt", last)
    prune_checkpoints(out_dir, tcfg.get("keep_last", 5), upto=step)
    if is_best:
        save_checkpoint(out_dir / "checkpoint_best.pt", model, None, None, state, cfg, meta)
        print(f"   new best BLEU {bleu:.2f}", flush=True)


if __name__ == "__main__":
    main()
