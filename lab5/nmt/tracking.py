"""用 SwanLab（https://swanlab.cn）记录与管理实验：超参数、训练 / 验证曲线、验证集译文样例、硬件信息。

配置在 YAML 的 swanlab 段（见 configs/base.yaml），也可以用 --set swanlab.mode=offline 等覆盖：
  mode: online    同步到 SwanLab 云端（需要先在服务器上运行一次 `swanlab login`）
        offline   只写到本地 log_dir，之后用 `swanlab sync <目录>` 上传
        local     只写到本地，用 `swanlab watch <log_dir>` 打开本地看板（需要 pip install "swanlab[dashboard]"）
        disabled  不记录
设计原则：实验记录是辅助功能，任何情况下都不能影响训练本身——
  * 没有安装 swanlab、初始化失败时只打印警告，训练照常进行；
  * online 模式在后台（nohup，没有终端）运行且未登录时，SwanLab 无法交互式登录，此时自动退回 offline 模式。
实验五的约定：项目名为 lab05；教师的实验记在 @yangtianlin/lab05（configs/base_h20x4.yaml、small_h20x4.yaml 等），
学生的实验记在各自个人空间的 lab05（configs/lab5.yaml，workspace 留空），
实验名为“<group>-<输出目录名>”（group 填学号，如 2026000001-lab5）。
续训（--resume）时沿用同一个 SwanLab 实验（online 模式下），曲线接在原来的后面。
训练日志（stdout）中每 log_every 步打印 train loss / ppl / lr / gnorm，每次验证打印 valid loss / ppl / BLEU，
SwanLab 不可用时可以从日志中解析出这些曲线。

GPU 监控：SwanLab 自带的硬件监控会通过 NVML 枚举机器上的所有 GPU（cs66 上包括显示卡 T400，
读它的功耗会不断报错），这里把它关掉，改为只采集本次训练实际使用的 GPU（按 UUID 对应，与编号顺序无关），
记录为 gpu<nvidia-smi 编号>/{util_pct, mem_GB, temp_C, sm_clock_MHz, power_W}。
"""

from __future__ import annotations

from pathlib import Path

RUN_ID_FILE = "swanlab_run_id"  # 保存在 out_dir 中，续训时用来找回同一个实验


class _GPUMonitor:
    """用 NVML 读取当前进程可见的 GPU（即 CUDA_VISIBLE_DEVICES 中的卡）的状态；不可用时 sample() 返回空字典。"""

    def __init__(self):
        self.devices = []  # [(nvidia-smi 编号, NVML handle)]
        try:
            import pynvml
            import torch
            if not torch.cuda.is_available():
                return
            pynvml.nvmlInit()
            for i in range(torch.cuda.device_count()):
                uuid = str(torch.cuda.get_device_properties(i).uuid)
                handle = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
                self.devices.append((pynvml.nvmlDeviceGetIndex(handle), handle))
            self._nvml = pynvml
        except Exception as e:  # noqa: BLE001  没有 pynvml、驱动不支持等：只是少记录 GPU 状态
            print(f"swanlab: 无法读取 GPU 状态（{type(e).__name__}: {e}），不记录 gpu/* 指标", flush=True)
            self.devices = []

    def sample(self) -> dict:
        nv, out = getattr(self, "_nvml", None), {}
        readers = {
            "util_pct": lambda h: nv.nvmlDeviceGetUtilizationRates(h).gpu,
            "mem_GB": lambda h: nv.nvmlDeviceGetMemoryInfo(h).used / 2**30,  # 整张卡的显存占用（含其他进程）
            "temp_C": lambda h: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            "sm_clock_MHz": lambda h: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            "power_W": lambda h: nv.nvmlDeviceGetPowerUsage(h) / 1000,
        }
        for idx, h in self.devices:
            for key, read in readers.items():
                try:
                    out[f"gpu{idx}/{key}"] = float(read(h))
                except Exception:  # noqa: BLE001  个别指标不支持时跳过
                    pass
        return out


class SwanLabTracker:
    """只在 rank 0 上创建。所有方法在 SwanLab 不可用时都是空操作。"""

    def __init__(self, scfg: dict | None, cfg: dict, out_dir: Path, resume: bool):
        self.run = None
        self._swanlab = None
        scfg = dict(scfg or {})
        mode = scfg.get("mode", "online")
        if mode == "disabled":
            print("swanlab: disabled", flush=True)
            return
        try:
            import swanlab
        except Exception as e:  # noqa: BLE001  没有安装，或导入时出错
            print(f"swanlab: 无法导入（{type(e).__name__}: {e}；需要 pip install \"swanlab==0.10.6\"），只写训练日志", flush=True)
            return
        self._swanlab = swanlab

        group = scfg.get("group")
        if group is not None:
            group = str(group)  # 学号在 YAML 中会被解析成整数
        # 实验名默认为“<学号>-<输出目录名>”，如 2026000001-lab5 / 2026000001-lab5_postln
        name = scfg.get("name") or (f"{group}-{out_dir.name}" if group else out_dir.name)
        kw = dict(
            project=scfg.get("project", "lab05"),
            workspace=scfg.get("workspace"),
            name=name,
            description=scfg.get("description"),
            group=group,
            tags=scfg.get("tags"),
            public=scfg.get("public"),
            log_dir=scfg.get("log_dir", "swanlog"),
            config=cfg,  # 最终生效的全部配置（含 --set 覆盖项），可在 SwanLab 中按超参数对比实验
        )
        kw = {k: v for k, v in kw.items() if v is not None}
        id_file = out_dir / RUN_ID_FILE
        if resume and mode == "online" and id_file.exists():
            kw.update(id=id_file.read_text().strip(), resume="allow")

        # 关闭 SwanLab 自带的硬件监控（会采集机器上所有 GPU），由 _GPUMonitor 只采集训练用的 GPU
        try:
            kw["settings"] = swanlab.Settings(probe=swanlab.Settings.Probe(monitor=False))  # 0.10 起的 API
            self.run = swanlab.init(mode=mode, **kw)
        except Exception as e:  # noqa: BLE001  未登录、网络不通、参数错误等
            if mode != "online":
                print(f"swanlab: 初始化失败（{type(e).__name__}: {e}），只写训练日志", flush=True)
                return
            ws = kw.get("workspace")
            print(f"swanlab: online 模式初始化失败（{type(e).__name__}: {e}）\n"
                  f"swanlab: 改用 offline 模式，之后可用 `swanlab sync {kw.get('log_dir', 'swanlog')}/run-<实验 ID>` 上传。请确认已在服务器上运行过 `swanlab login`"
                  + (f"，且当前账号有权写入空间 {ws}（学生请用 configs/lab5.yaml，记在自己的个人空间）" if ws else ""),
                  flush=True)
            kw.pop("id", None)
            kw.pop("resume", None)
            try:
                self.run = swanlab.init(mode="offline", **kw)
            except Exception as e2:  # noqa: BLE001
                print(f"swanlab: offline 模式也失败（{type(e2).__name__}: {e2}），只写训练日志", flush=True)
                return

        self._gpus = _GPUMonitor()
        id_file.write_text(self.run.id)
        if self.run.mode == "online":
            print(f"swanlab: {self.run.url}", flush=True)

    def log(self, metrics: dict, step: int):
        """记录标量，如 {"train/loss": 2.9}。"""
        if self.run is not None:
            self.run.log(metrics, step=step)

    def log_gpus(self, step: int):
        """记录训练所用 GPU 的利用率、显存、温度、SM 频率与功耗。"""
        if self.run is not None:
            metrics = self._gpus.sample()
            if metrics:
                self.run.log(metrics, step=step)

    def log_texts(self, key: str, texts: list[str], step: int):
        """记录若干条文本（验证集译文样例），在 SwanLab 中可以按步数翻看译文的变化。"""
        if self.run is not None and texts:
            self.run.log({key: [self._swanlab.Text(t) for t in texts]}, step=step)

    def finish(self, state: str = "success"):
        """state：success | crashed | aborted。"""
        if self.run is not None:
            self.run.finish(state=state)
            self.run = None
