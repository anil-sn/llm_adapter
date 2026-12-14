#!/usr/bin/env python3
"""
LLM Server Status - Comprehensive monitoring script for running LLM servers
Displays GPU metrics, process information, and performance calculations
"""

import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional

import psutil
import pynvml
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich import box

@dataclass
class GPUMetrics:
    """GPU metrics data"""
    index: int
    name: str
    uuid: str
    memory_used_mb: int
    memory_total_mb: int
    memory_util_pct: float
    gpu_util_pct: int
    temperature_c: int
    power_w: int
    power_limit_w: int
    memory_clock_mhz: int
    graphics_clock_mhz: int
    pcie_gen: int
    pcie_width: int
    max_pcie_gen: int
    max_pcie_width: int
    memory_bandwidth_gbps: float  # Theoretical max

@dataclass
class ProcessInfo:
    """LLM process information"""
    pid: int
    gpu_index: int
    gpu_memory_mb: int
    model_name: str
    model_path: str
    host: str
    port: int
    max_length: int
    quantization: str
    extra_flags: List[str]
    cpu_percent: float
    memory_mb: int
    runtime_hours: float
    command: str

class LLMMonitor:
    def __init__(self):
        self.console = Console()
        pynvml.nvmlInit()
        self.device_count = pynvml.nvmlDeviceGetCount()

    def __del__(self):
        try:
            pynvml.nvmlShutdown()
        except:
            pass

    def get_gpu_metrics(self, index: int) -> GPUMetrics:
        """Get comprehensive GPU metrics"""
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)

        # Basic info
        name = pynvml.nvmlDeviceGetName(handle)
        uuid = pynvml.nvmlDeviceGetUUID(handle)

        # Memory
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        memory_used_mb = mem_info.used // 1024 // 1024
        memory_total_mb = mem_info.total // 1024 // 1024
        memory_util_pct = (mem_info.used / mem_info.total) * 100

        # Utilization
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = util.gpu
        except:
            gpu_util = 0

        # Temperature
        try:
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        except:
            temp = 0

        # Power
        try:
            power_w = pynvml.nvmlDeviceGetPowerUsage(handle) // 1000
        except:
            power_w = 0
        try:
            power_limit_w = pynvml.nvmlDeviceGetPowerManagementLimit(handle) // 1000
        except:
            power_limit_w = 0

        # Clocks
        try:
            mem_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
        except:
            mem_clock = 0
        try:
            graphics_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
        except:
            graphics_clock = 0

        # PCIe info
        try:
            pcie_gen = pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle)
            pcie_width = pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle)
            max_pcie_gen = pynvml.nvmlDeviceGetMaxPcieLinkGeneration(handle)
            max_pcie_width = pynvml.nvmlDeviceGetMaxPcieLinkWidth(handle)
        except:
            pcie_gen = pcie_width = max_pcie_gen = max_pcie_width = 0

        # Memory bandwidth calculation (theoretical max)
        # RTX 6000 Ada has 960 GB/s bandwidth
        memory_bandwidth_gbps = 960.0  # For RTX 6000 Ada Generation

        return GPUMetrics(
            index=index,
            name=name,
            uuid=uuid,
            memory_used_mb=memory_used_mb,
            memory_total_mb=memory_total_mb,
            memory_util_pct=memory_util_pct,
            gpu_util_pct=gpu_util,
            temperature_c=temp,
            power_w=power_w,
            power_limit_w=power_limit_w,
            memory_clock_mhz=mem_clock,
            graphics_clock_mhz=graphics_clock,
            pcie_gen=pcie_gen,
            pcie_width=pcie_width,
            max_pcie_gen=max_pcie_gen,
            max_pcie_width=max_pcie_width,
            memory_bandwidth_gbps=memory_bandwidth_gbps
        )

    def parse_karpo_command(self, cmdline: List[str]) -> Dict:
        """Parse karpo-decision server command line"""
        result = {
            'model_name': 'unknown',
            'model_path': '',
            'host': '127.0.0.1',
            'port': 0,
            'max_length': 0,
            'quantization': '',
            'extra_flags': []
        }

        for i, arg in enumerate(cmdline):
            if arg == '--checkpoint' and i + 1 < len(cmdline):
                path = cmdline[i + 1]
                result['model_path'] = path
                # Extract model name from path
                match = re.search(r'models--([^/]+)/snapshots', path)
                if match:
                    result['model_name'] = match.group(1).replace('--', '/')
            elif arg == '--host' and i + 1 < len(cmdline):
                result['host'] = cmdline[i + 1]
            elif arg == '--port' and i + 1 < len(cmdline):
                result['port'] = int(cmdline[i + 1])
            elif arg == '--max-length' and i + 1 < len(cmdline):
                result['max_length'] = int(cmdline[i + 1])
            elif arg == '--fp8':
                result['quantization'] = 'FP8'
            elif arg == '--graphs':
                result['extra_flags'].append('cuda-graphs')
            elif arg.startswith('--') and arg not in ['--checkpoint', '--host', '--port', '--max-length']:
                result['extra_flags'].append(arg[2:])

        return result

    def get_process_info(self, pid: int, gpu_index: int, gpu_mem_mb: int) -> Optional[ProcessInfo]:
        """Get detailed process information"""
        try:
            proc = psutil.Process(pid)
            cmdline = proc.cmdline()

            # Check if it's a karpo-decision server
            if 'karpo_decision.serve.server' not in ' '.join(cmdline):
                return None

            parsed = self.parse_karpo_command(cmdline)

            # Get process stats
            cpu_percent = proc.cpu_percent(interval=0.1)
            memory_mb = proc.memory_info().rss // 1024 // 1024
            create_time = proc.create_time()
            runtime_hours = (time.time() - create_time) / 3600

            return ProcessInfo(
                pid=pid,
                gpu_index=gpu_index,
                gpu_memory_mb=gpu_mem_mb,
                model_name=parsed['model_name'],
                model_path=parsed['model_path'],
                host=parsed['host'],
                port=parsed['port'],
                max_length=parsed['max_length'],
                quantization=parsed['quantization'],
                extra_flags=parsed['extra_flags'],
                cpu_percent=cpu_percent,
                memory_mb=memory_mb,
                runtime_hours=runtime_hours,
                command=' '.join(cmdline)
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None

    def get_gpu_processes(self) -> Dict[int, List[ProcessInfo]]:
        """Get all LLM processes grouped by GPU"""
        gpu_processes = {i: [] for i in range(self.device_count)}

        for i in range(self.device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                for proc in procs:
                    gpu_mem_mb = proc.usedGpuMemory // 1024 // 1024
                    proc_info = self.get_process_info(proc.pid, i, gpu_mem_mb)
                    if proc_info:
                        gpu_processes[i].append(proc_info)
            except pynvml.NVMLError:
                pass

        return gpu_processes

    def create_gpu_table(self, gpu_metrics: List[GPUMetrics]) -> Table:
        """Create GPU metrics table"""
        table = Table(title="🎮 GPU Metrics", box=box.ROUNDED, show_header=True, header_style="bold magenta")

        table.add_column("GPU", style="cyan", width=3)
        table.add_column("Name", style="green", width=24)
        table.add_column("Memory", style="yellow", width=20)
        table.add_column("Util", style="blue", width=8)
        table.add_column("Temp", style="red", width=7)
        table.add_column("Power", style="magenta", width=12)
        table.add_column("Clocks (M/G)", style="cyan", width=16)
        table.add_column("PCIe", style="white", width=10)

        for gpu in gpu_metrics:
            mem_bar = self._make_bar(gpu.memory_util_pct, 10)
            util_bar = self._make_bar(gpu.gpu_util_pct, 5)
            power_pct = (gpu.power_w / gpu.power_limit_w * 100) if gpu.power_limit_w > 0 else 0

            table.add_row(
                str(gpu.index),
                gpu.name[:24],
                f"{mem_bar} {gpu.memory_used_mb:,}MB / {gpu.memory_total_mb:,}MB",
                f"{util_bar} {gpu.gpu_util_pct}%",
                f"{gpu.temperature_c}°C",
                f"{gpu.power_w}W / {gpu.power_limit_w}W",
                f"{gpu.memory_clock_mhz}MHz / {gpu.graphics_clock_mhz}MHz",
                f"Gen{gpu.pcie_gen} x{gpu.pcie_width}"
            )

        return table

    def create_process_table(self, processes: List[ProcessInfo]) -> Table:
        """Create LLM process table"""
        table = Table(title="🚀 LLM Server Processes", box=box.ROUNDED, show_header=True, header_style="bold cyan")

        table.add_column("GPU", style="cyan", width=3)
        table.add_column("PID", style="yellow", width=7)
        table.add_column("Port", style="green", width=6)
        table.add_column("Model", style="magenta", width=35)
        table.add_column("VRAM", style="blue", width=10)
        table.add_column("Max Len", style="cyan", width=8)
        table.add_column("Quant", style="yellow", width=6)
        table.add_column("Flags", style="white", width=15)
        table.add_column("Runtime", style="green", width=10)

        for proc in sorted(processes, key=lambda p: (p.gpu_index, p.port)):
            runtime = str(timedelta(hours=proc.runtime_hours)).split('.')[0]
            flags = ','.join(proc.extra_flags[:2]) if proc.extra_flags else '-'

            table.add_row(
                str(proc.gpu_index),
                str(proc.pid),
                str(proc.port),
                proc.model_name[:35],
                f"{proc.gpu_memory_mb:,}MB",
                f"{proc.max_length:,}",
                proc.quantization or '-',
                flags,
                runtime
            )

        return table

    def create_capacity_table(self, gpu_metrics: List[GPUMetrics], processes: List[ProcessInfo]) -> Table:
        """Create capacity planning table"""
        table = Table(title="📊 Capacity Analysis", box=box.ROUNDED, show_header=True, header_style="bold green")

        table.add_column("Metric", style="cyan", width=30)
        table.add_column("Value", style="yellow", width=40)
        table.add_column("Notes", style="white", width=50)

        # Total calculations
        total_vram_mb = sum(g.memory_total_mb for g in gpu_metrics)
        total_used_mb = sum(g.memory_used_mb for g in gpu_metrics)
        total_free_mb = total_vram_mb - total_used_mb
        avg_util = sum(g.gpu_util_pct for g in gpu_metrics) / len(gpu_metrics)
        total_power_w = sum(g.power_w for g in gpu_metrics)
        total_power_limit_w = sum(g.power_limit_w for g in gpu_metrics)
        total_bandwidth_gbps = sum(g.memory_bandwidth_gbps for g in gpu_metrics)

        # Process calculations
        total_servers = len(processes)
        avg_vram_per_server = sum(p.gpu_memory_mb for p in processes) / total_servers if total_servers > 0 else 0

        table.add_row(
            "Total GPUs",
            f"{len(gpu_metrics)} x {gpu_metrics[0].name if gpu_metrics else 'N/A'}",
            "NVIDIA RTX 6000 Ada Generation"
        )
        table.add_row(
            "Total VRAM",
            f"{total_vram_mb:,}MB ({total_vram_mb/1024:.1f}GB)",
            f"Used: {total_used_mb:,}MB ({total_used_mb/total_vram_mb*100:.1f}%), Free: {total_free_mb:,}MB"
        )
        table.add_row(
            "Memory Bandwidth (Theoretical)",
            f"{total_bandwidth_gbps:.0f} GB/s total",
            f"{total_bandwidth_gbps/len(gpu_metrics):.0f} GB/s per GPU"
        )
        table.add_row(
            "Average GPU Utilization",
            f"{avg_util:.1f}%",
            "Current compute utilization across all GPUs"
        )
        table.add_row(
            "Total Power Draw",
            f"{total_power_w}W / {total_power_limit_w}W ({total_power_w/total_power_limit_w*100:.1f}%)",
            f"Max TDP: {total_power_limit_w}W"
        )
        table.add_row(
            "Active LLM Servers",
            str(total_servers),
            f"Distributed across {len(set(p.gpu_index for p in processes))} GPUs"
        )
        table.add_row(
            "Avg VRAM per Server",
            f"{avg_vram_per_server:,.0f}MB",
            f"Model: {processes[0].model_name if processes else 'N/A'}"
        )
        table.add_row(
            "Quantization",
            processes[0].quantization if processes else 'N/A',
            "FP8 reduces memory by ~2x vs FP16"
        )
        table.add_row(
            "Max Context Length",
            f"{processes[0].max_length:,} tokens" if processes else 'N/A',
            "Configured max sequence length"
        )

        # Theoretical throughput calculations (rough estimates)
        # Assuming ~100 tokens/sec per server in FP8
        est_throughput = total_servers * 100
        table.add_row(
            "Est. Throughput (decode)",
            f"~{est_throughput:,} tokens/sec total",
            f"~100 tokens/sec per server (FP8, batch=1)"
        )

        return table

    def create_model_detail_table(self, processes: List[ProcessInfo]) -> Table:
        """Create detailed model configuration table"""
        if not processes:
            return Table(title="🔧 Model Configuration", box=box.ROUNDED)

        table = Table(title="🔧 Model Configuration", box=box.ROUNDED, show_header=True, header_style="bold yellow")

        table.add_column("Setting", style="cyan", width=25)
        table.add_column("Value", style="yellow", width=80)

        proc = processes[0]  # Use first process as template

        table.add_row("Model Name", proc.model_name)
        table.add_row("Model Path", proc.model_path[:80])
        table.add_row("Host:Port Range", f"{proc.host}:{min(p.port for p in processes)}-{max(p.port for p in processes)}")
        table.add_row("Quantization", proc.quantization or "None")
        table.add_row("Max Context Length", f"{proc.max_length:,} tokens")
        table.add_row("Extra Flags", ', '.join(proc.extra_flags) if proc.extra_flags else "None")
        table.add_row("Server Module", "karpo_decision.serve.server")
        table.add_row("Launcher", "torchrun --standalone --nproc_per_node 1")

        return table

    def _make_bar(self, percent: float, width: int = 10) -> str:
        """Create a visual bar chart"""
        filled = int(percent / 100 * width)
        empty = width - filled
        return f"[{'█' * filled}{'░' * empty}]"

    def display_status(self):
        """Display comprehensive status"""
        self.console.clear()

        # Gather all metrics
        gpu_metrics = [self.get_gpu_metrics(i) for i in range(self.device_count)]
        gpu_processes = self.get_gpu_processes()
        all_processes = [p for procs in gpu_processes.values() for p in procs]

        # Header
        self.console.print(Panel.fit(
            "[bold cyan]LLM Server Status Monitor[/bold cyan]\n"
            f"[dim]Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}[/dim]",
            border_style="cyan"
        ))

        # GPU Metrics
        self.console.print()
        self.console.print(self.create_gpu_table(gpu_metrics))

        # Process Table
        self.console.print()
        self.console.print(self.create_process_table(all_processes))

        # Model Configuration
        if all_processes:
            self.console.print()
            self.console.print(self.create_model_detail_table(all_processes))

        # Capacity Analysis
        self.console.print()
        self.console.print(self.create_capacity_table(gpu_metrics, all_processes))

        # Footer with key metrics
        total_vram_gb = sum(g.memory_total_mb for g in gpu_metrics) / 1024
        used_vram_gb = sum(g.memory_used_mb for g in gpu_metrics) / 1024
        avg_temp = sum(g.temperature_c for g in gpu_metrics) / len(gpu_metrics)

        self.console.print()
        self.console.print(Panel(
            f"[bold]Summary:[/bold] "
            f"{len(gpu_metrics)} GPUs | "
            f"VRAM: {used_vram_gb:.1f}GB / {total_vram_gb:.1f}GB | "
            f"Servers: {len(all_processes)} | "
            f"Avg Temp: {avg_temp:.0f}°C",
            border_style="green"
        ))

def main():
    try:
        monitor = LLMMonitor()
        monitor.display_status()
    except KeyboardInterrupt:
        print("\nExiting...")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
