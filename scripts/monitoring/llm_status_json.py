#!/usr/bin/env python3
"""
LLM Server Status - JSON export mode
Exports all metrics as JSON for programmatic analysis
"""

import json
import sys
import time
from pathlib import Path

# Import the monitor class
sys.path.insert(0, str(Path(__file__).parent))
from llm_status import LLMMonitor
import pynvml

def export_metrics_json():
    """Export all metrics as structured JSON"""
    pynvml.nvmlInit()
    monitor = LLMMonitor()

    # Gather metrics
    gpu_metrics = [monitor.get_gpu_metrics(i) for i in range(monitor.device_count)]
    gpu_processes = monitor.get_gpu_processes()
    all_processes = [p for procs in gpu_processes.values() for p in procs]

    # Build JSON structure
    data = {
        "timestamp": time.time(),
        "timestamp_iso": time.strftime('%Y-%m-%dT%H:%M:%S'),
        "system": {
            "total_gpus": len(gpu_metrics),
            "gpu_model": gpu_metrics[0].name if gpu_metrics else None,
            "cuda_driver": pynvml.nvmlSystemGetDriverVersion(),
        },
        "gpus": [],
        "processes": [],
        "summary": {}
    }

    # GPU metrics
    for gpu in gpu_metrics:
        data["gpus"].append({
            "index": gpu.index,
            "name": gpu.name,
            "uuid": gpu.uuid,
            "memory": {
                "used_mb": gpu.memory_used_mb,
                "total_mb": gpu.memory_total_mb,
                "utilization_pct": round(gpu.memory_util_pct, 2),
                "free_mb": gpu.memory_total_mb - gpu.memory_used_mb
            },
            "compute": {
                "utilization_pct": gpu.gpu_util_pct,
                "temperature_c": gpu.temperature_c,
            },
            "power": {
                "usage_w": gpu.power_w,
                "limit_w": gpu.power_limit_w,
                "utilization_pct": round((gpu.power_w / gpu.power_limit_w * 100) if gpu.power_limit_w > 0 else 0, 2)
            },
            "clocks": {
                "memory_mhz": gpu.memory_clock_mhz,
                "graphics_mhz": gpu.graphics_clock_mhz
            },
            "pcie": {
                "current_gen": gpu.pcie_gen,
                "current_width": gpu.pcie_width,
                "max_gen": gpu.max_pcie_gen,
                "max_width": gpu.max_pcie_width
            },
            "bandwidth": {
                "theoretical_max_gbps": gpu.memory_bandwidth_gbps
            }
        })

    # Process information
    for proc in all_processes:
        data["processes"].append({
            "pid": proc.pid,
            "gpu_index": proc.gpu_index,
            "port": proc.port,
            "model": {
                "name": proc.model_name,
                "path": proc.model_path,
                "max_length": proc.max_length,
                "quantization": proc.quantization
            },
            "resources": {
                "gpu_memory_mb": proc.gpu_memory_mb,
                "system_memory_mb": proc.memory_mb,
                "cpu_percent": round(proc.cpu_percent, 2)
            },
            "config": {
                "host": proc.host,
                "extra_flags": proc.extra_flags
            },
            "runtime": {
                "hours": round(proc.runtime_hours, 2),
                "days": round(proc.runtime_hours / 24, 2)
            }
        })

    # Summary statistics
    total_vram_mb = sum(g.memory_total_mb for g in gpu_metrics)
    total_used_mb = sum(g.memory_used_mb for g in gpu_metrics)

    data["summary"] = {
        "vram": {
            "total_mb": total_vram_mb,
            "total_gb": round(total_vram_mb / 1024, 2),
            "used_mb": total_used_mb,
            "used_gb": round(total_used_mb / 1024, 2),
            "free_mb": total_vram_mb - total_used_mb,
            "free_gb": round((total_vram_mb - total_used_mb) / 1024, 2),
            "utilization_pct": round((total_used_mb / total_vram_mb * 100), 2)
        },
        "compute": {
            "avg_utilization_pct": round(sum(g.gpu_util_pct for g in gpu_metrics) / len(gpu_metrics), 2) if gpu_metrics else 0,
            "avg_temperature_c": round(sum(g.temperature_c for g in gpu_metrics) / len(gpu_metrics), 1) if gpu_metrics else 0
        },
        "power": {
            "total_usage_w": sum(g.power_w for g in gpu_metrics),
            "total_limit_w": sum(g.power_limit_w for g in gpu_metrics),
            "utilization_pct": round((sum(g.power_w for g in gpu_metrics) / sum(g.power_limit_w for g in gpu_metrics) * 100), 2) if gpu_metrics else 0
        },
        "bandwidth": {
            "total_theoretical_gbps": sum(g.memory_bandwidth_gbps for g in gpu_metrics),
            "per_gpu_theoretical_gbps": gpu_metrics[0].memory_bandwidth_gbps if gpu_metrics else 0
        },
        "processes": {
            "total_count": len(all_processes),
            "gpus_in_use": len(set(p.gpu_index for p in all_processes)),
            "avg_vram_per_process_mb": round(sum(p.gpu_memory_mb for p in all_processes) / len(all_processes), 0) if all_processes else 0,
            "total_ports": sorted(list(set(p.port for p in all_processes))),
            "estimated_throughput_tokens_per_sec": len(all_processes) * 100  # Rough estimate
        }
    }

    pynvml.nvmlShutdown()
    return data

def main():
    try:
        data = export_metrics_json()
        print(json.dumps(data, indent=2))
    except Exception as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
