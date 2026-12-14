#!/usr/bin/env python3
"""Sample NFS and network health; optionally probe file-operation latency."""
import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


def command(args, timeout=5):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def mount_for(path):
    result = command(["findmnt", "-J", "-T", str(path), "-o", "TARGET,SOURCE,FSTYPE,OPTIONS"])
    try:
        return json.loads(result["stdout"])["filesystems"][0]
    except (KeyError, ValueError, IndexError):
        raise RuntimeError(f"Cannot determine mount for {path}: {result}")


def nfs_counters(target):
    with open('/proc/self/mountstats', encoding='utf-8') as stream:
        sections = stream.read().split('device ')
    for section in sections:
        first = section.splitlines()[0] if section else ''
        marker = f' mounted on {target} with fstype nfs'
        if marker not in first:
            continue
        operations = {}
        for line in section.splitlines():
            fields = line.strip().split()
            if len(fields) >= 9 and fields[0].endswith(':'):
                try:
                    operations[fields[0][:-1]] = [int(x) for x in fields[1:]]
                except ValueError:
                    continue
        return operations
    return {}


def network_counters(interface):
    root = Path('/sys/class/net') / interface / 'statistics'
    names = ('rx_bytes', 'tx_bytes', 'rx_errors', 'tx_errors', 'rx_dropped', 'tx_dropped', 'rx_missed_errors')
    values = {}
    for name in names:
        try:
            values[name] = int((root / name).read_text().strip())
        except OSError:
            pass
    return values


def route_for(host):
    result = command(['ip', '-j', 'route', 'get', host])
    try:
        return json.loads(result['stdout'])[0]
    except (ValueError, KeyError, IndexError):
        return {}


def op_rates(before, after, seconds):
    out = {}
    for name in ('GETATTR', 'LOOKUP', 'ACCESS', 'READ', 'WRITE', 'CREATE', 'REMOVE', 'RENAME', 'READDIR', 'COMMIT'):
        if name not in before or name not in after:
            continue
        diff = [b-a for a, b in zip(before[name], after[name])]
        if len(diff) < 8 or any(x < 0 for x in diff):
            continue
        ops, transmissions = diff[0], diff[1]
        out[name] = {'operations': ops, 'ops_per_sec': round(ops / seconds, 2),
                     'retransmissions': max(0, transmissions - ops),
                     'avg_queue_ms': round(diff[5] / ops, 3) if ops else None,
                     'avg_rtt_ms': round(diff[6] / ops, 3) if ops else None,
                     'avg_execution_ms': round(diff[7] / ops, 3) if ops else None}
    return out


def percentile(values, p):
    values = sorted(values)
    return round(values[max(0, math.ceil(len(values)*p)-1)], 3)


def probe(directory, count, size):
    timings = {name: [] for name in ('create_write', 'stat', 'rename', 'delete')}
    with tempfile.TemporaryDirectory(prefix='.nfs-diagnostic-', dir=directory) as temp:
        base = Path(temp)
        data = b'x' * size
        def measure(name, operation):
            start = time.perf_counter_ns()
            operation()
            timings[name].append((time.perf_counter_ns()-start)/1e6)
        for i in range(count):
            original, renamed = base / f'{i}.tmp', base / f'{i}.renamed'
            measure('create_write', lambda: original.write_bytes(data))
            measure('stat', original.stat)
            measure('rename', lambda: original.rename(renamed))
            measure('delete', renamed.unlink)
    return {name: {'count': len(values), 'median_ms': percentile(values, .5),
                   'p95_ms': percentile(values, .95), 'max_ms': round(max(values), 3)}
            for name, values in timings.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mount', default='.', help='path on the filesystem to inspect')
    parser.add_argument('--duration', type=int, default=10, help='passive sample duration in seconds (default: 10)')
    parser.add_argument('--probe', action='store_true', help='create and delete a bounded set of temporary files')
    parser.add_argument('--compare', help='also run the active probe in this directory; requires --probe')
    parser.add_argument('--files', type=int, default=20, help='files per active probe (1–1000; default: 20)')
    parser.add_argument('--size', type=int, default=4096, help='bytes per file (0–1048576; default: 4096)')
    parser.add_argument('--json', metavar='FILE', help='write a JSON report to FILE')
    args = parser.parse_args()
    if not 1 <= args.duration <= 3600 or not 1 <= args.files <= 1000 or not 0 <= args.size <= 1048576:
        parser.error('duration must be 1–3600, files 1–1000 and size 0–1048576')
    if args.compare and not args.probe:
        parser.error('--compare requires --probe')
    path = Path(args.mount).resolve()
    mount = mount_for(path)
    is_nfs = mount.get('fstype', '').startswith('nfs')
    host = mount['source'].split(':', 1)[0] if is_nfs else None
    try:
        address = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0] if host else None
    except socket.gaierror:
        address = host
    route = route_for(address) if address else {}
    interface = route.get('dev')
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'path': str(path),
              'mount': mount, 'route': route, 'duration_seconds': args.duration,
              'limitations': ['NFS metrics are interval averages, not latency percentiles.',
                              'Network counters cover the entire interface, not only NFS.',
                              'Client measurements alone cannot isolate network and server latency.']}
    print(f"Sampling {path} ({mount['source']}, {mount['fstype']}) for {args.duration}s...", file=sys.stderr)
    first_nfs = nfs_counters(mount['target']) if is_nfs else {}
    first_net = network_counters(interface) if interface else {}
    start = time.monotonic()
    time.sleep(args.duration)
    elapsed = time.monotonic() - start
    second_nfs = nfs_counters(mount['target']) if is_nfs else {}
    second_net = network_counters(interface) if interface else {}
    report['nfs_operations'] = op_rates(first_nfs, second_nfs, elapsed)
    if first_net and second_net:
        delta = {k: second_net[k]-v for k, v in first_net.items() if k in second_net and second_net[k] >= v}
        report['network'] = {'interface': interface, 'rx_mbps': round(delta.get('rx_bytes', 0)*8/elapsed/1e6, 2),
                             'tx_mbps': round(delta.get('tx_bytes', 0)*8/elapsed/1e6, 2), 'counter_delta': delta}
        try:
            report['network']['link_speed_mbps'] = int((Path('/sys/class/net') / interface / 'speed').read_text())
        except (OSError, ValueError):
            pass
    if host:
        report['ping'] = command(['ping', '-n', '-c', '3', '-W', '2', host], timeout=10)
        report['tcp'] = command(['ss', '-ti', 'dst', f'{address}:2049'])
    report['tools'] = {name: shutil.which(name) for name in ('nfsiostat', 'mountstats', 'nfsstat', 'fio', 'ethtool')}
    if args.probe:
        report['probes'] = {}
        for item in [path] + ([Path(args.compare).resolve()] if args.compare else []):
            print(f'Running active probe in {item}...', file=sys.stderr)
            try:
                report['probes'][str(item)] = {'mount': mount_for(item), 'results': probe(item, args.files, args.size)}
            except OSError as exc:
                report['probes'][str(item)] = {'error': str(exc)}
        report['limitations'].append('File probes use buffered I/O and warm metadata; they are not durable-write or bulk-throughput benchmarks.')
    output = json.dumps(report, indent=2)
    print(f"Mount: {mount['target']} ({mount['source']}, {mount['fstype']})")
    if 'network' in report:
        net = report['network']
        print(f"Interface {net['interface']}: RX {net['rx_mbps']} Mbps, TX {net['tx_mbps']} Mbps; link {net.get('link_speed_mbps', 'unknown')} Mbps")
    if report['nfs_operations']:
        print('NFS operation             ops/s    avg RTT ms    avg queue ms   avg execution ms')
        for name, stats in report['nfs_operations'].items():
            if stats['operations']:
                print(f"{name:20} {stats['ops_per_sec']:8.2f} {stats['avg_rtt_ms']:13.3f} {stats['avg_queue_ms']:15.3f} {stats['avg_execution_ms']:18.3f}")
    if args.probe:
        for location, result in report['probes'].items():
            print(f"Probe {location}:")
            if 'error' in result:
                print(f"  Error: {result['error']}")
            else:
                for name, stats in result['results'].items():
                    print(f"  {name}: median {stats['median_ms']} ms, p95 {stats['p95_ms']} ms, max {stats['max_ms']} ms")
    if args.json:
        Path(args.json).write_text(output + '\n', encoding='utf-8')
        print(f'JSON report: {args.json}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
