#!/usr/bin/env python3
"""Read-only Linux MAGI-2 measurement; no cache drops or benchmark writes.

Block counters use Linux's 512-byte accounting sectors. PID read_bytes is
storage-layer accounting, while diskstats is physical device-wide traffic.
NVML PCIe RX/TX are instantaneous KB/s samples, not exact cumulative counters.
"""
import argparse
import ctypes
import datetime as dt
import json
import math
import os
import pathlib
import re
import statistics
import sys
import time

GIB = 2**30
STEP = re.compile(r"\[MAGI2-W4A8\] Step (\d+)/(\d+) in ([0-9.]+)s")
CACHE = re.compile(r"\[MAGI2-CACHE\] (.*)")
START = re.compile(r"\[MAGI2-W4A8\] Denoising \d+ tokens")
FINISH = re.compile(r"\[MAGI2-W4A8\] Denoising finished")

def counters(path):
    result = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                key, _, value = line.partition(":")
                m = re.match(r"\s*(\d+)\b", value)
                if m:
                    result[key] = int(m.group(1))
    except OSError:
        pass
    return result

def disks(names):
    out = {}
    try:
        with open("/proc/diskstats", encoding="utf-8") as f:
            for line in f:
                xs = line.split()
                if len(xs) < 14 or xs[2] not in names:
                    continue
                out[xs[2]] = dict(read_bytes=int(xs[5])*512,
                                  write_bytes=int(xs[9])*512,
                                  reads=int(xs[3]), writes=int(xs[7]),
                                  read_ms=int(xs[6]), io_ms=int(xs[12]))
    except OSError:
        pass
    return out

class Memory(ctypes.Structure):
    _fields_ = [(k, ctypes.c_ulonglong) for k in ("total","free","used")]

class Util(ctypes.Structure):
    _fields_ = [(k, ctypes.c_uint) for k in ("gpu","memory")]

class NVML:
    def __init__(self,index):
        self.lib = None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            handle = ctypes.c_void_p()
            if lib.nvmlInit_v2():
                return
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index),ctypes.byref(handle)):
                lib.nvmlShutdown()
                return
            self.lib, self.handle = lib,handle
        except (OSError, AttributeError):
            pass

    def get(self):
        if not self.lib:
            return {}
        out = {}
        mem = Memory()
        util = Util()
        if not self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(mem)):
            out.update(vram_used_bytes=mem.used, vram_free_bytes=mem.free, vram_total_bytes=mem.total)
        if not self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util)):
            out.update(gpu_util_pct=util.gpu, memory_util_pct=util.memory)
        power=ctypes.c_uint()
        temp=ctypes.c_uint()
        try:
            if not self.lib.nvmlDeviceGetPowerUsage(self.handle,ctypes.byref(power)):
                out["power_mw"]=power.value
        except AttributeError:
            pass
        try:
            if not self.lib.nvmlDeviceGetTemperature(self.handle,ctypes.c_uint(0),ctypes.byref(temp)):
                out["temperature_c"]=temp.value
        except AttributeError:
            pass
        for kind,key in [(0,"pcie_tx_kB_s"),(1,"pcie_rx_kB_s")]:
            value=ctypes.c_uint()
            try:
                if not self.lib.nvmlDeviceGetPcieThroughput(self.handle,ctypes.c_uint(kind),ctypes.byref(value)):
                    out[key]=value.value
            except AttributeError:
                pass
        for func,key in [("nvmlDeviceGetCurrPcieLinkGeneration","pcie_gen"),
                         ("nvmlDeviceGetCurrPcieLinkWidth","pcie_width")]:
            value=ctypes.c_uint()
            try:
                if not getattr(self.lib,func)(self.handle,ctypes.byref(value)):
                    out[key]=value.value
            except AttributeError:
                pass
        return out

    def close(self):
        if self.lib:
            self.lib.nvmlShutdown()
            self.lib=None

def snap(pid,names,nvml):
    mem=counters("/proc/meminfo")
    proc=counters(f"/proc/{pid}/io") if pid else {}
    st=counters(f"/proc/{pid}/status") if pid else {}
    # /proc/*/status and /proc/meminfo are KiB; /proc/*/io is bytes.
    return dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                mono=time.monotonic(),
                pid=pid, proc_io={k:proc[k] for k in ("read_bytes","write_bytes","rchar","wchar") if k in proc},
                proc_rss_bytes=st.get("VmRSS",0)*1024 if "VmRSS" in st else None,
                mem_available_bytes=mem.get("MemAvailable",0)*1024 if "MemAvailable" in mem else None,
                swap_free_bytes=mem.get("SwapFree",0)*1024 if "SwapFree" in mem else None,
                disks=disks(names), gpu=nvml.get())

def cache_fields(line):
    match=CACHE.search(line)
    if not match:return {}
    out={}
    for k,v in re.findall(r"([\w]+)=(-?\d+(?:\.\d+)?)",match.group(1)):
        out[k]=float(v) if "." in v else int(v)
    return out

def watch(a,nvml):
    path=pathlib.Path(a.log)
    pos=path.stat().st_size if path.exists() and not a.from_start else 0
    pending=b""
    saved_cache={}
    with open(a.output,"x",encoding="utf-8") as f:
        def emit(kind, **kw):
            row=snap(a.pid,a.disk,nvml)
            row.update(kind=kind,**kw)
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
            f.flush()
        emit("watch_start",log=str(path),log_offset=pos)
        try:
            while True:
                new=b""
                try:
                    with path.open("rb") as log:
                        if path.stat().st_size < pos:
                            pos=0;pending=b""
                        log.seek(pos)
                        new=log.read()
                        pos=log.tell()
                except OSError:
                    pass
                if new:
                    lines=(pending+new).split(b"\n"); pending=lines.pop()
                    for b in lines:
                        line=b.decode("utf-8",errors="replace").strip()
                        if START.search(line):
                            saved_cache={}
                            emit("denoise_start",line=line)
                        cf=cache_fields(line)
                        if cf:
                            saved_cache=cf
                            emit("cache",line=line,cache=cf)
                        m=STEP.search(line)
                        if m:
                            step,total,t=int(m[1]),int(m[2]),float(m[3])
                            emit("step",step=step,total=total,step_seconds=t,cache=saved_cache,line=line)
                            if a.until_step and step >= a.until_step:
                                return
                        if FINISH.search(line):
                            emit("denoise_finish",line=line)
                            if a.until_finish: return
                emit("sample")
                if a.pid and not pathlib.Path(f"/proc/{a.pid}").exists():
                    emit("pid_gone");return
                time.sleep(a.interval)
        except KeyboardInterrupt:
            emit("watch_stop")

def delta(a,b):
    out={"sample_elapsed_s":round(b["mono"]-a["mono"],3)}
    for k in ("read_bytes","write_bytes","rchar","wchar"):
        if k in a["proc_io"] and k in b["proc_io"]:
            n=b["proc_io"][k]-a["proc_io"][k]
            out["proc_"+k+"_gib"]=round(n/GIB,4) if n>=0 else None
    for name in a["disks"].keys() & b["disks"].keys():
        x,y=a["disks"][name],b["disks"][name]
        out["disk_"+name]={k+"_gib": round((y[k]-x[k])/GIB,4) if y[k]>=x[k] else None
                          for k in ("read_bytes","write_bytes")}
    return out

def report(filename):
    rows=[json.loads(x) for x in pathlib.Path(filename).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows: raise SystemExit("empty measurement")
    base=rows[0]
    steps=[]
    for r in rows:
        if r.get("kind")=="denoise_start":base=r
        if r.get("kind")=="step":
            d=delta(base,r)
            d.update(step=r["step"],step_seconds=r["step_seconds"],cache=r.get("cache",{}))
            steps.append(d);base=r
    # The rates are point samples; report mean and max, not claimed exact transfer volume.
    samples=[r for r in rows if r.get("kind") in ("sample","watch_start","step")]
    def extrema(key):
        values=[r[key]/GIB for r in samples if isinstance(r.get(key),int)]
        return {"min_gib":round(min(values),3),"max_gib":round(max(values),3)} if values else {}
    gpu={}
    for key in ("pcie_tx_kB_s","pcie_rx_kB_s","gpu_util_pct","pcie_gen","pcie_width"):
        vs=[r["gpu"][key] for r in samples if key in r["gpu"]]
        if vs: gpu[key]={"mean":round(statistics.mean(vs),1),"max":max(vs),"samples":len(vs)}
    vr=[r["gpu"]["vram_used_bytes"]/GIB for r in samples if "vram_used_bytes" in r["gpu"]]
    if vr:gpu["peak_observed_vram_gib"]=round(max(vr),3)
    times=[r["step_seconds"] for r in steps if r["step"]>1]
    result={"total_observed":delta(rows[0],rows[-1]),"steps":steps,
            "warm_step_median_seconds":round(statistics.median(times),3) if times else None,
            "host_available":extrema("mem_available_bytes"),"process_RSS":extrema("proc_rss_bytes"),
            "swap_free":extrema("swap_free_bytes"),"gpu_sampled":gpu,
            "note":"Block-device data are device-wide; process io includes the indicated PID. PCIe rates are sampled and unsupported NVML fields are omitted. Step-boundary counters have up to one poll-interval timing uncertainty."}
    print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("snapshot")
    w=sub.add_parser("watch")
    for p in (s,w):
        p.add_argument("--pid",type=int,required=True)
        p.add_argument("--disk",action="append",required=True,help="Whole physical block device kernel name e.g. nvme0n1. Repeat only for distinct physical devices, never partition and parent.")
        p.add_argument("--gpu",type=int,default=0)
    s.add_argument("--output")
    w.add_argument("--log",required=True)
    w.add_argument("--output",required=True,help="New JSONL file; will not overwrite")
    w.add_argument("--interval",type=float,default=1.0)
    w.add_argument("--from-start",action="store_true",help="Only for a new empty log; historical data have no historical counters.")
    w.add_argument("--until-step",type=int)
    w.add_argument("--until-finish",action="store_true")
    r=sub.add_parser("report");r.add_argument("file")
    d=sub.add_parser("diff");d.add_argument("before");d.add_argument("after")
    a=ap.parse_args()
    if a.cmd=="report":report(a.file);return
    if a.cmd=="diff":
        print(json.dumps(delta(json.loads(pathlib.Path(a.before).read_text()),json.loads(pathlib.Path(a.after).read_text())),indent=2));return
    if sys.platform!="linux":raise SystemExit("snapshot/watch require Linux /proc")
    if any("/" in x for x in a.disk):raise SystemExit("provide block-device names, not /dev paths")
    if len(a.disk)!=len(set(a.disk)):raise SystemExit("duplicate disk names")
    if set(disks(a.disk)) != set(a.disk):raise SystemExit("unknown physical disk name(s)")
    if not pathlib.Path(f"/proc/{a.pid}/io").exists():raise SystemExit("unknown PID")
    nvml=NVML(a.gpu)
    try:
        if a.cmd=="snapshot":
            row=json.dumps(snap(a.pid,a.disk,nvml),indent=2)
            if a.output:
                with open(a.output,"x",encoding="utf-8") as f:f.write(row+"\n")
            else:print(row)
        else:
            if not math.isfinite(a.interval) or a.interval < 0.2:raise SystemExit("interval must be >= 0.2s")
            watch(a,nvml)
    finally:nvml.close()
if __name__=="__main__":main()
