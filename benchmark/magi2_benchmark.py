#!/usr/bin/env python3
"""Reproduce a single-clip MAGI-2 ComfyUI benchmark, with optional local telemetry.

Standard-library only. Requires an already configured MAGI-2 ComfyUI instance.
Never starts/stops the server, modifies weights, changes global configuration,
clears caches, or sends a global interrupt. Run only on a dedicated idle GPU.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit, quote
import uuid

import magi2_metrics as metrics

PRESETS = {"safe103": (103.0, 22.0), "experimental107": (107.0, 22.0)}
DEFAULT_PROMPT = ("A red fox walks across fresh snow beside a quiet pine forest at sunrise. "
                  "Low golden sunlight illuminates the fur and falling snow. Soft wind moves "
                  "through the pines with gentle crunching footsteps. No music or speech.")
GIB = 2**30

class BenchError(RuntimeError): pass

class API:
    def __init__(self, url):
        self.base=url.rstrip('/')
        u=urlsplit(self.base)
        if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query or u.fragment:
            raise BenchError('Pass an http(s) server address without credentials, query or fragment.')
    def request(self, endpoint, body=None):
        data=json.dumps(body).encode('utf-8') if body is not None else None
        req=urllib.request.Request(self.base+endpoint,data=data,headers={'Content-Type':'application/json'} if data is not None else {})
        try:
            with urllib.request.urlopen(req,timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            # Avoid copying a private prompt/model path out of a server error body.
            raise BenchError(f'HTTP {e.code} from {endpoint.split("/")[1]}') from e
        except (OSError, ValueError) as e:
            raise BenchError(f'Cannot read {endpoint.split("/")[1]}: {type(e).__name__}') from e

    def assert_idle(self):
        q=self.request('/queue')
        if not isinstance(q,dict) or 'queue_running' not in q or 'queue_pending' not in q:
            raise BenchError('Unexpected queue response; no prompt submitted.')
        if q['queue_running'] or q['queue_pending']:
            raise BenchError('ComfyUI queue is not idle; do not overlap benchmarks.')

    def check_nodes(self, graph):
        infos={}
        for cls in sorted({node['class_type'] for node in graph.values()}):
            info=self.request('/object_info/'+quote(cls,safe=''))
            if not info.get(cls): raise BenchError(f'Missing node: {cls}')
            infos[cls]=info[cls]
        for node in graph.values():
            required=infos[node['class_type']].get('input',{}).get('required',{})
            for key,val in node['inputs'].items():
                if key in required:
                    kind=required[key][0]
                    if isinstance(kind,list) and isinstance(val,str) and val not in kind:
                        raise BenchError(f'{node["class_type"]}.{key} is unavailable; verify model/LoRA/node version.')


def make_graph(a, tag):
    ram,vram=PRESETS[a.preset]
    graph={
       '1':{'class_type':'MAGI2LoadModel','inputs':{'model':a.model,'ram_gb':ram,'vram_preset':'Manual','vram_cache_gb':vram,
            'experts_per_batch':16,'token_chunk':512,'prefetch':True,'fast_grouped_mm':True,'direct_io':True,
            'model_path_override':'','progressive_experts_dir':'Auto','progressive_bpw':'Auto'}},
       '2':{'class_type':'MAGI2W4A8TextEncode','inputs':{'text_encoder':'auto','prompt':a.prompt,'tokenizer_dir':''}},
       '3':{'class_type':'MAGI2EmptyLatent','inputs':{'width':640,'height':352,'seconds':5.0,'fps':12.5,'batch_size':1,'vae_name':'auto'}},
       '4':{'class_type':'MAGI2Sampler','inputs':{'model':['1',0],'positive':['2',0],'latent_image':['3',0],
            'seed':a.seed,'steps':a.steps,'sampler_name':'euler','scheduler':'magi2_shifted','speed_mode':'Exact',
            'live_metrics':True,'top_k':8,'video_shift':7.0,'audio_shift':3.0,'attention_backend':'Default',
            'spark_keep_percent':30.0,'spark_warmup':'Flash H8','preview_step':0,'save_resume_checkpoint':False}},
       '5':{'class_type':'MAGI2Decode','inputs':{'samples':['4',0],'video_decoder':'auto','audio_decoder':'auto',
            'tile_size':256,'audio_stats_override':'','clip_index':0}},
       '6':{'class_type':'CreateVideo','inputs':{'images':['5',0],'audio':['5',1],'fps':['5',2]}},
       '7':{'class_type':'SaveVideo','inputs':{'video':['6',0],'filename_prefix':'benchmarks/'+tag,'format':'mp4','codec':'auto'}}}
    if a.lora:
        graph['8']={'class_type':'MAGI2W4A8LoadLoRA','inputs':{'model':['1',0],'lora':a.lora,'strength':1.0,
                   'lora_path_override':'','skip_layers':'auto'}}
        graph['4']['inputs']['model']=['8',0]
    return graph


class LogTail:
    """Read only new lines in a dedicated server log; never include raw text in reports."""
    def __init__(self,path):
        self.path=Path(path) if path else None
        self.pos=self.path.stat().st_size if self.path else 0
        self.pending=b''; self.cache={}
    def events(self):
        if not self.path:return []
        st=self.path.stat()
        if st.st_size<self.pos: raise BenchError('Log was rotated/truncated during the run; stop measuring.')
        with self.path.open('rb') as f:
            f.seek(self.pos); new=f.read(); self.pos=f.tell()
        if not new:return []
        rows=(self.pending+new).split(b'\n');self.pending=rows.pop()
        out=[]
        for row in rows:
            line=row.decode('utf-8',errors='replace').strip()
            if metrics.START.search(line): self.cache={};out.append({'kind':'denoise_start'})
            cf=metrics.cache_fields(line)
            if cf and 'step' in cf:
                self.cache=cf;out.append({'kind':'cache','cache':cf})
            m=metrics.STEP.search(line)
            if m:
                n,total,t=int(m[1]),int(m[2]),float(m[3])
                out.append({'kind':'step','step':n,'total':total,'step_seconds':t,'cache':dict(self.cache)})
            if metrics.FINISH.search(line): out.append({'kind':'denoise_finish'})
        return out


class Monitor:
    def __init__(self,a):
        self.a=a;self.nvml=None;self.tail=LogTail(a.log)
        if a.pid is not None or a.disk:
            if sys.platform!='linux':raise BenchError('Local PID/disk telemetry requires Linux.')
        if a.pid is not None and not Path(f'/proc/{a.pid}/io').is_file():raise BenchError('Unknown/inaccessible server PID.')
        if len(set(a.disk))!=len(a.disk) or any('/' in d or not d for d in a.disk):raise BenchError('Use unique whole block-device names, not /dev paths.')
        for d in a.disk:
            if Path('/sys/class/block',d,'partition').exists():raise BenchError(f'{d} is a partition; measure its whole device instead.')
        if set(metrics.disks(a.disk))!=set(a.disk):raise BenchError('Unknown disk counter name(s).')
        if sys.platform=='linux' and not a.remote:
            self.nvml=metrics.NVML(a.gpu)
        self.baseline=None;self.warned=set();self.rows=[];self.warning_list=[]
    def snapshot(self):
        if self.nvml is not None:
            return metrics.snap(self.a.pid,self.a.disk,self.nvml)
        return dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),mono=time.monotonic(),pid=None,
                    proc_io={},proc_rss_bytes=None,mem_available_bytes=None,swap_free_bytes=None,disks={},gpu={})
    def preflight(self):
        self.baseline=self.snapshot()
        if self.a.remote:return
        ram,vram=PRESETS[self.a.preset];s=self.baseline
        if s['mem_available_bytes'] is None or 'vram_free_bytes' not in s['gpu']:
            raise BenchError('Cannot read local RAM/NVML. Run on Linux server, or use --remote after manually verifying free RAM/VRAM.')
        r=s['mem_available_bytes']/GIB;g=s['gpu']['vram_free_bytes']/GIB
        # Conservative 640x352/5s only. Real peak depends on runtime, not just weights.
        if r<ram+self.a.host_reserve or g<vram+8:
            raise BenchError(f'Insufficient idle headroom: available RAM={r:.2f} GiB, free GPU={g:.2f} GiB; require RAM>={ram+self.a.host_reserve:g}, GPU>={vram+8:g}.')
    def warnings(self,row):
        mem=row.get('mem_available_bytes');free=row.get('gpu',{}).get('vram_free_bytes')
        swap=row.get('swap_free_bytes');orig=self.baseline.get('swap_free_bytes') if self.baseline else None
        checks=[('host_low',mem is not None and mem<8*GIB,'Host available RAM < 8 GiB'),
                ('gpu_low',free is not None and free<GIB,'GPU free memory < 1 GiB'),
                ('swap_growth',swap is not None and orig is not None and orig-swap>128*2**20,'Swap use grew more than 128 MiB')]
        for code,active,msg in checks:
            if active and code not in self.warned:
                self.warned.add(code);self.warning_list.append(code)
                print('WARNING:',msg+'. If generation becomes unstable, stop only your benchmark in the dedicated ComfyUI instance.',file=sys.stderr,flush=True)
    def emit(self,f,kind,**extra):
        r=self.snapshot();r.update(kind=kind,**extra)
        self.rows.append(r);f.write(json.dumps(r)+'\n');f.flush();self.warnings(r)
        return r
    def poll(self,f):
        for event in self.tail.events():
            kind=event.pop('kind');r=self.emit(f,kind,**event)
            if kind=='step':
                c=r.get('cache',{});print(f'Step {r["step"]}/{r["total"]}: {r["step_seconds"]:.1f}s, GPU layers={c.get("gpu_layers","?")}, RAM layers={c.get("ram_layers","?")}',flush=True)
        self.emit(f,'sample')
    def report(self):
        if not self.rows:return {}
        result={'total_observed':metrics.delta(self.rows[0],self.rows[-1]),'steps':[],'pressure_warnings':self.warning_list}
        base=self.rows[0];times=[]
        for r in self.rows:
            if r['kind']=='denoise_start':base=r
            if r['kind']=='step':
                x=metrics.delta(base,r);x.update(step=r['step'],step_seconds=r['step_seconds'],cache=r.get('cache',{}));result['steps'].append(x);base=r
                if r['step']>1:times.append(r['step_seconds'])
        result['warm_step_median_seconds']=statistics.median(times) if times else None
        observed=[x['cache'] for x in result['steps'] if x.get('cache')]
        result['last_observed_cache']=observed[-1] if observed else None
        def vals(key):return [r[key]/GIB for r in self.rows if isinstance(r.get(key),int)]
        h=vals('mem_available_bytes');rss=vals('proc_rss_bytes')
        result['min_host_available_gib']=min(h) if h else None;result['peak_process_rss_gib']=max(rss) if rss else None
        gpu={}
        for k in ('vram_used_bytes','vram_free_bytes','gpu_util_pct','memory_util_pct','power_mw','temperature_c','pcie_tx_kB_s','pcie_rx_kB_s','pcie_gen','pcie_width'):
            x=[r['gpu'][k] for r in self.rows if k in r['gpu']]
            if x:gpu[k]={'min':min(x),'max':max(x),'mean':statistics.mean(x),'count':len(x)}
        result['gpu_point_samples']=gpu
        result['measurement_note']='Device-wide diskstats count 512-byte sectors; process read_bytes can differ. PCIe/utilization point samples are not integrated byte counts or Tensor Core occupancy. Log-derived counter boundaries have poll-interval uncertainty.'
        return result
    def close(self):
        if self.nvml:self.nvml.close()


def run(a):
    if a.preset=='experimental107' and not a.experimental:raise BenchError('107/22 requires --experimental and dedicated-machine observation.')
    if a.steps<16 and not a.lora:raise BenchError('6/8 steps require an explicit compatible --lora filename.')
    if a.steps==16 and a.lora:raise BenchError('This benchmark uses 16 steps without LoRA; use 6/8 for LoRA comparison.')
    if a.remote and (a.pid is not None or a.disk or a.log):raise BenchError('Local PID/disk/log telemetry is not available in --remote mode. Run on server for metrics.')
    if not math.isfinite(a.poll) or a.poll<0.5 or not math.isfinite(a.timeout) or a.timeout<=0:raise BenchError('Invalid poll interval or timeout.')
    if a.host_reserve<10 or not math.isfinite(a.host_reserve):raise BenchError('Require at least 10 GiB host reserve for this benchmark.')
    tag='magi2_'+a.preset+'_'+uuid.uuid4().hex[:12]
    graph=make_graph(a,tag)
    if a.dry_run: print(json.dumps(graph,indent=2));return 0
    api=API(a.server);api.assert_idle();api.check_nodes(graph)
    m=Monitor(a)
    try:
        m.preflight()
        # Re-check immediately before submit. This is not an atomic lock; dedicate this server to the benchmark.
        api.assert_idle()
        out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
        (out/'graph.json').write_text(json.dumps(graph,indent=2)+'\n',encoding='utf-8')
        meta={'preset':a.preset,'ram_cache_gib':PRESETS[a.preset][0], 'vram_cache_gib':PRESETS[a.preset][1],
              'declared_cache_mode':a.cache_layout,'steps':a.steps,'seed':a.seed,'geometry':'640x352 / 5 seconds / 12.5fps','lora':bool(a.lora)}
        start=time.monotonic();prompt_id=None;status='unknown';history=None
        with (out/'telemetry.jsonl').open('x',encoding='utf-8') as f:
            m.emit(f,'submit_before')
            try:
                resp=api.request('/prompt',{'prompt':graph,'client_id':tag})
                prompt_id=resp.get('prompt_id')
                if not prompt_id:raise BenchError('Server did not accept graph.')
                (out/'prompt_id.txt').write_text(str(prompt_id)+'\n',encoding='utf-8')
                print('Accepted benchmark:',prompt_id,flush=True)
                while True:
                    m.poll(f)
                    history=api.request('/history/'+quote(str(prompt_id),safe='')).get(str(prompt_id))
                    if history and history.get('status',{}).get('completed'):
                        status=history['status'].get('status_str','unknown');break
                    if history and history.get('status',{}).get('status_str') in ('error','failed'):
                        status='error';break
                    if time.monotonic()-start>a.timeout:status='timeout';break
                    time.sleep(a.poll)
            except KeyboardInterrupt:status='monitor_interrupted'
            except BenchError as e:status='monitor_error';print('ERROR:',e,file=sys.stderr)
            finally:
                try:m.poll(f)
                except (BenchError,OSError):pass
                m.emit(f,'end',status=status)
        # Keep no raw server history, paths, or server response text in published summaries.
        summary=dict(meta,status=status,prompt_id=prompt_id,api_wall_seconds=time.monotonic()-start,**m.report())
        if history:
            result=[]
            for item in history.get('outputs',{}).get('7',{}).values():
                if isinstance(item,list):
                    result += [Path(x['filename']).name for x in item if isinstance(x,dict) and isinstance(x.get('filename'),str)]
            summary['output_filenames']=result
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        print('Result:',status,'wall seconds:',round(summary['api_wall_seconds'],2),'summary:',out/'summary.json')
        if status!='success':print('The runner never cancels jobs automatically. Check the saved prompt ID and server queue.',file=sys.stderr)
        return 0 if status=='success' else 2
    finally:m.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server',default='http://127.0.0.1:8188',help='ComfyUI base URL (already running)')
    p.add_argument('--preset',choices=PRESETS,default='safe103')
    p.add_argument('--experimental',action='store_true',help='Explicit opt-in for 107/22')
    p.add_argument('--cache-layout',choices=('baseline','split','unspecified'),default='unspecified',help='Metadata only. Configure MAGI2_CACHE_NONMOE_VRAM on the SERVER before launch.')
    p.add_argument('--model',default='qtip_2bit_sharded',help='Name selected by the MAGI-2 loader')
    p.add_argument('--steps',type=int,choices=(6,8,16),default=16)
    p.add_argument('--lora',help='File selection as shown in MAGI-2 Load LoRA; required for 6/8 steps')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--prompt',default=DEFAULT_PROMPT)
    p.add_argument('--pid',type=int,help='Local ComfyUI PID for Linux RSS/process IO counters')
    p.add_argument('--disk',action='append',default=[],help='Whole physical block-device name; repeat for distinct devices')
    p.add_argument('--gpu',type=int,default=0,help='Physical NVML device index, not CUDA_VISIBLE_DEVICES index')
    p.add_argument('--log',help='Server stdout log, monitored from current EOF (dedicated idle instance)')
    p.add_argument('--host-reserve',type=float,default=10.0)
    p.add_argument('--output',default='benchmark-run',help='New results directory; refuses to overwrite')
    p.add_argument('--poll',type=float,default=2.0);p.add_argument('--timeout',type=float,default=3600)
    p.add_argument('--remote',action='store_true',help='API-only benchmark: manually verify resources on server; no local telemetry/preflight')
    p.add_argument('--dry-run',action='store_true',help='Print API graph without connecting or generating')
    a=p.parse_args(argv)
    try:return run(a)
    except (BenchError,OSError) as e:print('ERROR:',e,file=sys.stderr);return 2

if __name__=='__main__': raise SystemExit(main())
