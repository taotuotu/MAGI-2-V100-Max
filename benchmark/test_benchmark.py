#!/usr/bin/env python3
"""Offline tests using a local ephemeral mock ComfyUI (no GPU, no real jobs)."""
import contextlib
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
import magi2_benchmark as b

class FakeComfy(BaseHTTPRequestHandler):
    busy=False
    graph=None
    def log_message(self,*args):pass
    def reply(self,body):
        raw=json.dumps(body).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        if self.path=='/queue':self.reply({'queue_running':[] if not type(self).busy else [[1,'other']], 'queue_pending':[]})
        elif self.path.startswith('/object_info/'):
            c=self.path.rsplit('/',1)[-1];self.reply({c:{'input':{'required':{}}}})
        elif self.path=='/history/test-identifier':self.reply({'test-identifier':{'status':{'status_str':'success','completed':True},'outputs':{'7':{'videos':[{'filename':'generated.mp4','subfolder':'benchmarks','type':'output'}]}}}})
        else:self.send_error(404)
    def do_POST(self):
        if self.path!='/prompt':self.send_error(404);return
        type(self).graph=json.loads(self.rfile.read(int(self.headers['Content-Length'])))['prompt'];self.reply({'prompt_id':'test-identifier'})

class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.dir=Path(self.temp.name);FakeComfy.busy=False;FakeComfy.graph=None
        self.server=ThreadingHTTPServer(('127.0.0.1',0),FakeComfy);self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start();self.url=f'http://127.0.0.1:{self.server.server_address[1]}'
    def tearDown(self):self.server.shutdown();self.server.server_close();self.temp.cleanup()
    def run_bench(self,*extra):
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            return b.main(['--server',self.url,'--remote','--output',str(self.dir/'run'),*extra])
    def test_full_graph(self):
        self.assertEqual(self.run_bench(),0);self.assertEqual(FakeComfy.graph['1']['inputs']['ram_gb'],103.0)
        self.assertEqual(FakeComfy.graph['4']['inputs']['steps'],16)
        self.assertEqual(FakeComfy.graph['4']['inputs']['speed_mode'],'Exact');report=json.loads((self.dir/'run'/'summary.json').read_text())
        self.assertEqual(report['status'],'success');self.assertEqual(report['output_filenames'],['generated.mp4'])
        self.assertEqual(self.run_bench(),2) # no overwrite
    def test_busy(self):
        FakeComfy.busy=True;self.assertEqual(self.run_bench(),2);self.assertIsNone(FakeComfy.graph)
    def test_experimental_flag(self):
        self.assertEqual(self.run_bench('--preset','experimental107'),2);self.assertIsNone(FakeComfy.graph)
        self.assertEqual(self.run_bench('--preset','experimental107','--experimental','--cache-layout','split'),0)
        self.assertEqual(FakeComfy.graph['1']['inputs']['ram_gb'],107.0)
    def test_lora(self):
        self.assertEqual(self.run_bench('--steps','6'),2);self.assertIsNone(FakeComfy.graph)
        self.assertEqual(self.run_bench('--steps','6','--lora','example.safetensors'),0)
        self.assertEqual(FakeComfy.graph['4']['inputs']['model'],['8',0]);self.assertEqual(FakeComfy.graph['8']['inputs']['strength'],1.0)
    def test_log_tail(self):
        path=self.dir/'synthetic.log';path.write_text('[MAGI2-W4A8] Step 99/99 in 5.0s\n')
        t=b.LogTail(path)
        with path.open('a') as f:
            f.write('[MAGI2-W4A8] Denoising 15230 tokens\n[MAGI2-CACHE] step=1 gpu_layers=6 ram_layers=30 gpu_nonmoe_layers=4\n[MAGI2-W4A8] Step 1/16 in 100.0s\n')
        out=t.events();self.assertEqual([i['kind'] for i in out],['denoise_start','cache','step']);self.assertEqual(out[-1]['cache']['ram_layers'],30);self.assertEqual(out[-1]['step_seconds'],100.0)
        self.assertEqual(t.events(),[])

if __name__=='__main__':unittest.main()
