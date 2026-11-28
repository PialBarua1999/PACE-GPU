import io, json
from pacegpu.inference_driver import _content_text, load_prompts

def test_content_parser_supports_string_and_text_parts():
    assert _content_text("hello") == "hello"
    assert _content_text([{"type":"text","text":"a"},{"type":"text","text":"b"}]) == "ab"

def test_prompt_csv_template_is_readable():
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/"data/calibration/inference_prompts_TEMPLATE.csv"
    prompts=load_prompts(path,5)
    assert len(prompts)==5 and all(prompts)

def test_prompt_csv_rejects_missing_prompt_column(tmp_path):
    p=tmp_path/"bad.csv";p.write_text("text\nhello\n",encoding="utf-8")
    import pytest
    with pytest.raises(ValueError,match="prompt"):
        load_prompts(p,5)


def test_hardware_sampler_rejects_invalid_arguments_before_gpu_probe(tmp_path):
    import pytest
    from pacegpu.hardware_measure import measure
    with pytest.raises(ValueError,match='Provide an actual inference command'):
        measure([],tmp_path)
    with pytest.raises(ValueError,match='Sampling interval'):
        measure(['python','-c','pass'],tmp_path,interval=0)
    with pytest.raises(ValueError,match='Idle baseline'):
        measure(['python','-c','pass'],tmp_path,idle_baseline_w=-1)


def test_stream_chat_completion_records_ttft_usage_and_chunk_intervals():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pacegpu.inference_driver import stream_chat_completion

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size=int(self.headers.get('Content-Length','0'))
            self.rfile.read(size)
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.end_headers()
            messages=[
                {'choices':[{'delta':{'content':'hello'},'finish_reason':None}]},
                {'choices':[{'delta':{'content':' world'},'finish_reason':'stop'}],
                 'usage':{'prompt_tokens':4,'completion_tokens':2}},
            ]
            for item in messages:
                self.wfile.write(('data: '+json.dumps(item)+'\n\n').encode())
                self.wfile.flush()
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
        def log_message(self,*args):
            return

    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        result=stream_chat_completion(
            f'http://127.0.0.1:{server.server_port}/v1','test-model','hello',32,5)
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)
    assert result['status']=='success'
    assert result['content_chunk_count']==2
    assert result['prompt_tokens_reported']==4
    assert result['completion_tokens_reported']==2
    assert result['ttft_first_content_chunk_ms'] <= result['http_e2e_ms']
