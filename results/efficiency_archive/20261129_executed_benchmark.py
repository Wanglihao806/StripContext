"""One bounded, predeclared inference benchmark; never training or accuracy testing."""
from pathlib import Path
import sys, os, json, hashlib, datetime, time, statistics, subprocess, ctypes, gc, traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT/'runs/paper_efficiency_five_v1_20261129'
MODELS = ['FastSDNet','FSD_StripContext','FSD_E3SPM','FSD_E3CoordAtt','FSD_E3ECA']
ORDERS = [[(j+i)%5 for j in range(5)] for i in range(5)]
LIMIT = 26000
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def read(p): return json.loads(Path(p).read_text('utf-8-sig'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def immutable(p,d):
    with Path(p).open('x',encoding='utf-8') as f: json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def atomic(p,d):
    q=Path(str(p)+'.tmp'); q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),'utf-8'); os.replace(q,p)
class Power(ctypes.Structure):
    _fields_=[('ac',ctypes.c_ubyte),('flag',ctypes.c_ubyte),('percent',ctypes.c_ubyte),('reserved',ctypes.c_ubyte),('remaining',ctypes.c_uint32),('full',ctypes.c_uint32)]
def ac():
    p=Power(); assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)); return int(p.ac)
def smi(args):
    p=subprocess.run(['nvidia-smi',*args],capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=20)
    return {'time':now(),'returncode':p.returncode,'stdout':p.stdout.strip(),'stderr':p.stderr.strip()}
def telemetry():
    return smi(['--query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.current.graphics,clocks.current.memory,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'])
def controls():
    paths=[ROOT/'STOP',ROOT/'STOP_AFTER_EPOCH',ROOT/'STOP_EVALUATION',ROOT/'reports/TRAINING_GUARD_DISABLED',RUN/'STOP']
    assert not [str(p) for p in paths if p.exists()], 'Stop/disable marker present'
    assert ac()==1, 'AC power is required'
def prepare():
    controls()
    assert not RUN.exists(), 'Existing benchmark must not be allocated twice'
    old=ROOT/'runs/paper_efficiency_v3_20261118/plan.json'
    sources=read(old)['source_sha256']
    for f in ['runs/fast_strip_eca_v1_20261129/eca_models.py','runs/fast_strip_eca_v1_20261129/author/eca_module.py']:
        sources[f]=sha(ROOT/f)
    assert all(sha(ROOT/f)==h for f,h in sources.items()), 'Frozen model sources changed'
    assert all(sorted(o)==list(range(5)) for o in ORDERS)
    assert all(sorted(o[i] for o in ORDERS)==list(range(5)) for i in range(5))
    assert 1000+len(MODELS)*2*len(ORDERS)*(100+200+200)==LIMIT
    RUN.mkdir()
    plan={
        'created':now(),'authorization':'2026-11-29 user: 把这个加进去，按照之前的论文的要求完成，同时满足前六条的需求; new five-method matched efficiency benchmark',
        'models':MODELS,'seed':1261985776,'input_h_w':[512,256],'batches':[1,16],
        'weights':'Fresh initialized fixed-seed models; zero trained checkpoint reads; weights are not trained',
        'outputs':'Original full four-head graph; no pruning, compile, CUDA Graph, TensorRT, BN fusion or argmax',
        'precision':'FP32 parameters and input, BF16 autocast',
        'runtime':{'threads':4,'interop_threads':1,'deterministic':True,'cudnn_benchmark':False,'TF32':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8'},
        'preconditioning_forwards':1000,'preconditioning_model':'FastSDNet B16',
        'orders':ORDERS,'block_warmup':100,'single_latency_forwards':200,'streamed_throughput_forwards':200,
        'forward_limit':LIMIT,'optimizer_updates':0,'training':False,
        'timing':{
            'single':'Preallocated CUDA Events; synchronized wall time per inference. File/control checks, telemetry, and output validation outside timed blocks.',
            'streamed':'One start/end CUDA Event pair and synchronized wall time for 200 forwards; no per-forward synchronization or I/O. Throughput is distinct from request latency.',
            'scope':'GPU-resident synthetic FP32 input, all four outputs on GPU; excludes transfer, normalization, decoding, resize, argmax and CPU output. Not end-to-end deployment latency.',
            'memory':'Peak allocated and peak reserved PyTorch memory, MiB; includes model, input, outputs and temporaries, excludes CUDA context/driver/other programs.',
        },
        'stability_rule':{'single_max_block_p50_ratio':1.15,'single_max_within_block_CV':0.15,'single_max_half_median_ratio':1.15,'throughput_max_block_ratio':1.15,'throughput_max_block_CV':0.15},
        'new_benchmark_reason':'Add ECA and measure all five methods in one matched session; previous benchmark retained in archive',
        'no_outlier_removal':True,'no_selective_reruns':True,'no_automatic_retry':True,
        'source_sha256':sources,'script_sha256':sha(__file__),
        'support_sha256':{s:sha(ROOT/s) for s in ['research_queue_guard_v2.py','training_guard.py','training_guard_check.py']},
        'prior_result':str(ROOT/'runs/paper_efficiency_v3_20261118/result.json'),
        'prior_result_sha256':sha(ROOT/'runs/paper_efficiency_v3_20261118/result.json'),
        'references':['https://docs.pytorch.org/docs/2.9/notes/cuda.html','https://docs.pytorch.org/docs/2.9/benchmark_utils.html'],
    }
    immutable(RUN/'plan.json',plan)
    immutable(RUN/'preflight_review.json',{'status':'PASS_FIXED_BUDGET_AND_BALANCED_ORDER_SOURCE_REVIEW','created':now(),'source_count':len(sources),'forwards':0,'gpu_queries':0,'plan_sha256':sha(RUN/'plan.json')})
    print('PREPARED',RUN,flush=True)
def run():
    controls(); p=read(RUN/'plan.json')
    assert sha(__file__)==p['script_sha256']
    for f,h in {**p['source_sha256'],**p['support_sha256']}.items(): assert sha(ROOT/f)==h,f
    assert not (RUN/'launch_reserved.json').exists(),'Consumed run; no retry'
    import research_queue_guard_v2 as guard
    from training_guard import Awake
    with guard.shared_lock(guard.files()['lock']),guard.shared_lock(),Awake() as awake:
        others=[x for x in guard._processes() if x['ProcessId'] not in [os.getpid(),os.getppid()] and 'surface_three_awake_v1_20261127.py' not in (x.get('CommandLine') or '')]
        assert not others, 'Another Python process is active; benchmark not launched'
        launch={'created':now(),'identity':guard.identity(os.getpid()),'parent_pid':os.getppid(),'plan_sha256':sha(RUN/'plan.json')}
        immutable(RUN/'launch_reserved.json',launch)
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch, numpy as np
        from fast_structure_candidates_r2_v1 import build_variant as original
        from fast_strip_close2_models_v1 import build_variant as comparison
        import importlib.util
        es=importlib.util.spec_from_file_location("benchmark_eca",ROOT/"runs/fast_strip_eca_v1_20261129/eca_models.py")
        em=importlib.util.module_from_spec(es);es.loader.exec_module(em)
        torch.set_num_threads(4); torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        assert torch.__version__=='2.9.1+cu128', torch.__version__
        environment={'created':now(),'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(),'cpu_threads':4,'interop_threads':1,'ac':ac(),'awake':True,'telemetry':telemetry(),'clock_locking':False,'windows_power_scheme':'Existing balanced scheme; no hardware power or clock overrides'}
        immutable(RUN/'environment.json',environment)
        ledger={'reserved':0,'completed':0,'limit':LIMIT,'blocks':[]}; rows=[]
        def reserve(label,n):
            controls();awake.renew()
            assert ledger['reserved']==ledger['completed'] and ledger['reserved']+n<=LIMIT
            apps=smi(['--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'])
            assert apps['returncode']==0, apps
            for line in apps['stdout'].splitlines():
                fields=line.split(','); assert not fields[0].strip().isdigit() or int(fields[0])==os.getpid(),apps
            ledger['reserved']+=n;ledger['blocks'].append({'label':label,'forwards':n,'state':'reserved','compute_process_check':apps})
            atomic(RUN/'ledger.json',ledger)
        def commit(n):
            ledger['completed']+=n;ledger['blocks'][-1]['state']='completed';atomic(RUN/'ledger.json',ledger)
        def build(i):
            torch.manual_seed(p['seed']);return (original if i<2 else em.build_variant if i==4 else comparison)(MODELS[i],p['seed']).cuda().eval()
        def digest(model):
            h=hashlib.sha256()
            for k,v in model.state_dict().items():
                h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
            return h.hexdigest()
        reserve('preconditioning_baseline_b16',1000)
        m=build(0);torch.manual_seed(314159);x=torch.randn(16,3,512,256,device='cuda')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(1000):
                if i%100==0:controls()
                m(x)
        torch.cuda.synchronize();commit(1000);del m,x;gc.collect();torch.cuda.empty_cache()
        print('PRECONDITIONING_COMPLETED 1000',flush=True)
        for batch in p['batches']:
            for block,order in enumerate(ORDERS,1):
                for position,idx in enumerate(order,1):
                    name=MODELS[idx];label=f'B{batch}:block{block}:{name}';reserve(label,500)
                    m=build(idx);before_state=digest(m)
                    host=torch.randn(batch,3,512,256,generator=torch.Generator().manual_seed(314159+batch))
                    input_sha=hashlib.sha256(host.numpy().tobytes()).hexdigest();x=host.cuda();del host
                    event_pairs=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(200)]
                    stream_start,stream_end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    # Materialize event handles outside every timed interval.
                    for a,b in event_pairs:a.record();b.record()
                    stream_start.record();stream_end.record();torch.cuda.synchronize()
                    before_telemetry=telemetry();walls=[];cuda=[]
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        for _ in range(100):out=m(x)
                        torch.cuda.synchronize()
                        assert len(out)==4 and all(tuple(z.shape)==(batch,2,512,256) and bool(torch.isfinite(z).all()) for z in out)
                        del out
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                        for a,b in event_pairs:
                            t=time.perf_counter_ns();a.record();out=m(x);b.record();b.synchronize()
                            walls.append((time.perf_counter_ns()-t)/1e6)
                            cuda.append(a.elapsed_time(b));del out
                        single_peak={'allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'reserved_MiB':torch.cuda.max_memory_reserved()/2**20}
                        controls();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                        t=time.perf_counter_ns();stream_start.record()
                        for _ in range(200):out=m(x);del out
                        stream_end.record();stream_end.synchronize();stream_wall_ms=(time.perf_counter_ns()-t)/1e6
                        stream_gpu_ms=stream_start.elapsed_time(stream_end)
                        throughput_peak={'allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'reserved_MiB':torch.cuda.max_memory_reserved()/2**20}
                    after_telemetry=telemetry()
                    # Shape/finite validation used the last already-budgeted warmup result.
                    assert digest(m)==before_state, 'Inference mutated parameters/buffers'
                    assert len(walls)==len(cuda)==200 and all(v>0 for v in walls+cuda)
                    controls();commit(500)
                    halves=[statistics.median(walls[:100]),statistics.median(walls[100:])]
                    row={'batch':batch,'block':block,'position':position,'model':name,'parameters':sum(z.numel() for z in m.parameters()),'input_sha256':input_sha,'model_state_sha256':before_state,'state_unchanged':True,'wall_ms':walls,'cuda_ms':cuda,'p50_ms':float(np.median(walls)),'p95_ms':float(np.quantile(walls,.95)),'CV':statistics.stdev(walls)/statistics.mean(walls),'half_median_ratio':max(halves)/min(halves),'single_peak':single_peak,'streamed_wall_ms':stream_wall_ms,'streamed_cuda_ms':stream_gpu_ms,'streamed_images_s':200*batch*1000/stream_wall_ms,'throughput_peak':throughput_peak,'telemetry_before':before_telemetry,'telemetry_after':after_telemetry}
                    rows.append(row);atomic(RUN/'progress.json',{'status':'MEASURING','updated':now(),'completed_forwards':ledger['completed'],'limit':LIMIT,'rows':rows})
                    print(label,'p50_ms',round(row['p50_ms'],3),'images_s',round(row['streamed_images_s'],2),'forwards',ledger['completed'],flush=True)
                    del m,x,event_pairs,stream_start,stream_end;gc.collect();torch.cuda.empty_cache()
        assert ledger['reserved']==ledger['completed']==LIMIT
        summary=[]
        for batch in p['batches']:
            for model in MODELS:
                rr=[r for r in rows if (r['batch'],r['model'])==(batch,model)]
                assert len(rr)==5 and len({r['input_sha256'] for r in rr})==1 and len({r['model_state_sha256'] for r in rr})==1
                walls=[t for r in rr for t in r['wall_ms']];cu=[t for r in rr for t in r['cuda_ms']];med=[r['p50_ms'] for r in rr];ips=[r['streamed_images_s'] for r in rr]
                summary.append({'batch':batch,'model':model,'p50_ms':float(np.median(walls)),'p95_ms':float(np.quantile(walls,.95)),'cuda_p50_ms':float(np.median(cu)),'cuda_p95_ms':float(np.quantile(cu,.95)),'block_p50_ms':med,'block_p50_ratio':max(med)/min(med),'max_within_block_CV':max(r['CV'] for r in rr),'max_half_ratio':max(r['half_median_ratio'] for r in rr),'single_stable':max(med)/min(med)<=1.15 and max(r['CV'] for r in rr)<=.15 and max(r['half_median_ratio'] for r in rr)<=1.15,'streamed_images_s_mean':statistics.mean(ips),'streamed_images_s_sample_SD':statistics.stdev(ips),'block_streamed_images_s':ips,'throughput_stable':max(ips)/min(ips)<=1.15 and statistics.stdev(ips)/statistics.mean(ips)<=.15,'peak_allocated_MiB':max(max(r['single_peak']['allocated_MiB'],r['throughput_peak']['allocated_MiB']) for r in rr),'peak_reserved_MiB':max(max(r['single_peak']['reserved_MiB'],r['throughput_peak']['reserved_MiB']) for r in rr)})
        immutable(RUN/'result.json',{'status':'COMPLETED_FIXED_PROTOCOL','created':now(),'plan_sha256':sha(RUN/'plan.json'),'rows':rows,'summary':summary,'environment':environment,'forwards':LIMIT,'updates':0,'raw_cache_checkpoint_reads':0,'no_outliers_removed':True})
        atomic(RUN/'progress.json',{'status':'COMPLETED','updated':now(),'completed_forwards':LIMIT,'result_sha256':sha(RUN/'result.json')})
    immutable(RUN/'worker_exit.json',{'status':'COMPLETED_RELEASED_LOCKS_AND_AWAKE_REQUEST','created':now(),'result_sha256':sha(RUN/'result.json')})
    print('COMPLETED',LIMIT,flush=True)
if __name__=='__main__':
    try: {'prepare':prepare,'run':run}[sys.argv[1]]()
    except BaseException:
        if RUN.exists():
            f=RUN/('failure_'+str(time.time_ns())+'.json')
            immutable(f,{'status':'FAILED_NO_AUTOMATIC_RETRY','created':now(),'traceback':traceback.format_exc()})
        raise
