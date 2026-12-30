"""Local FastAPI service, persistent experiment outputs, no external inference."""
from pathlib import Path
import sys,json,time,uuid,threading,traceback,zipfile,io,math,importlib
from importlib.metadata import PackageNotFoundError,version
from collections import OrderedDict
from hashlib import sha256
from shutil import rmtree
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];S=ROOT/'support';sys.path.insert(0,str(S/'runtime'))
from fastapi import FastAPI,UploadFile,File,Form,HTTPException
from fastapi.responses import FileResponse,RedirectResponse
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from common import Result,read_image,save_json,load_json
from catalog import MODULES,BY_ID,MODEL_ASSETS
from sample_sets import matching_examples
from extended import MODES, media_upload, run_extended
from classical import RUNNERS as C
import numpy as np,cv2

app=FastAPI(title='CV 实验平台',version='1.1.0')
for folder in ['outputs','samples','reports']:(S/folder).mkdir(exist_ok=True)
app.mount('/static',StaticFiles(directory=ROOT/'frontend'),name='static')
app.mount('/samples',StaticFiles(directory=S/'samples'),name='samples')
app.mount('/outputs',StaticFiles(directory=S/'outputs'),name='outputs')
def deferred_runner(module, name):
    def run(*args, **kwargs):
        return importlib.import_module(module).RUNNERS[name](*args, **kwargs)
    return run

FACE_MODULES={'retinaface','facenet','arcface','viola'}
RUNNERS={**C,**{name:deferred_runner('faces' if name in FACE_MODULES else 'deep',name)
               for name in BY_ID if name not in C and name not in MODES}}
GALLERY=S/'datasets/gallery.json'

def gallery():return load_json(GALLERY,{'model':'arcface-resnet100-onnx','identities':{}})
model_pool=ThreadPoolExecutor(max_workers=1)
basic_pool=ThreadPoolExecutor(max_workers=1)
jobs={}
lock=threading.Lock()
reusable=OrderedDict()
active_keys={}
MAX_CACHED=64


def file_version(path):
    if path and path.is_file():
        stat=path.stat()
        return (path.name,stat.st_size,stat.st_mtime_ns)
    return None


def input_version(path, folder):
    if not path or path.parent!=folder:
        return file_version(path)
    digest=sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            digest.update(chunk)
    return (path.suffix,digest.hexdigest())


def cache_key(spec, params, first, second, data, folder):
    if spec['id']=='arcface' or data:
        return None
    report=spec['report']
    paths=MODEL_ASSETS.get(spec['id'],[])
    versions=tuple(file_version(S/path) for path in paths)
    return (spec['id'],json.dumps(params,sort_keys=True),input_version(first,folder),
            input_version(second,folder),file_version(S/'samples'/spec['sample']) if spec['sample'] else None,
            versions,file_version(S/'reports'/f'{report}.json') if report else None)


@app.get('/')
def root_redirect():return RedirectResponse('/basics',status_code=307)

@app.get('/basics')
@app.get('/models')
@app.get('/extension')
def index():return FileResponse(ROOT/'frontend/index.html')

@app.get('/api/catalog')
def catalog():return {'modules':MODULES,'groups':[{'id':'basics','title':'课程基础'},{'id':'models','title':'模型展示'},{'id':'extension','title':'拓展延伸'}]}

@app.get('/api/health')
def health():
    try:torch_version=version('torch')
    except PackageNotFoundError:torch_version=None
    with lock:
        active_jobs=sum(j['status'] in ('queued','running') for j in jobs.values())
    return {'status':'ok','python':sys.version.split()[0],'torch':torch_version,'device':'cpu','modules':len(MODULES),'completed_reports':len(list((S/'reports').glob('*.json'))),'active_jobs':active_jobs}

@app.get('/api/assets/{module}')
def assets(module:str):
    if module not in BY_ID:raise HTTPException(404,'模块不存在')
    return [{'path':p,'filename':Path(p).name,'ready':(S/p).is_file()} for p in MODEL_ASSETS.get(module,[])]

def validate_params(module,values):
    if not isinstance(values,dict):raise ValueError('参数必须是 JSON 对象')
    result=dict(module.get('defaults',{}))
    for d in module['params']:
        key=d['key'];v=values.get(key,d['value'])
        if d['type']=='number':
            v=float(v)
            if not math.isfinite(v) or not d['min']<=v<=d['max']:raise ValueError(f'{d["label"]} 应位于 {d["min"]} 到 {d["max"]}')
            if d['step']==1 and v!=int(v):raise ValueError(f'{d["label"]} 必须是整数')
            if key=='window' and (v!=int(v) or not int(v)%2):raise ValueError('局部纹理窗口必须是奇数')
        elif d['type']=='select' and v not in d['options']:raise ValueError('无效选项')
        elif d['type']=='checks' and (not isinstance(v,list) or any(k not in d['options'] for k in v)):raise ValueError('无效多选项')
        elif d['type']=='text':
            if not isinstance(v,str) or len(v)>2000:raise ValueError('文本参数无效或过长')
        result[key]=v
    if module['id']=='sift' and result['operation']!='特征提取':
        result['engine']='OpenCV SIFT'
    return result


def sample_input(item, slot):
    if not item:
        return None
    path=item.get(f'path{slot}')
    source=item.get(f'source{slot}')
    if source:
        return S/source
    return S/'samples'/path if path else None


async def image_upload(upload,folder,name):
    if upload is None or not upload.filename:return None
    raw=await upload.read(20*1024*1024+1)
    if len(raw)>20*1024*1024:raise ValueError('单张图片不能超过 20 MB')
    a=await run_in_threadpool(cv2.imdecode,np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if a is None:raise ValueError('图片格式无法读取，请使用 PNG、JPG、BMP 或 WebP')
    if a.shape[0]*a.shape[1]>20_000_000:raise ValueError('图片像素不能超过两千万')
    path=folder/name
    await run_in_threadpool(path.write_bytes,raw)
    return path

async def dataset_upload(upload,folder,module):
    if upload is None or not upload.filename:return None
    raw=await upload.read(100*1024*1024+1)
    if len(raw)>100*1024*1024:raise ValueError('数据文件最多 100 MB')
    if module!='bovw':
        path=folder/'data.csv';path.write_bytes(raw);return path
    dest=folder/'dataset';dest.mkdir()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files=z.infolist()
        if len(files)>3000 or sum(f.file_size for f in files)>300*1024*1024:raise ValueError('ZIP 解压后最多 300 MB、3000 个文件')
        for f in files:
            target=(dest/f.filename.replace('\\','/')).resolve()
            if not target.is_relative_to(dest.resolve()):raise ValueError('ZIP 文件含有无效路径')
            if f.is_dir():continue
            if target.suffix.lower() not in ['.png','.jpg','.jpeg']:continue
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(f))
    if not (dest/'train').exists() or not (dest/'test').exists():raise ValueError('ZIP 根目录须包含 train/类别 和 test/类别 文件夹')
    return dest

def save_job(record):
    path=S/'outputs'/record['id']/'job.json'
    temporary=path.with_suffix('.tmp')
    save_json(temporary,record)
    temporary.replace(path)


def execute(job,module,params,first,second,data,key):
    start=time.perf_counter();record=jobs[job];record.update(status='running',started=time.time())
    save_job(record)
    try:
        r=Result(job)
        if module in MODES:
            run_extended(module,first,second,params,r)
        else:
            a=read_image(first) if first else None;b=read_image(second) if second else None
            RUNNERS[module](a,b,params,r,data)
        expected=record.get('sample',{}).get('expected')
        if expected is not None:
            r.data['metrics']['样例真实标签']=expected
        r.data['elapsed']=round(time.perf_counter()-start,3);r.data['module']=module;r.data['params']=params
        save_json(r.folder/'result.json',r.data);record.update(status='completed',elapsed=r.data['elapsed'],result=r.data)
    except ModuleNotFoundError as e:
        record.update(status='failed',error=f'缺少依赖 {e.name}。模型功能需要完整环境，请按 README 手动安装 support/requirements.txt 及 FaceNet 兼容依赖。');(S/'outputs'/job/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
    except FileNotFoundError as e:
        record.update(status='failed',error='所需文件尚未就绪。');(S/'outputs'/job/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
    except Exception as e:
        record.update(status='failed',error=str(e));(S/'outputs'/job/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
    save_job(record)
    if key:
        with lock:
            active_keys.pop(key,None)
            if record['status']=='completed':
                reusable[key]=job
                if len(reusable)>MAX_CACHED:
                    reusable.popitem(last=False)

@app.post('/api/run/{module}')
async def run(module:str,params:str=Form('{}'),sample:int=Form(0),image:UploadFile|None=File(None),image2:UploadFile|None=File(None),dataset:UploadFile|None=File(None)):
    if module not in BY_ID:raise HTTPException(404,'找不到实验模块')
    spec=BY_ID[module];job=uuid.uuid4().hex;folder=S/'outputs'/job;folder.mkdir()
    try:
        p=validate_params(spec,json.loads(params))
        examples=matching_examples(spec,p)
        if not 0<=sample<max(1,len(examples)):
            raise ValueError('所选样例与当前操作不匹配')
        example=examples[sample] if examples else None
        default_second=sample_input(example,'2')
        paired=default_second is not None and not example.get('reference',False)
        media=spec.get('media')
        if media:
            first=await media_upload(image,folder,'input',media)
            second=await media_upload(image2,folder,'input2',media) if paired else None
        else:
            first=await image_upload(image,folder,'input.png')
            second=await image_upload(image2,folder,'input2.png') if paired else None
        if paired and bool(first)!=bool(second):
            raise ValueError('请上传一组完整输入，或选择一组成对样例。')
        using_example=first is None and example is not None
        if using_example:
            first=sample_input(example,'')
            second=default_second
        data=await dataset_upload(dataset,folder,module) if spec['data'] else None
        key=await run_in_threadpool(cache_key,spec,p,first,second,data,folder)
        with lock:
            completed=reusable.get(key)
            if completed and (S/'outputs'/completed/'result.json').is_file():
                reusable.move_to_end(key)
                rmtree(folder)
                return {'job_id':completed,'status':'completed','cached':True}
            pending=active_keys.get(key)
            if pending:
                rmtree(folder)
                return {'job_id':pending,'status':jobs[pending]['status'],'cached':False}
            if sum(j['status'] in ('queued','running') for j in jobs.values())>=6:
                raise HTTPException(429,'任务队列已满，请等已有任务完成')
            jobs[job]={'id':job,'module':module,'title':spec['title'],'status':'queued','created':time.time(),'params':p}
            if using_example:
                jobs[job]['sample']={k:example[k] for k in ('label','path','path2','expected') if k in example}
            if key:
                active_keys[key]=job
            pool=basic_pool if spec['group']=='basics' else model_pool
            pool.submit(execute,job,module,p,first,second,data,key)
        return {'job_id':job,'status':'queued','cached':False}
    except HTTPException:
        rmtree(folder)
        raise
    except (ValueError,TypeError,json.JSONDecodeError,zipfile.BadZipFile) as e:
        rmtree(folder)
        raise HTTPException(422,str(e))

@app.get('/api/jobs/{job}')
def get_job(job:str):
    if len(job)!=32 or not all(c in '0123456789abcdef' for c in job):raise HTTPException(404,'任务不存在')
    result=jobs.get(job) or load_json(S/'outputs'/job/'job.json')
    if not result:raise HTTPException(404,'任务不存在')
    return result

@app.get('/api/history')
def history():
    records=[]
    for path in sorted((S/'outputs').glob('*/job.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:40]:
        try:
            rec=load_json(path)
        except (OSError,ValueError):
            continue
        if rec:
            records.append({k:v for k,v in rec.items() if k!='result'})
    return records

@app.get('/api/reports/{name}')
def reports(name:str):
    if not name.replace('_','').isalnum():raise HTTPException(404)
    doc=load_json(S/'reports'/f'{name}.json')
    if doc is None:raise HTTPException(404,'尚无已完成报告')
    return doc

@app.get('/api/gallery')
def get_gallery():return [{'name':k,'images':len(v)} for k,v in gallery()['identities'].items()]

@app.delete('/api/gallery/{name}')
def delete_gallery(name:str):
    if any(j['status'] in ['queued','running'] and j['module']=='arcface' for j in jobs.values()):raise HTTPException(409,'请等待识别任务完成后再编辑图库')
    g=gallery()
    if name not in g['identities']:raise HTTPException(404,'身份不存在')
    del g['identities'][name];save_json(GALLERY,g);return {'deleted':name}

@app.get('/api/download/{job}')
def download(job:str):
    get_job(job);path=S/'outputs'/job/'result.json'
    if not path.exists():raise HTTPException(404,'任务还未完成')
    return FileResponse(path,filename=f'experiment-{job[:8]}.json')
