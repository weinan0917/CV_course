"""生成可离线打开的学生报告和教师参考页。"""
from pathlib import Path
import html,json
STYLE='''
:root{--paper:#f4f1e9;--ink:#183c35;--muted:#64766c;--line:#cbd2c8;--accent:#ac6137}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:Georgia,"Microsoft YaHei","Noto Serif CJK SC",serif;line-height:1.7}main{max-width:1120px;margin:auto;padding:40px 30px 70px}small,.muted{color:var(--muted)}.eyebrow{font:12px Consolas,monospace;letter-spacing:.14em;color:var(--accent)}h1{font-size:36px;font-weight:500;margin:10px 0 12px}h2{font-size:22px;font-weight:500;margin:34px 0 12px}a{color:var(--ink);text-underline-offset:4px}table{border-collapse:collapse;width:100%;background:#fffefa;font:14px "Microsoft YaHei",sans-serif}td,th{padding:11px 14px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{width:29%;font-weight:500;color:var(--muted)}.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.gallery figure{margin:0;background:#fffefa;border:1px solid var(--line);padding:12px}.gallery img{display:block;width:100%;height:260px;object-fit:contain}figcaption{font:12px Consolas,monospace;color:var(--muted);overflow-wrap:anywhere;margin-top:7px}video{width:100%;max-height:520px;background:#111}li{margin:7px 0}pre{background:#fffefa;border:1px solid var(--line);padding:18px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.7 Consolas,monospace}.tag{display:inline-block;border:1px solid var(--line);font:12px "Microsoft YaHei",sans-serif;padding:3px 9px;margin-bottom:12px}.video{margin:20px 0}.video p{font:13px Consolas,monospace}@media(max-width:650px){.gallery{grid-template-columns:1fr}main{padding:24px 18px}h1{font-size:28px}}
'''
def write_report(folder,title,summary,reference=False):
    folder=Path(folder);escape=html.escape
    mode='教师参考结果' if reference else '本次运行结果'
    rows=[]
    labels={'frames':'视频帧数','video_frames':'视频帧数','images':'图片数','people':'人体检测数','people_frame_detections':'逐帧人体检测总数','output_frames':'输出光流帧数','input_frames':'输入帧数','unique_track_ids':'跟踪编号数','track_rows':'轨迹记录数','joints':'关节数','measurements':'有效测量数','total_figures':'导出图表数','device':'运行设备','model':'模型','algorithm':'算法','elapsed_seconds':'本次耗时 秒','net_resolution':'网络输入尺寸','detector':'人体检测器','tracker':'跟踪方法'}
    for key,label in labels.items():
        if key in summary:rows.append(f'<tr><th>{label}</th><td>{escape(str(summary[key]))}</td></tr>')
    if isinstance(summary.get('notebooks'),list):rows.append(f'<tr><th>Notebook 数量</th><td>{len(summary["notebooks"])}</td></tr>')
    media=[]
    for p in sorted(folder.glob('*.mp4')):
        media.append(f'<div class="video"><video controls preload="metadata" src="{escape(p.name)}"></video><p><a href="{escape(p.name)}" download>下载 {escape(p.name)}</a></p></div>')
    images=[]
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.suffix.lower() in ['.png','.jpg','.jpeg']:
            rel=p.relative_to(folder).as_posix();images.append(f'<figure><a href="{escape(rel)}"><img loading="lazy" src="{escape(rel)}" alt="{escape(p.stem)}"></a><figcaption>{escape(rel)}</figcaption></figure>')
        if len(images)>=12:break
    links=[]
    for p in sorted(folder.rglob('*')):
        if not p.is_file() or p.name=='index.html':continue
        if p.suffix.lower() in ['.json','.csv','.ipynb','.html','.avi']:
            rel=p.relative_to(folder).as_posix();links.append(f'<li><a href="{escape(rel)}">{escape(rel)}</a></li>')
    predictions=''
    candidates=summary.get('videos') or [{'top5':summary.get('top5')}]
    for candidate in candidates:
        top=candidate.get('top5')
        if not top:continue
        subtitle=' '+escape(candidate['video']) if candidate.get('video') else ''
        predictions+='<h2>动作分类候选'+subtitle+'</h2><table>'+''.join(f'<tr><th>{escape(p["label"])}</th><td>{p["probability"]:.2%}</td></tr>' for p in top)+'</table><p class="muted">数值为模型对这段输入的分类分数，不是数据集准确率。</p>'
    document=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)} {mode}</title><style>{STYLE}</style></head><body><main><div class="eyebrow">COMPUTER VISION LAB</div><h1>{escape(title)}</h1><div class="tag">{mode}</div><p>记录实际运行的输入、输出与参数。人体姿态、动作分类和目标跟踪属于不同任务；本页展示预训练推理或传统算法运行结果。</p><table>{''.join(rows)}</table>{predictions}<h2>输出视频</h2>{''.join(media) or '<p class="muted">本项输出以图片、轨迹或图表为主。</p>'}<h2>图片与图表</h2><div class="gallery">{''.join(images)}</div><h2>数据与完整文件</h2><ul>{''.join(links)}</ul><details><summary>展开完整运行记录</summary><pre>{escape(json.dumps(summary,ensure_ascii=False,indent=2))}</pre></details></main></body></html>'''
    (folder/'index.html').write_text(document,encoding='utf-8')
