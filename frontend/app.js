'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const groups = {basics:'课程基础', models:'模型展示', extension:'拓展延伸'};
const colors = ['#328b71','#6b9fca','#9b8ac4','#dcaa65','#d27e87','#6cafa4'];
const icons = {
  home:'<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1Z"/>',
  grid:'<rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/>',
  layers:'<path d="m12 3 10 5-10 5L2 8Z"/><path d="m2 12 10 5 10-5M2 16l10 5 10-5"/>',
  face:'<rect x="4" y="3" width="16" height="18" rx="6"/><path d="M8 9h.01M16 9h.01M8 15q4 4 8 0M12 9v3"/>',
  image:'<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8" cy="8" r="1.5"/><path d="m21 15-6-6-9 12"/>',
  arrow:'<path d="M5 12h14m-5-5 5 5-5 5"/>',
  upload:'<path d="M12 16V4m-5 5 5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
  search:'<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  menu:'<path d="M4 6h16M4 12h16M4 18h16"/>',
  play:'<path d="m9 5 11 7-11 7z"/>',
  file:'<path d="M6 3h8l4 4v14H6zM14 3v5h4m-9 4h6m-6 4h6"/>',
  expand:'<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>'
};
function icon(name) {return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] || icons.image}</svg>`;}
let modules = [];
const pages = new Map();
const statusLabels = {queued:'排队中',running:'正在处理',completed:'已完成',failed:'未完成'};
const reportRequests = new Map();

function toast(message) {
  const element = $('#toast'); element.textContent = message; element.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => element.hidden = true, 5000);
}
async function api(url, options) {
  const response = await fetch(url, options);
  let data;
  try {data = await response.json();} catch {throw new Error('服务未返回有效数据');}
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || '请求失败'));
  return data;
}
function reportData(name) {
  if (!reportRequests.has(name)) {
    reportRequests.set(name,api('/api/reports/'+name).catch(error => {reportRequests.delete(name);throw error;}));
  }
  return reportRequests.get(name);
}
function moduleURL(module) {return `/${module.group}#module-${module.id}`;}
function closeMenu() {
  document.body.classList.remove('menu-open');
  $('#menu-toggle').setAttribute('aria-expanded','false');
}
document.addEventListener('click', event => {
  const link = event.target.closest('a[href]');
  if (!link || event.defaultPrevented || event.button!==0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  if (link.origin!==location.origin || link.hasAttribute('download') || link.target || !/^\/(basics|models|extension)$/.test(link.pathname)) return;
  event.preventDefault();
  for (const dialog of $$('dialog[open]')) dialog.close();
  if (link.href!==location.href) history.pushState({},'',link.pathname+link.search+link.hash);
  renderRoute();
});
history.scrollRestoration='manual';
window.addEventListener('popstate',renderRoute);
$('#fullscreen').innerHTML = icon('expand');
$('#fullscreen').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => toast('可使用 F11 切换全屏'));
$('#menu-toggle').innerHTML=icon('menu');
$('#menu-toggle').onclick=()=>$('#menu-toggle').setAttribute('aria-expanded',String(document.body.classList.toggle('menu-open')));
for (const [group,symbol] of Object.entries({basics:'grid',models:'layers',extension:'face'})) {
  $(`#main-nav [data-group="${group}"] .nav-icon`).innerHTML=icon(symbol);
}
$('#search-open').insertAdjacentHTML('afterbegin',icon('search'));
$('#history-open').insertAdjacentHTML('afterbegin',icon('clock'));
for (const dialog of $$('dialog')) {
  $('.dialog-close',dialog).onclick=()=>dialog.close();
  dialog.addEventListener('click',event=>{if(event.target===dialog)dialog.close();});
}
function showSearch() {
  const dialog=$('#search-dialog');
  closeMenu();
  if(!dialog.open)dialog.showModal();
  $('#search-field').focus();
  filterSearch();
}
function filterSearch() {
  const query=$('#search-field').value.trim().toLowerCase();
  const matches=modules.filter(m=>[m.title,m.id,m.subtitle,groups[m.group]].some(text=>text.toLowerCase().includes(query)));
  $('#search-results').innerHTML=matches.map(m=>`<a class="dialog-link" href="${moduleURL(m)}"><span>${esc(m.title)}</span><small>${groups[m.group]}</small></a>`).join('')||'<p class="result-note">未找到匹配的实验。</p>';
}
$('#search-open').onclick=showSearch;
$('#search-field').oninput=filterSearch;
$('#search-field').onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();$('#search-results a')?.click();}};
document.addEventListener('keydown',event=>{
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='k'){event.preventDefault();showSearch();}
});
$('#history-open').onclick=async()=>{
  const dialog=$('#history-dialog'),list=$('#history-list');
  if(!dialog.open)dialog.showModal();
  list.textContent='正在读取运行记录…';
  try {
    const records=await api('/api/history');
    list.innerHTML=records.map(record=>{
      const m=modules.find(item=>item.id===record.module);
      if(!m)return '';
      const date=new Date(record.created*1000).toLocaleString('zh-CN',{hour12:false});
      return `<a class="dialog-link" href="/${m.group}?job=${encodeURIComponent(record.id)}#module-${m.id}"><span>${esc(m.title)}</span><small>${esc(statusLabels[record.status])} · ${esc(date)}</small></a>`;
    }).join('')||'<p class="result-note">暂无运行记录。</p>';
  }catch(error){list.textContent=error.message;}
};
async function init() {
  try {
    modules=(await api('/api/catalog')).modules;
    for(const id of Object.keys(groups)) $(`#main-nav [data-group="${id}"] .count`).textContent=modules.filter(m=>m.group===id).length;
    renderRoute();
    api('/api/health').then(()=>$('#server-state').textContent='本地服务已连接').catch(()=>$('#server-state').textContent='服务状态未知');
  }catch(error){
    $('#content').innerHTML=`<div class="error-panel">连接服务失败。${esc(error.message)}<br>请运行项目目录中的 start.cmd。</div>`;
    $('#server-state').textContent='未连接';
  }
}
function renderRoute() {
  if(!modules.length)return;
  const requested=location.pathname.slice(1), group=groups[requested]?requested:'basics';
  const args=new URLSearchParams(location.search);
  const id=location.hash.startsWith('#module-')?location.hash.slice(8):args.get('module');
  const listing=modules.filter(m=>m.group===group),active=listing.find(m=>m.id===id)||listing[0];
  if(requested!==group||(!location.hash&&id)) history.replaceState({},'',moduleURL(active));
  document.title=active.title+' · CV 实验平台';
  $('#breadcrumb').textContent=groups[group];
  $('#crumb-module').textContent=active.title;
  $$('#main-nav a').forEach(link=>{
    const on=link.dataset.group===group;
    link.classList.toggle('active',on);
    if(on)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');
  });
  $('#module-nav').innerHTML=listing.map(m=>`<a href="${moduleURL(m)}" ${m===active?'class="active" aria-current="location"':''}>${esc(m.title)}</a>`).join('');
  if(!pages.has(active.id)){
    const section=document.createElement('article');
    section.className='experiment-section';
    section.id='module-'+active.id;
    section.innerHTML=`<header class="experiment-heading"><h1>${esc(active.title)}</h1><p>${esc(active.subtitle)}</p></header><div class="experiment-workspace"></div>`;
    const experiment=createExperiment(active,$('.experiment-workspace',section));
    pages.set(active.id,{section,experiment});
  }
  const page=pages.get(active.id);
  if($('#content').firstChild!==page.section){
    $('#content video')?.pause();
    $('#content').replaceChildren(page.section);
    window.scrollTo({top:0,behavior:'instant'});
    requestAnimationFrame(()=>window.scrollTo({top:0,behavior:'instant'}));
  }
  const nav=$('#module-nav'),current=nav.querySelector('[aria-current]');
  const rail=nav.getBoundingClientRect(),item=current.getBoundingClientRect();
  if(item.left<rail.left||item.right>rail.right)nav.scrollLeft+=item.left-rail.left;
  if(item.top<rail.top||item.bottom>rail.bottom)nav.scrollTop+=item.top-rail.top;
  const job=args.get('job');
  if(job&&/^[a-f0-9]{32}$/.test(job))page.experiment.restore(job);
  closeMenu();
}

function createExperiment(module, root) {
  const active = module;
  const $ = (selector, scope = root) => selector === '#image-dialog' ? document.querySelector(selector) : scope.querySelector(selector.replace(/#([\w-]+)/g, (_, id) => '#' + active.id + '-' + id));
  const $$ = (selector, scope = root) => [...scope.querySelectorAll(selector.replace(/#([\w-]+)/g, (_, id) => '#' + active.id + '-' + id))];
  let result = null, resultTab = 'input', currentJob = null, routeVersion = 0;
  let currentRecord = null, lastResponse = null, cacheHit = false, currentReport = null, restoring = null;
  let sampleIndex = 0, examples = [], showSample = false;
  let previewCanvas = null, previewImage = null, busy = false, grayPreview = null, previewVersion = 0;
  const selectedFiles = {image:null, image2:null, dataset:null};
  const params = active.params;
  function fieldHTML(field) {
    const id = active.id + '-field-' + field.key;
    let input;
    if (field.type === 'select') input = `<select id="${id}" name="${field.key}">${field.options.map(option => `<option value="${esc(option)}" ${option === field.value ? 'selected' : ''}>${esc(option)}</option>`).join('')}</select>`;
    else if (field.type === 'checks') input = `<div class="checks">${field.options.map((option,index) => `<label class="check"><input id="${id}-${index}" type="checkbox" name="${field.key}" value="${esc(option)}" ${field.value.includes(option) ? 'checked' : ''}>${esc(option)}</label>`).join('')}</div>`;
    else input = `<input id="${id}" name="${field.key}" type="${field.type === 'number' ? 'number' : 'text'}" value="${esc(field.value)}" ${field.type === 'number' ? `min="${field.min}" max="${field.max}" step="${field.step}"` : ''} required>`;
    return `<div class="field" data-field="${field.key}"><label class="field-label" ${field.type !== 'checks' ? `for="${id}"` : ''}>${esc(field.label)}</label>${input}${field.help ? `<small>${esc(field.help)}</small>` : ''}</div>`;
  }
  const objectURLs = {};
  const catalogExamples = active.examples || [];
  const mediaDetails = {
    pcd:{label:'点云',accept:'.pcd',detail:'PCD · 每份最大 24 MB',symbol:'layers'},
    video:{label:'视频',accept:'.mp4,.avi,.mov,.mkv,.webm',detail:'MP4、AVI、MOV、MKV、WebM · 最大 100 MB',symbol:'play'},
    'image-video':{label:'图像或视频',accept:'.jpg,.jpeg,.png,.bmp,.mp4,.avi,.mov,.mkv,.webm',detail:'JPEG、PNG、BMP、MP4、AVI、MOV · 最大 100 MB',symbol:'play'},
    image:{label:'图像',accept:'.jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff',detail:'JPEG、PNG、WebP、TIFF、BMP · 最大 20 MB',symbol:'image'}
  };
  const media=mediaDetails[active.media||'image'];
  const archModules=new Set(['lenet','cifar100','fcn','fasterrcnn','maskrcnn','yolov1','yolov3','facenet','retinaface','arcface','bev-registration','yolo11','fall-detection']);
  const sampleURL=path=>path?'/samples/'+encodeURI(path):'';
  const isVideo=file=>/\.(mp4|avi|mov|mkv|webm)$/i.test(file);

  function uploadHTML(name) {
    const second=name==='image2';
    const label=active.media==='pcd'?(second?'点云 B':'点云 A'):(second?'第二张图像':'输入'+media.label);
    return `<div class="image-input" data-input="${name}">
      ${active.second?'<div class="control-section">'+label+'</div>':''}
      <div class="upload-zone" id="${active.id}-zone-${name}">
        <input type="file" id="${active.id}-file-${name}" accept="${media.accept}" aria-label="${label}">
        <div class="upload-prompt">
          <span class="upload-glyph">${icon('upload')}</span>
          <strong>拖放${second&&!active.media?'第二张图像':media.label}，或点击选取</strong>
          ${!second?'<span>也可以选用下方的随包样例</span>':''}
          <small>${media.detail}</small>
        </div>
        <img id="${active.id}-preview-${name}" alt="${label}预览" hidden>
        <div id="${active.id}-media-${name}" class="media-preview" hidden></div>
      </div>
      <span class="file-name" id="${active.id}-filename-${name}"></span>
      <button class="reset-button" id="${active.id}-change-${name}" type="button" hidden>更换${media.label}</button>
    </div>`;
  }
  function renderExamples() {
    const strip=$('#sample-strip');
    if(!strip)return;
    strip.hidden=!examples.length;
    strip.innerHTML=examples.map((item,index)=>{
      const paths=[item.path,item.path2].filter(Boolean);
      const thumbs=paths.map(path=>{
        const poster=isVideo(path)?path.replace(/\.mp4$/i,'.jpg'):path;
        return '<img alt="" loading="lazy" src="'+esc(sampleURL(poster))+'">';
      }).join('');
      return '<button class="sample-button'+(item.path2?' sample-pair':'')+'" type="button" data-example="'+index+
        '" aria-pressed="'+String(showSample&&index===sampleIndex)+'"><span class="sample-thumbs">'+thumbs+
        '</span><span class="sample-label">'+esc(item.label)+'</span></button>';
    }).join('');
  }
  function refreshExamples() {
    const next=catalogExamples.filter(item=>Object.entries(item.when||{}).every(([name,values])=>{
      const value=$('[name="'+name+'"]')?.value ?? active.defaults?.[name];
      return values.includes(value);
    }));
    if(next.length===examples.length&&next.every((item,i)=>item===examples[i]))return;
    examples=next;
    sampleIndex=0;
    if(!needsSecond()&&selectedFiles.image2)clearUpload('image2');
    showSample=Boolean(examples[0]?.path2);
    renderExamples();
    syncSamplePreviews();
  }
  function showPreview(name,url,video=false,filename='') {
    const zone=$('#zone-'+name),preview=$('#preview-'+name),holder=$('#media-'+name);
    zone.querySelector('.upload-prompt').hidden=Boolean(url);
    preview.hidden=!url||video;
    if(url&&!video)preview.src=url;else preview.removeAttribute('src');
    holder.hidden=!url||!video;
    holder.replaceChildren();
    if(url&&video){
      const element=document.createElement('video');
      element.controls=true;element.preload='metadata';element.src=url;
      holder.append(element);
    }
    $('#change-'+name).hidden=!video;
    $('#filename-'+name).textContent=filename;
  }
  function clearUpload(name) {
    selectedFiles[name]=null;
    const input=$('#file-'+name);
    if(input)input.value='';
    if(objectURLs[name]){URL.revokeObjectURL(objectURLs[name]);delete objectURLs[name];}
    if($('#zone-'+name))showPreview(name,'');
  }
  function syncSamplePreviews() {
    const item=examples[sampleIndex];
    if(!$('#zone-image'))return;
    const custom=selectedFiles.image||(needsSecond()&&selectedFiles.image2);
    for(const [name,path] of [['image',item?.path],['image2',item?.path2]]){
      if(!$('#zone-'+name)||selectedFiles[name])continue;
      const url=!custom&&showSample?sampleURL(path):'';
      const label=url?(name==='image'?(item.path2?'样例 A':'随包样例'):item.reference?'演示参考照片':'样例 B'):'';
      showPreview(name,url,Boolean(path&&isVideo(path)),label);
    }
    if(!selectedFiles.image){
      previewVersion++;previewImage=null;previewCanvas=null;grayPreview=null;updateDimensions();
      if(!custom&&item&&!active.media&&(showSample||['pixels','transforms'].includes(active.id))){
        loadPreview(sampleURL(item.path));
      }
    }
  }
  function useExample(index) {
    if(!examples[index])return;
    sampleIndex=index;
    showSample=true;
    clearUpload('image');clearUpload('image2');
    syncSamplePreviews();updateVisible();
    $$('.sample-button').forEach(button=>button.setAttribute('aria-pressed',String(Number(button.dataset.example)===index)));
  }
  function renderWorkspace() {
    const tabs=[['input','输入'],['progress','过程'],['process','结果'],['response','响应'],['code','代码']];
    if(active.report)tabs.push(['evidence',['bev-registration','yolo11','fall-detection'].includes(active.id)?'实验指标':'训练与测试']);
    if(archModules.has(active.id))tabs.push(['architecture','结构']);
    const datasetLabel=active.id==='bovw'?'ZIP：train/类别、test/类别':'CSV，无表头，两列坐标';
    root.innerHTML=`<div class="workbench">
      <header class="workbench-top">
        <span class="workbench-type">${icon(catalogExamples.length?media.symbol:'file')}${catalogExamples.length?media.label+'实验':'数据实验'}</span>
        <div class="tabs" role="tablist" aria-label="实验工作台">${tabs.map(([tab,label])=>`<button id="${active.id}-tab-${tab}" class="tab" role="tab" type="button" data-tab="${tab}" aria-selected="false" aria-controls="${active.id}-${tab==='input'?'controls':'output'}">${label}</button>`).join('')}</div>
      </header>
      <section id="${active.id}-controls" class="control-panel" role="tabpanel" aria-labelledby="${active.id}-tab-input">
        <form id="${active.id}-experiment-form" novalidate>
          ${catalogExamples.length?'<div class="input-area" id="'+active.id+'-inputs">'+uploadHTML('image')+'<div class="input-dimensions" id="'+active.id+'-image-dimensions" aria-live="polite"></div>'+(active.second?uploadHTML('image2'):'')+'</div><div class="sample-strip" id="'+active.id+'-sample-strip" aria-label="随包样例"></div>':''}
          ${active.data?`<div class="data-input"><label class="field-label" for="${active.id}-file-dataset">数据文件</label><input type="file" id="${active.id}-file-dataset" accept="${active.id==='bovw'?'.zip':'.csv'}"><span id="${active.id}-filename-dataset" class="file-name"></span><small>${datasetLabel}</small></div>`:''}
          ${params.length?`<details class="params-shell" id="${active.id}-param-details" ${!catalogExamples.length||['pixels','transforms','sift','arcface','fcn','facenet','vehicle','yolov3'].includes(active.id)?'open':''}><summary>参数</summary><div id="${active.id}-params" class="params">${params.map(fieldHTML).join('')}</div></details>`:''}
          ${active.id==='pixels'?`<div id="${active.id}-live-pixel" class="pixel-readout" aria-live="polite"></div>`:''}
        </form>
        ${active.id==='arcface'?`<div class="gallery-panel"><div class="gallery-title">个人图库</div><div id="${active.id}-gallery-list" class="gallery-list"></div></div>`:''}
      </section>
      <section id="${active.id}-output" class="result-column" role="tabpanel" hidden><div id="${active.id}-result-body"></div></section>
      <footer class="control-footer">
        <span class="result-badge" id="${active.id}-result-badge" role="status"></span>
        <div class="control-buttons">
          ${params.length?`<button class="reset-button" id="${active.id}-reset-params" type="button">重置参数</button>`:''}
          <button class="primary run-button" id="${active.id}-run" type="submit" form="${active.id}-experiment-form">${icon('play')}运行实验</button>
        </div>
      </footer>
    </div>`;
    $('#experiment-form').onsubmit=run;
    const reset=$('#reset-params');
    if(reset)reset.onclick=()=>{
      for(const field of params){
        if(field.type==='checks')$$(`[name="${field.key}"]`).forEach(input=>input.checked=field.value.includes(input.value));
        else $(`[name="${field.key}"]`).value=field.value;
      }
      updateVisible();updatePixel();if(resultTab!=='input')renderResult();
    };
    $$('[data-tab]').forEach(tab=>{
      tab.onclick=()=>setTab(tab.dataset.tab);
      tab.onkeydown=event=>{
        if(event.key!=='ArrowRight'&&event.key!=='ArrowLeft')return;
        event.preventDefault();
        const all=$$('[data-tab]'),index=all.indexOf(tab);
        const next=all[(index+(event.key==='ArrowRight'?1:-1)+all.length)%all.length];
        setTab(next.dataset.tab);next.focus();
      };
    });
    $$('#params input,#params select').forEach(input=>input.addEventListener('change',()=>{
      updateVisible();updatePixel();if(input.name==='model')currentReport=null;
    }));
    for(const name of ['image','image2','dataset']){
      const input=$('#file-'+name),zone=$('#zone-'+name);
      if(input)input.onchange=()=>selectFile(name,input.files[0]);
      if(!zone)continue;
      $('#change-'+name).onclick=()=>input.click();
      zone.ondragover=event=>{event.preventDefault();zone.classList.add('is-dragging');};
      zone.ondragleave=()=>zone.classList.remove('is-dragging');
      zone.ondrop=event=>{
        event.preventDefault();zone.classList.remove('is-dragging');selectFile(name,event.dataTransfer.files[0]);
      };
    }
    const strip=$('#sample-strip');
    if(strip)strip.onclick=event=>{
      const button=event.target.closest('[data-example]');
      if(button)useExample(Number(button.dataset.example));
    };
    if(active.id==='pixels')$$('#params input').forEach(input=>input.addEventListener('input',updatePixel));
    updateVisible();renderResult();
    if(active.id==='arcface')loadGallery();
  }
  function setTab(tab) {
    if(tab!==resultTab)$('#result-body video')?.pause();
    resultTab=tab;routeVersion++;renderResult();
  }

  function relevant(field) {
    return Object.entries(field.when || {}).every(([key,values]) => values.includes($(`[name="${key}"]`)?.value));
  }
  function needsSecond() {
    const item=examples[sampleIndex];
    return Boolean(item?.path2&&!item.reference);
  }
  function updateVisible() {
    refreshExamples();
    for (const field of params) {
      const wrapper = $(`[data-field="${field.key}"]`), visible = relevant(field);
      wrapper.hidden = !visible;
      $$('input,select',wrapper).forEach(input => input.disabled = !visible);
    }
    const inputs=$('#inputs');
    if(inputs)inputs.hidden=!examples.length;
    const second=$('[data-input=image2]'),item=examples[sampleIndex];
    if(second){
      const reference=Boolean(item?.reference&&!selectedFiles.image&&showSample);
      second.hidden=!(needsSecond()||reference);
      $('#file-image2').disabled=!needsSecond();
      const heading=second.querySelector('.control-section');
      if(active.id==='arcface'&&heading)heading.textContent=reference?'演示图库参考原图':'第二张图像';
    }
    if ($('#preview-image')) $('#preview-image').style.filter = $('[name=mode]')?.value === '灰度' ? 'grayscale(1)' : '';
    updateDimensions();
  }
  function selectFile(name,file) {
    if(!file||(name==='image2'&&!needsSecond()))return;
    const limit=({pcd:24,video:100,'image-video':100})[active.media]||(name==='dataset'?100:20);
    if(file.size>limit*1024*1024){toast('单份文件不能超过 '+limit+' MB');return;}
    if(name!=='dataset'&&!media.accept.split(',').some(ext=>file.name.toLowerCase().endsWith(ext))){
      toast('请选择实验支持的文件格式。');return;
    }
    selectedFiles[name]=file;
    $('#filename-'+name).textContent=file.name;
    if(name==='dataset')return;
    showSample=false;
    syncSamplePreviews();
    $$('.sample-button').forEach(button=>button.setAttribute('aria-pressed','false'));
    if(name==='image'){
      previewVersion++;
      previewImage=null;previewCanvas=null;grayPreview=null;updateDimensions();
    }
    if(objectURLs[name])URL.revokeObjectURL(objectURLs[name]);
    if(active.media==='pcd'){showPreview(name,'',false,file.name);updateVisible();return;}
    const url=objectURLs[name]=URL.createObjectURL(file);
    showPreview(name,url,isVideo(file.name),file.name);
    if(name==='image'&&!active.media)loadPreview(url);
    updateVisible();
  }
  function updateDimensions() {
    const target = $('#image-dimensions');
    if(!target)return;
    if(!previewImage){target.textContent='';return;}
    const mode = $('[name=mode]')?.value;
    target.textContent=`${previewImage.naturalWidth} × ${previewImage.naturalHeight} px${mode ? ' · '+mode : ''}`;
  }
  function loadPreview(src) {
    if(!src)return;
    const version=++previewVersion;
    const image = new Image();
    image.onload = () => {
      if(version!==previewVersion)return;
      previewImage=image;updateDimensions();
      if (['pixels','transforms'].includes(active.id)) {
        previewCanvas=document.createElement('canvas');previewCanvas.width=image.naturalWidth;previewCanvas.height=image.naturalHeight;
        const ctx=previewCanvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(image,0,0);
        if(active.id==='pixels') {for(const key of ['x','y'])$(`[name=${key}]`).max=(key==='x'?image.naturalWidth:image.naturalHeight)-1;updatePixel();}
        else {
          const pixels=ctx.getImageData(0,0,previewCanvas.width,previewCanvas.height);
          for(let i=0;i<pixels.data.length;i+=4){const value=Math.round(.299*pixels.data[i]+.587*pixels.data[i+1]+.114*pixels.data[i+2]);pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=value;}
          ctx.putImageData(pixels,0,0);grayPreview=previewCanvas.toDataURL('image/png');if(!result&&resultTab==='process')renderResult();
        }
      }
    };
    image.onerror=()=>{if(version===previewVersion)$('#image-dimensions').textContent='浏览器无法预览此图像，仍可提交给后端处理。';};
    image.src=src;
  }
  function updatePixel() {
    if(!previewCanvas||active.id!=='pixels')return;
    const x=Number($('[name=x]').value),y=Number($('[name=y]').value),element=$('#live-pixel');
    if(!Number.isInteger(x)||!Number.isInteger(y)||x<0||y<0||x>=previewCanvas.width||y>=previewCanvas.height){element.textContent='坐标超出图像范围';return;}
    const p=previewCanvas.getContext('2d').getImageData(x,y,1,1).data;
    const value=$('[name=mode]').value==='灰度'?Math.round(.299*p[0]+.587*p[1]+.114*p[2]):`${p[2]}, ${p[1]}, ${p[0]} (B,G,R)`;
    element.hidden=!['读取像素','设置像素'].includes($('[name=operation]').value);
    element.innerHTML=`获取 (${x}, ${y}) 处像素值为 <strong>${value}</strong>`;
  }
  function formValues() {
    return Object.fromEntries(params.filter(relevant).map(field=>{
      const value=field.type==='checks'?$$(`[name="${field.key}"]:checked`).map(input=>input.value)
        :field.type==='number'?Number($(`[name="${field.key}"]`).value):$(`[name="${field.key}"]`).value;
      return [field.key,value];
    }));
  }
  function updateJob(job) {
    currentRecord=job;lastResponse=job;
    if(job.status==='completed')result=job.result;
    $('#result-badge').textContent=job.status==='completed'?(cacheHit?'已复用结果':`已完成 · ${job.elapsed} 秒`):statusLabels[job.status]||'处理中';
    if(job.status==='completed'&&active.id==='arcface')loadGallery();
  }
  async function follow(jobID) {
    currentJob=jobID;
    let job;
    do {
      job=await api('/api/jobs/'+jobID);
      const changed=currentRecord?.status!==job.status;
      updateJob(job);
      if(changed&&['progress','response'].includes(resultTab))renderResult();
      if(['queued','running'].includes(job.status))await new Promise(resolve=>setTimeout(resolve,job.status==='queued'?800:500));
    }while(['queued','running'].includes(job.status));
    if(job.status==='completed'&&resultTab==='progress')setTab('process');
    else if(['progress','process','response'].includes(resultTab))renderResult();
  }
  async function run(event) {
    event.preventDefault();
    if(busy)return;
    const form=$('#experiment-form'),invalid=form.querySelector(':invalid');
    if(invalid){
      setTab('input');
      const details=$('#param-details');
      if(details?.contains(invalid))details.open=true;
      form.reportValidity();return;
    }
    const body=new FormData();
    body.set('params',JSON.stringify(formValues()));
    body.set('sample',String(sampleIndex));
    if(needsSecond()&&Boolean(selectedFiles.image)!==Boolean(selectedFiles.image2)){
      setTab('input');toast('请上传两份对应素材，或点击下方任一成对样例。');return;
    }
    for(const[name,file]of Object.entries(selectedFiles)){
      if(file&&(name==='dataset'||(examples.length&&(name!=='image2'||needsSecond()))))body.set(name,file);
    }
    busy=true;result=null;lastResponse=null;currentJob=null;currentRecord=null;cacheHit=false;
    $('#run').disabled=true;$('#result-badge').textContent='正在提交';setTab('progress');
    try{
      const submitted=await api('/api/run/'+active.id,{method:'POST',body});
      lastResponse=submitted;cacheHit=Boolean(submitted.cached);
      await follow(submitted.job_id);
    }catch(error){
      currentRecord={status:'failed',error:error.message};lastResponse=currentRecord;
      $('#result-badge').textContent='未完成';
      if(['progress','process','response'].includes(resultTab))renderResult();
    }finally{busy=false;$('#run').disabled=false;}
  }
  async function restore(jobID) {
    if(busy||restoring===jobID||currentJob===jobID){
      if(currentJob===jobID&&result)setTab('process');
      return;
    }
    restoring=jobID;
    try{
      const job=await api('/api/jobs/'+jobID);
      if(job.module!==active.id)return;
      result=null;currentJob=job.id;cacheHit=false;updateJob(job);
      setTab(job.status==='completed'?'process':'progress');
      if(['queued','running'].includes(job.status)){
        busy=true;$('#run').disabled=true;
        try{await follow(job.id);}finally{busy=false;$('#run').disabled=false;}
      }
    }catch(error){toast(error.message);}
    finally{restoring=null;}
  }
  function renderProgress(){
    const el=$('#result-body');
    if(!currentRecord){el.innerHTML=`<div class="empty-state">${busy?'正在提交素材与参数…':'运行实验后显示处理过程'}</div>`;return;}
    const job=currentRecord;
    const step=(label,time)=>`<li>${esc(label)}${time?'<time>'+esc(new Date(time*1000).toLocaleTimeString('zh-CN',{hour12:false}))+'</time>':''}</li>`;
    const stages=[job.created?step('接收素材与参数',job.created):'',job.started?step('执行本地算法',job.started):''];
    if(job.status==='queued')stages.push(step('等待可用执行通道'));
    if(job.status==='running')stages.push(step('生成图像、视频或数据'));
    if(job.status==='completed')stages.push(step(cacheHit?'复用已完成结果':'保存结果',job.started+job.elapsed));
    el.innerHTML='<ol class="task-steps">'+stages.join('')+'</ol>'+(job.error?`<div class="error-panel">${esc(job.error)}</div>`:'');
    if(job.status==='completed'&&result?.images.length>1){
      el.insertAdjacentHTML('beforeend','<div class="image-grid">'+imageCards(result.images.slice(0,-1))+'</div>');
      wireImages(result.images);
    }
  }
  function technical(text,buttonLabel) {
    $('#result-body').innerHTML=`<div class="code-tools"><button class="secondary" id="${active.id}-copy" type="button">${esc(buttonLabel)}</button></div><pre class="technical-block"><code>${esc(text)}</code></pre>`;
    $('#copy').onclick=()=>navigator.clipboard.writeText(text).then(()=>toast('已复制')).catch(()=>toast('复制失败，请选中文本复制。'));
  }
  function renderCode(){
    const params=JSON.stringify(formValues(),null,2).replaceAll('\n','\n  ');
    const request=[
      "async function runExperiment(files = {}) {",
      "  const form = new FormData();",
      "  form.set('params', JSON.stringify("+params+"));",
      "  form.set('sample', '"+sampleIndex+"');",
      "  for (const [key, file] of Object.entries(files)) form.set(key, file);",
      "  const response = await fetch('/api/run/"+active.id+"', { method: 'POST', body: form });",
      "  if (!response.ok) throw new Error(await response.text());",
      "  const { job_id } = await response.json();",
      "  while (true) {",
      "    const job = await fetch('/api/jobs/' + job_id).then(res => res.json());",
      "    if (job.status === 'completed' || job.status === 'failed') return job;",
      "    await new Promise(resolve => setTimeout(resolve, 500));",
      "  }",
      "}",
      "",
      "// 使用随包样例。上传时可传入 { image, image2, dataset } 中所需的 File。",
      "console.log(await runExperiment());"
    ];
    technical(request.join('\n'),'复制代码');
  }
  function imageCards(images){
    return images.map((image,index)=>`<figure class="image-card"><button data-image="${index}" type="button" aria-label="放大${esc(image.title)}"><img src="${esc(image.url)}" alt="${esc(image.title)}" loading="lazy"></button><figcaption><span>${esc(image.title)}</span><a href="${esc(image.url)}" download>下载</a></figcaption></figure>`).join('');
  }
  function wireImages(images){
    $$('[data-image]').forEach(button=>button.onclick=()=>{
      const image=images[Number(button.dataset.image)],dialog=$('#image-dialog');
      $('img',dialog).src=image.url;$('p',dialog).textContent=image.title;dialog.showModal();
    });
  }
  function renderResult(){
    $$('[data-tab]').forEach(tab=>{
      const on=tab.dataset.tab===resultTab;
      tab.classList.toggle('active',on);tab.setAttribute('aria-selected',String(on));tab.tabIndex=on?0:-1;
    });
    $('#controls').hidden=resultTab!=='input';$('#output').hidden=resultTab==='input';
    $('#output').setAttribute('aria-labelledby',active.id+'-tab-'+resultTab);
    if(resultTab==='input')return;
    if(resultTab==='progress'){renderProgress();return;}
    if(resultTab==='response'){
      if(lastResponse)technical(JSON.stringify(lastResponse,null,2),'复制响应');
      else $('#result-body').innerHTML='<div class="empty-state">运行实验后查看 API 响应</div>';
      return;
    }
    if(resultTab==='code'){renderCode();return;}
    if(resultTab==='evidence'){renderEvidence();return;}
    if(resultTab==='architecture'){renderArchitecture();return;}
    if(!result){
      $('#result-body').innerHTML=currentRecord?.error?`<div class="error-panel">${esc(currentRecord.error)}</div>`:grayPreview?`<figure class="image-card"><img src="${grayPreview}" alt="灰度图"><figcaption>灰度图预览</figcaption></figure>`:'<div class="empty-state">暂无实验结果</div>';
      return;
    }
    const r=result;
    const compare=['bev-registration','yolo11'].includes(active.id);
    const matched=['input_bev','original_matches','improved_matches','original_overlay','improved_overlay','mosaic'];
    const byStage=image=>matched.indexOf(image.url.split('/').pop().replace(/\.png$/,''));
    const images=active.id==='bev-registration'&&r.images.every(image=>byStage(image)>=0)
      ? [...r.images].sort((a,b)=>byStage(a)-byStage(b)) : r.images;
    const videos=(r.videos||[]).map(video=>`<figure class="image-card video-card"><video controls preload="metadata" src="${esc(video.url)}"></video><figcaption><span>${esc(video.title)}</span><a href="${esc(video.url)}" download>下载</a></figcaption></figure>`).join('');
    const files=(r.files||[]).map(file=>`<a class="secondary" href="${esc(file.url)}" download>${esc(file.title)}</a>`).join('');
    const metrics=Object.entries(r.metrics).map(([key,value])=>`<div class="metric-card"><small>${esc(key)}</small><strong>${esc(typeof value==='boolean'?(value?'是':'否'):value)}</strong></div>`).join('');
    $('#result-body').innerHTML=`${r.pixel?`<div class="pixel-line">(${r.pixel.x}, ${r.pixel.y})：<strong>${esc(r.pixel.values.join(', '))} (${esc(r.pixel.order)})</strong></div>`:''}
      ${metrics?'<div class="result-metrics">'+metrics+'</div>':''}
      ${r.scatter?`<canvas class="scatter-canvas" id="${active.id}-scatter"></canvas><div class="scatter-help">拖动旋转，滚轮缩放。★ 为聚类中心。</div>`:''}
      <div class="image-grid ${compare?'comparison-grid':''}">${imageCards(images)}</div>${videos}
      ${r.plots.map(plotHTML).join('')}${r.tables.map(tableHTML).join('')}
      ${r.notes.map(note=>`<p class="result-note">${esc(note)}</p>`).join('')}
      <div class="report-actions">${files}<a class="secondary" href="/api/download/${currentJob}" download>导出数据</a></div>`;
    wireImages(images);
    if(r.scatter)drawScatter(r.scatter);
  }

function tableHTML(t){return `<section class="table-wrap"><h3 class="table-title">${esc(t.title)}</h3><table><thead><tr>${t.columns.map(c=>`<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${t.rows.map(row=>`<tr>${row.map(v=>`<td>${esc(typeof v==='boolean'?(v?'通过':'未通过'):(v??'—'))}</td>`).join('')}</tr>`).join('')}</tbody></table></section>`}
function plotHTML(p){const w=680,h=240,pad={l:50,r:20,t:15,b:40};const values=p.series.flatMap(s=>s.values).filter(Number.isFinite);const max=Math.max(...values,1e-5)*1.1,min=Math.min(...values,0);const xs=i=>pad.l+i*(w-pad.l-pad.r)/Math.max(1,p.x.length-1),ys=v=>h-pad.b-(v-min)/(max-min)*(h-pad.t-pad.b);let svg='';for(let i=0;i<=4;i++){const v=min+(max-min)*i/4,y=ys(v);svg+=`<line x1="${pad.l}" y1="${y}" x2="${w-pad.r}" y2="${y}" stroke="#e5eee9"/><text x="${pad.l-9}" y="${y+4}" text-anchor="end" fill="#768c83" font-size="10">${v<1?v.toFixed(2):v.toFixed(1)}</text>`}const stride=Math.max(1,Math.ceil(p.x.length/9));p.x.forEach((x,i)=>{if(i%stride===0||i===p.x.length-1)svg+=`<text x="${xs(i)}" y="${h-15}" text-anchor="middle" fill="#768c83" font-size="9">${esc(String(x).slice(0,12))}</text>`});p.series.forEach((s,k)=>{const color=colors[k%colors.length];if(p.kind==='bar'){const bw=Math.min(35,(w-pad.l-pad.r)/Math.max(1,p.x.length)*.65/p.series.length);s.values.forEach((v,i)=>svg+=`<rect x="${xs(i)-bw/2+k*bw}" y="${ys(v)}" width="${bw}" height="${Math.max(0,ys(0)-ys(v))}" rx="1" fill="${color}" opacity=".8"><title>${esc(p.x[i])}: ${v.toFixed(4)}</title></rect>`)}else{svg+=`<path d="${s.values.map((v,i)=>Number.isFinite(v)?(Number.isFinite(s.values[i-1])?'L':'M')+xs(i)+','+ys(v):'').join(' ')}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>`;if(s.values.length<50)s.values.forEach((v,i)=>{if(Number.isFinite(v))svg+=`<circle cx="${xs(i)}" cy="${ys(v)}" r="3" fill="${color}"><title>${esc(p.x[i])}: ${v.toFixed(4)}</title></circle>`})}});return `<section class="plot-card"><h3>${esc(p.title)}</h3><svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(p.title)}">${svg}</svg><div class="legend">${p.series.map((s,i)=>`<span><i style="background:${colors[i%colors.length]}"></i>${esc(s.name)}</span>`).join('')}</div></section>`}

async function renderEvidence(){const el=$('#result-body'),version=routeVersion;const name=active.id==='fcn'?($('[name=model]')?.value||'FCN32').toLowerCase():active.report;currentReport=null;if(!name){el.innerHTML='<div class="report-empty">无需训练。</div>';return}el.innerHTML='<div class="loading">正在读取实验报告…</div>';try{const doc=result?.report&&active.id!=='fcn'?result.report:await reportData(name);if(version!==routeVersion||resultTab!=='evidence')return;currentReport=doc;const rows=[];for(const [k,v] of Object.entries(doc.test||{}))if(['number','string'].includes(typeof v))rows.push([k,typeof v==='number'?Number(v.toFixed(6)):v]);const charts=[];if(doc.history?.length){const hs=doc.history;charts.push({title:'训练与验证损失',x:hs.map(v=>v.epoch),series:['loss','val_loss'].filter(k=>k in hs[0]).map(k=>({name:k,values:hs.map(v=>v[k])}))});const keys=['accuracy','val_accuracy','val_pixel_accuracy','val_mean_iou'].filter(k=>k in hs[0]);if(keys.length)charts.push({title:'准确率与分割指标',x:hs.map(v=>v.epoch),series:keys.map(k=>({name:k,values:hs.map(v=>v[k])}))})}el.innerHTML=`<dl class="report-kv">${['model','source','train_count','validation_count','epochs','scope','split_note'].filter(k=>doc[k]!==undefined).map(k=>`<dt>${esc(({model:'模型',source:'来源',train_count:'训练样本',validation_count:'验证样本',epochs:'训练轮数',scope:'实验范围',split_note:'数据划分'})[k])}</dt><dd>${esc(doc[k])}</dd>`).join('')}</dl>${(doc.tables||[]).map(tableHTML).join('')}${charts.map(plotHTML).join('')}${rows.length?tableHTML({title:'独立测试结果',columns:['指标','数值'],rows}):''}${doc.test?.comparisons?tableHTML({title:'特征组合测试对比',columns:['特征','维度','准确率'],rows:doc.test.comparisons.map(c=>[c.features,c.dimensions,(c.accuracy*100).toFixed(2)+'%'])}):''}${doc.test?.confusion?`<section class="plot-card"><h3>混淆矩阵 · 纵轴为真实类别，横轴为预测类别</h3><canvas id="${active.id}-heatmap" class="heatmap"></canvas></section>`:''}${doc.note?`<p class="result-note">${esc(doc.note)}</p>`:''}${!doc.history&&!doc.tables?'<p class="result-note">未提供训练曲线。</p>':''}`;if(doc.test?.confusion)heatmap(doc.test.confusion)}catch(e){if(version===routeVersion&&resultTab==='evidence')el.innerHTML=`<div class="report-empty">暂无训练与测试记录。</div>`}}
async function renderArchitecture(){const el=$('#result-body'),version=routeVersion;const flows={
'bev-registration':['两车 PCD → 高度 BEV','原版：PythonSIFT → FLANN 比率检验 → RANSAC 单应','改进版：纹理阈值 → 米制描述子 → 双向匹配 → SE(2)','对齐与拼接'],
yolo11:['图像 Letterbox','C3k2 / SPPF / C2PSA','上采样与 P3/P4/P5 融合','三个尺度检测头','置信度过滤 / NMS'],
'fall-detection':['15 Hz 视频采样','MediaPipe Pose 33 点','关节点滤波 / 12 帧窗口','MotionBERT-Lite 17 关节编码','时序卷积与三状态分类','连续判定与告警'],
lenet:['28×28 灰度','Conv 1→6','AvgPool','Conv 6→16','FC 400→120→84','10 类'],cifar100:['32×32 RGB','Conv 64','ResBlock ×2','128 / 256 / 512','全局平均池化','100 类'],fcn:['RGB 128×128','VGG16 编码器','卷积分类头','跳跃融合','双线性上采样','21 类像素标签'],fasterrcnn:['ResNet50 + FPN','RPN 候选框','RoIAlign','分类与框回归'],maskrcnn:['ResNet50 + FPN','RPN','RoIAlign','分类 / 框 / 掩膜'],yolov3:['Darknet53','多尺度特征融合','三个检测头','NMS'],yolov1:['RGB 112×112','轻量卷积骨干','7×7 网格','B=2 / C=3','NMS'],retinaface:['MobileNet 0.25','FPN + SSH','分类 / 框 / 五点','NMS'],facenet:['RetinaFace 检测','五点对齐 160×160','InceptionResnetV1','512 维嵌入','欧氏距离'],arcface:['RetinaFace 检测','五点对齐 112×112','ArcFace ResNet100','512 维归一化','图库余弦匹配']};const f=flows[active.id];if(!f){el.innerHTML='<div class="report-empty">此模块无神经网络结构。</div>';return}el.innerHTML=`<div class="arch-flow">${f.map((s,i)=>`${i?'<span class="arch-arrow">→</span>':''}<div class="arch-node">${esc(s)}</div>`).join('')}</div><div id="${active.id}-arch-detail"></div>`;let doc=result?.report||currentReport;const name=active.id==='fcn'?($('[name=model]')?.value||'FCN32').toLowerCase():active.report;if(!doc&&name)try{doc=await reportData(name)}catch{}if(version!==routeVersion||resultTab!=='architecture')return;$('#arch-detail').innerHTML=doc?.architecture?`${doc.parameters?`<p class="result-note">当前权重结构的参数数量：${Number(doc.parameters).toLocaleString()}</p>`:''}<pre class="architecture">${esc(doc.architecture)}</pre>`:(['bev-registration','yolo11','fall-detection'].includes(active.id)?'':'<p class="result-note">详细结构待权重报告生成后显示。</p>')}
function heatmap(cm){const canvas=$('#heatmap'),n=cm.length;const size=n>30?820:560,pad=35;canvas.width=size;canvas.height=size;const ctx=canvas.getContext('2d'),cell=(size-pad*2)/n,max=Math.max(...cm.flat(),1);ctx.fillStyle='#f7fbf9';ctx.fillRect(0,0,size,size);cm.forEach((row,y)=>row.forEach((v,x)=>{const intensity=Math.sqrt(v/max);ctx.fillStyle=`rgb(${Math.round(237-intensity*196)},${Math.round(247-intensity*105)},${Math.round(241-intensity*129)})`;ctx.fillRect(pad+x*cell,pad+y*cell,cell,cell);if(n<=12){ctx.fillStyle=intensity>.6?'#ffffff':'#355e4e';ctx.font='11px Consolas';ctx.textAlign='center';ctx.fillText(v,pad+(x+.5)*cell,pad+(y+.5)*cell+4)}}));ctx.fillStyle='#6e857b';ctx.font='10px Consolas';for(let i=0;i<n;i+=n>30?10:1){ctx.fillText(i,pad+(i+.5)*cell,25);ctx.fillText(i,16,pad+(i+.5)*cell+4)}}
function drawScatter(s){const canvas=$('#scatter'),ctx=canvas.getContext('2d');let yaw=.45,pitch=.3,zoom=1,drag=null;const points=s.points.map(p=>[...p,p[2]??0]),dim=s.points[0].length;let low=[0,1,2].map(i=>Math.min(...points.map(p=>p[i]))),high=[0,1,2].map(i=>Math.max(...points.map(p=>p[i])));const center=low.map((v,i)=>(v+high[i])/2),range=Math.max(...high.map((v,i)=>v-low[i]),1);function project(p){let [x,y,z]=[0,1,2].map(i=>((p[i]??0)-center[i])/range);if(dim===3){const x1=x*Math.cos(yaw)-z*Math.sin(yaw),z1=x*Math.sin(yaw)+z*Math.cos(yaw),y1=y*Math.cos(pitch)-z1*Math.sin(pitch);x=x1;y=y1}return [canvas.width/2+x*canvas.width*.65*zoom,canvas.height/2-y*canvas.height*.75*zoom]}function draw(){const rect=canvas.getBoundingClientRect();canvas.width=Math.round(rect.width*devicePixelRatio);canvas.height=Math.round(420*devicePixelRatio);ctx.fillStyle='#f7fbf9';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#e3ede7';ctx.lineWidth=1;for(let j=1;j<10;j++){ctx.beginPath();ctx.moveTo(j*canvas.width/10,0);ctx.lineTo(j*canvas.width/10,canvas.height);ctx.stroke();ctx.beginPath();ctx.moveTo(0,j*canvas.height/10);ctx.lineTo(canvas.width,j*canvas.height/10);ctx.stroke()}points.forEach((p,i)=>{const [x,y]=project(p);ctx.fillStyle=colors[s.labels[i]%colors.length];ctx.beginPath();ctx.arc(x,y,3.5*devicePixelRatio,0,Math.PI*2);ctx.fill()});s.centers.forEach((p,i)=>{const[x,y]=project(p);ctx.fillStyle='#277c65';ctx.font=`${22*devicePixelRatio}px sans-serif`;ctx.textAlign='center';ctx.fillText('★',x,y+7*devicePixelRatio);ctx.font=`${10*devicePixelRatio}px Consolas`;ctx.fillText('C'+(i+1),x,y-13*devicePixelRatio)})}canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.01;pitch+=(e.clientY-drag[1])*.01;drag=[e.clientX,e.clientY];draw()};canvas.onpointerup=()=>drag=null;canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.4,Math.min(3,zoom*(e.deltaY>0?.9:1.1)));draw()};new ResizeObserver(()=>{if(canvas.isConnected)draw()}).observe(canvas);draw()}
async function loadGallery(){try{const list=await api('/api/gallery');$('#gallery-list').innerHTML=list.length?list.map(g=>`<div class="gallery-row"><span>${esc(g.name)} <small>· ${g.images} 张</small></span><button type="button" data-delete="${esc(g.name)}">移除</button></div>`).join(''):'<div class="status-line">图库为空。</div>';$$('[data-delete]').forEach(b=>b.onclick=async()=>{try{await api('/api/gallery/'+encodeURIComponent(b.dataset.delete),{method:'DELETE'});loadGallery()}catch(e){toast(e.message)}})}catch(e){toast(e.message)}}

renderWorkspace();
return {restore};
}

init();
