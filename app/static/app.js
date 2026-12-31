'use strict';
const $ = (id) => document.getElementById(id);
const state = {status:null,file:null,fileUrl:null,result:null,busy:false,modelKey:'',samplesLoaded:false,datasetKey:'',pollTimer:null,polling:false,jobKey:'',currentPage:'detect'};
const pageNames = {detect:'Detect & sort',dataset:'Dataset',training:'Training',evaluation:'Evaluation',guide:'Quick guide'};
const bins = [
  {name:'Plastic',subtitle:'Plastic bottles'},
  {name:'Metal',subtitle:'Drink & food cans'},
  {name:'Paper',subtitle:'Paper & cardboard'},
  {name:'Other',subtitle:'Other detected materials'}
];
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icon = (name) => '<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const number = (value) => Number.isFinite(Number(value)) ? Number(value).toLocaleString() : '—';
const percent = (value) => value === null || value === undefined || !Number.isFinite(Number(value)) ? '—' : (Number(value)*100).toFixed(1)+'%';
function toast(message, error=false) {
  $('toast').textContent = message;
  $('toast').classList.toggle('error',error);
  $('toast').hidden = false;
  clearTimeout(toast.timer);
  toast.timer=setTimeout(() => {$('toast').hidden=true;}, error?8500:4500);
}
async function api(path, options={}) {
  const headers = {...(options.headers || {})};
  if(options.body && !(options.body instanceof FormData)) headers['Content-Type']='application/json';
  const response = await fetch(path,{...options,headers});
  const content = response.headers.get('content-type') || '';
  let data;
  if(content.includes('application/json')) data=await response.json();
  else data={error:await response.text()};
  if(!response.ok) {
    const err=data.error || data.message || 'The local request could not be completed.';
    throw new Error(typeof err==='string'?err:JSON.stringify(err));
  }
  return data;
}
function switchPage(page) {
  if(!pageNames[page]) page='detect';
  state.currentPage=page;
  document.querySelectorAll('.page').forEach(el=>el.classList.toggle('active',el.id==='page-'+page));
  document.querySelectorAll('.nav-item').forEach(el=>{
    const active=el.dataset.page===page;
    el.classList.toggle('active',active);
    if(active) el.setAttribute('aria-current','page'); else el.removeAttribute('aria-current');
  });
  $('breadcrumb').textContent=pageNames[page];
  if(location.hash !== '#'+page) history.replaceState(null,'','#'+page);
  window.scrollTo({top:0,behavior:'instant'});
}
document.querySelectorAll('.nav-item').forEach(button=>button.addEventListener('click',()=>switchPage(button.dataset.page)));
window.addEventListener('hashchange',()=>switchPage(location.hash.slice(1)));
switchPage(location.hash.slice(1)||'detect');
function activeJob(job) {return job && ['queued','running','stopping','starting','pending'].includes(job.status);}
function classNames(value) {
  if(Array.isArray(value)) return value.map(v=>typeof v==='object'?(v.name||v.class_name||'Class'):String(v));
  if(value && typeof value==='object') return Object.values(value).map(String);
  return [];
}
function updateControls() {
  const status=state.status || {};
  const running=activeJob(status.job);
  const modelReady=Boolean(status.model?.ready);
  const trainingModelReady=modelReady || Boolean(status.model?.base_ready);
  const datasetReady=Boolean(status.dataset?.ready);
  $('detect-button').disabled=!state.file || !modelReady || running || state.busy;
  $('model-select').disabled=running || state.busy || !status.models?.length;
  $('train-button').disabled=running || state.busy || !datasetReady || !trainingModelReady;
  $('evaluate-button').disabled=running || state.busy || !datasetReady || !modelReady;
  $('import-button').disabled=running || state.busy || !$('dataset-input').files.length;
  $('dataset-browse').disabled=running || state.busy;
  $('prepare-button').disabled=running || state.busy;
  $('train-button').title=!datasetReady?'Prepare or import a dataset first.':!trainingModelReady?'A local model is required.':'';
  $('evaluate-button').title=!datasetReady?'Prepare or import a dataset first.':!modelReady?'A local model is required.':'';
}
function renderModels(status) {
  const model=status.model || {};
  if(state.result && state.result.model !== model.name) {
    resetResults();
    if(state.fileUrl) $('preview-image').src=state.fileUrl;
  }
  let models=Array.isArray(status.models)?status.models:[];
  if(!models.length && model.name) models=[{name:model.name,active:true}];
  const key=JSON.stringify(models)+'|'+model.name+'|'+model.ready+'|'+model.trained;
  if(state.modelKey !== key) {
    state.modelKey=key;
    $('model-select').replaceChildren();
    if(!models.length) $('model-select').add(new Option('No local model available',''));
    models.forEach(item=>{
      const name=typeof item==='string'?item:item.name;
      const label=typeof item==='string'?name:(item.display_name||name);
      const option=new Option(label,name);
      option.selected=Boolean(item.active)||name===model.name;
      $('model-select').add(option);
    });
  }
  const strategy=model.details?.inference_variant?.id;
  const profile=model.details?.native_inference_profile;
  const methodLabel=profile?' · '+profile.imgsz+' px · Native TTA '+(profile.augment?'on':'off'):strategy==='whole_plus_tiles960_overlap020'?' · Enhanced detail detection':strategy==='whole960'?' · Whole-image detection':'';
  $('model-caption').textContent=model.ready ? (profile?'Published V5 weights'+methodLabel:model.trained?'Waste-trained local weights'+methodLabel:'Pretrained weights · training recommended') : 'No usable weights available';
  $('model-warning').hidden=Boolean(model.ready);
}
function renderDataset(dataset={}) {
  const counts=dataset.real_source_image_counts || dataset.counts || {};
  const train=Number(counts.train ?? 0),val=Number(counts.val ?? counts.validation ?? 0),test=Number(counts.test ?? 0);
  const crops=Number(dataset.derived_image_counts?.train || 0);
  const metrics=[['Source photos',train+val+test,'Original photographed images'],['Training photos',train,crops?number(crops)+' additional labeled crops':'Used to learn parameters'],['Validation',val,'Used to tune the model'],['Test',test,'Held out for final evaluation']];
  $('dataset-counts').innerHTML=metrics.map(([label,count,note])=>'<div class="metric-tile"><span>'+label+'</span><strong>'+number(count)+'</strong><p>'+note+'</p></div>').join('');
  const source=typeof dataset.source==='object'?JSON.stringify(dataset.source):dataset.source;
  $('dataset-source').textContent=dataset.ready?(source||'Local labeled waste dataset, ready for training.')+(crops?' Available training data includes '+number(train+crops)+' samples: '+number(train)+' source photos and '+number(crops)+' derived crops. Crops come only from training photos.':''):'No prepared dataset is available. Import a ZIP or prepare TACO images below.';
  if(dataset.ready && dataset.partial_class_annotations){
    const reserved=dataset.partial_class_annotations.supplemental_evaluation?.counts || {};
    const reservedCount=Object.values(reserved).reduce((sum,value)=>sum+Number(value||0),0);
    $('dataset-source').textContent+=' Some training sources label only selected categories; training accounts for each source\'s incomplete category coverage. Main validation and test sets use all three categories.'+(reservedCount?' Another '+number(reservedCount)+' photos are reserved for a separate bottle/can benchmark.':'');
  }
  $('dataset-classes').innerHTML=classNames(dataset.classes).map(c=>'<span class="class-tag">'+esc(c)+'</span>').join('');
}
function renderMetrics(metrics) {
  const fields=[['Precision','precision','Correct predictions among detections'],['Recall','recall','Labeled objects successfully found'],['mAP@50','map50','Average precision at IoU 0.50'],['mAP@50–95','map50_95','Stricter average across IoU thresholds']];
  $('evaluation-metrics').innerHTML=fields.map(([label,key,note])=>'<div class="metric-tile"><span>'+label+'</span><strong>'+percent(metrics?.[key])+'</strong><p>'+note+'</p></div>').join('');
  $('evaluation-empty').hidden=Boolean(metrics);
  $('report-link').style.display=metrics?'':'none';
  let perClass=metrics?.per_class || [];
  if(!Array.isArray(perClass)) perClass=Object.entries(perClass).map(([name,v])=>({name,...v}));
  $('class-metrics-card').hidden=!perClass.length;
  $('metrics-split').textContent=(metrics?.split||'TEST').toUpperCase()+' SET';
  $('class-metrics').innerHTML=perClass.map(c=>'<tr><td>'+esc(c.name || c.class_name || c.class)+'</td><td>'+percent(c.precision)+'</td><td>'+percent(c.recall)+'</td><td>'+percent(c.map50)+'</td><td>'+percent(c.map50_95)+'</td></tr>').join('');
  const strategy=metrics?.inference_variant?.id;
  const profile=metrics?.native_inference_profile;
  const methodNote=profile?' Native whole-image inference: '+profile.imgsz+' px; TTA '+(profile.augment?'on':'off')+'.':strategy==='whole_plus_tiles960_overlap020'?' Detection method: whole image plus overlapping regions.':strategy==='whole960'?' Detection method: whole image.':'';
  $('metrics-context').hidden=!(metrics?.cohort_note || methodNote);
  $('metrics-context').textContent=(metrics?.cohort_note || '')+methodNote;
  const benchmarks=Array.isArray(metrics?.benchmarks)?metrics.benchmarks:[];
  $('benchmark-baseline-label').textContent=metrics?.benchmark_baseline_label || 'V3 mAP@50';
  $('benchmark-card').hidden=!benchmarks.length;
  $('benchmark-rows').innerHTML=benchmarks.map(row=>{
    const delta=(Number(row.selected_map50)-Number(row.baseline_map50))*100;
    const change=Number.isFinite(delta)?(delta>=0?'+':'')+delta.toFixed(1)+' pp':'—';
    return '<tr><td>'+esc(row.label)+'</td><td>'+number(row.images)+'</td><td>'+esc(row.scope)+'</td><td>'+percent(row.baseline_map50)+'</td><td>'+percent(row.selected_map50)+'</td><td>'+change+'</td></tr>';
  }).join('');
  renderArtifacts(metrics);
}
function renderArtifacts(metrics) {
  const mount=$('evaluation-artifacts');
  const artifacts=Object.entries(metrics?.artifacts || {}).filter(([name,path])=>{
    if(!/\.png$/i.test(name) || typeof path!=='string' || !path.startsWith('/reports/') || path.startsWith('//')) return false;
    try {return new URL(path,location.origin).origin===location.origin;} catch{return false;}
  });
  mount.hidden=!artifacts.length;
  if(!artifacts.length){mount.replaceChildren();delete mount.dataset.artifactKey;return;}
  const key=JSON.stringify(artifacts);
  if(mount.dataset.artifactKey===key) return;
  mount.dataset.artifactKey=key;
  mount.replaceChildren();
  const heading=document.createElement('div');heading.className='section-title';
  heading.innerHTML='<div><h2>Evaluation plots</h2><p>Saved figures from this model and dataset evaluation.</p></div>';
  mount.appendChild(heading);
  const plots=document.createElement('div');plots.className='plot-grid';
  const preferred=artifacts.filter(([name])=>/^(confusion_matrix_normalized|BoxPR_curve|PR_curve)\.png$/i.test(name));
  preferred.forEach(([name,path])=>{
    const card=document.createElement('a');card.className='card plot-card';card.href=path;card.target='_blank';card.rel='noopener';
    const caption=document.createElement('h3');caption.textContent=name.startsWith('confusion')?'Normalized confusion matrix':'Precision–recall curve';
    const img=document.createElement('img');img.src=path;img.alt=caption.textContent;img.loading='lazy';
    img.addEventListener('error',()=>{card.remove();if(!plots.children.length)plots.remove();},{once:true});
    card.append(caption,img);plots.appendChild(card);
  });
  if(preferred.length)mount.appendChild(plots);
  const links=document.createElement('div');links.className='artifact-links';
  artifacts.forEach(([name,path])=>{
    const link=document.createElement('a');link.href=path;link.textContent=name;link.target='_blank';link.rel='noopener';links.appendChild(link);
  });
  mount.appendChild(links);
}
function jobTitle(job) {
  const kind=job.kind || 'local';
  if(kind.includes('train')) return 'Training run';
  if(kind.includes('eval')) return 'Model evaluation';
  if(kind.includes('import')) return 'Dataset import';
  if(kind.includes('prep') || kind.includes('data')) return 'Dataset preparation';
  return kind.replace(/[_-]/g,' ')+' run';
}
function renderJob(job) {
  if(!job) {
    document.querySelectorAll('.job-mount').forEach(el=>el.replaceChildren());
    state.jobKey='';
    return;
  }
  const key=JSON.stringify(job);
  if(key===state.jobKey) return;
  state.jobKey=key;
  const running=activeJob(job);
  let progress=Number(job.progress);
  if(!Number.isFinite(progress)) progress=0;
  // The API expresses progress from 0 through 100.
  progress=Math.max(0,Math.min(100,progress));
  const logs=Array.isArray(job.logs)?job.logs.join('\n'):String(job.logs || '');
  const html='<div class="card job-panel"><div class="card-header"><h2>'+icon(running?'train':'chart')+esc(jobTitle(job))+'</h2><div class="row-actions">'+(running?'<button class="text-button stop-job">Stop run</button>':'')+'<span class="job-state '+(job.status==='failed'?'failed':'')+'">'+esc((job.status||'unknown').toUpperCase())+'</span></div></div><div class="job-content"><div class="job-topline"><span>'+esc(job.stage || (running?'Processing locally':'Latest run'))+'</span><strong>'+Math.round(progress)+'%</strong></div><div class="progress-track" role="progressbar" aria-valuenow="'+progress+'" aria-valuemin="0" aria-valuemax="100" aria-label="Job progress"><div class="progress-fill" style="width:'+progress+'%"></div></div><p class="job-message '+(job.status==='failed'?'job-error':'')+'">'+esc(job.message || (running?'The local runtime is working.':'Run finished.'))+'</p>'+(logs?'<details '+(running||job.status==='failed'?'open':'')+'><summary>Runtime log</summary><pre class="job-log">'+esc(logs)+'</pre></details>':'')+'</div></div>';
  document.querySelectorAll('.job-mount').forEach(el=>{
    const oldLog=el.querySelector('.job-log');
    const atBottom=!oldLog || oldLog.scrollHeight-oldLog.clientHeight-oldLog.scrollTop<45;
    el.innerHTML=html;
    const log=el.querySelector('.job-log');
    if(log && atBottom) log.scrollTop=log.scrollHeight;
  });
  document.querySelectorAll('.stop-job').forEach(button=>button.addEventListener('click',async()=>{
    button.disabled=true;
    try {await api('/api/jobs/stop',{method:'POST',body:'{}'});toast('Stop requested. Training stops after the current epoch and validation step; other jobs finish their current safe step.');await refreshStatus();}
    catch(error){toast(error.message,true);button.disabled=false;}
  }));
}
async function refreshStatus() {
  if(state.polling) return;
  state.polling=true;
  try {
    const status=await api('/api/status');
    const wasRunning=activeJob(state.status?.job);
    const previousJob=state.status?.job;
    state.status=status;
    $('connection-dot').className='status-dot connected';
    const device=status.runtime?.device || 'CPU';
    $('runtime-label').textContent='Local runtime · '+String(device).toUpperCase();
    $('compute-note').textContent='Runs on your local '+device;
    renderModels(status);renderDataset(status.dataset);renderMetrics(status.metrics);renderJob(status.job);updateControls();
    const runtime=status.runtime || {};
    $('runtime-details').textContent='Runtime: Python '+(runtime.python||'—')+' · PyTorch '+(runtime.torch||'—')+' · Device '+device+(runtime.device_name?' ('+runtime.device_name+')':'')+(runtime.portable?' · Isolated portable environment':'')+(runtime.reason?' · '+runtime.reason:'');
    if(wasRunning && previousJob?.id===status.job?.id && !activeJob(status.job)) {
      if(status.job.status==='completed' || status.job.status==='succeeded') toast(jobTitle(status.job)+' completed.');
      else if(status.job.status==='failed') toast(status.job.message || 'The local run failed. See the runtime log.',true);
      if((status.job.kind||'').match(/data|import|prep/)) loadSamples();
    }
    const datasetKey=JSON.stringify(status.dataset||{});
    if(datasetKey!==state.datasetKey && status.dataset?.ready) loadSamples();
    state.datasetKey=datasetKey;
  } catch(error) {
    $('connection-dot').className='status-dot disconnected';
    $('runtime-label').textContent='Local runtime disconnected';
    $('detect-button').disabled=true;
  } finally {
    state.polling=false;
    clearTimeout(state.pollTimer);
    state.pollTimer=setTimeout(refreshStatus,activeJob(state.status?.job)?2000:5000);
  }
}
function renderBins(detections=[]) {
  $('bins').innerHTML=bins.map(bin=>{
    const objects=detections.filter(d=>(d.bin||'Other').toLowerCase()===bin.name.toLowerCase());
    const labels=[...new Set(objects.map(d=>d.class_name))];
    return '<div class="bin-card" data-bin="'+bin.name+'"><div class="bin-content"><div class="bin-icon">'+icon('bin')+'</div><div class="bin-text"><strong>'+bin.name+'</strong><span>'+bin.subtitle+'</span></div><span class="bin-count">'+objects.length+'</span></div><div class="bin-footer"><span>'+esc(labels.length?labels.join(', '):'Awaiting detected objects')+'</span><span>'+objects.length+' '+(objects.length===1?'item':'items')+'</span></div></div>';
  }).join('');
}
function resetResults() {
  state.result=null;
  $('object-count').textContent='—';
  $('latency').textContent='—';
  $('result-dot').textContent='READY';
  $('summary-note').textContent='Image loaded. Run detection to identify and sort objects.';
  $('result-card').hidden=true;
  renderBins();
}
async function selectImage(file, label) {
  if(!file) return;
  if(state.busy){toast('Wait for the current request to finish before changing the image.');return;}
  if(file.size>20*1024*1024){toast('Choose an image smaller than 20 MB.',true);return;}
  if(!['image/jpeg','image/png','image/webp','image/bmp'].includes(file.type) && !/\.(jpg|jpeg|png|webp|bmp)$/i.test(file.name||'')){toast('Please choose a JPG, PNG, WEBP or BMP image.',true);return;}
  let nextUrl=URL.createObjectURL(file);
  try {
    const img=new Image();
    await new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=()=>reject(new Error('This image could not be read. Try another file.'));img.src=nextUrl;});
    if(state.fileUrl) URL.revokeObjectURL(state.fileUrl);
    state.fileUrl=nextUrl;state.file=file;
    $('preview-image').src=nextUrl;$('preview-image').hidden=false;
    $('preview-image').alt='Selected waste image: '+(label||file.name);
    $('drop-zone').hidden=true;
    $('image-stage').classList.add('has-image');
    $('image-size').textContent=img.naturalWidth+' × '+img.naturalHeight+' PX';
    $('image-name').textContent=label || file.name || 'Selected image';
    $('change-image').hidden=false;
    resetResults();updateControls();
  } catch(error){URL.revokeObjectURL(nextUrl);toast(error.message,true);}
}
$('drop-zone').addEventListener('click',()=>$('image-input').click());
$('drop-zone').addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();$('image-input').click();}});
$('change-image').addEventListener('click',()=>$('image-input').click());
$('image-input').addEventListener('change',event=>selectImage(event.target.files[0]));
['dragenter','dragover'].forEach(name=>$('image-stage').addEventListener(name,event=>{event.preventDefault();$('drop-zone').classList.add('dragging');}));
['dragleave','drop'].forEach(name=>$('image-stage').addEventListener(name,event=>{event.preventDefault();$('drop-zone').classList.remove('dragging');}));
$('image-stage').addEventListener('drop',event=>selectImage(event.dataTransfer.files[0]));
$('confidence').addEventListener('input',()=>{$('confidence-value').textContent=$('confidence').value+'%';if(state.result)$('summary-note').textContent='Confidence changed. Run detection again to update the results.';});
$('model-select').addEventListener('change',async()=>{
  state.busy=true;updateControls();
  try {
    await api('/api/model/select',{method:'POST',body:JSON.stringify({name:$('model-select').value})});
    resetResults();
    if(state.fileUrl) $('preview-image').src=state.fileUrl;
    toast('Active model updated.');state.modelKey='';await refreshStatus();
  } catch(error){toast(error.message,true);state.modelKey='';await refreshStatus();}
  finally{state.busy=false;updateControls();}
});
$('detect-button').addEventListener('click',async()=>{
  if(!state.file || state.busy) return;
  state.busy=true;updateControls();$('stage-status').hidden=false;
  $('result-dot').textContent='ANALYZING';
  try {
    const form=new FormData();form.append('file',state.file);form.append('confidence',Number($('confidence').value)/100);form.append('iou','0.7');
    const result=await api('/api/detect',{method:'POST',body:form});
    state.result=result;
    const detections=Array.isArray(result.detections)?result.detections:[];
    if(result.image){$('preview-image').src=result.image;$('download-image').href=result.image;}
    if(result.width && result.height) $('image-size').textContent=result.width+' × '+result.height+' PX';
    $('download-image').hidden=!result.image;
    $('object-count').textContent=detections.length;
    const elapsed=Number(result.elapsed_ms);
    $('latency').textContent=Number.isFinite(elapsed)?(elapsed>=1000?(elapsed/1000).toFixed(1)+'s':Math.round(elapsed)+'ms'):'—';
    $('result-dot').textContent='COMPLETE';
    $('summary-note').textContent=detections.length?'Sorted '+detections.length+' '+(detections.length===1?'object':'objects')+' using predicted material labels.':'No objects met the confidence threshold. Try a lower threshold or another image.';
    if(result.inference_variant==='whole_plus_tiles960_overlap020') $('summary-note').textContent+=' Enhanced detection · '+(1+Number(result.views?.tiles || 0))+' image views.';
    if(result.native_inference_profile) $('summary-note').textContent+=' '+result.inference_image_size+' px · Native TTA '+(result.native_inference_profile.augment?'on':'off')+' · '+String(result.device).toUpperCase()+'.';
    renderBins(detections);
    $('detections-table').innerHTML=detections.length?detections.map((d,index)=>'<tr><td>'+String(d.id ?? index+1).padStart(2,'0')+'</td><td>'+esc(d.class_name)+'</td><td><div class="confidence-bar"><span>'+percent(d.confidence)+'</span><span class="confidence-track"><i style="width:'+Math.max(0,Math.min(100,Number(d.confidence)*100))+'%"></i></span></div></td><td><span class="sort-badge">'+esc(d.bin||'Other')+'</span></td><td>'+esc((d.box||[]).map(n=>Math.round(n)).join(', '))+'</td></tr>').join(''):'<tr><td colspan="5">No objects detected at this threshold.</td></tr>';
    $('result-card').hidden=false;
  } catch(error){toast(error.message,true);$('result-dot').textContent='FAILED';$('summary-note').textContent='Detection failed. '+error.message;}
  finally{state.busy=false;$('stage-status').hidden=true;updateControls();}
});
$('export-detections').addEventListener('click',()=>{
  if(!state.result) return;
  const report={...state.result};delete report.image;
  const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='wastevision-detections.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
async function loadSamples() {
  state.samplesLoaded=true;
  try {
    const data=await api('/api/samples');
    $('samples').replaceChildren();
    const samples=Array.isArray(data)?data:(data.samples||[]);
    if(!samples.length){$('samples').innerHTML='<span class="muted">Samples appear after dataset preparation.</span>';return;}
    samples.slice(0,6).forEach((sample,index)=>{
      const button=document.createElement('button');button.className='sample-button';
      const name=sample.name || 'Dataset sample '+(index+1);
      button.title=name;button.setAttribute('aria-label','Load '+name);
      const img=document.createElement('img');img.src=sample.url;img.alt=name;img.loading='lazy';button.appendChild(img);
      button.addEventListener('click',async()=>{
        try {
          const response=await fetch(sample.url);if(!response.ok)throw new Error('Sample image is unavailable.');
          const blob=await response.blob();const file=new File([blob],name,{type:blob.type || 'image/jpeg'});
          await selectImage(file,name);
          $('samples').querySelectorAll('button').forEach(el=>el.classList.toggle('active',el===button));
        } catch(error){toast(error.message,true);}
      });
      $('samples').appendChild(button);
    });
  } catch(error){$('samples').innerHTML='<span class="muted">Sample images are not available.</span>';}
}
async function startJob(path,body,label) {
  state.busy=true;updateControls();
  try {
    const response=await api(path,{method:'POST',body:body instanceof FormData?body:JSON.stringify(body)});
    if(response.job){state.status={...(state.status||{}),job:response.job};renderJob(response.job);}
    toast(label);await refreshStatus();
  } catch(error){toast(error.message,true);}
  finally{state.busy=false;updateControls();}
}
$('train-form').addEventListener('submit',event=>{
  event.preventDefault();
  const form=new FormData(event.target);
  startJob('/api/train',{epochs:Number(form.get('epochs')),imgsz:Number(form.get('imgsz')),batch:Number(form.get('batch')),lr0:Number(form.get('lr0'))},'Local training started.');
});
$('evaluate-button').addEventListener('click',()=>startJob('/api/evaluate',{split:$('eval-split').value},'Local evaluation started.'));
$('dataset-browse').addEventListener('click',()=> $('dataset-input').click());
$('dataset-input').addEventListener('change',()=>{
  const file=$('dataset-input').files[0];
  $('dataset-file-name').textContent=file?file.name:'No archive selected';updateControls();
});
$('import-button').addEventListener('click',()=>{
  const file=$('dataset-input').files[0];if(!file)return;
  if(!/\.zip$/i.test(file.name)){toast('Choose a dataset ZIP archive.',true);return;}
  if(file.size>512*1024*1024){toast('Choose a dataset ZIP no larger than 512 MB.',true);return;}
  const form=new FormData();form.append('file',file);
  startJob('/api/dataset/import',form,'Dataset import started.');
});
$('prepare-button').addEventListener('click',()=>{
  const limit=Number($('dataset-limit').value);
  if(!Number.isInteger(limit)||limit<30||limit>1500){toast('Choose an image limit between 30 and 1500.',true);return;}
  startJob('/api/dataset/prepare',{limit,seed:42},'Downloading and preparing TACO data.');
});
renderBins();renderDataset();renderMetrics(null);loadSamples();refreshStatus();
