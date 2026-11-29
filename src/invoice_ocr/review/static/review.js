'use strict';
const $=id=>document.getElementById(id);
function parseJSON(text){return JSON.parse(text,(key,value,context)=>{if(typeof value==='number'){if(!context?.source||typeof JSON.rawJSON!=='function')throw Error('Cần Chrome/Edge mới để giữ chính xác số.');return JSON.rawJSON(context.source);}return value;});}
const clone=value=>parseJSON(JSON.stringify(value));
let records=[],visible=[],current=null,imageIndex=0,token='',busy=false;
const fieldChoices=new Map();
const key=r=>'invoice-groundtruth:invoice-v4:'+r.document_id;
function message(text,error=false){$('message').textContent=text;$('message').className=error?'error':'';}
function persist(r){try{localStorage.setItem(key(r),JSON.stringify(r));}catch(e){message('Bộ nhớ trình duyệt đầy. Bấm Cập nhật hoặc xuất JSONL để giữ bản sửa.',true);}}
function autoLabeled(r){return r.auto_labeled===true||r.review?.action==='gemini_draft'||String(r.review?.model||'').startsWith('gemini-');}
function phase(r){if(r.review_status==='reviewed')return r.review?.action==='automatic_agreement'?'Hai kết quả khớp · tự reviewed':'Đã review thủ công';return ({pending:'Nhãn hiện tại · chờ bộ kiểm tra độc lập',unlabeled:'Chưa có nhãn ban đầu',agreed:'Hai kết quả khớp · chờ xác nhận lại',disagreed:'Có lệch · cần bạn kiểm tra',error:'Bộ kiểm tra độc lập lỗi · cần xử lý'})[r.verification?.status]||'Nhãn hiện tại · chờ bộ kiểm tra độc lập';}
function matchesFilter(r,f){if(f==='all')return true;if(f==='reviewed'||f==='needs_review')return r.review_status===f;if(f==='agreed')return r.review_status==='reviewed'&&r.review?.action==='automatic_agreement';if(r.review_status==='reviewed')return false;const v=r.verification?.status||'pending';if(f==='attention')return ['disagreed','error','agreed'].includes(v)||r.review?.action==='user_unreview_invoice';return v===f;}
function counts(){const rs=records.filter(r=>r.split===$('split').value);$('counts').textContent=rs.length+' hóa đơn · '+rs.filter(r=>matchesFilter(r,'pending')).length+' chờ bộ kiểm tra độc lập · '+rs.filter(r=>matchesFilter(r,'attention')).length+' cần kiểm tra · '+rs.filter(r=>matchesFilter(r,'agreed')).length+' tự reviewed · '+rs.filter(r=>r.review_status==='reviewed'&&r.review?.action!=='automatic_agreement').length+' review thủ công';}
function badge(){if(!current)return;$('status').textContent=phase(current);$('status').className=current.review_status;const option=Array.from($('doc').options).find(o=>o.value===current.document_id);if(option)option.textContent=label(current);counts();}
function label(r){return '['+phase(r)+'] '+(r.vendor_folder?r.vendor_folder+' / ':'')+r.document_id;}
function fieldPath(field){
  if(!/^[a-z_]+(?:\[\d+\]|\.[a-z_]+)*$/.test(field))throw Error('Không hỗ trợ đường dẫn trường: '+field);
  return field.replace(/\[(\d+)\]/g,'.$1').split('.').map(x=>/^\d+$/.test(x)?Number(x):x);
}
function putField(data,path,value){
  let target=data;
  for(const part of path.slice(0,-1)){if(target?.[part]===undefined)throw Error('Dòng đã thay đổi; tải lại hóa đơn hoặc sửa JSON trực tiếp.');target=target[part];}
  target[path.at(-1)]=clone(value);
}
function applyFieldChoices(base,choices,diffs){
  const data=clone(base),removals=[],additions=[];
  for(const [index,side] of choices){
    const d=diffs[index],value=side==='A'?d.label_value:d.checker_value;
    if(d.field==='__evidence__')continue;
    const extra=/^(items|totals\.taxes)\[extra:(\d+)\]$/.exec(d.field);
    if(extra){if(side==='B')additions.push({path:fieldPath(extra[1]),index:Number(extra[2]),value:parseJSON(value)});continue;}
    const path=fieldPath(d.field);
    if(value==='<missing>'){removals.push(path);continue;}
    putField(data,path,parseJSON(value));
  }
  removals.sort((a,b)=>Number(b.at(-1))-Number(a.at(-1)));
  for(const path of removals){let parent=data;for(const part of path.slice(0,-1))parent=parent[part];if(!Array.isArray(parent))throw Error('Không thể bỏ khóa bắt buộc; sửa JSON trực tiếp.');parent.splice(path.at(-1),1);}
  additions.sort((a,b)=>a.index-b.index);
  for(const entry of additions){let rows=data;for(const part of entry.path)rows=rows[part];rows.splice(Math.min(entry.index,rows.length),0,clone(entry.value));}
  return data;
}
function chooseField(index,side){
  if(!current||busy)return;
  try{
    let state=fieldChoices.get(current.document_id);
    if(!state||state.text!==$('json').value)state={base:parseJSON($('json').value),choices:new Map()};
    const choices=new Map(state.choices);choices.set(index,side);
    const result=applyFieldChoices(state.base,choices,current.verification.differences||[]);
    state.choices=choices;$('json').value=JSON.stringify(result,null,2);state.text=$('json').value;
    fieldChoices.set(current.document_id,state);invalidate();renderVerification();
    message('Đã chọn model '+side+' cho trường này. Bấm Cập nhật để lưu và xác nhận reviewed.');
  }catch(e){message('Chưa chọn được: '+e.message,true);}
}
function renderVerification(){
  const v=current?.verification||{status:'pending'};
  $('verificationTitle').textContent=phase(current);
  $('verificationNote').textContent=v.error||('Bộ kiểm tra độc lập: '+(v.model||'chưa chạy')+(v.checked_at?' · '+v.checked_at:'')+'\nChọn A/B cho từng trường hoặc sửa JSON. Các lựa chọn chỉ được ghi khi bấm Cập nhật.');
  $('diffBody').replaceChildren();const diffs=v.differences||[];
  const state=fieldChoices.get(current.document_id),selected=state?.text===$('json').value?state.choices:new Map();
  diffs.forEach((d,index)=>{
    const tr=document.createElement('tr');
    for(const value of [d.field+(d.checker_field&&d.checker_field!==d.field?' → '+d.checker_field:''),d.label_value,d.checker_value]){const td=document.createElement('td');td.textContent=value;tr.append(td);}
    const td=document.createElement('td'),actions=document.createElement('div');actions.className='field-actions';
    for(const side of ['A','B']){const button=document.createElement('button');button.type='button';button.textContent='Chọn '+side;button.disabled=busy||d.field==='__evidence__';button.setAttribute('aria-pressed',String(selected.get(index)===side));button.onclick=()=>chooseField(index,side);actions.append(button);}
    td.append(actions);tr.append(td);$('diffBody').append(tr);
  });
  $('diffTable').hidden=!diffs.length;$('candidateDetails').hidden=!v.candidate;$('candidateJson').textContent=v.candidate?JSON.stringify(v.candidate,null,2):'';
}
function drawImage(){if(!current)return;const image=current.images[imageIndex],url='/'+image.file.split('/').map(encodeURIComponent).join('/');$('image').value=String(imageIndex);$('preview').src=url;$('original').href=url;$('preview').closest('.viewer').scrollTop=0;$('imagePrev').disabled=imageIndex===0;$('imageNext').disabled=imageIndex===current.images.length-1;$('name').textContent=current.source+' · ảnh '+(imageIndex+1)+'/'+current.images.length;}
function openDoc(id){current=records.find(r=>r.document_id===id)||null;$('main').hidden=!current;$('main').style.display=current?'grid':'none';$('empty').hidden=!!current;if(!current)return;imageIndex=0;$('image').replaceChildren();current.images.forEach((image,index)=>$('image').add(new Option(String(index+1),String(index))));$('json').value=current.editor_draft??JSON.stringify(current.annotation,null,2);$('json').scrollTop=0;$('dirty').textContent=current.editor_draft!==undefined?'Có bản sửa chưa ghi JSONL':'';message('');drawImage();badge();renderVerification();}
function list(prefer){const query=$('search').value.toLowerCase();visible=records.filter(r=>r.split===$('split').value&&JSON.stringify([r.document_id,r.source,r.vendor_folder]).toLowerCase().includes(query)&&matchesFilter(r,$('filter').value));$('doc').replaceChildren();visible.forEach(r=>$('doc').add(new Option(label(r),r.document_id)));const id=visible.some(r=>r.document_id===prefer)?prefer:visible[0]?.document_id;if(id)$('doc').value=id;openDoc(id);counts();}
function invalidate(){if(!current)return;current.editor_draft=$('json').value;current.review_status='needs_review';persist(current);$('dirty').textContent='Bản nháp · bấm Cập nhật để ghi JSONL';badge();}
function setBusy(value){busy=value;for(const id of ['json','update','unreview','useModel2','reload','doc','split','search','filter','prev','next','import','export'])$(id).disabled=value;for(const button of document.querySelectorAll('.field-actions button'))button.disabled=value||button.closest('tr').firstChild.textContent==='__evidence__';}
async function writeDisk(record){const response=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':token},body:JSON.stringify(record)});const result=await response.json();if(!response.ok)throw Error(result.error||'Không ghi được JSONL');record._disk_revision=result.revision;if(result.verification)record.verification=result.verification;persist(record);return result;}
$('update').onclick=async()=>{if(!current||busy)return;const record=clone(current);try{record.annotation=parseJSON($('json').value);record.auto_labeled=autoLabeled(record);delete record.editor_draft;record.review_status='reviewed';record.review={...(record.review||{}),reviewed_at:new Date().toISOString(),action:'user_update_invoice'};setBusy(true);message('Đang ghi JSONL…');const result=await writeDisk(record);Object.assign(current,record);fieldChoices.delete(record.document_id);$('dirty').textContent='';list(record.document_id);message('Đã ghi annotations/'+result.file+'. Đã đồng bộ reviewed/'+result.file+'.');}catch(e){message('Chưa cập nhật: '+e.message,true);}finally{setBusy(false);}};
$('unreview').onclick=async()=>{if(!current||busy)return;const record=clone(current);try{record.auto_labeled=autoLabeled(record);record.review_status='needs_review';record.review={...(record.review||{}),reviewed_at:null,action:'user_unreview_invoice'};setBusy(true);message('\u0110ang c\u1eadp nh\u1eadt tr\u1ea1ng th\u00e1i...');const result=await writeDisk(record);Object.assign(current,record);list(record.document_id);message('\u0110\u00e3 chuy\u1ec3n v\u1ec1 ch\u1edd review; gi\u1eef nguy\u00ean nh\u00e3n v\u00e0 lo\u1ea1i kh\u1ecfi reviewed/'+result.file+'.');}catch(e){message('Ch\u01b0a c\u1eadp nh\u1eadt: '+e.message,true);}finally{setBusy(false);}};
$('useModel2').onclick=()=>{if(!current?.verification?.candidate||busy)return;fieldChoices.delete(current.document_id);$('json').value=JSON.stringify(current.verification.candidate,null,2);invalidate();renderVerification();message('Đã chép bộ kiểm tra độc lập vào bản sửa; đối chiếu ảnh rồi bấm Cập nhật.');};
$('reload').onclick=()=>{if(records.some(r=>r.editor_draft!==undefined)){message('Có bản sửa chưa lưu. Cập nhật hoặc xuất JSONL trước khi tải trạng thái mới.',true);return;}location.reload();};
$('json').addEventListener('input',()=>{if(current)fieldChoices.delete(current.document_id);invalidate();renderVerification();});
$('doc').onchange=()=>openDoc($('doc').value);
for(const id of ['split','filter','search'])$(id).addEventListener(id==='search'?'input':'change',()=>list());
for(const [id,step]of [['prev',-1],['next',1]])$(id).onclick=()=>{const index=visible.findIndex(r=>r.document_id===current?.document_id),next=visible[index+step];if(next){$('doc').value=next.document_id;openDoc(next.document_id);}};
$('image').onchange=()=>{imageIndex=Number($('image').value);drawImage();};
for(const [id,step]of [['imagePrev',-1],['imageNext',1]])$(id).onclick=()=>{imageIndex+=step;drawImage();};
$('preview').onclick=()=>window.open($('original').href,'_blank','noopener');
$('export').onclick=()=>{const rs=records.filter(r=>r.split===$('split').value).map(r=>{const result=clone(r);delete result._disk_revision;return result;});const url=URL.createObjectURL(new Blob([rs.map(r=>JSON.stringify(r)).join('\n')+'\n'],{type:'application/x-ndjson;charset=utf-8'}));const link=document.createElement('a');link.href=url;link.download=$('split').value+'.jsonl';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('import').onclick=()=>$('importFile').click();
$('importFile').onchange=async()=>{let saved=0;try{const file=$('importFile').files[0];if(!file)return;const incoming=(await file.text()).split(/\r?\n/).filter(x=>x.trim()).map(parseJSON);for(const r of incoming){const target=records.find(t=>t.document_id===r.document_id&&t.split===r.split);if(!target||r.label_format!=='invoice-v4'||r.source_sha256!==target.source_sha256||JSON.stringify(r.images)!==JSON.stringify(target.images))throw Error('JSONL phải khớp invoice-v4 và ảnh hiện tại.');}setBusy(true);for(const r of incoming){const target=records.find(t=>t.document_id===r.document_id&&t.split===r.split);r._disk_revision=target._disk_revision;await writeDisk(r);Object.assign(target,r);saved++;}list(current?.document_id);message('Đã nhập và ghi '+saved+' hóa đơn.');}catch(e){message('Đã ghi '+saved+' hóa đơn; dừng do: '+e.message,true);}finally{setBusy(false);$('importFile').value='';}};
(async()=>{try{const response=await fetch('/api/records');if(!response.ok)throw Error('Không đọc được ground truth');const data=parseJSON(await response.text());records=data.records;token=data.server_token;for(const r of records){try{const saved=parseJSON(localStorage.getItem(key(r))||'null');if(saved&&saved._disk_revision===r._disk_revision&&JSON.stringify(saved.images)===JSON.stringify(r.images))Object.assign(r,saved);}catch(e){}}list();}catch(e){$('counts').textContent='Chạy invoice-ocr label review rồi mở localhost. '+e.message;}})();
