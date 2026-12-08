"""Visual demo report from actual artifacts, shared by notebook and offline HTML."""
import base64
from collections import Counter
import html
from pathlib import Path

from invoice_ocr.storage.files import loads_exact, dumps_exact

LABELS={'company_name':'Nhà cung cấp','bill_to':'Bill to','ship_to':'Ship to','invoice_id':'Số hóa đơn',
        'date':'Ngày hóa đơn','purchase_order':'Purchase Order','currency':'Tiền tệ',
        'totals.subtotal':'Subtotal','totals.taxes':'Thuế','totals.total_payment':'Tổng tiền'}
SOURCES={'roi':'Registry crop','supplement':'VLM bổ sung','full_page':'VLM toàn trang',
         'unresolved':'Chưa lấy được','pending_supplement':'Chờ VLM bổ sung'}
TITLES={'input':'1. Ảnh đầu vào','preprocessing':'2. Chỉnh ảnh: trước và sau',
        'retrieval':'3. Nhận diện nhóm','registry':'4. Registry và ảnh mới',
        'ocr':'5. OCR hỗ trợ định vị','localization':'6. Định vị vùng trên ảnh mới',
        'crops':'7. Các vùng cắt','registry_values':'8. Giá trị đọc từ crop',
        'supplement':'9. VLM bổ sung','full_page':'9. VLM toàn trang',
        'final':'10. Kết quả hóa đơn'}
STYLE='''<style>.invoice-demo{font:15px system-ui;line-height:1.5;color:#172b38}.invoice-demo h3{margin:20px 0 12px}
.invoice-demo .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:16px;margin:14px 0}
.invoice-demo .compare{grid-template-columns:repeat(2,minmax(0,1fr))}.invoice-demo figure{margin:0;padding:12px;border:1px solid #cbd5df;border-radius:10px;background:#fff}
.invoice-demo img{display:block;width:100%;max-height:380px;object-fit:contain;margin:8px 0}.invoice-demo figcaption{white-space:pre-wrap;overflow-wrap:anywhere}
.invoice-demo details{margin:10px 0}.invoice-demo summary{cursor:pointer}.invoice-demo .zoom[open] img{max-height:none}
.invoice-demo figure:has(.zoom[open]){grid-column:1/-1}.invoice-demo .scroll{overflow-x:auto}
.invoice-demo table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0}.invoice-demo th,.invoice-demo td{border:1px solid #d5dee5;padding:9px;text-align:left;vertical-align:top;white-space:pre-wrap;overflow-wrap:anywhere}
.invoice-demo th{background:#eaf1f6}.invoice-demo tr:nth-child(even){background:#f8fafc}.invoice-demo .notice{padding:12px;background:#edf5fb;border-left:4px solid #24729d;margin:12px 0}
.invoice-demo .warning{padding:12px;background:#fff3d8;border-left:4px solid #c88400;margin:12px 0}.invoice-demo pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7f9;padding:12px}
.invoice-demo .scorebar{position:relative;height:18px;background:#e6edf2;min-width:160px;border-left:0}.invoice-demo .scorebar:before{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #7a8997}.invoice-demo .scorebar i{position:absolute;height:100%;background:#2179a0}
@media(max-width:650px){.invoice-demo .compare{grid-template-columns:1fr}}</style>'''


def read_json(folder,name,default=None):
    path=Path(folder)/name
    return loads_exact(path.read_text(encoding='utf-8')) if path.is_file() else default


def fmt(value):
    return '—' if value is None else dumps_exact(value) if isinstance(value,(dict,list)) else str(value)


def esc(value):return html.escape(fmt(value))


def table(rows,columns):
    rows=list(rows)
    if not rows:return '<p>Chưa có dữ liệu ở bước này.</p>'
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(c)+'</th>' for c in columns)+\
        '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(row.get(c))+'</td>' for c in columns)+'</tr>' for row in rows)+'</tbody></table></div>'


def detail(title,value):
    return '<details><summary>'+esc(title)+'</summary><pre>'+esc(value)+'</pre></details>'


def picture(folder,name,title,caption=''):
    path=(Path(folder)/name).resolve()
    if not path.is_relative_to(Path(folder).resolve()):raise ValueError('Unsafe artifact image path')
    if not path.is_file():return '<figure><b>'+esc(title)+'</b><p>Chưa có ảnh.</p></figure>'
    mime='image/jpeg' if path.suffix.lower() in ('.jpg','.jpeg') else 'image/png'
    return '<figure><details class="zoom"><summary><strong>'+esc(title)+\
        '</strong> · bấm để phóng to<img alt="'+html.escape(str(title),quote=True)+'" src="data:'+mime+';base64,'+\
        base64.b64encode(path.read_bytes()).decode()+'"></summary></details><figcaption>'+esc(caption)+'</figcaption></figure>'


def call_details(folder,stage):
    parts=[]
    for suffix in ('prompt','raw','schema'):
        path=Path(folder)/(stage+'_'+suffix+('.json' if suffix=='schema' else '.txt'))
        if path.is_file():parts.append(detail(stage+' '+suffix,path.read_text(encoding='utf-8')))
    return ''.join(parts)


def crop_grid(folder,with_values=False):
    evidence=read_json(folder,'registry_values.json',{}).get('fields',{})
    cards=[]
    for region in read_json(folder,'crop_manifest.json',[]):
        field=region['field'];index=int(region['region']);entries=evidence.get(field,{}).get('regions',[])
        value=entries[index-1] if with_values and len(entries)>=index else None
        caption='Trang '+fmt(region.get('page'))+' | '+fmt(region.get('role'))+' | vùng '+str(index)
        if value is not None:caption+='\nModel đọc: '+fmt(value.get('value',value.get('error')))
        cards.append(picture(folder,f'crops/{field}__{index}.png',LABELS.get(field,field),caption))
    return '<div class="grid">'+''.join(cards)+'</div>' if cards else '<p>Không có crop tin cậy; xem lý do fallback.</p>'


def final_tables(folder):
    invoice=read_json(folder,'result.json')
    if invoice is None:return '<p>Chưa có kết quả cuối.</p>'
    trace=read_json(folder,'trace.json',read_json(folder,'pipeline_trace.json',{}))
    sources={r['field']:r for r in read_json(folder,'field_sources.json',[])}
    crops=read_json(folder,'crop_manifest.json',[]);pending=set(trace.get('unresolved_fields',[]))
    def row(field,value):
        source=sources.get(field,{}).get('source','unresolved')
        pages=sorted({r['page'] for r in crops if r['field']==field and r.get('page') is not None}) if source=='roi' else []
        status='Chưa lấy được' if field in pending else 'Không có giá trị' if value is None or value==[] else 'Đúng định dạng'
        if trace.get('fields',{}).get(field,{}).get('conflict'):status+='; crop mâu thuẫn — cần review'
        return {'Trường':LABELS.get(field,field),'Giá trị':value,'Nguồn':SOURCES.get(source,source),
                'Trang evidence':', '.join(map(str,pages)) or ('Toàn bộ' if source in ('supplement','full_page') else '—'),'Trạng thái':status}
    columns=['Trường','Giá trị','Nguồn','Trang evidence','Trạng thái']
    body='<div class="notice">Đúng định dạng không có nghĩa nội dung đã được xác nhận đúng. Các giá trị dưới đây là kết quả model thực tế.</div>'
    body+='<h4>Thông tin hóa đơn</h4>'+table([row(k,v) for k,v in invoice.items() if k not in ('items','totals')],columns)
    body+='<h4>Danh sách items</h4>'+table(invoice.get('items',[]),['item_code','description','quantity','unit_price','line_total'])
    totals=invoice.get('totals',{})
    body+='<h4>Tổng tiền</h4>'+table([row('totals.'+k,v) for k,v in totals.items() if k!='taxes'],columns)
    body+='<h4>Thuế</h4>'+table(totals.get('taxes',[]),['label','rate','amount'])
    counts=Counter(r.get('source','unresolved') for r in sources.values())
    body+='<h4>Tổng kết</h4>'+table([{'Trạng thái':trace.get('status'),'Trang':len(read_json(folder,'input_manifest.json',{}).get('pages',[])),
        'Trường từ crop':counts['roi'],'Trường từ VLM toàn trang':counts['supplement']+counts['full_page'],
        'Chưa lấy được':len(pending),'Số lần gọi VLM':len(trace.get('calls',[]))}],
        ['Trạng thái','Trang','Trường từ crop','Trường từ VLM toàn trang','Chưa lấy được','Số lần gọi VLM'])
    timings=read_json(folder,'timings.json',{})
    if timings:body+=table([{'Bước':k,'Giây':round(float(v),2)} for k,v in timings.items()],['Bước','Giây'])
    if trace.get('fallback_reason'):body+='<div class="warning">Fallback: '+esc(trace['fallback_reason'])+'</div>'
    if trace.get('validation_issues'):body+=detail('Các cảnh báo',trace['validation_issues'])
    return body+detail('JSON kết quả',invoice)+detail('Trace chi tiết',trace)


def render_step(folder,step):
    folder=Path(folder);body=''
    if step=='input':
        data=read_json(folder,'input_manifest.json',{});pages=data.get('pages',[])
        if data.get('self_reference_smoke_test'):body+='<div class="warning">Smoke test trùng train; không phải đánh giá độc lập.</div>'
        body+=table([{'Trang':p['page'],'Tên ảnh':p.get('source_name'),'Vai trò':'single' if len(pages)==1 else 'first' if p['page']==1 else 'last' if p['page']==len(pages) else 'middle','Kích thước':p.get('size')} for p in pages],['Trang','Tên ảnh','Vai trò','Kích thước'])
        body+='<div class="grid">'+''.join(picture(folder,p['image'],'Trang '+str(p['page'])) for p in pages)+'</div>'
    elif step=='preprocessing':
        for page in read_json(folder,'preprocessing.json',[]):
            operations=page.get('operations',[])
            body+='<h4>Trang '+str(page['page'])+'</h4>'+table([{'Thao tác':[{'method':o['method'],'angle':o.get('angle_degrees')} for o in operations] or 'Giữ nguyên',
                'Trạng thái':page.get('status'),'Cảnh báo':page.get('warnings',[]),'Cần review':page.get('review_required')}],['Thao tác','Trạng thái','Cảnh báo','Cần review'])
            body+='<div class="grid compare">'+picture(folder,page['original'],'Ảnh gốc')+picture(folder,page['processed'],'Ảnh sau xử lý','Ảnh này được dùng cho ViT, OCR và VLM')+'</div>'
            body+=detail('Thông số hướng ảnh, phối cảnh và chất lượng',page)
    elif step=='retrieval':
        data=read_json(folder,'retrieval.json',{});ranking=data.get('ranking',[])
        body+='<div class="notice">Điểm nhóm = trung bình cosine với gallery train. Điểm này không phải xác suất đúng.</div>'
        body+=table([{'Nhóm':r['template_id'],'Mean cosine':r['score'],'Số mẫu gallery':r.get('support_count'),'Mẫu gần nhất':r.get('document_id')} for r in ranking],['Nhóm','Mean cosine','Số mẫu gallery','Mẫu gần nhất'])
        for r in ranking:
            score=max(-1,min(1,float(r['score'])));left=50 if score>=0 else 50+50*score
            body+='<p>'+esc(r['template_id'])+' · '+f'{score:.4f}'+'</p><div class="scorebar"><i style="left:'+str(left)+'%;width:'+str(abs(score)*50)+'%"></i></div>'
        body+=table([{'Nhóm top 1':ranking[0]['template_id'] if ranking else None,'Chấp nhận registry':data.get('accepted'),
                      'Chênh lệch top 1/2':data.get('margin'),'Ngưỡng cosine':data.get('threshold'),'Ngưỡng margin':data.get('minimum_margin')}],
                    ['Nhóm top 1','Chấp nhận registry','Chênh lệch top 1/2','Ngưỡng cosine','Ngưỡng margin'])
        if data.get('image_quality_gate'):body+='<div class="warning">Bỏ registry do chất lượng ảnh: '+esc(data['image_quality_gate'])+'</div>'
        body+=detail('Embedding và các điểm so khớp',data)
    elif step=='registry':
        inputs=read_json(folder,'input_manifest.json',{}).get('pages',[])
        for ref in read_json(folder,'registry_manifest.json',[]):
            role=ref['reference']['reference_page_role']
            matches=[p for p in inputs if ('single' if len(inputs)==1 else 'first' if p['page']==1 else 'last' if p['page']==len(inputs) else 'middle')==role]
            if not matches:continue
            body+='<h4>'+esc(ref['template_id'])+' / '+esc(role)+'</h4><p>Đỏ: value · xanh dương: anchor · cam: context.</p>'
            for page in matches:body+='<div class="grid compare">'+picture(folder,ref['preview'],'Reference đã gán')+picture(folder,page['image'],'Ảnh mới — trang '+str(page['page']))+'</div>'
            body+=detail('Các trường đăng ký',ref['fields'])
    elif step=='ocr':
        body+='<p>OCR hỗ trợ tìm vị trí; giá trị cuối do VLM đọc ảnh.</p><div class="grid">'
        for path in sorted(folder.glob('ocr_page_*.json')):
            data=read_json(folder,path.name,{})
            body+=picture(folder,path.with_suffix('.jpg').name,'OCR trang '+str(data.get('page')),'Số từ: '+str(len(data.get('words',[]))))
        body+='</div>'
        for path in sorted(folder.glob('ocr_page_*.json')):body+=detail(path.name,read_json(folder,path.name,{}))
    elif step=='localization':
        body+='<p>Cam: vùng đề xuất · xanh dương: từ OCR chung · xanh lá: crop cuối.</p><div class="grid">'
        for path in sorted(folder.glob('localization_page_*.jpg')):body+=picture(folder,path.name,path.stem)
        body+='</div>'+detail('Kết quả định vị từng trường',read_json(folder,'localization.json',[]))
    elif step in ('crops','registry_values'):
        body+=crop_grid(folder,with_values=step=='registry_values')
        if step=='registry_values':
            data=read_json(folder,'registry_values.json',{})
            body+=table([{'Trường':LABELS.get(f,f),'Giá trị từng vùng':[r.get('value',r.get('error')) for r in e.get('regions',[])],
                          'Mâu thuẫn':e.get('conflict'),'Nguồn':SOURCES.get(e.get('source'),e.get('source'))} for f,e in data.get('fields',{}).items()],
                         ['Trường','Giá trị từng vùng','Mâu thuẫn','Nguồn'])+call_details(folder,'registry')
    elif step in ('supplement','full_page'):
        trace=read_json(folder,'pipeline_trace.json',{});sources=read_json(folder,'field_sources.json',[])
        body+=table([{'Trường':LABELS.get(r['field'],r['field']),'Giá trị':r['value'],'Nguồn':SOURCES.get(r['source'],r['source'])} for r in sources if r['source']!='roi'],['Trường','Giá trị','Nguồn'])
        reason=trace.get('fallback_reason') or 'Các trường chưa được khóa từ crop; luôn đọc items trên toàn hóa đơn.'
        body+='<div class="notice">'+esc(reason)+'</div>'+call_details(folder,step)
    elif step=='final':body+=final_tables(folder)
    return STYLE+'<section class="invoice-demo"><h3>'+esc(TITLES.get(step,step))+'</h3>'+body+'</section>'


def render_report(folder):
    fallback=read_json(folder,'pipeline_trace.json',{}).get('fallback_reason')
    return '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Invoice demo</title><body style="max-width:1400px;margin:24px auto;padding:16px">'+\
        ''.join(render_step(folder,step) for step in TITLES if step!=('supplement' if fallback else 'full_page'))+ '</body></html>'
