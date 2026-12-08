"""Render real cloud-run artifacts in IPython. Does not invoke any models."""
import html
from pathlib import Path

from invoice_ocr.storage.files import loads_exact, dumps_exact


def read_json(folder,name,default=None):
    path=Path(folder)/name
    return loads_exact(path.read_text(encoding='utf-8')) if path.is_file() else default


def table(rows, columns):
    def cell(value):
        text=dumps_exact(value) if isinstance(value,(dict,list)) else str(value)
        return '<td style="padding:6px;border:1px solid #ddd;white-space:pre-wrap">'+html.escape(text)+'</td>'
    return '<table><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in columns)+'</tr>'+''.join(
        '<tr>'+''.join(cell(row.get(c,'')) for c in columns)+'</tr>' for row in rows)+'</table>'


def show_step(folder,step):
    from IPython.display import HTML, Image, display, FileLink
    folder=Path(folder)
    titles={'input':'1. Input invoice','preprocessing':'1b. Geometry, orientation and image quality','retrieval':'2. ViT template retrieval',
        'registry':'3. Registry field boxes','ocr':'4. OCR: real recognized words and boxes',
        'localization':'5. Region localization','crops':'5. Final crops supplied to VLM',
        'registry_values':'6. VLM: values read from crops','supplement':'7. VLM: full-page missing fields and items',
        'full_page':'7. VLM: full-page fallback','final':'8. Final validated invoice','archive':'Download results'}
    display(HTML('<h3>'+html.escape(titles.get(step,step))+'</h3>'))
    def show_json(name):
        value=read_json(folder,name)
        if value is not None: display(HTML('<pre>'+html.escape(dumps_exact(value))+'</pre>'))
        return value
    def show_image(name,width=850):
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()): raise ValueError('Unsafe artifact image path')
        if path.is_file(): display(Image(filename=str(path),width=width))
    def show_rows(rows,columns): display(HTML(table(rows,columns)))
    def show_call(stage):
        for suffix in ('prompt','raw'):
            path=folder/f'{stage}_{suffix}.txt'
            if path.is_file():
                opened=' open' if suffix=='raw' else ''
                display(HTML('<details'+opened+'><summary>'+html.escape(stage+' '+suffix)+
                    '</summary><pre>'+html.escape(path.read_text(encoding='utf-8'))+'</pre></details>'))
        schema_path=folder/f'{stage}_schema.json'
        if schema_path.is_file():
            display(HTML('<details><summary>JSON Schema used during token generation</summary><pre>'+
                html.escape(schema_path.read_text(encoding='utf-8'))+'</pre></details>'))
    if step=='input':
        data=show_json('input_manifest.json') or {}
        if data.get('self_reference_smoke_test'):
            display(HTML('<b>Self-reference smoke test: checks execution, not independent accuracy.</b>'))
        for page in data.get('pages',[]): show_image(page['image'])
    elif step=='preprocessing':
        for page in read_json(folder,'preprocessing.json',[]):
            show_rows([page],['page','status','operations','orientation','quality','warnings','review_required'])
            display(HTML('<p>Original</p>')); show_image(page['original'],650)
            display(HTML('<p>Processed — used by ViT, OCR and VLM</p>')); show_image(page['processed'],650)
    elif step=='retrieval':
        data=read_json(folder,'retrieval.json',{})
        vector=data.get('query_embedding',[])
        display(HTML('<p>Query CLS embedding: '+str(len(vector))+' dimensions, L2-normalized. First 12 values: '+
            html.escape(str(vector[:12]))+'</p>'))
        show_rows(data.get('ranking',[]),['template_id','score','support_count','best_support_score','document_id'])
        display(HTML('<p>Group score is MEAN cosine over all train supports, not probability. Accepted: '+html.escape(str(data.get('accepted')))+
            '; margin: '+html.escape(str(data.get('margin')))+'.</p>'))
    elif step=='registry':
        for ref in read_json(folder,'registry_manifest.json',[]):
            display(HTML('<b>'+html.escape(ref['reference_id'])+'</b><p>Red: value; blue: anchor; orange: context.</p>'))
            show_rows([{'field':field,**region} for field,regions in ref['fields'].items() for region in regions],
                ['field','region_id','bbox','context'])
            show_image(ref['preview'])
    elif step=='ocr':
        for path in sorted(folder.glob('ocr_page_*.json')):
            data=read_json(folder,path.name,{})
            show_image(path.with_suffix('.jpg').name)
            show_rows(data.get('words',[]),['text','bbox','score'])
        for path in sorted(folder.glob('reference_ocr_*.json')):
            display(HTML('<details><summary>'+html.escape(path.name)+'</summary><pre>'+
                html.escape(path.read_text(encoding='utf-8'))+'</pre></details>'))
    elif step=='localization':
        rows=read_json(folder,'localization.json',[])
        show_rows(rows,['page','field','reference_id','selected','accepted','correlation','common_word','method','reason','error','final_bbox'])
        for path in sorted(folder.glob('localization_page_*.jpg')): show_image(path.name)
    elif step=='crops':
        for region in read_json(folder,'crop_manifest.json',[]):
            show_rows([region],['image','field','region','page','final_bbox'])
            show_image(f'crops/{region["field"]}__{region["region"]}.png',650)
    elif step=='registry_values':
        show_call('registry')
        data=read_json(folder,'registry_values.json',{})
        show_rows([{'field':field,**entry} for field,entry in data.get('fields',{}).items()],
            ['field','source','regions','conflict'])
        display(HTML('<p>Locked fields: '+html.escape(', '.join(data.get('locked_fields',[])))+'</p>'))
    elif step in ('supplement','full_page'):
        show_call(step)
        trace=read_json(folder,'pipeline_trace.json',{})
        display(HTML('<p>Requested fields: '+html.escape(', '.join(trace.get('supplement_fields',[])))+'</p>'))
        show_rows(read_json(folder,'field_sources.json',[]),['field','value','source'])
        show_rows(trace.get('validation_issues',[]),['stage','field','error'])
    elif step=='final':
        show_json('result.json')
        show_rows(read_json(folder,'field_sources.json',[]),['field','value','source'])
        trace=read_json(folder,'trace.json',{})
        display(HTML('<p>Status: '+html.escape(trace.get('status','unknown'))+'; evaluation: '+
            html.escape(trace.get('evaluation_mode','unknown'))+'</p>'))
        if trace.get('fallback_reason'):
            display(HTML('<p>Full-page fallback: '+html.escape(trace['fallback_reason'])+'</p>'))
        show_rows(trace.get('validation_issues',[]),['stage','field','error'])
    elif step=='archive':
        index=folder/'viewers/index.html'
        if index.is_file(): display(FileLink(str(index)))
        archive=folder.parent/'results.zip'
        if archive.is_file(): display(FileLink(str(archive)))
        error=read_json(folder,'error.json')
        if error: show_json('error.json')
