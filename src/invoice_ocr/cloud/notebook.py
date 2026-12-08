"""Notebook display of actual artifacts; visual rendering is shared with HTML viewers."""
from pathlib import Path
from invoice_ocr.viewers.demo import read_json, table, render_step


def show_step(folder, step):
    from IPython.display import HTML, display, FileLink
    folder=Path(folder)
    if step == 'archive':
        for path in (folder/'viewers/index.html', folder.parent/'results.zip'):
            if path.is_file(): display(FileLink(str(path)))
        error=read_json(folder,'error.json')
        if error: display(HTML('<pre>'+__import__('html').escape(str(error))+'</pre>'))
    else:
        display(HTML(render_step(folder,step)))


def compare_pairs(rows):
    """Compare observed outputs, without treating the original prediction as truth."""
    by_id={r['case_id']:r for r in rows};comparisons=[]
    def flatten(value,prefix=''):
        if isinstance(value,dict):
            result={}
            for key,item in value.items():result.update(flatten(item,prefix+'.'+key if prefix else key))
            return result
        return {prefix:value}
    for row in rows:
        parent=by_id.get(row.get('paired_with'))
        if not parent:continue
        left=flatten(read_json(Path(parent['output'])/'results','result.json',{}))
        right=flatten(read_json(Path(row['output'])/'results','result.json',{}))
        for field in sorted(left.keys()|right.keys()):
            available=parent['exit_code']==row['exit_code']==0 and field in left and field in right
            comparisons.append({'original_case':parent['case_id'],'phone_case':row['case_id'],
                'field':field,'original':left.get(field),'phone':right.get(field),
                'comparison':('same' if left[field]==right[field] else 'different') if available else 'unavailable'})
        if not left and not right:
            comparisons.append({'original_case':parent['case_id'],'phone_case':row['case_id'],
                                'field':'(no result)','comparison':'unavailable'})
    return comparisons


def run_cases(run,cases,common_args,env):
    """Sequential GPU workers; stream real artifacts and keep a failed case reviewable."""
    import html
    import re
    import subprocess
    import sys
    import uuid
    from zipfile import ZipFile,ZIP_DEFLATED
    from IPython.display import HTML,display,FileLink
    from invoice_ocr.storage.files import write_json
    from invoice_ocr.viewers import write_page
    run=Path(run);rows=[];logs=[]
    for case in cases:
        case_id=case['case_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',case_id):raise ValueError('Invalid case ID')
        output=run/(case_id+'-'+uuid.uuid4().hex[:8]);log=run/(output.name+'.log');logs.append(log)
        display(HTML('<h2>Demo: '+html.escape(case_id)+'</h2>'))
        if case.get('overlaps_train'):
            display(HTML('<p><b>Smoke test trùng train — không tính điểm test độc lập.</b></p>'))
        command=[sys.executable,'-u','-m','invoice_ocr.cloud.demo',*common_args,'--output',str(output)]
        if case.get('images'):command+=['--images',*[str(p) for p in case['images']]]
        else:command+=['--document',case['document']]
        with log.open('w',encoding='utf-8') as stream:
            with subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding='utf-8',errors='replace',bufsize=1) as worker:
                try:
                    for line in worker.stdout:
                        stream.write(line);stream.flush()
                        if line.startswith('INVOICE_STEP::'):
                            try:
                                import json
                                show_step(output/'results',json.loads(line.split('::',1)[1])['step'])
                            except Exception as error:print('Artifact display error:',error,flush=True)
                        else:print(line,end='',flush=True)
                    code=worker.wait()
                except KeyboardInterrupt:
                    worker.terminate()
                    try:worker.wait(timeout=20)
                    except subprocess.TimeoutExpired:worker.kill();worker.wait()
                    raise
        trace=read_json(output/'results','trace.json',{});invoice=read_json(output/'results','result.json',{})
        timings=read_json(output/'results','timings.json',{})
        rows.append({'case_id':case_id,'status':'failed' if code else trace.get('status','unknown'),
                     'invoice_id':invoice.get('invoice_id'),'total_payment':invoice.get('totals',{}).get('total_payment'),
                     'seconds':timings.get('total'),'source_evaluation':case.get('evaluation_type','external_upload_unscored'),
                     'variant':case.get('variant','external'),'paired_with':case.get('paired_with'),
                     'overlaps_train':case.get('overlaps_train'),'exit_code':code,'output':str(output)})
        display(FileLink(str(log)))
        if code:print('Case failed; inspect this log. Continuing with the next invoice.',flush=True)
    write_json(run/'demo_summary.json',rows)
    comparisons=compare_pairs(rows)
    write_json(run/'demo_comparison.json',comparisons)
    from invoice_ocr.viewers.demo import STYLE
    summary=STYLE+'<div class="invoice-demo"><h1>Demo summary</h1><p>Model outputs require content review. No ground-truth scoring is performed here.</p>'+table(rows,
        ['case_id','status','invoice_id','total_payment','seconds','source_evaluation'])
    if comparisons:
        summary+='<h2>Original / phone comparison</h2><p>Same means agreement between predictions, not correctness. Phone copies are not independent test invoices.</p>'+table(comparisons,
            ['original_case','phone_case','field','original','phone','comparison'])
    for row in rows:
        relative='../'+Path(row['output']).name+'/results/viewers/index.html'
        if (Path(row['output'])/'results/viewers/index.html').is_file():
            summary+='<p><a href="'+html.escape(relative,quote=True)+'">'+html.escape(row['case_id'])+'</a></p>'
    summary+='</div>'
    preview=write_page(run,'demo_summary',summary)
    display(HTML('<div class="invoice-demo">'+summary+'</div>'))
    archive=run/'demo-results.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as bundle:
        paths=[run/'demo_summary.json',run/'demo_comparison.json',*logs,*list((run/'viewers').glob('*.html'))]
        for row in rows:paths += [p for p in (Path(row['output'])/'results').rglob('*') if p.is_file()]
        for path in paths:bundle.write(path,path.relative_to(run).as_posix())
    display(FileLink(str(preview)));display(FileLink(str(archive)))
    return rows
