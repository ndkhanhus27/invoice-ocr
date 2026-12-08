"""Cloud bootstrap checks. No models are loaded or downloaded here."""
import argparse
import importlib.metadata
import json
import subprocess
import sys


def optional_rag_packages():
    # PaddleX 3.3 conditionally imports legacy LangChain interfaces. OCR needs none
    # of these packages; removing the entire optional family avoids mixed major APIs.
    return sorted({d.metadata['Name'] for d in importlib.metadata.distributions()
                   if d.metadata.get('Name','').lower().replace('_','-').startswith('langchain')})


def check_imports():
    try:
        from paddleocr import PaddleOCR
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
    except Exception as error:
        raise RuntimeError('Cloud dependency check failed before inference. Restart session and rerun '
            'the notebook installation cell. Original error: '+repr(error)) from error
    packages=('paddleocr','paddlex','paddlepaddle','lm-format-enforcer','transformers')
    print('OCR/JSON imports OK: '+json.dumps({n:importlib.metadata.version(n) for n in packages}),flush=True)
    check_decoder()


def check_decoder():
    """Exercise the real character parser before loading any model on cloud."""
    from lmformatenforcer import JsonSchemaParser
    from invoice_ocr.extraction.pipeline import stage_schema
    cases=[
        (stage_schema(['date']),'{"date":"2031-02-17"}',True),
        (stage_schema(['date']),'{"date":null}',True),
        (stage_schema(['date']),'{"date":"17 February 2031"}',False),
        (stage_schema(['date'],{'date':1}),'{"date":["2031-02-17"]}',True),
        (stage_schema(['date'],{'date':1}),'{"date":["17 February 2031"]}',False),
        (stage_schema(['currency']),'{"currency":"cad"}',False),
        (stage_schema(['totals.subtotal']),'{"totals.subtotal":17.20}',True),
        (stage_schema(['totals.subtotal']),'{"totals.subtotal":"17.20"}',False),
    ]
    for schema,text,expected in cases:
        parser=JsonSchemaParser(schema)
        accepted=True
        for char in text:
            if char not in parser.get_allowed_characters():
                accepted=False
                break
            parser=parser.add_character(char)
        accepted=accepted and parser.can_end()
        if accepted!=expected:
            raise RuntimeError('JSON decoder regression check failed for '+text+
                               '; inference stopped before loading models')
    print('JSON decoder checks OK: ISO dates, nullable fields, currency and numeric types',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remove-optional-rag',action='store_true',help='Remove unused LangChain family from this cloud environment')
    args=parser.parse_args()
    if args.remove_optional_rag:
        packages=optional_rag_packages()
        print('Unused cloud RAG packages to remove: '+', '.join(packages),flush=True)
        if packages:
            subprocess.run([sys.executable,'-m','pip','uninstall','-y',*packages],check=True)
    else:
        check_imports()


if __name__=='__main__':
    main()
