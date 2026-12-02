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
