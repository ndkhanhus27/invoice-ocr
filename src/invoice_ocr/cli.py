"""CLI for extraction, labeling and evaluation; load optional SDKs on demand."""
from __future__ import annotations

import importlib
import argparse
import sys

from .config import parse_args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--env-file')
    selected, forwarded = bootstrap.parse_known_args(argv)
    if len(forwarded) >= 2 and forwarded[0] == 'template' and forwarded[1] in ('prepare', 'split', 'review', 'embed', 'evaluate'):
        return importlib.import_module('invoice_ocr.templates.'+forwarded[1]).main(forwarded[2:]) or 0
    if forwarded and forwarded[0] == 'evaluate':
        module = 'invoice_ocr.evaluation.runner'
        arguments = forwarded[1:]
        result = importlib.import_module(module).main(arguments)
        return result or 0
    label_modules = {name: 'invoice_ocr.labeling.'+name for name in ('prepare', 'generate', 'verify', 'export', 'migrate')}
    label_modules['review'] = 'invoice_ocr.review.server'
    if len(forwarded) >= 2 and forwarded[0] == 'label' and forwarded[1] in label_modules:
        module = label_modules[forwarded[1]]
        arguments = forwarded[2:]
        if selected.env_file and forwarded[1] in ('generate', 'verify'):
            arguments += ['--env-file', selected.env_file]
        result = importlib.import_module(module).main(arguments)
        return result or 0
    args = parse_args(argv)
    if args.command in ('extract', 'plan'):
        from .extraction.pipeline import extract, jobs
        if args.command == 'extract':
            return extract(args)
        for source, target in jobs(args):
            print(f'{source} -> {target}')
        return 0
    if args.command == 'gpu':
        from .extraction.backends import transformers
        return {'setup': transformers.setup_gpu, 'doctor': transformers.doctor,
                'download': transformers.download}[args.gpu_action](args) or 0
    if args.command == 'ollama':
        from .extraction.backends.ollama import doctor
        return doctor(args)
    return 0


def entrypoint(argv=None):
    try:
        raise SystemExit(main(argv))
    except Exception as error:
        print(f'ERROR: {type(error).__name__}: {error}', file=sys.stderr)
        raise SystemExit(1) from None
