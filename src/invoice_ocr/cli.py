"""Single CLI router; each feature owns its detailed arguments and optional imports."""
import argparse
import importlib
import sys

GROUPS={
    'dataset':('Dataset and HF',{
        name:'invoice_ocr.dataset.'+name for name in ('prepare','split','review','hub','rebuild','demo')}),
    'retrieval':('Frozen ViT mean-cosine retrieval',{
        name:'invoice_ocr.retrieval.'+name for name in ('embed','evaluate')}),
    'registry':('Label Studio metadata and reference builds',{
        name:'invoice_ocr.registry.'+name for name in ('annotation','build')}),
    'label':('Generate, verify, review and export invoice labels',{
        **{name:'invoice_ocr.labeling.'+name for name in ('prepare','generate','verify','export')},
        'review':'invoice_ocr.labeling.review.server'}),
}


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    bootstrap=argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--env-file')
    selected,forwarded=bootstrap.parse_known_args(argv)
    parser=argparse.ArgumentParser(description='Invoice demo: data, registry, cloud inference and evaluation')
    parser.add_argument('--env-file',help='Label API configuration, only for label generate/verify')
    commands=parser.add_subparsers(dest='command',required=True)
    for name,(description,routes) in GROUPS.items():
        group=commands.add_parser(name,help=description)
        actions=group.add_subparsers(dest='action',required=True)
        for action,module in routes.items():
            leaf=actions.add_parser(action,add_help=False,help='Use '+name+' '+action+' --help')
            leaf.set_defaults(module=module)
    for name,module,description in (
        ('demo','invoice_ocr.cloud.demo','Run end-to-end on a cloud GPU'),
        ('evaluate','invoice_ocr.evaluation.runner','Score extracted invoice JSON against reviewed labels')):
        leaf=commands.add_parser(name,add_help=False,help=description)
        leaf.set_defaults(module=module)
    args,remaining=parser.parse_known_args(forwarded)
    if selected.env_file:
        if args.module not in ('invoice_ocr.labeling.generate','invoice_ocr.labeling.verify'):
            parser.error('--env-file is only supported by label generate/verify')
        remaining += ['--env-file',selected.env_file]
    return importlib.import_module(args.module).main(remaining) or 0


def entrypoint(argv=None):
    try:
        raise SystemExit(main(argv))
    except Exception as error:
        print(f'ERROR: {type(error).__name__}: {error}',file=sys.stderr)
        raise SystemExit(1) from None
