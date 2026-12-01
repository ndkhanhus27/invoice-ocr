"""Read draft registry without silently promoting it to a verified template."""
import json


def load_reference(root, template, page_count):
    if not template or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in template):
        raise ValueError('Invalid template ID')
    if page_count != 1:
        return None, 'multi_page_reference_not_registered'
    folder = root / template
    path = folder/'config.json'
    if not path.is_file():
        return None, 'template_not_registered'
    config = json.loads(path.read_text(encoding='utf-8'))
    if (config['template_id'] != template or config.get('schema_version') != 1 or
            config.get('method') != 'roi_ocr' or config.get('bbox_format') != 'xywh_normalized' or
            config['reference']['reference_page_role'] != 'single'):
        raise ValueError('Unsupported registry config')
    # reference.jpg is a re-encoded display copy. Verify original data separately in the runner.
    if not (folder/'reference.jpg').is_file():
        raise ValueError('Missing reference image')
    from invoice_ocr.contracts.invoice import TEXT_KEYS
    allowed = {*TEXT_KEYS, 'totals.subtotal', 'totals.taxes', 'totals.total_payment'}
    if not config.get('fields') or set(config['fields']) - allowed:
        raise ValueError('Missing or unknown registry fields')
    return (config, folder/'reference.jpg'), None
