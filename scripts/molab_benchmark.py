"""Thin GitHub bootstrap for Molab; benchmark logic lives in src/."""
import importlib
import sys
from pathlib import Path

_loaded_source = None


def _bootstrap(repo, revision, github_token=""):
    """Fetch package code at the notebook's pinned GitHub commit."""
    import re
    import shutil
    import tempfile
    import zipfile
    from urllib.parse import quote
    from urllib.request import Request, urlopen
    global _loaded_source
    identity = (repo, revision)
    existing = sys.modules.get('invoice_ocr')
    if existing is not None and getattr(existing, '__benchmark_source__', None) == identity:
        _loaded_source = identity
        return
    if _loaded_source == identity:
        return
    if _loaded_source is not None:
        raise RuntimeError('GitHub commit đã đổi; restart kernel rồi chạy các cell từ đầu.')
    local = Path(__file__).resolve().parents[1] / "src"
    if (local / "invoice_ocr/benchmark/runner.py").is_file():
        sys.path.insert(0, str(local))
        _loaded_source = identity
        return
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("GitHub repo must be owner/repo")
    target = Path(tempfile.mkdtemp(prefix="invoice-package-"))
    headers = {"User-Agent": "invoice-ocr-molab"}
    if github_token:
        headers["Authorization"] = "Bearer " + github_token
    print("Đang tải package benchmark từ GitHub, commit " + revision, flush=True)
    archive = target / "code.zip"
    url = f"https://api.github.com/repos/{repo}/zipball/{quote(revision, safe='')}"
    with urlopen(Request(url, headers=headers), timeout=120) as response, archive.open("wb") as dest:
        shutil.copyfileobj(response, dest)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            parts = Path(member.filename).parts[1:]
            if not parts:
                continue
            path = target.joinpath(*parts)
            if not path.resolve().is_relative_to(target.resolve()) or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Unsafe path/link in GitHub archive")
            if member.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, path.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
    existing = sys.modules.get('invoice_ocr')
    if existing is not None:
        raise RuntimeError('Kernel đang giữ package invoice_ocr cũ; restart kernel rồi chạy từ đầu.')
    sys.path.insert(0, str(target / "src"))
    importlib.invalidate_caches()
    _loaded_source = identity


def install_dependencies(requirements_url, github_token=""):
    from urllib.parse import urlsplit
    parts = urlsplit(requirements_url)
    segments = parts.path.strip("/").split("/")
    if parts.scheme != "https" or parts.netloc != "raw.githubusercontent.com" or len(segments) < 5:
        raise ValueError("Expected pinned GitHub raw requirements URL")
    _bootstrap("/".join(segments[:2]), segments[2], github_token)
    from invoice_ocr.benchmark.runtime import install_dependencies as install
    sys.modules['invoice_ocr'].__benchmark_source__ = _loaded_source
    return install(requirements_url, github_token)


def run_from_notebook(config, github_token=""):
    _bootstrap(config["github_repo"], config["github_ref"], github_token)
    from invoice_ocr.benchmark.runner import run_from_notebook as run
    sys.modules['invoice_ocr'].__benchmark_source__ = _loaded_source
    return run(config, github_token=github_token)


def show_results(result):
    from invoice_ocr.benchmark.runner import show_results as show
    return show(result)
