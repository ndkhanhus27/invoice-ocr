"""Molab benchmark sources. Optional SDKs are loaded on demand."""
def load_reviewed_groundtruth(dataset, split, emit):
    """Prefer exported reviewed labels; otherwise use explicitly reviewed annotations only."""
    import json
    from pathlib import Path
    if split not in ("train", "valid", "test"):
        raise ValueError("Split phải là train, valid hoặc test.")
    dataset = Path(dataset)
    reviewed = dataset / "groundtruth" / "reviewed" / (split + ".jsonl")
    annotations = dataset / "groundtruth" / "annotations" / (split + ".jsonl")
    if reviewed.is_file():
        source = reviewed
        lines = [line for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    elif annotations.is_file():
        source = annotations
        lines = []
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("review_status") == "reviewed" and "editor_draft" not in record:
                lines.append(line)  # Preserve numeric literals without float round-tripping.
        emit(f"Thiếu {reviewed.relative_to(dataset)}; lấy {len(lines)} hóa đơn có review_status=reviewed từ {source.relative_to(dataset)}.")
    else:
        available = ", ".join(str(p.relative_to(dataset)) for p in sorted((dataset / "groundtruth").rglob("*.jsonl"))) or "không có JSONL"
        raise FileNotFoundError(f"Dataset thiếu groundtruth cho {split}. Cần {reviewed.relative_to(dataset)} hoặc {annotations.relative_to(dataset)} có review_status=reviewed. Hiện có: {available}. Hãy upload groundtruth/reviewed/{split}.jsonl lên HF rồi chạy lại với dataset_ref=main.")
    if not lines:
        raise ValueError(f"{source.relative_to(dataset)} không có hóa đơn reviewed để chấm; cần review/export nhãn rồi cập nhật HF.")
    emit(f"Groundtruth: {source.relative_to(dataset)} — {len(lines)} hóa đơn reviewed.")
    # Project legacy HF labels in memory; never edit the downloaded snapshot.
    from invoice_ocr.storage.files import loads_exact, dumps_exact
    from invoice_ocr.labeling.migrate import migrate_record
    projected = []
    migrated = 0
    for line in lines:
        record = loads_exact(line)
        if record.get('label_format') == 'invoice-v3' or 'vehicle_information' in record.get('annotation', {}):
            projected.append(dumps_exact(migrate_record(record)))
            migrated += 1
        else:
            projected.append(line)
    if migrated:
        emit(f'Đã chuyển {migrated} nhãn cũ sang invoice-v4 trong bộ nhớ; HF snapshot giữ nguyên.')
    return source, projected

def materialize_image_tree(source, destination, emit):
    """HF snapshot files point outside data/; create ordinary files without changing guards."""
    import os
    from pathlib import Path
    import shutil
    import time
    counts = {"hardlinked": 0, "copied": 0}
    last_report = time.monotonic()

    def link_or_copy(src, dst):
        nonlocal last_report
        resolved = Path(src).resolve(strict=True)
        try:
            os.link(resolved, dst)
            counts["hardlinked"] += 1
        except OSError:
            shutil.copyfile(resolved, dst)
            counts["copied"] += 1
        if time.monotonic() - last_report >= 15:
            emit(f"Đang chuẩn bị ảnh: {sum(counts.values())} file")
            last_report = time.monotonic()
        return dst

    emit("Chuẩn bị data/ từ HF cache: hardlink file thật; copy nếu khác filesystem.")
    shutil.copytree(source, destination, symlinks=False, copy_function=link_or_copy)
    emit(f"Đã chuẩn bị ảnh: {counts['hardlinked']} hardlink, {counts['copied']} copy.")
    return counts

def verify_image_files(root, records):
    """Report absent uploads separately from cache symlink containment errors."""
    from pathlib import Path, PurePosixPath
    missing = []
    for record in records:
        for image in record.get("images", []):
            name = image if isinstance(image, str) else image.get("file", "")
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != "data" or "\\" in name:
                raise ValueError("Đường dẫn ảnh không hợp lệ trong groundtruth: " + name)
            if not (Path(root) / name).is_file():
                missing.append(name)
    if missing:
        raise FileNotFoundError(f"Dataset thiếu {len(missing)} ảnh được groundtruth tham chiếu. Ví dụ: {', '.join(missing[:5])}. Upload các ảnh này vào đúng data/<split>/<document_id>/ trên HF rồi chạy lại.")



def download_file(url, destination, emit, headers=None):
    import time
    from urllib.request import Request, urlopen
    temporary = destination.with_suffix(destination.suffix + ".part")
    emit(f"Bắt đầu tải {destination.name}")
    with urlopen(Request(url, headers=headers or {}), timeout=120) as response, temporary.open("wb") as target:
        total = int(response.headers.get("Content-Length", 0))
        received = 0
        last_report = time.monotonic()
        while chunk := response.read(1024 * 1024):
            target.write(chunk)
            received += len(chunk)
            if time.monotonic() - last_report >= 10:
                suffix = f" / {total / 2**20:.0f} MiB ({100 * received / total:.1f}%)" if total else " MiB"
                emit(f"{destination.name}: {received / 2**20:.0f}" + suffix)
                last_report = time.monotonic()
    temporary.replace(destination)
    emit(f"Đã tải {destination.name}: {received / 2**20:.1f} MiB")

def prepare_sources(config, hf_token, gh_token, run, checkout, stage):
    """Fetch pinned GitHub/HF snapshots and materialize image files for strict paths."""
    import json
    import shutil
    import zipfile
    from pathlib import Path
    from urllib.parse import quote
    from urllib.request import Request, urlopen
    from huggingface_hub import HfApi, snapshot_download
    materialization = {}
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "invoice-ocr-molab"}
    if gh_token:
        headers["Authorization"] = "Bearer " + gh_token
    repo_url = "https://api.github.com/repos/" + config["github_repo"]
    with urlopen(Request(repo_url + "/commits/" + quote(config["github_ref"], safe=""), headers=headers), timeout=60) as response:
        code_sha = json.load(response)["sha"]
    stage("GitHub commit: " + code_sha)
    archive = run / "code.zip"
    download_file(repo_url + "/zipball/" + code_sha, archive, stage, headers)
    checkout.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            parts = Path(member.filename).parts[1:]
            if not parts:
                continue
            target = checkout.joinpath(*parts)
            if not target.resolve().is_relative_to(checkout.resolve()) or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Unsafe path/link in GitHub archive")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
    info = HfApi(token=hf_token).repo_info(config["dataset"], repo_type="dataset", revision=config["dataset_ref"])
    stage("HF dataset commit: " + info.sha + "; bắt đầu snapshot_download (xem progress bên dưới)")
    dataset = Path(snapshot_download(repo_id=config["dataset"], repo_type="dataset", revision=info.sha, token=hf_token))
    stage("Đã tải FULL dataset: " + str(dataset))
    for name in ("data", "data_split", "groundtruth"):
        source = dataset / name
        if not source.exists() and name != "data_split":
            raise ValueError("Dataset thiếu thư mục " + name)
        if source.exists():
            if (checkout / name).exists():
                raise ValueError("GitHub chứa thư mục dữ liệu " + name + "; cần tách data sang HF.")
            if name == "data":
                materialization = materialize_image_tree(source, checkout / name, stage)
            else:
                (checkout / name).symlink_to(source, target_is_directory=True)
    return dataset, {"github_commit":code_sha, "dataset_commit":info.sha, "image_materialization":materialization}
