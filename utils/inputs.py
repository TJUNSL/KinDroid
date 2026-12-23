"""Read only the images and labels selected by the revised KinDroid protocols."""
import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "resources" / "splits"
COMBINED_ARCHIVE = "KinDroid-Data-20261223.zip"
INDEX = json.loads((SPLITS / "index.json").read_text(encoding="utf-8"))
ALIASES = {
    "amd": "amd", "iamd": "amd",
    "vs": "vs", "ivirusshare": "vs", "virusshare": "vs", "virusshareimg": "vs",
    "years": "years", "ivirusshareyear": "years",
    "virusshareyear": "years", "virusshareyearsimg": "years",
}


def dataset_key(value):
    key = ALIASES.get(value.lower())
    if key is None:
        raise ValueError("Choose amd, vs or years")
    return key


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def frozen_inputs(key):
    spec = INDEX[key]
    raw = gzip.decompress((SPLITS / (key + ".tsv.gz")).read_bytes())
    order = (SPLITS / (key + ".json")).read_bytes()
    # Reconstruct the original line endings if a text checkout normalized them.
    if digest(order) != spec["order_sha256"]:
        order = order.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    require(digest(raw) == spec["manifest_sha256"], f"Changed split manifest for {key}")
    require(digest(order) == spec["order_sha256"], f"Changed class order for {key}")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t"))
    names = json.loads(order)["class_order"]
    require(len(rows) == spec["rows"] == len({r["path"] for r in rows}), "Invalid image list")
    require(set(names) == {r["family"] for r in rows} and len(set(names)) == len(names),
            "Family list mismatch")
    for r in rows:
        path = PurePosixPath(r["path"])
        require(len(path.parts) == 6 and path.parts[0] == "images" and path.parts[2] == "legacy"
                and path.suffix == ".png" and ".." not in path.parts
                and "\\" not in str(path) and ":" not in str(path), "Unexpected manifest path")
        require(r["split"] in ("train", "test"), "Inactive row in training data")
    for field in ("group_id", "pixel_sha256", "sha256", "apk_sha256"):
        trained = {r[field] for r in rows if r["split"] == "train" and r[field]}
        require(not any(r[field] in trained for r in rows if r["split"] == "test"),
                f"Overlapping train and test {field}")
    return raw, order, rows


def put(path, data, root):
    """Keep original data intact and reuse identical files from earlier runs."""
    require(path.parent.resolve().is_relative_to(root) and not path.is_symlink(),
            f"Unexpected destination: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(path.is_file() and path.read_bytes() == data,
                f"Conflicting cached file: {path}. Choose a different output root.")
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def child(directory, label):
    """Find legacy archive and folder names across case-sensitive filesystems."""
    direct = directory / label
    if direct.exists() or not directory.is_dir():
        return direct
    matches = [f for f in directory.iterdir() if f.name.casefold() == label.casefold()]
    require(len(matches) <= 1, f"Ambiguous name {label} under {directory}")
    return matches[0] if matches else direct


def image_path(root, name):
    # The historical train/test folder is a storage location only.
    if (root / "train").is_dir() and (root / "test").is_dir():
        return root.joinpath(*PurePosixPath(name).parts[3:])
    return root / name


def load_archives(items, rows, cache, legacy):
    # Read selected PNGs in memory. No extractall or external archiver is used.
    wanted = {}
    for r in rows:
        path = r["path"]
        member = (path[7:].replace("/legacy/", "/", 1) if legacy else "data/" + path)
        wanted[member.casefold()] = r
    require(len(wanted) == len(rows), "Ambiguous PNG names")
    found = set()
    for path in items:
        print(f"Reading {path.name}", flush=True)
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                key = member.filename.casefold()
                if key not in wanted:
                    continue
                require(key not in found and 0 < member.file_size <= 2**20,
                        f"Duplicate or invalid PNG: {member.filename}")
                found.add(key)
                row = wanted[key]
                target = cache / row["path"]
                data = z.read(member)
                require(digest(data) == row["sha256"], f"Wrong PNG content: {member.filename}")
                put(target, data, cache)
    require(len(found) == len(wanted), f"Found {len(found)} of {len(wanted)} required images")
    return cache


def locate(key, source, rows, cache):
    spec = INDEX[key]
    label = Path(spec["archive"]).stem
    if source.is_file() and source.name.casefold() == COMBINED_ARCHIVE.casefold():
        return load_archives([source], rows, cache, False)
    roots = [source]
    if source == (ROOT / "data").resolve():
        roots.append(ROOT)
    for d in roots:
        candidate = d / rows[0]["path"]
        if candidate.is_file() and (d / rows[-1]["path"]).is_file():
            return d
        folder = child(d, label)
        for loc in (d, folder, child(folder, label)):
            if (loc / "train").is_dir() and (loc / "test").is_dir() and image_path(loc, rows[0]["path"]).is_file():
                return loc.resolve()
        combined = child(d, COMBINED_ARCHIVE)
        if combined.is_file():
            return load_archives([combined], rows, cache, False)
        archives = [child(d, fname) for fname in spec["new_archives"]]
        if key == "smoke" and not archives[0].exists():
            archives = [child(d, fname) for fname in INDEX["amd"]["new_archives"]]
        if any(f.is_file() for f in archives):
            for f in archives:
                require(f.is_file(), f"Missing archive: {f}")
            return load_archives(archives, rows, cache, False)
        archive = child(d, spec["archive"])
        if archive.is_file():
            return load_archives([archive], rows, cache, True)
    raise FileNotFoundError(f"Place {spec['archive']} or the extracted {label} folder under {source} "
                            "or select the parent directory with --data-root")


def prepare(key, source, output):
    spec = INDEX[key]
    raw, order, rows = frozen_inputs(key)
    cache = output.resolve() / "_inputs"
    cache.mkdir(parents=True, exist_ok=True)
    require(cache.resolve().parent == output.resolve(), "Unrecognized cache location")
    root = locate(key, source.expanduser().resolve(), rows, cache)

    def validate(row):
        p = image_path(root, row["path"]).resolve()
        require(p.is_relative_to(root) and p.is_file(), f"Missing PNG: {p}")
        require(digest(p.read_bytes()) == row["sha256"], f"Image mismatch: {p}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for off in range(0, len(rows), 1024):
            list(pool.map(validate, rows[off:off + 1024]))
    manifest = cache / spec["manifest"]
    classes = cache / spec["class_order_file"]
    put(manifest, raw, cache)
    put(classes, order, cache)
    train = sum(r["split"] == "train" for r in rows)
    print(f"{key}: verified {len(rows)} PNGs ({train} train, {len(rows)-train} test)", flush=True)
    return dict(data_root=str(root), manifest=str(manifest), class_order_file=str(classes))
