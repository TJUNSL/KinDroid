"""Read only the images and labels selected by the revised KinDroid protocols."""
import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
import zipfile
import zlib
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


def verify_archive(path):
    """Check the complete download, including members outside the selected split."""
    checksums = (SPLITS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    expected = {name.casefold(): sha for sha, name in (line.split(maxsplit=1) for line in checksums)}
    if path.name.casefold() not in expected:
        return  # Optional local smoke archive has no published checksum.
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    require(sha.hexdigest() == expected[path.name.casefold()],
            f"Archive SHA-256 mismatch: {path}. Check the download or verify the extracted images.")
    print(f"Archive SHA-256 OK: {path.name}", flush=True)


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
        if cache is None:
            verify_archive(path)
        try:
            with zipfile.ZipFile(path) as z:
                for member in z.infolist():
                    key = member.filename.casefold()
                    if key not in wanted:
                        continue
                    require(key not in found and 0 < member.file_size <= 2**20,
                            f"Duplicate or invalid PNG in {path.name}: {member.filename}")
                    row = wanted[key]
                    data = z.read(member)
                    require(digest(data) == row["sha256"],
                            f"Wrong PNG content in {path.name}: {member.filename}")
                    if cache is not None:
                        put(cache / row["path"], data, cache)
                    found.add(key)
        except (zipfile.BadZipFile, EOFError, zlib.error, RuntimeError) as exc:
            raise ValueError(f"Cannot read {path}. Check the ZIP download. {exc}") from exc
    if len(found) != len(wanted):
        missing = next(row["path"] for name, row in wanted.items() if name not in found)
        raise ValueError(f"Found {len(found)} of {len(wanted)} required images. Missing: {missing}")
    return cache


def archive_groups(key):
    """Keep revised and original formats separate, even if both are installed."""
    yield [COMBINED_ARCHIVE], False
    yield INDEX[key]["new_archives"], False
    if key == "smoke":
        yield INDEX["amd"]["new_archives"], False
    yield [INDEX[key]["archive"]], True


def select_archives(key, directory, explicit=None):
    for names, legacy in archive_groups(key):
        if explicit and explicit.name.casefold() not in {name.casefold() for name in names}:
            continue
        paths = [explicit if explicit and explicit.name.casefold() == name.casefold()
                 else child(directory, name) for name in names]
        if explicit or any(p.is_file() for p in paths):
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing archive: {path}. Place all parts together.")
            return paths, legacy
    if explicit:
        expected = ", ".join(INDEX[key]["new_archives"] + [INDEX[key]["archive"], COMBINED_ARCHIVE])
        raise ValueError(f"{explicit.name} is not an image archive for {key}. "
                         f"Check --dataset (amd, vs, years) and --data-root. Expected: {expected}")
    return None


def locate(key, source, rows, cache):
    spec = INDEX[key]
    label = Path(spec["archive"]).stem
    if source.is_file() or (source.suffix.lower() == ".zip" and not source.exists()):
        items, legacy = select_archives(key, source.parent, source)
        return load_archives(items, rows, cache, legacy)
    roots = [source]
    if source == (ROOT / "data").resolve():
        roots.append(ROOT)
    for d in roots:
        for folder in (d, d / "data"):
            if (folder / rows[0]["path"]).is_file() and (folder / rows[-1]["path"]).is_file():
                return folder.resolve()
        folder = child(d, label)
        for loc in (d, folder, child(folder, label)):
            if (loc / "train").is_dir() and (loc / "test").is_dir() and image_path(loc, rows[0]["path"]).is_file():
                return loc.resolve()
        archives = select_archives(key, d)
        if archives:
            items, legacy = archives
            return load_archives(items, rows, cache, legacy)
    revised = " and ".join(INDEX["amd" if key == "smoke" else key]["new_archives"])
    raise FileNotFoundError(f"Missing {key} data under {source}. Place {revised}, {spec['archive']} "
                            "or the extracted images here, or specify --data-root.")


def prepare(key, source, output, *, verify_only=False):
    spec = INDEX[key]
    raw, order, rows = frozen_inputs(key)
    cache = None
    if not verify_only:
        cache = output.resolve() / "_inputs"
        cache.mkdir(parents=True, exist_ok=True)
        require(cache.resolve() == cache, "Unrecognized cache location")
    root = locate(key, source.expanduser().resolve(), rows, cache)

    def validate(row):
        p = image_path(root, row["path"]).resolve()
        require(p.is_relative_to(root) and p.is_file(), f"Missing PNG: {p}")
        require(digest(p.read_bytes()) == row["sha256"], f"Image mismatch: {p}")

    if root is not None:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for off in range(0, len(rows), 1024):
                list(pool.map(validate, rows[off:off + 1024]))
    train = sum(r["split"] == "train" for r in rows)
    print(f"{key}: verified {len(rows)} PNGs ({train} train, {len(rows)-train} test)", flush=True)
    if verify_only:
        return
    manifest = cache / spec["manifest"]
    classes = cache / spec["class_order_file"]
    put(manifest, raw, cache)
    put(classes, order, cache)
    return dict(data_root=str(root), manifest=str(manifest), class_order_file=str(classes))
