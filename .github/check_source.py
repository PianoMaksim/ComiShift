"""Check the Git index before committing and on the CI checkout. No network access."""
from collections import defaultdict
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIRS = {
    "工程", "翻译结果", "原图", "漫画", "models", "ollama", "ballontrans_pylibs_win",
    "config", "cache", "logs", ".btrans_cache", "kit", "review", "releases",
}
PRIVATE_TYPES = {
    ".jpg", ".jpeg", ".webp", ".bmp", ".jxl", ".gif", ".tif", ".tiff", ".avif", ".psd",
    ".pdf", ".cbz", ".cb7", ".cbr", ".zip", ".rar", ".tar", ".gz", ".7z",
    ".gguf", ".ckpt", ".safetensors", ".pt", ".pth", ".onnx", ".bin", ".pkl",
    ".dll", ".exe", ".log", ".bak", ".tmp", ".pem", ".key", ".pfx", ".sqlite", ".db",
}
RESOURCE_JSON = {
    "app/data/pkusegscores.json",
    "app/resources/themes.json",
    "app/resources/font_registry_overrides.json",
}
CURSOR = re.compile(r"app/resources/icons/(cursor_rotate_[0-3]|rotate_cursor[0-7])\.png")
# Only this existing font is larger than the limit. A replacement needs explicit review.
CJK_FONT = ("app/fonts/NotoSansCJKsc-Regular.otf", "dc15562470b4f842321894787a0d066879ccff8b")
SENSITIVE_TEXT = (
    r"([A-Za-z]:[\\/]+Users[\\/]+|/[U]sers/|/[h]ome/)[^/\\[:space:]]+"
    r"|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[0-9A-Za-z]{26,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[a-zA-Z0-9_-]{32,}|AKIA[A-Z0-9]{16}"
)


def private_path(name: str) -> bool:
    path = PurePosixPath(name.casefold())
    return (
        bool(PRIVATE_DIRS.intersection(path.parts[:-1]))
        or path.name == ".env" or path.name.startswith((".env.", "imgtrans_", "批次"))
        or path.suffix in PRIVATE_TYPES
        or bool(re.search(r"\.(7z|zip|rar)\.\d+$", path.name))
        or (path.suffix == ".png" and not CURSOR.fullmatch(name))
        or (path.suffix == ".json" and name not in RESOURCE_JSON)
    )


def main() -> int:
    problems = defaultdict(set)
    # Inspect staged blobs, including forced additions, even when the worktree differs.
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
    files = []
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        meta, raw_path = entry.split(b"\t", 1)
        mode, oid, stage = meta.decode("ascii").split()
        name = raw_path.decode("utf-8")
        if mode not in {"100644", "100755"} or stage != "0":
            problems["link, submodule or unresolved conflict"].add(name)
        elif private_path(name):
            problems["private data or unapproved asset"].add(name)
        else:
            files.append((name, oid))

    ignored = subprocess.check_output(
        ["git", "ls-files", "-ci", "-z", "--exclude-per-directory=.gitignore"], cwd=ROOT
    )
    for name in ignored.decode("utf-8").split("\0"):
        if name:
            problems["tracked despite .gitignore"].add(name)

    sizes = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objectsize)"],
        input=b"".join(oid.encode("ascii") + b"\n" for _, oid in files), cwd=ROOT,
    )
    for item, size in zip(files, sizes.splitlines(), strict=True):
        if int(size) > 5 * 1024 * 1024 and item != CJK_FONT:
            problems["file over 5 MiB"].add(item[0])

    result = subprocess.run(
        ["git", "grep", "--cached", "-I", "-l", "-z", "-E", "-e", SENSITIVE_TEXT, "--"],
        cwd=ROOT, stdout=subprocess.PIPE,
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    for name in result.stdout.decode("utf-8").split("\0"):
        if name:
            problems["possible personal path or credential"].add(name)

    for reason, names in problems.items():
        print(f"{reason}: {len(names)}", file=sys.stderr)
        if not os.environ.get("GITHUB_ACTIONS"):
            for name in sorted(names):
                print(f"  {name!r}", file=sys.stderr)
    if problems:
        print("Review the index locally with python .github/check_source.py", file=sys.stderr)
        return 1
    print(f"Source check passed for {len(files)} tracked files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
