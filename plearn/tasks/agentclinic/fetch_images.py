"""Download the pictures of the AgentClinic NEJM cases (NEJM Image Challenge; each case's image_url) into data/nejm_images/, on the
machine that runs the test. NEJM owns the pictures and AgentClinic only links them, so they are not in git (.gitignore beside them).
A picture already there is kept when it opens; one that does not open as an image is not saved. A JPEG is saved with its original
bytes, any other format as a JPEG. Each file is written beside its final name and moved there when complete, so a stopped run leaves
no half file. Exit status 1 when any picture is missing after the run.

    python -m plearn.tasks.agentclinic.fetch_images [--only N] [--retries 3]
"""
from __future__ import annotations
import argparse, io, os, sys, time, urllib.request
from plearn.tasks.agentclinic.ac_env import IMAGE_DIR, load

USER_AGENT = "plearn-agentclinic/1.0 (research test harness)"


def fetch(url, retries=3, timeout=60):
    """The picture at url as JPEG bytes (the original bytes when it is a JPEG); the last error after the retries (at least one try)."""
    from PIL import Image
    err = None
    for k in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r: raw = r.read()
            im = Image.open(io.BytesIO(raw)); im.load()
            if im.format == "JPEG": return raw
            out = io.BytesIO(); im.convert("RGB").save(out, "JPEG", quality=95); return out.getvalue()
        except Exception as e:
            err = e; time.sleep(2.0 * (k + 1))
    raise err


def opens(path):
    """Whether the file at path opens as a complete image."""
    from PIL import Image
    try:
        with Image.open(path) as im: im.load()
        return True
    except Exception:
        return False


def save(path, data):
    """Write data to path through a temporary file beside it, so the final name only ever holds a complete file."""
    tmp = path + ".part"
    with open(tmp, "wb") as f: f.write(data)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", type=int, default=0, help="the first N cases only (a check)")
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args(argv)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    items = load("nejm")[: a.only or None]; got = kept = 0; failed = []
    for it in items:
        path = os.path.join(IMAGE_DIR, it["image"])
        if os.path.isfile(path) and opens(path): kept += 1; continue
        try: save(path, fetch(it["image_url"], a.retries)); got += 1
        except Exception as e: failed.append(f"{it['image']}: {type(e).__name__}")
    print(f"{got} downloaded, {kept} already there, {len(failed)} failed (of {len(items)}) -> {IMAGE_DIR}")
    for f in failed: print("  " + f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
