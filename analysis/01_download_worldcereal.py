"""
01 - Download the ESA WorldCereal 2021 tiles that cover Kenya.

Source: ESA WorldCereal 10 m 2021 v100, Zenodo record 7875105 (CC-BY-4.0)
        https://zenodo.org/records/7875105

Each product on Zenodo is one global zip (7-25 GB) holding one GeoTIFF per
agro-ecological zone (AEZ). Kenya is covered by AEZs 12048, 31114 and 36124.
Instead of downloading the whole zip we:
  1. read only the zip's table of contents (a few MB at the end of the file)
     using HTTP "range" requests,
  2. download only the compressed bytes of the Kenya tiles,
  3. decompress them straight to disk and check the CRC checksum.

Output: data/worldcereal/<tile>.tif   (raw, never edited afterwards)
Standard library only. Safe to re-run: finished tiles are skipped.
"""
import io
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

RECORD = "https://zenodo.org/records/7875105/files/"
PRODUCTS = [
    "WorldCereal_2021_tc-maize-main_maize_classification.zip",
    "WorldCereal_2021_tc-maize-second_maize_classification.zip",
    "WorldCereal_2021_tc-annual_temporarycrops_classification.zip",
]
KENYA_AEZ = ["12048", "31114", "36124"]
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "worldcereal"
CHUNK = 4 * 1024 * 1024


class HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable 'file' backed by HTTP range requests,
    so zipfile can read the table of contents without a full download."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0:
            return b""
        data = get_range(self.url, self.pos, self.pos + n - 1).read()
        self.pos += len(data)
        return data


def get_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req, timeout=120)


def download_member(url, info, out_path):
    """Download one zip member's compressed bytes and inflate them to out_path."""
    # The local file header (30 bytes + name + extra) sits before the data.
    header = get_range(url, info.header_offset, info.header_offset + 29).read()
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    end = start + info.compress_size - 1

    if info.compress_type == zipfile.ZIP_DEFLATED:
        inflater = zlib.decompressobj(-15)
    elif info.compress_type == zipfile.ZIP_STORED:
        inflater = None
    else:
        raise ValueError(f"Unsupported compression type {info.compress_type}")

    tmp = out_path.with_suffix(".part")
    crc, done, t0 = 0, 0, time.time()
    with get_range(url, start, end) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(CHUNK):
            done += len(chunk)
            data = inflater.decompress(chunk) if inflater else chunk
            crc = zlib.crc32(data, crc)
            f.write(data)
            mb_s = done / 1e6 / max(time.time() - t0, 1e-6)
            print(f"\r    {done / 1e6:8.1f} / {info.compress_size / 1e6:.1f} MB"
                  f"  ({mb_s:.1f} MB/s)", end="", flush=True)
        if inflater:
            tail = inflater.flush()
            crc = zlib.crc32(tail, crc)
            f.write(tail)
    print()

    if crc != info.CRC or tmp.stat().st_size != info.file_size:
        tmp.unlink()
        raise IOError(f"Checksum/size mismatch for {out_path.name}; deleted, re-run to retry")
    tmp.replace(out_path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for product in PRODUCTS:
        url = RECORD + product
        print(f"\n{product}: reading table of contents...")
        members = [
            m for m in zipfile.ZipFile(HTTPRangeFile(url)).infolist()
            if Path(m.filename).name.split("_")[0] in KENYA_AEZ
        ]
        for m in members:
            out_path = OUT_DIR / Path(m.filename).name
            if out_path.exists() and out_path.stat().st_size == m.file_size:
                print(f"  skip (already downloaded): {out_path.name}")
                continue
            print(f"  downloading {out_path.name}")
            for attempt in range(1, 4):
                try:
                    download_member(url, m, out_path)
                    break
                except Exception as e:  # network hiccups on multi-GB transfers
                    print(f"\n    attempt {attempt} failed: {e}")
                    if attempt == 3:
                        sys.exit(1)
                    time.sleep(10)
    print("\nDone. Files in", OUT_DIR)


if __name__ == "__main__":
    main()
