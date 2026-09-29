"""
Parser for the KNBS National Agriculture Production Report annex tables, which
are printed rotated 90 degrees. Used by 08_validate_counties.py.

pdfplumber returns each rotated character with its position; characters on the
same printed line share an x position, and reading order runs from bottom to
top of the page. Numbers are separated by blank space, so a gap between two
consecutive characters that is wider than a normal letter gap starts a new token.
"""
import re
from collections import defaultdict

import pdfplumber

GAP = 1.5  # points; letter gaps inside a number are ~0, column gaps are several points


def rotated_lines(page):
    """Return text lines (list of tokens) for rotated text, in reading order."""
    lines = defaultdict(list)
    for c in page.chars:
        if not c["upright"]:
            lines[round(c["x0"])].append(c)
    out = []
    for x in sorted(lines):
        cs = sorted(lines[x], key=lambda c: -c["bottom"])  # bottom of page = start of line
        tokens, cur, prev = [], "", None
        for c in cs:
            if prev is not None and (prev["top"] - c["bottom"]) > GAP:
                tokens.append(cur)
                cur = ""
            cur += c["text"]
            prev = c
        tokens.append(cur)
        out.append((x, [t.strip() for t in tokens if t.strip()]))
    return out


NUM = re.compile(r"^-?[\d,]+(\.\d+)?$|^-$")


def to_number(tok):
    if tok in ("-", "--"):
        return 0.0
    return float(tok.replace(",", ""))


def parse_annex(pdf_path, pages, first_year, n_years=5):
    """Rows: county + (area, production) for n_years starting at first_year."""
    rows, raw_lines = [], []
    with pdfplumber.open(pdf_path) as pdf:
        for pn in pages:
            for x, toks in rotated_lines(pdf.pages[pn - 1]):
                raw_lines.append((pn, x, " | ".join(toks)))
                # a data line: text tokens (county name) followed by 2*n_years numbers
                nums = [t for t in toks if NUM.match(t)]
                names = [t for t in toks if not NUM.match(t)]
                if len(nums) == 2 * n_years and names:
                    # the PDFs encode the apostrophe in "Murang'a" as various non-ASCII characters
                    county = re.sub(r"[^\x00-\x7F]", "'", " ".join(names)).strip()
                    vals = [to_number(t) for t in nums]
                    for k in range(n_years):
                        rows.append(dict(county=county, year=first_year + k,
                                         area_ha=vals[2 * k], production_t=vals[2 * k + 1],
                                         page=pn))
    return rows, raw_lines
