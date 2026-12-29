"""Render content_list.json (v1) and content_list_v2.json from a MinerU 4.x middle_json.json.

`mineru-kit parse --format zip` does not write these two, so use MinerU's own renderers.
Usage: python scripts/render_content_lists.py data/mineru/<arxiv_id> [...]
"""

import json
import pathlib
import sys

from mineru.render import render_content_list, render_content_list_v2
from mineru.types import MiddleJson

for folder in map(pathlib.Path, sys.argv[1:]):
    middle = MiddleJson.from_json((folder / "middle_json.json").read_text(encoding="utf-8"))
    for name, fn in (("content_list.json", render_content_list),
                     ("content_list_v2.json", render_content_list_v2)):
        (folder / name).write_text(json.dumps(fn(middle), ensure_ascii=False, indent=2), encoding="utf-8")
