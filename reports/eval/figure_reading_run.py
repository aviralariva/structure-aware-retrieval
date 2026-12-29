"""Figure-reading test: each question with the image only, on local Inkling (no OpenRouter).
sizes: orig = the file the agent sends first; 768 = the agent's downscaled retry; hires = the PDF region rendered at 3x.
python run.py orig 768      (all questions)    python run.py hires ID.q ...  (listed questions only)"""
import base64, io, json, os, sys, time
from pathlib import Path
import yaml
os.environ.pop("SAR_BACKEND", None)
ROOT = Path(__file__).resolve().parents[2]; os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from sar.config import settings
from sar.agent.streaming import stream_call, Live
from PIL import Image
OUT = Path(__file__).parent / "answers.jsonl"
SYS = ("You read one image from a research paper and answer a question about it. Use only what the image shows. "
       "If the image does not show the answer, say so plainly instead of guessing. Answer in 1-3 sentences.")
cfg = yaml.safe_load(open("eval/figure_reading.yaml"))
assets = {json.loads(l)["asset_id"]: json.loads(l) for l in open("data/store/records/assets.jsonl")}
llm = ChatOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, model="thinkingmachines/inkling-2-mini",
                 max_tokens=1500, timeout=900)
live = Live(str(Path(__file__).parent / "live.log"))


def b64(img, size):
    if size == "orig":
        return base64.b64encode(Path(img["path"]).read_bytes()).decode(), Image.open(img["path"]).size
    if size == "768":
        im = Image.open(img["path"]).convert("RGB"); im.thumbnail((768, 768))
    else:  # hires: render the asset's region from the PDF at 3x (216 dpi)
        import fitz
        a = next(v for k, v in assets.items() if v["doc_id"] == img["asset"].split(":")[0]
                 and v.get("image_path") and img["path"].endswith(v["image_path"]))
        doc = fitz.open(img["pdf"]); pg = doc[int(a["page_idx"])]
        bb = a["bbox_body"]; x0, y0, x1, y1 = json.loads(bb) if isinstance(bb, str) else bb; W, H = pg.rect.width, pg.rect.height
        pad = 4
        clip = fitz.Rect(x0 * W - pad, y0 * H - pad, x1 * W + pad, y1 * H + pad)
        z = max(3.0, 1400 / max(clip.width, clip.height))   # long side at least 1400 px
        pix = pg.get_pixmap(matrix=fitz.Matrix(z, z), clip=clip)
        im = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode(), im.size


sizes = [a for a in sys.argv[1:] if a in ("orig", "768", "hires")]
only = {a for a in sys.argv[1:] if "." in a}
for img in cfg["images"]:
    for i, q in enumerate(img["questions"], 1):
        qid = f"{img['id']}.{i}"
        if only and qid not in only:
            continue
        for size in sizes:
            data, wh = b64(img, size)
            msg = [SystemMessage(SYS), HumanMessage(content=[{"type": "text", "text": f"Question: {q['q']}"},
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}])]
            t0 = time.time()
            try:
                a = stream_call(llm, msg, step=f"fig-{qid}-{size}", live=live, think_tokens=4000, first_s=600,
                                gap_s=120, extra={"reasoning_effort": "medium"})
                ans, md = a.content, a.response_metadata
            except Exception as ex:  # noqa: BLE001
                ans, md = f"ERROR {type(ex).__name__}: {str(ex)[:200]}", {}
            rec = {"qid": qid, "size": size, "px": list(wh), "q": q["q"], "truth": q["truth"], "answer": ans,
                   "seconds": round(time.time() - t0, 1), "thinking_chars": md.get("thinking_chars"),
                   "finish": md.get("finish")}
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(qid, size, wh, rec["seconds"], "s |", ans.replace("\n", " ")[:160], flush=True)
