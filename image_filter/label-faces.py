"""Build a keyboard-driven labeling page for the faces listed in labels_full.csv.

Shows one face at a time. Press 1 = usable, 0 = unusable, then it moves on.
The filter's decision is hidden while you label (press H to peek) so it can't
bias you. Progress is saved in your browser automatically, and the Download
button writes labels_full.csv (face_id,keep,reason) for plot-scores.py.

Usage:
    python label-faces.py --labels labels_full.csv --results filter_results_new_cubes.csv --images <faces folder> --out label_page.html
Then open label_page.html in your browser.

Keep the HTML where the relative path to the images folder works (same
folder as the images folder, or a parent of it).
"""
import argparse
import csv
import json
import os
import random

p = argparse.ArgumentParser()
p.add_argument("--labels", default="labels_full.csv")
p.add_argument("--results", required=True)
p.add_argument("--images", required=True)
p.add_argument("--out", default="label_page.html")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

with open(args.labels, newline="") as f:
    labels = list(csv.DictReader(f))
with open(args.results, newline="") as f:
    res = {r["face_id"]: r for r in csv.DictReader(f)}

faces = []
for r in labels:
    fid = r["face_id"]
    s = res.get(fid, {})
    faces.append({
        "id": fid,
        "keep": (r.get("keep") or "").strip(),
        "reason": r.get("reason") or "",
        "kept": s.get("kept", ""),
        "drop": s.get("drop_reason", ""),
        "blur": s.get("blur_score", ""),
        "bright": s.get("brightness_mean", ""),
        "dark": s.get("pct_dark", ""),
        "blown": s.get("pct_bright", ""),
        "contrast": s.get("contrast", ""),
    })

random.Random(args.seed).shuffle(faces)  # blind order, not grouped by filter outcome

rel_dir = os.path.relpath(args.images, os.path.dirname(os.path.abspath(args.out))).replace(os.sep, "/")

page = """<!doctype html><html><head><meta charset="utf-8"><title>Label faces</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#fafafa;color:#222}
.top{padding:10px 16px;border-bottom:1px solid #ddd;position:sticky;top:0;background:#fafafa}
.wrap{display:flex;gap:20px;padding:16px;align-items:flex-start}
#img{height:80vh;max-width:70vw;object-fit:contain;background:#ddd;border:6px solid #ccc}
#img.u1{border-color:#2e9e4f}#img.u0{border-color:#d33}
button{padding:10px 16px;margin:3px;font-size:15px;cursor:pointer}
.b1{background:#2e9e4f;color:#fff;border:0}.b0{background:#d33;color:#fff;border:0}
#info{font-size:13px;line-height:1.6}
input{width:260px;padding:6px}
</style></head><body>
<div class="top"><b id="prog"></b>
 &nbsp; <button id="dl">Download labels_full.csv</button>
 &nbsp; <span style="font-size:13px">Keys: <b>1</b> usable, <b>0</b> unusable, <b>&larr;/&rarr;</b> move, <b>Backspace</b> clear, <b>H</b> show/hide filter info, <b>N</b> next unlabeled</span></div>
<div class="wrap"><img id="img" alt="">
<div><div id="id" style="font-weight:bold;margin-bottom:8px"></div>
<button class="b1" id="b1">1 &nbsp;Usable</button>
<button class="b0" id="b0">0 &nbsp;Unusable</button><br>
<div style="font-size:13px;margin:8px 0">Label by image quality only (dark, blurry, overexposed).<br>No building in the face is still usable.</div>
<input id="note" placeholder="optional note (e.g. dark canopy, detail visible)">
<div id="info" style="display:none;margin-top:12px"></div></div></div>
<script>
const FACES = __FACES__;
const DIR = "__DIR__";
const KEY = "labels:" + "__LABELS__";
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch(e) {}
FACES.forEach(f => { if (!(f.id in saved) && f.keep !== "") saved[f.id] = {keep: f.keep, reason: f.reason}; });
let i = 0, showInfo = false;
const $ = id => document.getElementById(id);
function persist(){ try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch(e) {} }
function done(){ return FACES.filter(f => saved[f.id] && saved[f.id].keep !== "").length; }
function render(){
  const f = FACES[i], s = saved[f.id] || {keep:"", reason:""};
  $("img").src = DIR + "/" + encodeURIComponent(f.id) + ".jpg";
  $("img").className = s.keep === "1" ? "u1" : s.keep === "0" ? "u0" : "";
  $("id").textContent = f.id + "  (" + (i+1) + " / " + FACES.length + ")";
  $("prog").textContent = "Labeled " + done() + " / " + FACES.length;
  $("note").value = s.reason || "";
  $("info").style.display = showInfo ? "block" : "none";
  $("info").innerHTML = "filter: <b>" + (f.kept === "True" ? "KEPT" : "DROPPED " + f.drop) + "</b><br>blur " + f.blur +
    " | bright " + f.bright + "<br>dark " + f.dark + " | blown " + f.blown + " | contrast " + f.contrast;
}
function setLabel(v){
  const f = FACES[i];
  saved[f.id] = {keep: v, reason: $("note").value};
  persist();
  if (v !== "" && i < FACES.length - 1) i++;
  render();
}
function go(d){ saved[FACES[i].id] = Object.assign({keep:""}, saved[FACES[i].id], {reason: $("note").value}); persist(); i = Math.max(0, Math.min(FACES.length-1, i+d)); render(); }
function nextUnlabeled(){ for (let k=1;k<=FACES.length;k++){ const j=(i+k)%FACES.length; const s=saved[FACES[j].id]; if(!s||s.keep===""){ i=j; break; } } render(); }
$("b1").onclick = () => setLabel("1");
$("b0").onclick = () => setLabel("0");
document.addEventListener("keydown", e => {
  if (e.target.id === "note") return;
  if (e.key === "1") setLabel("1");
  else if (e.key === "0") setLabel("0");
  else if (e.key === "ArrowRight") go(1);
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "Backspace") { e.preventDefault(); setLabel(""); }
  else if (e.key.toLowerCase() === "h") { showInfo = !showInfo; render(); }
  else if (e.key.toLowerCase() === "n") nextUnlabeled();
});
$("note").onchange = () => { const f = FACES[i]; saved[f.id] = Object.assign({keep:""}, saved[f.id], {reason: $("note").value}); persist(); };
$("dl").onclick = () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  let out = "face_id,keep,reason\\n";
  FACES.forEach(f => { const s = saved[f.id] || {keep:"", reason:""}; out += f.id + "," + s.keep + "," + q(s.reason || "") + "\\n"; });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([out], {type:"text/csv"}));
  a.download = "labels_full.csv"; a.click();
};
const firstOpen = FACES.findIndex(f => !(saved[f.id] && saved[f.id].keep !== ""));
i = firstOpen >= 0 ? firstOpen : 0;
render();
</script></body></html>"""

page = (page.replace("__FACES__", json.dumps(faces))
            .replace("__DIR__", rel_dir)
            .replace("__LABELS__", os.path.basename(args.labels)))
with open(args.out, "w", encoding="utf-8") as f:
    f.write(page)
print(f"Wrote {args.out} with {len(faces)} faces. Open it in your browser.")