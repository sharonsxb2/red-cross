"""Build an HTML contact sheet from filter-faces.py output.

Shows every face as a thumbnail: green border = kept, red border = dropped,
with scores and drop reason underneath. Filter by kept/dropped/reason and sort
by blur or brightness. Click a thumbnail to open the full-size image.

Usage:
    python make-review-faces.py --csv filter_results_cubes.csv --images cubes --out review_faces.html

Then open review_faces.html in your browser (double-click it).
Keep the HTML in the same folder as the 'cubes' folder (or pass paths that
work relative to where the HTML is saved).
"""
import argparse
import csv
import html
import os
from collections import Counter
from urllib.parse import quote


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="filter_results_cubes.csv")
    p.add_argument("--images", default="cubes")
    p.add_argument("--out", default="review_faces.html")
    args = p.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))

    # path from the HTML file to the images folder
    rel_dir = os.path.relpath(args.images, os.path.dirname(os.path.abspath(args.out)))
    rel_dir = rel_dir.replace(os.sep, "/")

    kept = sum(r["kept"] == "True" for r in rows)
    dropped = len(rows) - kept
    reasons = Counter()
    for r in rows:
        for reason in filter(None, r["drop_reason"].split(";")):
            reasons[reason] += 1

    # terminal summary
    print(f"Total faces: {len(rows)}")
    print(f"Kept:        {kept}")
    print(f"Dropped:     {dropped}")
    for reason, n in reasons.most_common():
        print(f"  {reason}: {n}")

    cards = []
    for r in rows:
        is_kept = r["kept"] == "True"
        src = f"{quote(rel_dir)}/{quote(r['face_id'])}.jpg"

        def num(key):
            try:
                return float(r[key])
            except (KeyError, ValueError):
                return -1

        cards.append(f"""
<div class="card {'kept' if is_kept else 'dropped'}"
     data-kept="{int(is_kept)}" data-reason="{html.escape(r['drop_reason'])}"
     data-blur="{num('blur_score')}" data-bright="{num('brightness_mean')}"
     data-id="{html.escape(r['face_id'])}">
  <a href="{src}" target="_blank"><img loading="lazy" src="{src}" alt="{html.escape(r['face_id'])}"></a>
  <div class="meta">
    <b>{html.escape(r['face_id'])}</b><br>
    {'KEPT' if is_kept else 'DROPPED: ' + html.escape(r['drop_reason'])}<br>
    blur {r.get('blur_score', '')} &middot; bright {r.get('brightness_mean', '')}<br>
    dark {r.get('pct_dark', '')} &middot; blown {r.get('pct_bright', '')}
  </div>
</div>""")

    reason_buttons = "".join(
        f'<button data-filter="reason:{html.escape(k)}">{html.escape(k)} ({v})</button>'
        for k, v in reasons.most_common()
    )

    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Face filter review</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 16px; background: #fafafa; color: #222; }}
  .bar {{ position: sticky; top: 0; background: #fafafa; padding: 8px 0; z-index: 5;
          border-bottom: 1px solid #ddd; margin-bottom: 12px; }}
  button, select {{ padding: 6px 10px; margin: 2px; cursor: pointer; }}
  button.active {{ background: #222; color: #fff; }}
  #grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(var(--w, 260px), 1fr)); gap: 12px; }}
  .card {{ background: #fff; border: 4px solid; border-radius: 6px; overflow: hidden; }}
  .card.kept {{ border-color: #2e9e4f; }}
  .card.dropped {{ border-color: #d33; }}
  .card img {{ width: 100%; display: block; aspect-ratio: 1 / 1; object-fit: cover; background: #ddd; }}
  .meta {{ font-size: 12px; padding: 6px 8px; line-height: 1.4; word-break: break-all; }}
  .kept .meta {{ background: #eaf7ee; }}
  .dropped .meta {{ background: #fdeaea; }}
</style></head>
<body>
<h2>Face filter review</h2>
<div class="bar">
  <b>{len(rows)}</b> faces &middot; <span style="color:#2e9e4f"><b>{kept}</b> kept</span>
  &middot; <span style="color:#d33"><b>{dropped}</b> dropped</span>
  <br>
  <button class="active" data-filter="all">All</button>
  <button data-filter="kept">Kept</button>
  <button data-filter="dropped">Dropped</button>
  {reason_buttons}
  &nbsp; Sort:
  <select id="sort">
    <option value="id">Name</option>
    <option value="blur-asc">Blur score (blurriest first)</option>
    <option value="blur-desc">Blur score (sharpest first)</option>
    <option value="bright-asc">Brightness (darkest first)</option>
    <option value="bright-desc">Brightness (brightest first)</option>
  </select>
  &nbsp; Size: <input type="range" id="size" min="120" max="600" value="260">
  <span id="count"></span>
</div>
<div id="grid">{''.join(cards)}</div>
<script>
  const grid = document.getElementById('grid');
  const cards = [...grid.children];
  let current = 'all';

  function show() {{
    let n = 0;
    cards.forEach(c => {{
      let ok = current === 'all'
        || (current === 'kept' && c.dataset.kept === '1')
        || (current === 'dropped' && c.dataset.kept === '0')
        || (current.startsWith('reason:') && c.dataset.reason.split(';').includes(current.slice(7)));
      c.style.display = ok ? '' : 'none';
      if (ok) n++;
    }});
    document.getElementById('count').textContent = ' showing ' + n;
  }}

  document.querySelectorAll('button[data-filter]').forEach(b => b.onclick = () => {{
    document.querySelectorAll('button[data-filter]').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    current = b.dataset.filter;
    show();
  }});

  document.getElementById('sort').onchange = e => {{
    const [key, dir] = e.target.value.split('-');
    const sorted = [...cards].sort((a, b) => {{
      if (key === 'id') return a.dataset.id.localeCompare(b.dataset.id);
      const d = parseFloat(a.dataset[key]) - parseFloat(b.dataset[key]);
      return dir === 'asc' ? d : -d;
    }});
    sorted.forEach(c => grid.appendChild(c));
  }};

  document.getElementById('size').oninput = e =>
    grid.style.setProperty('--w', e.target.value + 'px');

  show();
</script>
</body></html>"""

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"Wrote {args.out}  (open it in your browser)")


if __name__ == "__main__":
    main()