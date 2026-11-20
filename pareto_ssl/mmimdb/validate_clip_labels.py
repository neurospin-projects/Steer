"""
Generate an HTML validation page for face_labels_clip.json.
Shows 50 random posters per category with their confidence score.
"""

import json
import base64
import random
import collections
from pathlib import Path

BASE        = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")
LABELS_FILE = BASE / "face_labels_clip.json"
DATASET_DIR = BASE / "dataset"
OUTPUT_FILE = BASE / "validation_clip.html"
N_PER_CAT       = 50
CONF_THRESHOLD  = 85.0
SEED            = 42

CATEGORIES = {
    0: ("no_person", "#6c757d", "No human faces visible"),
    1: ("single",    "#0d6efd", "Exactly one human face"),
    2: ("duo",       "#198754", "Exactly two human faces"),
    3: ("group",     "#fd7e14", "Three or more human faces"),
}


def img_to_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def conf_color(conf: float) -> str:
    if conf >= 70:  return "#5cb85c"
    if conf >= 50:  return "#f0ad4e"
    return "#d9534f"


def main():
    with open(LABELS_FILE) as f:
        labels: dict = json.load(f)

    random.seed(SEED)

    # Group by category
    by_cat: dict[int, list] = collections.defaultdict(list)
    for movie_id, v in labels.items():
        cat = v.get("category", -1)
        if cat in CATEGORIES:
            by_cat[cat].append((movie_id, v))

    # Global confidence stats
    all_confs = [v["confidence"] for v in labels.values() if v.get("confidence", -1) >= 0]
    low_conf  = sum(1 for c in all_confs if c < 50)

    # Build sections
    sections = []
    for cat, (name, color, description) in CATEGORIES.items():
        entries  = by_cat[cat]
        total    = len(entries)
        filtered = [(mid, v) for mid, v in entries if v.get("confidence", 0) >= CONF_THRESHOLD]
        random.shuffle(filtered)
        sample   = filtered[:N_PER_CAT]

        cards = []
        for movie_id, v in sample:
            img_path = DATASET_DIR / f"{movie_id}.jpeg"
            if not img_path.exists():
                continue

            b64   = img_to_b64(img_path)
            conf  = v.get("confidence", -1)
            split = v.get("split", "?")
            cc    = conf_color(conf)

            cards.append(f"""
            <div style="display:inline-block;margin:5px;vertical-align:top;
                        border:2px solid {color};border-radius:8px;
                        background:#1a1a1a;width:130px;overflow:hidden">
              <img src="data:image/jpeg;base64,{b64}"
                   style="width:130px;height:185px;object-fit:cover;display:block">
              <div style="padding:5px 6px;font-size:11px;color:#ccc">
                <span style="color:#aaa;font-size:10px">{movie_id}</span><br>
                conf: <b style="color:{cc}">{conf:.1f}%</b>
                <span style="color:#555;font-size:10px;float:right">{split}</span>
              </div>
            </div>""")

        # confidence distribution for this category
        cat_confs = [v["confidence"] for _, v in entries if v.get("confidence", -1) >= 0]
        avg_conf  = sum(cat_confs) / len(cat_confs) if cat_confs else 0
        low       = sum(1 for c in cat_confs if c < 50)
        high      = sum(1 for c in cat_confs if c >= 70)

        sections.append(f"""
      <div style="margin-bottom:50px">
        <div style="border-left:5px solid {color};padding-left:15px;margin-bottom:14px">
          <h2 style="color:{color};margin:0">
            Category {cat} &mdash; {name.upper()}
            <span style="font-size:13px;color:#666;font-weight:normal">
              &nbsp;{len(filtered):,} / {total:,} above {CONF_THRESHOLD:.0f}% confidence
            </span>
          </h2>
          <p style="color:#888;margin:4px 0 0 0">{description}</p>
        </div>

        <div style="display:flex;gap:20px;margin-bottom:16px;flex-wrap:wrap">
          <div style="background:#2a2a2a;border-radius:6px;padding:10px 18px;min-width:120px">
            <div style="color:#888;font-size:11px">TOTAL</div>
            <div style="color:#fff;font-size:22px;font-weight:bold">{total:,}</div>
          </div>
          <div style="background:#2a2a2a;border-radius:6px;padding:10px 18px;min-width:120px">
            <div style="color:#888;font-size:11px">AVG CONFIDENCE</div>
            <div style="color:{conf_color(avg_conf)};font-size:22px;font-weight:bold">{avg_conf:.1f}%</div>
          </div>
          <div style="background:#2a2a2a;border-radius:6px;padding:10px 18px;min-width:120px">
            <div style="color:#888;font-size:11px">HIGH CONF ≥70%</div>
            <div style="color:#5cb85c;font-size:22px;font-weight:bold">{high:,}</div>
          </div>
          <div style="background:#2a2a2a;border-radius:6px;padding:10px 18px;min-width:120px">
            <div style="color:#888;font-size:11px">LOW CONF &lt;50%</div>
            <div style="color:#d9534f;font-size:22px;font-weight:bold">{low:,}</div>
          </div>
        </div>

        {''.join(cards) if cards else '<p style="color:#555">no images found in dataset/</p>'}
      </div>""")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>CLIP Face Label Validation</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: #111;
      color: #eee;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      padding: 30px;
    }}
    h1 {{ color: #fff; margin-bottom: 6px; }}
    .subtitle {{ color: #666; margin-bottom: 30px; font-size: 14px; }}
    .global-stats {{
      display: flex; gap: 16px; flex-wrap: wrap;
      margin-bottom: 40px;
      padding: 20px;
      background: #1e1e1e;
      border-radius: 10px;
    }}
    .stat {{
      text-align: center;
      min-width: 110px;
    }}
    .stat-val {{ font-size: 28px; font-weight: bold; color: #fff; }}
    .stat-lbl {{ font-size: 11px; color: #666; margin-top: 2px; }}
  </style>
</head>
<body>
  <h1>CLIP Face Label Validation</h1>
  <p class="subtitle">
    Model: openai/clip-vit-large-patch14-336 &nbsp;|&nbsp;
    {len(labels):,} posters &nbsp;|&nbsp;
    {N_PER_CAT} samples per category
  </p>

  <div class="global-stats">
    {''.join(f"""
    <div class="stat">
      <div class="stat-val" style="color:{CATEGORIES[c][1]}">{len(by_cat[c]):,}</div>
      <div class="stat-lbl">{CATEGORIES[c][0].upper()}</div>
    </div>""" for c in sorted(CATEGORIES))}
    <div class="stat">
      <div class="stat-val">{sum(len(by_cat[c]) for c in CATEGORIES):,}</div>
      <div class="stat-lbl">TOTAL LABELED</div>
    </div>
    <div class="stat">
      <div class="stat-val" style="color:{conf_color(sum(all_confs)/len(all_confs) if all_confs else 0)}">
        {sum(all_confs)/len(all_confs):.1f}%
      </div>
      <div class="stat-lbl">AVG CONFIDENCE</div>
    </div>
    <div class="stat">
      <div class="stat-val" style="color:#d9534f">{low_conf:,}</div>
      <div class="stat-lbl">LOW CONF &lt;50%</div>
    </div>
  </div>

  {''.join(sections)}

</body>
</html>"""

    with open(OUTPUT_FILE, "w") as f:
        f.write(html)

    print(f"Saved → {OUTPUT_FILE}")
    print(f"Open:    xdg-open {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
