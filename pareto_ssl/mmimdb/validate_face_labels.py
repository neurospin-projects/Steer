"""
Generate an HTML validation page for face_labels_vlm.json.

Shows a random sample of posters per category so you can visually
spot where the model goes wrong.

Output: validation_faces.html  — open in any browser
"""

import json
import base64
import random
import argparse
import collections
from pathlib import Path

BASE       = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")
CATEGORIES = {0: "no_face", 1: "solo", 2: "duo", 3: "group", 4: "crowd"}
COLORS     = {0: "#6c757d", 1: "#0d6efd", 2: "#198754", 3: "#fd7e14", 4: "#dc3545"}


def img_to_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def build_html(labels: dict, dataset_dir: Path, n_per_cat: int) -> str:
    # Group by category
    by_cat: dict[int, list] = collections.defaultdict(list)
    for movie_id, v in labels.items():
        cat = v.get("category", -1)
        if cat in CATEGORIES:
            by_cat[cat].append((movie_id, v))

    sections = []
    for cat in sorted(CATEGORIES):
        entries = by_cat[cat]
        random.shuffle(entries)
        sample  = entries[:n_per_cat]
        label   = CATEGORIES[cat]
        color   = COLORS[cat]
        total   = len(entries)

        cards = []
        for movie_id, v in sample:
            img_path = dataset_dir / f"{movie_id}.jpeg"
            if not img_path.exists():
                continue
            b64     = img_to_b64(img_path)
            conf    = v.get("confidence", -1)
            clean   = v.get("is_clean", False)
            raw     = v.get("raw_response", "")
            border  = "#198754" if clean else "#fd7e14"
            conf_str = f"{conf}%" if conf >= 0 else "n/a"

            cards.append(f"""
            <div style="display:inline-block;margin:6px;vertical-align:top;
                        border:2px solid {border};border-radius:6px;
                        background:#1e1e1e;width:140px;">
              <img src="data:image/jpeg;base64,{b64}"
                   style="width:140px;height:200px;object-fit:cover;
                          border-radius:4px 4px 0 0;display:block;">
              <div style="padding:4px 6px;font-size:11px;color:#ccc;">
                <b style="color:#fff">{movie_id}</b><br>
                conf: <b style="color:{'#5cb85c' if conf>=70 else '#f0ad4e' if conf>=40 else '#d9534f'}">{conf_str}</b>
                &nbsp;{'✓' if clean else '<span style="color:#fd7e14">~</span>'}
                <div style="font-size:10px;color:#888;margin-top:2px;
                            white-space:nowrap;overflow:hidden;text-overflow:ellipsis"
                     title="{raw}">{raw}</div>
              </div>
            </div>""")

        sections.append(f"""
        <div style="margin-bottom:40px">
          <h2 style="color:{color};border-bottom:2px solid {color};padding-bottom:6px">
            Category {cat} — {label.upper()}
            <span style="font-size:14px;color:#888;font-weight:normal">
              &nbsp;{total} total &nbsp;|&nbsp; showing {len(sample)}
            </span>
          </h2>
          {''.join(cards) if cards else '<p style="color:#888">no images found</p>'}
        </div>""")

    # confidence histogram data
    conf_by_cat = {c: [] for c in CATEGORIES}
    for v in labels.values():
        c = v.get("category", -1)
        conf = v.get("confidence", -1)
        if c in CATEGORIES and conf >= 0:
            conf_by_cat[c].append(conf)
    conf_summary = ""
    for c in sorted(CATEGORIES):
        confs = conf_by_cat[c]
        if confs:
            avg = sum(confs) / len(confs)
            low = sum(1 for x in confs if x < 50)
            conf_summary += (
                f"<tr><td style='color:{COLORS[c]}'>{c} — {CATEGORIES[c]}</td>"
                f"<td>{len(confs)}</td>"
                f"<td>{avg:.1f}%</td>"
                f"<td style='color:{'#d9534f' if low/len(confs)>0.2 else '#5cb85c'}'>"
                f"{low} ({100*low/len(confs):.0f}%)</td></tr>"
            )

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Face Label Validation</title>
  <style>
    body {{ background:#121212; color:#eee; font-family:sans-serif; padding:20px; }}
    h1   {{ color:#fff; }}
    table {{ border-collapse:collapse; margin-bottom:30px; }}
    td,th {{ padding:8px 16px; border:1px solid #333; }}
    th {{ background:#2a2a2a; }}
  </style>
</head>
<body>
  <h1>Face Label Validation — {len(labels)} posters</h1>

  <h2 style="color:#aaa">Confidence summary</h2>
  <table>
    <tr><th>Category</th><th>Count</th><th>Avg confidence</th><th>Low confidence (&lt;50%)</th></tr>
    {conf_summary}
  </table>

  {''.join(sections)}
</body>
</html>"""
    return html


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels",      default=str(BASE / "face_labels_vlm.json"))
    parser.add_argument("--dataset_dir", default=str(BASE / "dataset"))
    parser.add_argument("--output",      default=str(BASE / "validation_faces.html"))
    parser.add_argument("--n",           type=int, default=30,
                        help="Number of images to show per category")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    with open(args.labels) as f:
        labels = json.load(f)

    html = build_html(labels, Path(args.dataset_dir), args.n)

    with open(args.output, "w") as f:
        f.write(html)

    print(f"Saved → {args.output}")
    print(f"Open with:  firefox {args.output}  or  xdg-open {args.output}")


if __name__ == "__main__":
    main()
