"""Draw the README's pass-rate figure from docs/data/test_visibility/pools.json.

    python scripts/visibility_figure.py --check     # fail if a figure differs from the data
    python scripts/visibility_figure.py --write

One bar per policy on the held-out split. The dark part counts repairs that were complete before the
agent first touched a test. The light part is the rest: finished afterwards, or the record cannot tell.
Together they are pass@1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/data/test_visibility/pools.json"
FIGURES = {lang: ROOT / f"docs/figures/pass_rates.{lang}.svg" for lang in ("zh", "en")}
ROWS = [("round1-student-base-eval", "Qwen2.5-Coder-1.5B", "Qwen2.5-Coder-1.5B"), ("round4-relabel", "+ SFT", "+ SFT"),
        ("round5-eval-grpo", "+ GRPO（第五轮）", "+ GRPO (round 5)"), ("round8-eval-grpo", "+ GRPO（第八轮）", "+ GRPO (round 8)"),
        ("round1-teacher-eval", "7B 教师，未训练", "7B teacher, untrained")]
TEXT = {"zh": ("留出集一次修复成功率（pass@1）", "接触测试之前就已修好", "接触测试之后才修好，或记录里无法判断",
               "4 个未参与训练的仓库，96 题。每题采样 8 次，1.5B 原模型 4 次，7B 教师 2 次。"),
        "en": ("Held-out pass@1", "repaired before touching any test", "repaired after that, or the record cannot tell",
               "96 tasks from 4 repositories unseen in training. 8 samples per task; 4 for the base model, 2 for the teacher.")}
SURFACE, INK, MUTED, GRID, DARK, LIGHT = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0", "#a9cdf6"


def rates(pool: dict) -> tuple[float, float]:
    """(repaired before contact, pass@1), each averaged over tasks, in percent."""
    tasks = pool["tasks"].values()
    return (100 * sum(c[2] / c[0] for c in tasks) / len(tasks), 100 * sum(c[1] / c[0] for c in tasks) / len(tasks))


def bar(x: float, y: float, width: float, height: float, color: str, rounded: bool) -> str:
    if not rounded or width < 4:
        return f'<rect x="{x:.1f}" y="{y}" width="{width:.1f}" height="{height}" fill="{color}"/>'
    right = x + width
    return (f'<path d="M{x:.1f} {y}H{right - 4:.1f}a4 4 0 0 1 4 4V{y + height - 4}a4 4 0 0 1 -4 4H{x:.1f}Z" fill="{color}"/>')


def figure(pools: dict, lang: str) -> str:
    title, before_label, after_label, note = TEXT[lang]
    left, scale, top, step, height = 206, 40.0, 92, 40, 22   # scale: pixels per percentage point
    total = top + step * len(ROWS) + 62
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{total}" viewBox="0 0 900 {total}" role="img" '
           f'aria-label="{title}" font-family="-apple-system, \'Segoe UI\', \'PingFang SC\', \'Microsoft YaHei\', \'Noto Sans CJK SC\', sans-serif" font-size="14">',
           f'<rect width="900" height="{total}" rx="10" fill="{SURFACE}"/>',
           f'<text x="24" y="34" font-size="17" font-weight="600" fill="{INK}">{title}</text>',
           f'<rect x="24" y="52" width="12" height="12" rx="2" fill="{DARK}"/><text x="42" y="63" fill="{MUTED}">{before_label}</text>',
           f'<rect x="300" y="52" width="12" height="12" rx="2" fill="{LIGHT}"/><text x="318" y="63" fill="{MUTED}">{after_label}</text>']
    bottom = top + step * len(ROWS)
    for tick in (0, 5, 10, 15):
        x = left + tick * scale
        out.append(f'<line x1="{x}" y1="{top - 6}" x2="{x}" y2="{bottom}" stroke="{GRID}"/>')
        out.append(f'<text x="{x}" y="{bottom + 18}" fill="{MUTED}" text-anchor="middle" font-size="12">{tick}%</text>')
    for i, (pool, zh, en) in enumerate(ROWS):
        early, passed = rates(pools[pool])
        y = top + step * i + (step - height) // 2 - 3
        middle = y + height / 2 + 5
        out.append(f'<text x="{left - 14}" y="{middle}" fill="{INK}" text-anchor="end">{zh if lang == "zh" else en}</text>')
        late = passed - early
        out.append(bar(left, y, early * scale, height, DARK, late * scale < 1))
        if late * scale >= 1:
            out.append(bar(left + early * scale + 2, y, late * scale - 2, height, LIGHT, True))
        if early * scale > 60:
            out.append(f'<text x="{left + 10}" y="{middle}" fill="#ffffff">{early:.2f}%</text>')
        out.append(f'<text x="{left + passed * scale + 10:.1f}" y="{middle}" fill="{INK}" font-weight="600" '
                   f'stroke="{SURFACE}" stroke-width="4" paint-order="stroke">{passed:.2f}%</text>')
    out.append(f'<text x="24" y="{total - 14}" fill="{MUTED}" font-size="12">{note}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    pools = json.loads(DATA.read_text(encoding="utf-8"))
    stale = [lang for lang, path in FIGURES.items() if not path.exists() or path.read_text(encoding="utf-8") != figure(pools, lang)]
    if args.write:
        for lang in stale:
            FIGURES[lang].write_text(figure(pools, lang), encoding="utf-8", newline="\n")
        print(f"wrote {len(stale)} file(s)")
        return 0
    for lang in stale:
        print(f"{FIGURES[lang].relative_to(ROOT)} differs from the data; run scripts/visibility_figure.py --write", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
