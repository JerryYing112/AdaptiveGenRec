"""Render bilingual README figures from aggregate reports. Python 3.10+, no dependencies.

Attribution compares two final top-20 hit indicators per test request. Group
by whether the target was in the initial SID + ItemCF list. Within each
group count (adaptive, popularity) = (1, 0), (0, 1), and equal outcomes.
Only aggregate counts are distributed.
"""
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
TEST = json.loads((ROOT / "reports/routing.json").read_text())["test"]
ATTR = json.loads((ROOT / "reports/attribution.json").read_text())
CURVE = TEST["curve"]
MAIN = next(r for r in CURVE if r["budget"] == ATTR["budget"])
N = TEST["queries"]
INK, MUTED, GRID = "#142D45", "#465E73", "#D9E3EA"
BLUE, RED, SLATE = "#2166AC", "#B2182B", "#586D80"
LIGHT, WASH = "#EBF4FC", "#F4F7F9"


class SVG:
    def __init__(self, title, height):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
            f'viewBox="0 0 1120 {height}" role="img">',
            f"<title>{escape(title)}</title>",
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Arial, Helvetica, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
        ]

    def text(self, x, y, s, size=20, color=INK, anchor="middle", bold=False):
        self.lines.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
        )

    def rect(self, x, y, w, h, fill, stroke="none", radius=0):
        self.lines.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
        )

    def dot(self, x, y, r, color, fill):
        self.lines.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{fill}" '
                          f'stroke="{color}" stroke-width="2.7"/>')

    def line(self, pts, color=SLATE, width=2, dash=None, arrow=False):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in pts)
        self.lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                          f'stroke-width="{width}" stroke-linejoin="round"{attr}/>')
        if arrow:
            (u, v), (x, y) = pts[-2:]
            a, b = (x > u) - (x < u), (y > v) - (y < v)
            left, top = x - 10*a, y - 10*b
            self.lines.append(f'<polygon fill="{color}" points="{x},{y} '
                              f'{left-5*b},{top+5*a} {left+5*b},{top-5*a}"/>')

    def save(self, name, lang):
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / f"{name}-{lang}.svg").write_text(
            "\n".join(self.lines + ["</g>", "</svg>", ""]), encoding="utf-8"
        )


def framework(lang):
    def t(en, zh):
        return zh if lang == "zh" else en

    s = SVG(t("Retrieval, routing and candidate replacement", "基础召回、请求路由与候选替换"), 480)
    for i, heading in enumerate([t("Base retrieval", "基础召回"), t("Request routing", "请求级路由"),
                                 t("List refinement", "商品级重排")]):
        x = 32 + i*372
        s.text(x, 42, "abc"[i], 25, BLUE, "start", True)
        s.text(x+32, 42, heading, 24, INK, "start", True)
        s.line([(x, 59), (x+310, 59)], GRID, 1.6)

    def block(x, y, w, h, title, note="", focus=False):
        s.rect(x, y, w, h, LIGHT if focus else WASH, BLUE if focus else "#B6C8D6", 6)
        cy = y + h/2
        s.text(x+w/2, cy-4 if note else cy+7, title, 21, BLUE if focus else INK, bold=True)
        if note:
            s.text(x+w/2, cy+22, note, 18, MUTED)

    def arrow(*points):
        s.line(points, arrow=True)

    block(32, 86, 310, 70, t("Interaction history", "用户交互历史"), t("Observed items", "预测时点可见的商品"))
    for x, title, sub in [(32, "SID", t("Prefix index", "前缀索引")),
                          (196, "ItemCF", t("Co-occurrence", "商品共现"))]:
        block(x, 208, 146, 76, title, sub)
        arrow((187, 156), (187, 181), (x+73, 181), (x+73, 208))
        s.line([(x+73, 284), (x+73, 308), (187, 308)])
    arrow((187, 308), (187, 334))
    block(32, 334, 310, 74, t("Rank fusion", "倒数排名融合"),
          t("RRF  ·  base top 20", "RRF  ·  基础列表 Top 20"))

    block(404, 86, 310, 88, t("Net gain estimate", "预期净收益估计"),
          t("P(gain) − P(loss)", "新增概率 − 损失概率"), True)
    arrow((342, 112), (404, 112))
    arrow((342, 371), (370, 371), (370, 150), (404, 150))
    s.line([(430, 174), (430, 345)])
    for y in (239, 345):
        arrow((430, y), (462, y))
        arrow((714, y), (744, y))
    block(462, 196, 252, 86, t("Qwen2.5 + LoRA", "Qwen2.5 + LoRA"),
          t("Trie  ·  beam width 32", "前缀树  ·  束宽 32"), True)
    block(462, 302, 252, 86, t("Popularity", "热门商品补充"),
          t("Remaining requests", "其余请求"))
    block(776, 86, 310, 88, t("Protected items", "候选保护"),
          t("Top 10, long tail, overlap", "前 10 位、长尾与共同候选"))
    arrow((931, 174), (931, 221))
    block(776, 221, 310, 96, t("Dynamic replacement", "动态替换"),
          t("Maximize score gain", "最大化累计得分增量"), True)
    arrow((931, 317), (931, 365))
    s.rect(776, 365, 310, 68, INK, radius=6)
    s.text(931, 407, t("Final top 20", "最终推荐 Top 20"), 23, "white", bold=True)
    arrow((187, 408), (187, 446), (744, 446), (744, 127), (776, 127))
    s.text(470, 436, t("Base list", "基础候选列表"), 18, MUTED)
    s.save("framework", lang)


def budget(lang):
    def t(en, zh):
        return zh if lang == "zh" else en

    s = SVG(t("Hit rate by generation budget", "生成预算与命中率"), 506)
    s.text(34, 43, "HR@20 (%)", 23, INK, "start", True)
    s.text(1080, 43, f"Industrial   /   n = {N:,}", 19, MUTED, "end")
    left, right = 105, 1050
    x = lambda b: left + (right-left)*b
    y = lambda pct: 422 - (pct-18.1)*700
    mid = x(MAIN["budget"])
    s.rect(mid-22, 72, 44, 350, LIGHT)
    for i in range(6):
        v = 18.1 + i/10
        s.line([(left, y(v)), (right, y(v))], GRID if i else SLATE, 1.4)
        s.text(86, y(v)+7, f"{v:.1f}", 20, MUTED, "end")
    for r in CURVE:
        pos = x(r["budget"])
        s.line([(pos, 422), (pos, 428)], SLATE, 1.6)
        s.text(pos, 453, f"{r['budget']:.0%}", 20, BLUE if pos == mid else MUTED, bold=pos == mid)
    s.text(578, 490, t("Share of requests assigned to Qwen", "分配给 Qwen 的请求比例"), 21, INK)
    for key, color, label, lx in [
        ("random_hits", SLATE, t("Random (expected)", "随机分配（期望）"), 533),
        ("hits", BLUE, t("Adaptive", "自适应路由"), 330),
    ]:
        random = key == "random_hits"
        pts = [(x(r["budget"]), y(100*r[key]/N)) for r in CURVE]
        dash = "10 7" if random else None
        s.line([(lx,36), (lx+48,36)], color, 3.5, dash)
        s.text(lx+58, 43, label, 19, INK, "start")
        s.line(pts, color, 3.5, dash)
        for px, py in pts + [(lx+24, 36)]:
            if random:
                s.rect(px-6, py-6, 12, 12, "white", color)
            else:
                s.dot(px, py, 3 if px in (left, right) else 5, color, color)
    hi = y(100*MAIN["hits"]/N)
    lo = y(100*MAIN["random_hits"]/N)
    s.line([(mid, hi+12), (mid, lo-12)], BLUE, 2.3)
    for pos in (hi+12, lo-12):
        s.line([(mid-6, pos), (mid+6, pos)], BLUE, 2.3)
    s.rect(mid-47, hi-43, 94, 27, "white")
    s.rect(mid+30, (lo+hi)/2+5, 193, 29, "white")
    s.text(mid, hi-21, f"{MAIN['hits']/N:.2%}", 22, BLUE, bold=True)
    s.text(mid, lo+36, f"{MAIN['random_hits']/N:.2%}", 21, SLATE, bold=True)
    s.text(mid+35, (lo+hi)/2-4, t("Primary comparison", "主实验"), 18, MUTED, "start")
    s.text(mid+35, (lo+hi)/2+25, f"+{MAIN['delta_pp']:.3f}"+t(" pp", " 个百分点"), 22, BLUE, "start", True)
    s.save("budget", lang)


def attribution(lang):
    def t(en, zh):
        return zh if lang == "zh" else en

    s = SVG(t("Paired changes in top-20 hits", "Top 20 命中变化归因"), 376)
    groups = [ATTR["base_hit"], ATTR["base_miss"]]
    total = {key: sum(r[key] for r in groups) for key in groups[0]}
    assert sum(total.values()) == N and sum(groups[0].values()) == TEST["base_hits"]
    assert total["gained"]-total["lost"] == MAIN["hits"]-CURVE[0]["hits"]
    s.text(32, 42, t("Target in base top 20", "目标在基础列表中的状态"), 21, INK, "start", True)
    s.text(441, 42, t("Lost hits", "损失命中"), 21, RED, bold=True)
    s.text(786, 42, t("Gained hits", "新增命中"), 21, BLUE, bold=True)
    s.text(1049, 42, t("Net", "净增"), 21, INK, bold=True)
    s.line([(32, 61), (1088, 61)], GRID, 1.6)
    s.rect(16, 241, 1088, 88, WASH)
    origin, unit = 589, 9.7
    for tick in range(-20, 31, 10):
        xx = origin + tick*unit
        s.line([(xx, 73), (xx, 330)], SLATE if tick == 0 else GRID, 1.7 if tick == 0 else 1.3)
        s.text(xx, 355, str(tick).replace("-", "−"), 18, MUTED)
    s.line([(999, 73), (999, 330)], GRID, 1.5)
    for i, (label, row) in enumerate(zip(
        [t("Present", "已命中"), t("Absent", "未命中"), t("All requests", "全部请求")],
        [*groups, total],
    )):
        yy = 113 + i*86
        gain, loss = row["gained"], row["lost"]
        net = gain-loss
        if i < 2:
            assert net == MAIN[("retained_net_vs_hot", "recovered_net_vs_hot")[i]]
        s.text(32, yy-2, label, 22, INK, "start", True)
        s.text(32, yy+23, f"n = {sum(row.values()):,}", 18, MUTED, "start")
        for sign, count, color, anchor in [(-1,loss,RED,"end"), (1,gain,BLUE,"start")]:
            xx = origin + sign*unit*count
            s.rect(min(origin,xx), yy-16, unit*count, 32, color)
            s.rect(xx+4 if sign > 0 else xx-52, yy-15, 48, 30, WASH if i == 2 else "white")
            s.text(xx+sign*10, yy+7, ("+" if sign>0 else "−")+str(count), 22, color, anchor, True)
        s.text(1049, yy+8, f"{net:+d}", 25, INK, bold=True)
    s.save("attribution", lang)


if __name__ == "__main__":
    for language in ("en", "zh"):
        framework(language)
        budget(language)
        attribution(language)
