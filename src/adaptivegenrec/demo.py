"""An offline exercise: the same three requests under two generation budgets."""

from .budget import summary, select
from .ranker import swappable


def main():
    # Synthetic scores and product IDs. Ranks mirror three observed outcomes.
    scores = [0.9, 0.6, 0.3, 0.1]
    folds = [0] * 4
    labels = ["保住", "补回", "误换", "无变化"]
    base = [19, 0, 11, 0]
    qwen = [19, 17, 0, 0]
    hot = [0, 0, 11, 0]
    print("教学样本 · 分数为模拟值，0 表示未进 Top 20")
    traditional = list(range(1, 21))
    generated = [31, 32, 33, 34, 35, 19] + list(range(36, 50))
    slots, _ = swappable(traditional, generated, {i: 10 for i in traditional})
    print("第 19 名也出现在生成候选中。可换出的原排名为", sorted(s + 1 for s in slots))
    for f in (0.25, 0.5, 1.0):
        mask, _ = select(scores, folds, f)
        r = summary(scores, folds, base, qwen, hot, f)
        print(
            f"\n预算 {f:.0%} · {r['calls']} 次调用 · {r['hits']} 次命中 · 随机期望 {r['random_hits']:.2f}"
        )
        for i, use in enumerate(mask):
            print(
                f"  {labels[i]}  分数 {scores[i]:.1f}  {'生成' if use else '热门'}补充  目标排名 {base[i]} → {qwen[i] if use else hot[i]}"
            )


if __name__ == "__main__":
    main()
