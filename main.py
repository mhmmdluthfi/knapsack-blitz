import os
import sys
from bisect import bisect_right


def solve_case(items, W):
    # items: list of (weight, value) with weight <= W and value > 0
    n = len(items)
    if n == 0 or W == 0:
        return 0
    sum_w = 0
    sum_v = 0
    for w, v in items:
        sum_w += w
        sum_v += v
    if sum_w <= W:
        return sum_v

    cap_cost = n * (W if W < sum_w else sum_w)
    val_cost = n * sum_v
    mitm_cost = (1 << (n // 2)) * 6 if n <= 36 else 1 << 62

    if mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return solve_mitm(items, W)
    if cap_cost <= val_cost:
        return solve_cap(items, W, sum_w)
    return solve_val(items, W, sum_v)


def solve_cap(items, W, sum_w):
    # Group by weight when there are far more items than distinct weights:
    # for weight w at most W // w copies can ever be taken, keep the best.
    if len(items) > 4 * W:
        by_w = {}
        for w, v in items:
            lst = by_w.get(w)
            if lst is None:
                by_w[w] = [v]
            else:
                lst.append(v)
        grouped = []
        for w, vs in by_w.items():
            k = W // w
            if len(vs) > k:
                vs.sort(reverse=True)
                del vs[k:]
            for v in vs:
                grouped.append((w, v))
        items = grouped
    cap = W if W < sum_w else sum_w
    dp = [0] * (cap + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v
                  for a, b in zip(dp[w:], dp)]
    return dp[cap]


def solve_val(items, W, sum_v):
    # Group by value: for value v at most sum_v // v copies matter,
    # keep the lightest ones.
    if len(items) > 64:
        by_v = {}
        for w, v in items:
            lst = by_v.get(v)
            if lst is None:
                by_v[v] = [w]
            else:
                lst.append(w)
        grouped = []
        for v, ws in by_v.items():
            k = sum_v // v
            if len(ws) > k:
                ws.sort()
                del ws[k:]
            for w in ws:
                grouped.append((w, v))
        if len(grouped) < len(items):
            items = grouped
    items.sort(key=lambda p: p[1])
    INF = 1 << 62
    dp = [INF] * (sum_v + 1)
    dp[0] = 0
    lim = 0
    for w, v in items:
        lim += v
        hi = lim if lim < sum_v else sum_v
        dp[v:hi + 1] = [a if a <= b + w else b + w
                        for a, b in zip(dp[v:hi + 1], dp)]
    for v in range(sum_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _subsets(items, W):
    subs = [(0, 0)]
    for w, v in items:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    return subs


def solve_mitm(items, W):
    n = len(items)
    half = n // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort()
    # Pareto frontier of the right half: weight ascending, value strictly
    # increasing, so each entry beats every lighter one.
    fw = []
    fv = []
    best_v = -1
    for w, v in right:
        if v > best_v:
            fw.append(w)
            fv.append(v)
            best_v = v
    ans = 0
    for w, v in left:
        i = bisect_right(fw, W - w) - 1
        total = v + fv[i]
        if total > ans:
            ans = total
    return ans


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = os.listdir(in_dir)
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        out_path = os.path.join("/output", name.rsplit(".", 1)[0] + ".out")
    else:
        data = sys.stdin.buffer.read()
        out_path = None

    nums = list(map(int, data.split()))
    if not nums:
        return
    t = nums[0]
    pos = 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        append = items.append
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= W and v > 0:
                append((w, v))
        out_lines.append(str(solve_case(items, W)))

    text = "\n".join(out_lines) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
