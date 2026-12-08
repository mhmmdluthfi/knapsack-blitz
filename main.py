import os
import sys
from bisect import bisect_right


def solve_case(items, W):
    # items: list of (weight, value) with weight <= W and value > 0
    # Zero-weight items are always taken; peel them off up front so the
    # solvers below only ever see positive weights.
    base = 0
    pos = []
    for w, v in items:
        if w == 0:
            base += v
        else:
            pos.append((w, v))
    items = pos
    n = len(items)
    if n == 0 or W == 0:
        return base
    sum_w = 0
    sum_v = 0
    for w, v in items:
        sum_w += w
        sum_v += v
    if sum_w <= W:
        return base + sum_v

    cap_cost = n * (W if W < sum_w else sum_w)
    val_cost = n * sum_v
    mitm_cost = (1 << (n // 2)) * 6 if n <= 36 else 1 << 62

    if mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return base + solve_mitm(items, W)
    if cap_cost <= val_cost:
        return base + solve_cap(items, W, sum_w)
    return base + solve_val(items, W, sum_v)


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


def _packed_subsets(items, shift, limit):
    # Feasible subsets as single packed ints (weight << shift) | value.
    # shift is the bit length of the total value, so no subset's value
    # ever carries into the weight bits and packed addition is exact.
    # A subset stays feasible iff its packed form is below
    # limit = (W + 1) << shift. Plain ints enumerate and sort far
    # faster than (weight, value) tuples.
    subs = [0]
    for w, v in items:
        pw = (w << shift) + v
        subs += [p + pw for p in subs if p + pw < limit]
    return subs


def solve_mitm(items, W):
    shift = sum(v for _, v in items).bit_length()
    mask = (1 << shift) - 1
    limit = (W + 1) << shift
    # Deal items heaviest-first alternately into the two halves: heavy
    # items are enumerated early in each half, so subsets that bust the
    # capacity are pruned sooner when W is tight, and the halves stay
    # balanced in total weight.
    by_weight = sorted(items, key=lambda p: -p[0])
    # Pareto frontier of the right half: packed sort is weight-major,
    # so scanning and keeping only strictly increasing values leaves
    # weight ascending with value strictly increasing.
    right = _packed_subsets(by_weight[1::2], shift, limit)
    right.sort()
    fw = []
    fv = []
    best_v = -1
    for p in right:
        v = p & mask
        if v > best_v:
            fw.append(p >> shift)
            fv.append(v)
            best_v = v
    max_right = fv[-1]
    # Seed the answer with a greedy density solution (a feasible lower
    # bound, usually at or near the optimum) so the bound below can
    # discard most left subsets without a bisect lookup.
    ans = max_right
    gw = 0
    gv = 0
    for w, v in sorted(items, key=lambda p: p[1] / p[0], reverse=True):
        if gw + w <= W:
            gw += w
            gv += v
    if gv > ans:
        ans = gv
    br = bisect_right
    for p in _packed_subsets(by_weight[0::2], shift, limit):
        v = p & mask
        # v + max_right is this subset's best possible total; if it
        # cannot beat the incumbent answer, skip the lookup entirely.
        if v + max_right > ans:
            total = v + fv[br(fw, W - (p >> shift)) - 1]
            if total > ans:
                ans = total
    return ans


def main():
    # The local scorer stands in for the /input and /output mounts via
    # env vars; on the real server they are absent and the mounts win.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(in_dir):
        names = os.listdir(in_dir)
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        out_path = os.path.join(out_dir, name.rsplit(".", 1)[0] + ".out")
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
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
