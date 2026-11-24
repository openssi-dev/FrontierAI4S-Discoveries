"""Agreement of two ranking files on their common queries.

compare_rankings.py A/rankings.jsonl B/rankings.jsonl

Prints the number of common queries, and for how many of them the top candidate, the ordered top five
and the complete ranking are identical; for the differing ones the median first differing rank (1-based)
and the pools they belong to are not known here (rankings carry no pool id) - only counts are reported.
"""
import json
import statistics
import sys


def load(path):
    out = {}
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            key = next(k for k in ('query_id', 'identifier', 'id') if k in row)
            ranking = next(v for k, v in row.items() if isinstance(v, list))
            out[row[key]] = ranking
    return out


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    common = [q for q in a if q in b]
    top1 = sum(a[q][:1] == b[q][:1] for q in common)
    top5 = sum(a[q][:5] == b[q][:5] for q in common)
    full = sum(a[q] == b[q] for q in common)
    first = []
    for q in common:
        if a[q] != b[q]:
            first.append(next((i + 1 for i, (x, y) in enumerate(zip(a[q], b[q])) if x != y), min(len(a[q]), len(b[q])) + 1))
    print(json.dumps({'a': len(a), 'b': len(b), 'common': len(common), 'same_top1': top1, 'same_top5': top5,
                      'same_ranking': full, 'differing': len(first),
                      'first_difference_min': min(first) if first else None,
                      'first_difference_median': statistics.median(first) if first else None,
                      'top5_differing_queries': [q for q in common if a[q][:5] != b[q][:5]][:40]}))


if __name__ == '__main__':
    main()
