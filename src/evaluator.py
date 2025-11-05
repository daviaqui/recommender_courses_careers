def precision_at_k(recommended, ground_truth, k=5):
    rec_k = recommended[:k]
    hits = sum(1 for x in rec_k if x in ground_truth)
    return hits / k if k else 0.0

def recall_at_k(recommended, ground_truth, k=5):
    rec_k = recommended[:k]
    hits = sum(1 for x in rec_k if x in ground_truth)
    return hits / max(1, len(ground_truth))

def average_precision(recommended, ground_truth, k=10):
    ap, hits = 0.0, 0
    for i, item in enumerate(recommended[:k], start=1):
        if item in ground_truth:
            hits += 1
            ap += hits / i
    return ap / max(1, len(ground_truth))
