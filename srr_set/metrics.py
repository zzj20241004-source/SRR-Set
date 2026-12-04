"""Frozen legacy ranking/SD definitions. Orders are averaged equally by the trainer."""
import math
import numpy as np

def hit_at_k(ans, predicted, k):
    assert k >= 1
    for answer in ans:
        if answer in predicted[:k]:
            return 1
    return 0


def dcg_at_k(ans, method=1):
    if len(ans) == 0:
        return 0
    r = np.array(ans)
    if r.size:
        if method == 0:
            return r[0] + np.sum(r[1:] / np.log2(np.arange(2, r.size + 1)))
        elif method == 1:
            return np.sum(r / np.log2(np.arange(2, r.size + 2)))
        else:
            raise ValueError('method must be 0 or 1.')
    return 0.


def ndcg_at_k(ans, predicted, k, method=1):
    rel = [int(pred in ans) for pred in predicted[:k]]
    dcg = dcg_at_k(rel, method)
    ideal_relevance = [1] * min(len(ans), k)
    dcg_max = dcg_at_k(ideal_relevance, method)
    if not dcg_max:
        return 0.
    return dcg / dcg_max


def MRR(ans, predicted,k):
    if len(ans) == 0 or len(predicted) == 0:
        return 0
    idxList = []
    for answer in ans:
        if answer not in predicted:
            firstIdx = 1000000000
        else:
            firstIdx = predicted.index(answer)
        idxList.append(firstIdx)
    idxList.sort()
    if not idxList or idxList[0] >= k:
        return 0
    # print(idxList)
    return 1/(idxList[0] + 1)


def SD(li, predicted, k, api_tag, dataset_name='unknown'):
    #li表示查询API的ID列表
    #predicted表示推荐列表中API的ID
    #k表示只关注predicted中前k个推荐

    cur = 0     #计数器变量
    compared = len(li) * min(k, len(predicted))
    if compared == 0:
        return 0.0
    for v1 in li:
        if v1 not in api_tag:
            raise KeyError("Dataset '{}': query API ID {} is missing from api_tag".format(dataset_name, v1))
        for v2 in predicted[:k]:
            if v2 not in api_tag:
                raise KeyError("Dataset '{}': candidate API ID {} is missing from api_tag".format(dataset_name, v2))
            if api_tag[v1] == api_tag[v2]:
                cur += 1
    return cur / compared


def argsort_metrics_at_ks(ans, candidate_ids, scores, ks, query_api_ids,
                          api_tag, dataset_name='unknown',
                          return_ranking=False):
    """Compute several cutoffs from one stable full-candidate ranking.

    This is the recommendation-list-length sensitivity counterpart of
    :func:`argsort_metrics`. Candidate scores are sorted exactly once, so all
    cutoffs share an identical representative ranking and tie policy.
    """
    cutoffs = sorted(set(int(value) for value in ks))
    if not cutoffs or cutoffs[0] < 1:
        raise ValueError('ks must contain positive integers')
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    scores = np.asarray(scores)
    if candidate_ids.ndim != 1 or scores.ndim != 1:
        raise ValueError('candidate_ids and scores must be one-dimensional')
    if candidate_ids.shape != scores.shape:
        raise ValueError('candidate_ids and scores must have the same shape')
    if not np.isfinite(scores).all():
        raise ValueError('argsort metrics require finite eligible scores')

    order = np.argsort(-scores, kind='stable')
    ranked = candidate_ids[order].tolist()
    sorted_scores = scores[order]
    if len(sorted_scores):
        _, counts = np.unique(sorted_scores, return_counts=True)
        score_tied_query = bool(np.any(counts > 1))
    else:
        score_tied_query = False

    result = {}
    for k in cutoffs:
        boundary_tie_size = 0
        if len(sorted_scores) > k and sorted_scores[k - 1] == sorted_scores[k]:
            boundary = sorted_scores[k - 1]
            boundary_tie_size = int(np.count_nonzero(
                sorted_scores == boundary))
        result[k] = {
            'HIT@{}'.format(k): float(hit_at_k(ans, ranked, k)),
            'NDCG@{}'.format(k): float(ndcg_at_k(ans, ranked, k)),
            'MRR@{}'.format(k): float(MRR(ans, ranked, k)),
            'SD@{}'.format(k): float(
                SD(query_api_ids, ranked, k, api_tag, dataset_name)),
            'score_tied_query': float(score_tied_query),
            'top{}_boundary_tie'.format(k): float(boundary_tie_size > 0),
            'top{}_boundary_tie_size'.format(k): float(boundary_tie_size),
        }
    if return_ranking:
        return result, ranked, sorted_scores
    return result
