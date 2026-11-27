"""Four-source adaptive imputation over observational training pairs (Section 4)."""
import hashlib
import os
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn import config_context
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits


def cache_key(data, arrays, k, sigma):
    digest = hashlib.sha256(f"rq1-imputation-v2,K={k},bounds=5:20,sigma={sigma!r}".encode())
    for values in (data.rows, data.cols, arrays["users"], arrays["items"],
                   arrays["user_group"], arrays["item_group"]):
        digest.update(np.ascontiguousarray(values).view(np.uint8))
    return digest.hexdigest()


def private_columns(group):
    return slice(16 + 8 * group, 24 + 8 * group)


def widths(distances):
    n = distances.shape[1]
    if n < 3:
        return np.full(len(distances), n)
    knee = np.diff(distances, n=2, axis=1).argmax(axis=1) + 2
    return np.clip(knee, min(5, n), min(20, n))


def donor_geometry(search, candidates, k):
    # kneighbors(X=None) removes the querying training sample, including duplicate rows.
    count = min(k, len(candidates) - 1)
    if count == 0:
        return np.empty((1, 0), dtype=np.int32), np.zeros(1, dtype=int), np.ones(1)
    ds, ids = search.kneighbors(n_neighbors=count)
    width = widths(ds)
    keep = np.arange(count) < width[:, None]
    radius = ds[np.arange(len(ds)), width - 1].astype(np.float64)
    ratios = np.maximum(ds, 1e-12) / np.maximum(radius[:, None], 1e-12)
    inv_lid = -np.where(keep, np.log(ratios), 0).sum(axis=1) / width
    inv_lid = np.maximum(inv_lid, 0.)
    reliability = inv_lid / (1 + 1e-6 * inv_lid)
    return ids.astype(np.int32), width, reliability


def aggregate(distances, ids, geometry, vectors, sigma):
    neighbor_ids, donor_width, reliability = geometry
    result = np.empty((len(ids), vectors.shape[1]), dtype=np.float32)
    query_width = widths(distances)
    for k in np.unique(query_width):
        take = np.flatnonzero(query_width == k)
        near = ids[take, :k]
        ds = distances[take, :k].astype(np.float64)
        # Offset each query's IDs so a batched lookup only counts its own neighbors.
        offsets = np.arange(len(take), dtype=np.int64) * len(vectors)
        lookup = np.sort(near + offsets[:, None], axis=1).ravel()
        candidates = neighbor_ids[near] + offsets[:, None, None]
        pos = np.searchsorted(lookup, candidates).clip(max=len(lookup) - 1)
        valid = np.arange(neighbor_ids.shape[1]) < donor_width[near, None]
        snn = ((lookup[pos] == candidates) & valid).sum(axis=2) / k
        gaussian = np.exp(-(ds**2 - ds[:, :1]**2) / sigma**2)
        weights = gaussian * snn * reliability[near]
        # With zero joint support (including ties/singletons), retain distance information.
        empty = weights.sum(axis=1) == 0
        weights[empty] = gaussian[empty]
        weights /= weights.sum(axis=1, keepdims=True)
        result[take] = np.einsum("ij,ijk->ik", weights, vectors[near])
    return result


def rebuild(data, arrays, k, sigma, threads):
    users, items = arrays["users"], arrays["items"]
    ug, ig = arrays["user_group"], arrays["item_group"]
    order = np.lexsort((data.cols, data.rows))
    rows, cols = data.rows[order], data.cols[order]
    sources = 2 * ug[rows] + ig[cols]
    shared = np.concatenate((users[rows, :16], items[cols, :16]), axis=1)
    sums_u = np.zeros((len(users), 8), dtype=np.float64)
    sums_i = np.zeros((len(items), 8), dtype=np.float64)
    counts_u, counts_i = np.zeros(len(users), dtype=int), np.zeros(len(items), dtype=int)
    with config_context(working_memory=128), threadpool_limits(limits=threads):
        for source in range(4):
            gu, gi = divmod(source, 2)
            donors = np.flatnonzero(sources == source)
            targets = np.flatnonzero(sources != source)
            if not len(donors) or not len(targets):
                continue
            print(f"imputation source={source} donors={len(donors)} targets={len(targets)}", flush=True)
            candidate = shared[donors]
            count = min(k, len(donors))
            search = NearestNeighbors(algorithm="brute", metric="euclidean", n_jobs=1).fit(candidate)
            geometry = donor_geometry(search, candidate, count)
            vectors = np.concatenate((users[rows[donors], private_columns(gu)],
                                      items[cols[donors], private_columns(gi)]), axis=1)
            for start in range(0, len(targets), 1024):
                target = targets[start:start + 1024]
                ds, ids = search.kneighbors(shared[target], n_neighbors=count)
                estimate = aggregate(ds, ids, geometry, vectors, sigma)
                for entities, groups, donor_group, sums, counts, block in (
                    (rows[target], ug, gu, sums_u, counts_u, estimate[:, :8]),
                    (cols[target], ig, gi, sums_i, counts_i, estimate[:, 8:]),
                ):
                    missing = groups[entities] != donor_group
                    np.add.at(sums, entities[missing], block[missing])
                    np.add.at(counts, entities[missing], 1)
    def complete(original, groups, sums, counts):
        result = original.copy()
        for group in (0, 1):
            take = (groups == group) & (counts > 0)
            result[take, private_columns(1 - group)] = sums[take] / counts[take, None]
        return result
    return {"users": complete(users, ug, sums_u, counts_u), "items": complete(items, ig, sums_i, counts_i)}


def save_features(path, arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        name = temp.name
    try:
        np.savez_compressed(name, **arrays)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
