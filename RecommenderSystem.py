from collections import defaultdict
from datetime import datetime
import heapq
import json
import math
from operator import mul
import os
import random
import re


_EMPTY = "None"
_PRECOMPUTED_K = 20
_WORD_RE = re.compile(r"\b[a-z]+\b")
_STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "by", "with", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "should", "could",
    "may", "might", "must", "can", "that", "this", "it", "as", "from", "up",
    "about", "out", "if", "so", "than", "no", "not", "only", "own", "such",
    "too", "very", "just",
}


class Gallery:

    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []

    def __len__(self):
        return len(self.images)

    def __str__(self):
        return f"Gallery: {len(self.images)} imatges"


class RecommenderSystem:

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id
        self.vectors = {}
        if vectors_path and os.path.isfile(vectors_path):
            try:
                with open(vectors_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("vectors"), dict):
                    self.vectors = data["vectors"]
            except (OSError, json.JSONDecodeError):
                self.vectors = {}
        self._ids = []
        self._id_to_idx = {}
        self._unit_vectors = []
        self._centroids = []
        self._buckets = []
        self._knn = []
        self._prompts = {}
        self._word_to_idxs = {}
        self._ready = False

    @staticmethod
    def _extract_words(prompt: str) -> set:
        return {w for w in _WORD_RE.findall(prompt.lower()) if w not in _STOP_WORDS}

    def preprocess(self):
        self._prompts = {}
        if self.image_data is not None:
            for uuid in self.image_data.get_uuids():
                filename = self.image_data.get_filename(uuid)
                prompt = self.image_data.get_prompt(uuid)
                if filename and prompt is not None and prompt != _EMPTY:
                    stem = os.path.splitext(os.path.basename(filename))[0]
                    self._prompts[stem] = prompt

        self._ids = []
        self._id_to_idx = {}
        self._unit_vectors = []
        for vec_id, entry in self.vectors.items():
            if not isinstance(entry, dict):
                continue
            emb = entry.get("image_embedding")
            if not emb:
                continue
            norm = math.sqrt(sum(map(mul, emb, emb)))
            if norm == 0.0:
                continue
            inv = 1.0 / norm
            idx = len(self._ids)
            self._ids.append(vec_id)
            self._id_to_idx[vec_id] = idx
            self._unit_vectors.append(tuple(x * inv for x in emb))

        word_index = defaultdict(list)
        for stem, prompt in self._prompts.items():
            idx = self._id_to_idx.get(stem)
            if idx is not None:
                for word in self._extract_words(prompt):
                    word_index[word].append(idx)
        self._word_to_idxs = dict(word_index)

        n = len(self._unit_vectors)
        if n == 0:
            self._centroids = []
            self._buckets = []
            self._knn = []
            self._ready = True
            return

        unit_vecs = self._unit_vectors
        knn_k = min(_PRECOMPUTED_K, n - 1)

        if n <= 256:
            self._centroids = [unit_vecs[0]]
            self._buckets = [list(range(n))]
            self._knn = []
            for i in range(n):
                qv = unit_vecs[i]
                scored = [(sum(map(mul, qv, unit_vecs[j])), j) for j in range(n) if j != i]
                self._knn.append(heapq.nlargest(knn_k, scored))
            self._ready = True
            return

        dim = len(unit_vecs[0])
        num_clusters = min(200, max(16, int(math.sqrt(n) * 2)))
        n_probe = min(10, num_clusters)
        rng = random.Random(42)
        centroids = rng.sample(unit_vecs, num_clusters)

        counts = [0] * num_clusters
        sums = [[0.0] * dim for _ in range(num_clusters)]
        for uv in unit_vecs:
            best_c = 0
            best_sim = -2.0
            for c_idx, cv in enumerate(centroids):
                sim = sum(map(mul, uv, cv))
                if sim > best_sim:
                    best_sim = sim
                    best_c = c_idx
            counts[best_c] += 1
            acc = sums[best_c]
            for j, val in enumerate(uv):
                acc[j] += val

        refined = []
        for c_idx in range(num_clusters):
            if counts[c_idx] > 0:
                acc = sums[c_idx]
                norm = math.sqrt(sum(map(mul, acc, acc)))
                if norm > 0.0:
                    inv = 1.0 / norm
                    refined.append(tuple(x * inv for x in acc))
                else:
                    refined.append(centroids[c_idx])
            else:
                refined.append(centroids[c_idx])

        buckets = [[] for _ in range(num_clusters)]
        top_clusters_by_img = []
        for idx, uv in enumerate(unit_vecs):
            c_scores = [(sum(map(mul, uv, cv)), c_idx) for c_idx, cv in enumerate(refined)]
            best_clusters = heapq.nlargest(n_probe, c_scores)
            buckets[best_clusters[0][1]].append(idx)
            top_clusters_by_img.append([c_idx for _sim, c_idx in best_clusters])

        self._centroids = refined
        self._buckets = buckets

        knn = []
        for i in range(n):
            qv = unit_vecs[i]
            candidates = [idx for c_idx in top_clusters_by_img[i] for idx in buckets[c_idx]]
            if len(candidates) <= knn_k:
                candidates = range(n)
            scored = [(sum(map(mul, qv, unit_vecs[j])), j) for j in candidates if j != i]
            knn.append(heapq.nlargest(knn_k, scored))

        self._knn = knn
        self._ready = True

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(map(mul, vec_a, vec_b))
        norm_a = math.sqrt(sum(map(mul, vec_a, vec_a)))
        norm_b = math.sqrt(sum(map(mul, vec_b, vec_b)))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _query_ivf(self, q_idx: int, k: int) -> list:
        q_vec = self._unit_vectors[q_idx]
        num_clusters = len(self._centroids)
        if num_clusters <= 1:
            candidates = self._buckets[0] if self._buckets else ()
        else:
            n_probe = min(10, num_clusters)
            if k > 50:
                extra = (k * num_clusters) // max(1, len(self._ids))
                n_probe = min(num_clusters, n_probe + extra)
            top_clusters = heapq.nlargest(
                n_probe,
                range(num_clusters),
                key=lambda c_idx: sum(map(mul, q_vec, self._centroids[c_idx])),
            )
            candidates = [idx for c_idx in top_clusters for idx in self._buckets[c_idx]]
            if len(candidates) <= k:
                candidates = range(len(self._ids))

        unit_vecs = self._unit_vectors
        scored = [
            (sum(map(mul, q_vec, unit_vecs[idx])), idx)
            for idx in candidates
            if idx != q_idx
        ]
        top_k = heapq.nlargest(k, scored)
        return [self._ids[idx] for _sim, idx in top_k]

    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        gallery = Gallery()
        if k <= 0:
            return gallery
        if not self._ready:
            self.preprocess()
        q_idx = self._id_to_idx.get(query_uuid)
        if q_idx is None:
            return gallery
        if k <= len(self._knn[q_idx]):
            gallery.images = [self._ids[idx] for _sim, idx in self._knn[q_idx][:k]]
            return gallery
        gallery.images = self._query_ivf(q_idx, k)
        return gallery

    def _get_prompt(self, uid: str):
        prompt = self._prompts.get(uid)
        if prompt is not None:
            return prompt
        if self.image_data is not None:
            p = self.image_data.get_prompt(uid)
            if p is not None and p != _EMPTY:
                return p
            fn = self.image_data.get_filename(uid)
            if fn:
                stem = os.path.splitext(os.path.basename(fn))[0]
                return self._prompts.get(stem)
        return None

    def _dijkstra(self, start: int, goal: int, adj: dict) -> list:
        dist = {start: 0.0}
        parent = {}
        heap = [(0.0, start)]
        while heap:
            cost, curr = heapq.heappop(heap)
            if curr == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            if cost > dist.get(curr, float("inf")):
                continue
            for weight, nxt in adj.get(curr, ()):
                new_cost = cost + weight
                if new_cost < dist.get(nxt, float("inf")):
                    dist[nxt] = new_cost
                    parent[nxt] = curr
                    heapq.heappush(heap, (new_cost, nxt))
        return []

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        if not self._ready:
            self.preprocess()

        p1 = self._get_prompt(uuid_1)
        p2 = self._get_prompt(uuid_2)

        if p1 is None and p2 is None:
            return []
        if p1 is None:
            return [p2]
        if p2 is None:
            return [p1]
        if uuid_1 == uuid_2 or p1 == p2:
            return [p1]

        idx1 = self._id_to_idx.get(uuid_1)
        idx2 = self._id_to_idx.get(uuid_2)
        if idx1 is None or idx2 is None:
            return [p1, p2]

        unit_vecs = self._unit_vectors
        v1 = unit_vecs[idx1]
        v2 = unit_vecs[idx2]

        words = self._extract_words(p1) | self._extract_words(p2)
        pool = set()
        for w in words:
            pool.update(self._word_to_idxs.get(w, ()))
        for _sim, nbr in self._knn[idx1]:
            if self._ids[nbr] in self._prompts:
                pool.add(nbr)
        for _sim, nbr in self._knn[idx2]:
            if self._ids[nbr] in self._prompts:
                pool.add(nbr)
        pool.discard(idx1)
        pool.discard(idx2)

        if not pool:
            return [p1, p2]

        scored_pool = []
        for c in pool:
            vc = unit_vecs[c]
            s1 = sum(map(mul, v1, vc))
            s2 = sum(map(mul, v2, vc))
            scored_pool.append((s1 + s2, c))

        top_cands = [c for _score, c in heapq.nlargest(200, scored_pool)]
        nodes = [idx1, idx2] + top_cands

        adj = defaultdict(list)
        m = len(nodes)
        for i in range(m):
            u = nodes[i]
            vu = unit_vecs[u]
            nbrs = []
            for j in range(m):
                if i == j:
                    continue
                v = nodes[j]
                if (u == idx1 and v == idx2) or (u == idx2 and v == idx1):
                    continue
                sim = sum(map(mul, vu, unit_vecs[v]))
                if sim >= 0.45:
                    nbrs.append((sim, v))
            for sim, v in heapq.nlargest(15, nbrs):
                w = max(0.0, 1.0 - sim)
                adj[u].append((w, v))
                adj[v].append((w, u))

        path = self._dijkstra(idx1, idx2, adj)
        if not path:
            return [p1, p2]

        prompts = [p1]
        for idx in path[1:-1]:
            pr = self._prompts.get(self._ids[idx])
            if pr and pr != prompts[-1]:
                prompts.append(pr)
        if p2 != prompts[-1]:
            prompts.append(p2)
        return prompts

    def __len__(self):
        return len(self.vectors)

    def __str__(self):
        return f"RecommenderSystem: {len(self.vectors)} vectors"
