# Search

Run `python demos/demo_search.py` and `python experiments/evaluate_search.py`.
Implementation: `graph_search.py`, `document_search.py`, and `cli.py` in the Search
package. Neither submodel depends on another AI module.

The public directory has undirected manager/report edges plus explicit public
contact links. Any recognised role may traverse these links; only IDs and role
labels are retained. No salary, personnel notes, permissions, or display names are
exposed by a path. The visited/discovered sets prevent cycles. BFS pops an explicit
queue; DFS pops an explicit stack. Both record predecessor IDs for path reconstruction.
Sorted neighbours fix ties. Unknown IDs/roles raise ValueError; unreachable goals
return an empty path, with `edges=null` rather than a misleading zero-hop path.

Both traversals cost O(V+E) time and O(V) memory (apart from neighbour sorting).
BFS minimises the number of edges in an unweighted graph. DFS returns a valid path
but offers no shortest-path guarantee. In the supplied query, **both** actually
return EMP-014 → EMP-007 → EMP-002, two hops: BFS visits 5 nodes and DFS 3. Fifty
timing repetitions per algorithm are recorded in `results/search_metrics.json`;
microsecond timings on this small graph do not establish general superiority.

Document preprocessing lowercases and extracts ASCII alphanumeric tokens, with no
stop list/stemming. The keyword baseline counts distinct query tokens occurring in
title/body. TF-IDF uses `(1+log(tf)) * (1+log((N+1)/(df+1)))`; cosine similarity uses
the complete authorised document vector and in-vocabulary query vector. The
vocabulary and document frequency are fitted **after** permission filtering.
There is no count of hidden records or access-denial metadata in results. Empty,
all-OOV, and restricted-only queries return the identical empty result shape.

Visible documents are deterministically deduplicated by origin or normalised body;
the lowest ID wins. This prevents copies crowding top-k. Filtering precedes this
operation, so a hidden duplicate cannot suppress a visible result. Each result
contains only an authorised ID, title, short body snippet, rank and score.
The educational implementation scans all visible text at query time; it is not an
inverted index and lacks semantic matching, multilingual tokenisation or typo handling.

Ten labelled queries, all as IT_ADMIN, evaluate macro Precision@3 (fixed denominator
3 even when fewer results exist) and Recall@3 (all relevant IDs are visible). The
checked-in run yields keyword P@3 0.4333 / R@3 0.95, TF-IDF P@3 0.4667 / R@3 1.00.
Few labels and lexical judgements do not support wider retrieval claims. Leakage
is measured over every role/query plus restricted terms and is zero for both
methods. Tests also compare full-corpus results to a prefiltered corpus, ensuring
restricted records cannot alter scores or result counts.

References: Russell & Norvig (graph search); Salton & McGill (TF-IDF/cosine).
No external search framework or copied code is used.
