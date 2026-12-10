"""Real in-memory search trees referencing the existing inverted-index postings.

Height counts edges (empty tree -1, root-only tree 0). A key comparison is
one three-way lexicographic comparison against a stored key; pointer tests
and postings work are excluded. B-Tree nodes use counted binary search.
"""
from collections import deque
from dataclasses import dataclass, field
from random import Random
from statistics import mean, median, stdev
from time import perf_counter_ns

from inverted_index import prepare_query, retrieve_documents


BASELINE_OPTIONS = dict(lowercase=True, stopword_removal=True,
                        hyphen_mode='split', numeric_removal=False, morphology='none')
BENCHMARK_QUERIES = [
    ('power', 'AND'), ('converter', 'AND'), ('learning', 'AND'),
    ('inverter', 'AND'), ('0', 'AND'), ('power converter', 'AND'),
    ('power converter', 'OR'), ('machine learning', 'AND'),
    ('machine learning', 'OR'), ('power electronic converters', 'AND'),
    ('grid-forming inverter', 'AND'), ('50 Hz', 'AND'),
    ('xyznonexistent', 'AND'), ('the and is', 'AND'), ('', 'AND')]
INSERTION_SEED = 20261206


def compare_keys(left, right):
    return (left > right) - (left < right)


@dataclass(slots=True)
class BSTNode:
    key: str
    postings: dict
    left: 'BSTNode | None' = None
    right: 'BSTNode | None' = None


class BST:
    """Ordinary unbalanced BST; all depth-dependent operations are iterative."""
    def __init__(self):
        self.root = None
        self.key_count = 0

    def insert(self, key, postings):
        if self.root is None:
            self.root = BSTNode(key, postings)
            self.key_count += 1
            return
        node = self.root
        while True:
            comparison = compare_keys(key, node.key)
            if comparison == 0:
                node.postings = postings  # replace reference, never duplicate key
                return
            side = 'left' if comparison < 0 else 'right'
            child = getattr(node, side)
            if child is None:
                setattr(node, side, BSTNode(key, postings))
                self.key_count += 1
                return
            node = child

    def search(self, key, trace=True):
        node, comparisons, visited, path = self.root, 0, 0, []
        while node is not None:
            visited += 1
            comparisons += 1
            comparison = compare_keys(key, node.key)
            if trace:
                path.append({'keys': [node.key], 'comparison': comparison,
                             'next': 'found' if comparison == 0 else
                             ('left' if comparison < 0 else 'right')})
            if comparison == 0:
                return lookup_result(key, node.postings, comparisons, visited, path)
            node = node.left if comparison < 0 else node.right
        return lookup_result(key, None, comparisons, visited, path)

    def inorder(self):
        stack, node = [], self.root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            yield node.key, node.postings
            node = node.right

    def validate(self):
        stack = [(self.root, None, None, 0)] if self.root is not None else []
        seen, height = set(), -1
        while stack:
            node, lower, upper, depth = stack.pop()
            if id(node) in seen:
                raise ValueError('BST has a cycle or shared child')
            seen.add(id(node))
            if (lower is not None and node.key <= lower or
                    upper is not None and node.key >= upper):
                raise ValueError('BST key ordering violated')
            height = max(height, depth)
            if node.left is not None:
                stack.append((node.left, lower, node.key, depth + 1))
            if node.right is not None:
                stack.append((node.right, node.key, upper, depth + 1))
        if len(seen) != self.key_count:
            raise ValueError('BST key count mismatch')
        return dict(node_count=len(seen), key_count=self.key_count,
                    height=height, valid=True, minimum_degree=None)

    def preview(self, limit=24):
        queue = deque([(self.root, 'root', 0)]) if self.root is not None else deque()
        rows = []
        while queue and len(rows) < limit:
            node, address, depth = queue.popleft()
            rows.append(dict(node=address, depth=depth, keys=[node.key],
                             children=[address + side for side, child in
                                       (('/L', node.left), ('/R', node.right)) if child is not None]))
            for side, child in (('/L', node.left), ('/R', node.right)):
                if child is not None:
                    queue.append((child, address + side, depth + 1))
        return rows


@dataclass(slots=True)
class BTreeNode:
    keys: list = field(default_factory=list)
    postings: list = field(default_factory=list)
    children: list = field(default_factory=list)

    @property
    def leaf(self):
        return not self.children


def key_slot(keys, key):
    """Counted binary search inside a real multi-key B-Tree node."""
    lower, upper, comparisons = 0, len(keys), 0
    while lower < upper:
        middle = (lower + upper) // 2
        comparison = compare_keys(key, keys[middle])
        comparisons += 1
        if comparison == 0:
            return middle, True, comparisons
        if comparison < 0:
            upper = middle
        else:
            lower = middle + 1
    return lower, False, comparisons


class BTree:
    def __init__(self, minimum_degree=8):
        if isinstance(minimum_degree, bool) or not isinstance(minimum_degree, int) or minimum_degree < 2:
            raise ValueError('Minimum degree must be an integer >= 2')
        self.minimum_degree = minimum_degree
        self.root = BTreeNode()
        self.key_count = 0

    def _split_child(self, parent, position):
        degree = self.minimum_degree
        child = parent.children[position]
        right = BTreeNode(child.keys[degree:], child.postings[degree:],
                          child.children[degree:] if not child.leaf else [])
        parent.keys.insert(position, child.keys[degree - 1])
        parent.postings.insert(position, child.postings[degree - 1])
        parent.children.insert(position + 1, right)
        child.keys = child.keys[:degree - 1]
        child.postings = child.postings[:degree - 1]
        child.children = child.children[:degree] if not child.leaf else []

    def insert(self, key, postings):
        # Top-down splitting keeps the destination child non-full.
        if len(self.root.keys) == 2 * self.minimum_degree - 1:
            self.root = BTreeNode(children=[self.root])
            self._split_child(self.root, 0)
        node = self.root
        while True:
            position, found, _ = key_slot(node.keys, key)
            if found:
                node.postings[position] = postings
                return
            if node.leaf:
                node.keys.insert(position, key)
                node.postings.insert(position, postings)
                self.key_count += 1
                return
            if len(node.children[position].keys) == 2 * self.minimum_degree - 1:
                self._split_child(node, position)
                comparison = compare_keys(key, node.keys[position])
                if comparison == 0:
                    node.postings[position] = postings
                    return
                if comparison > 0:
                    position += 1
            node = node.children[position]

    def search(self, key, trace=True):
        node, comparisons, visited, path = self.root, 0, 0, []
        while node.keys:
            visited += 1
            position, found, count = key_slot(node.keys, key)
            comparisons += count
            if trace:
                path.append({'keys': list(node.keys), 'slot': position,
                             'next': 'found' if found else
                             ('absent' if node.leaf else f'child {position}')})
            if found:
                return lookup_result(key, node.postings[position], comparisons, visited, path)
            if node.leaf:
                break
            node = node.children[position]
        return lookup_result(key, None, comparisons, visited, path)

    def inorder(self):
        stack = [(self.root, 0, False)]
        while stack:
            node, position, emit = stack.pop()
            if emit:
                yield node.keys[position], node.postings[position]
            elif node.leaf:
                yield from zip(node.keys, node.postings)
            elif position < len(node.keys):
                stack.append((node, position + 1, False))
                stack.append((node, position, True))
                stack.append((node.children[position], 0, False))
            elif position == len(node.keys):
                stack.append((node.children[position], 0, False))
            else:
                raise ValueError('Invalid traversal position')

    def validate(self):
        degree, seen, leaves, count, height = self.minimum_degree, set(), set(), 0, -1
        stack = [(self.root, None, None, 0)]
        while stack:
            node, lower, upper, depth = stack.pop()
            if id(node) in seen:
                raise ValueError('B-Tree has a cycle or shared child')
            seen.add(id(node))
            n = len(node.keys)
            if len(node.postings) != n or n > 2 * degree - 1:
                raise ValueError('B-Tree key/postings count or maximum occupancy violated')
            if node is self.root:
                if n == 0 and not node.leaf:
                    raise ValueError('Empty B-Tree root has children')
            elif n < degree - 1:
                raise ValueError('B-Tree minimum occupancy violated')
            if any(a >= b for a, b in zip(node.keys, node.keys[1:])):
                raise ValueError('B-Tree keys are not strictly ordered')
            if any((lower is not None and key <= lower or
                    upper is not None and key >= upper) for key in node.keys):
                raise ValueError('B-Tree subtree bounds violated')
            count += n
            height = max(height, depth if n else -1)
            if node.leaf:
                leaves.add(depth)
            else:
                if len(node.children) != n + 1:
                    raise ValueError('B-Tree child count violated')
                bounds = [lower, *node.keys, upper]
                stack.extend((child, bounds[i], bounds[i + 1], depth + 1)
                             for i, child in enumerate(node.children))
        if len(leaves) != 1 or count != self.key_count:
            raise ValueError('B-Tree leaf depths or key count differ')
        return dict(node_count=len(seen) if count else 0, key_count=count,
                    height=height, valid=True, minimum_degree=degree)

    def preview(self, limit=24):
        queue, rows = deque([(self.root, 'root', 0)]), []
        while queue and len(rows) < limit:
            node, address, depth = queue.popleft()
            if not node.keys:
                continue
            children = [f'{address}/{i}' for i in range(len(node.children))]
            rows.append(dict(node=address, depth=depth, keys=list(node.keys), children=children))
            queue.extend((child, children[i], depth + 1) for i, child in enumerate(node.children))
        return rows


def lookup_result(key, postings, comparisons, nodes_visited, path):
    return dict(term=key, found=postings is not None, postings=postings,
                comparisons=comparisons, nodes_visited=nodes_visited, path=path)


def insertion_order(index, seed=INSERTION_SEED):
    keys = sorted(index)
    Random(seed).shuffle(keys)
    return keys


def construct_tree(index, keys, method='BST', degree=8):
    start = perf_counter_ns()
    tree = BST() if method == 'BST' else BTree(degree)
    for key in keys:
        tree.insert(key, index[key])
    elapsed = perf_counter_ns() - start
    statistics = tree.validate()  # validation is excluded from construction timing
    if statistics['key_count'] != len(index):
        raise ValueError('Tree vocabulary differs from inverted index')
    traversed = list(tree.inorder())
    if [key for key, _ in traversed] != sorted(index):
        raise ValueError('Tree traversal does not match sorted vocabulary')
    for key, postings in traversed:
        if key not in index or postings is not index[key]:
            raise ValueError('Tree postings do not reference original inverted index')
    return tree, dict(method=method, **statistics, construction_ns=elapsed,
                      vocabulary_size=len(index), seed=INSERTION_SEED)


def build_dictionaries(index, degree=8):
    keys = insertion_order(index)
    bst, bst_stats = construct_tree(index, keys)
    btree, btree_stats = construct_tree(index, keys, 'B-Tree', degree)
    return dict(bst=bst, btree=btree, statistics=[bst_stats, btree_stats], degree=degree)


def process_postings(terms, lookups, mode):
    """Boolean processing and the existing coverage/TF/document-ID ranking."""
    if mode not in ('AND', 'OR'):
        raise ValueError('Mode must be AND or OR')
    postings = [lookup['postings'] if lookup['found'] else {} for lookup in lookups]
    sets = [set(p) for p in postings]
    if not sets:
        matched = set()
    elif mode == 'AND':
        sets.sort(key=len)
        matched = sets[0].copy()
        for values in sets[1:]:
            matched.intersection_update(values)
            if not matched:
                break
    else:
        matched = set().union(*sets)
    results = []
    for doc_id in matched:
        found_terms = [term for term, p in zip(terms, postings) if doc_id in p]
        results.append({'Document ID': doc_id, 'Matched Terms': found_terms,
                        'Matched Term Count': len(found_terms),
                        'Total Term Frequency': sum(p.get(doc_id, 0) for p in postings)})
    results.sort(key=lambda row: (-row['Matched Term Count'], -row['Total Term Frequency'], row['Document ID']))
    return dict(document_ids=[row['Document ID'] for row in results], results=results,
                result_count=len(results), term_postings=[
                    {'Term': term, 'Document Frequency': len(p),
                     'Collection Frequency': sum(p.values()), 'Postings List': sorted(p)}
                    for term, p in zip(terms, postings)])


def tree_search(tree, query, options, mode='AND', trace=True):
    start = perf_counter_ns()
    mode = mode.upper()
    if mode not in ('AND', 'OR'):
        raise ValueError('Mode must be AND or OR')
    processed = prepare_query(query, options)
    terms = list(dict.fromkeys(processed))
    prepared = perf_counter_ns()
    lookups = [tree.search(term, trace=trace) for term in terms]
    looked_up = perf_counter_ns()
    result = process_postings(terms, lookups, mode)
    completed = perf_counter_ns()
    return dict(result, original_query=query, processed_query_terms=processed,
                query_tokens=terms, mode=mode, lookups=lookups,
                comparisons=sum(r['comparisons'] for r in lookups),
                nodes_visited=sum(r['nodes_visited'] for r in lookups),
                preprocessing_ns=prepared - start, lookup_ns=looked_up - prepared,
                processing_ns=completed - looked_up, total_ns=completed - start)


def summarize(samples, prefix):
    return {f'{prefix}_mean_ns': mean(samples), f'{prefix}_median_ns': median(samples),
            f'{prefix}_stdev_ns': stdev(samples) if len(samples) > 1 else 0,
            f'{prefix}_min_ns': min(samples), f'{prefix}_max_ns': max(samples)}


def measure_queries(trees, index, options, repetitions=100, queries=None):
    """Paired workload, alternating method order; tracing off for both trees."""
    if repetitions < 2:
        raise ValueError('Use at least two repetitions')
    rows = []
    for number, (query, mode) in enumerate(BENCHMARK_QUERIES if queries is None else queries, 1):
        terms = list(dict.fromkeys(prepare_query(query, options)))
        reference = retrieve_documents(index, terms, mode)
        samples = {name: {phase: [] for phase in ('lookup', 'processing', 'total')}
                   for name in trees}
        last = {}
        for name, tree in trees.items():
            tree_search(tree, query, options, mode, trace=False)  # excluded warm-up
        for iteration in range(repetitions):
            names = list(trees) if iteration % 2 == 0 else list(reversed(trees))
            for name in names:
                result = tree_search(trees[name], query, options, mode, trace=False)
                if result['document_ids'] != reference['document_ids'] or result['results'] != reference['results']:
                    raise ValueError(f'Retrieval/ranking mismatch: {name}, {query!r}, {mode}')
                for phase in samples[name]:
                    samples[name][phase].append(result[f'{phase}_ns'])
                last[name] = result
        for name, phases in samples.items():
            result = last[name]
            row = dict(experiment=f'D{number:02}', query=query, mode=mode, method=name,
                       query_tokens=terms, document_ids=result['document_ids'],
                       result_count=result['result_count'], comparisons=result['comparisons'],
                       nodes_visited=result['nodes_visited'], repetitions=repetitions, valid=True)
            for phase, values in phases.items():
                row.update(summarize(values, phase))
            rows.append(row)
    return rows


def dictionary_inferences(construction, queries, primary_degree):
    primary = [r for r in queries if r['method'] in ('BST', f'B-Tree t={primary_degree}')]
    groups = {name: [r for r in primary if r['method'] == name] for name in dict.fromkeys(r['method'] for r in primary)}
    lookup = {name: mean(r['lookup_median_ns'] for r in rows) for name, rows in groups.items()}
    total = {name: mean(r['total_median_ns'] for r in rows) for name, rows in groups.items()}
    fastest_degree = min((r for r in construction if r['method'] != 'BST'),
                         key=lambda c: mean(r['lookup_median_ns'] for r in queries if r['method'] == c['method']))
    fastest_build = min(construction, key=lambda r: r['construction_median_ns'])
    return [
        f'Across equally weighted query medians, lower primary lookup time: {min(lookup, key=lookup.get)}; lower end-to-end time: {min(total, key=total.get)}. Total includes query preprocessing, instrumented lookup and postings/ranking; rendering and loading are excluded.',
        'Measured heights (edges): ' + ', '.join(f"{r['method']}={r['height']}" for r in construction) + '.',
        f"Lowest lookup aggregate among tested B-Tree degrees: {fastest_degree['method']}. Lowest median construction time: {fastest_build['method']}. Degree comparisons use the same shuffled vocabulary, postings and query workloads.",
        'A smaller height does not guarantee faster lookup: multi-key nodes require within-node comparisons, Python list operations and additional bookkeeping. Larger degrees reduce node count and height but change occupancy and insertion-shift costs.',
        'The ordinary BST has no balancing guarantee. Sorted insertion can create a chain with linear lookup/insertion cost; fixed-seed shuffling reduces this risk but does not guarantee logarithmic height. Iterative BST operations avoid recursion failure.',
        'B-Trees are useful for external-memory indexes because a node can pack many keys into one page and reduce page visits. This experiment measures no disk I/O and demonstrates no disk performance improvement.',
        'These are in-memory, instrumented Python measurements on a small document collection with a large extracted vocabulary. Allocations, cache effects, timer overhead, garbage collection and desktop activity affect timings. No claim of universal superiority or statistical significance is made.']


def run_dictionary_experiments(index, options, degree=8, repetitions=100,
                               construction_repetitions=3, progress=None):
    if construction_repetitions < 2:
        raise ValueError('Use at least two construction repetitions')
    degrees = sorted({2, 4, 8, 16, 32, degree})
    specs = [('BST', None)] + [(f'B-Tree t={d}', d) for d in degrees]
    keys, construction, queries = insertion_order(index), [], []
    live_trees = {}
    # Retain the primary BST and selected B-Tree for comparable paired samples.
    for position, (name, current_degree) in enumerate(specs, 1):
        samples, stats, tree = [], None, None
        for _ in range(construction_repetitions):
            tree = None  # release previous tree before timing the next allocation
            tree, stats = construct_tree(index, keys, 'BST' if current_degree is None else 'B-Tree', current_degree)
            samples.append(stats['construction_ns'])
        construction.append(dict(stats, method=name, construction_repetitions=construction_repetitions,
                                 **summarize(samples, 'construction')))
        if name in ('BST', f'B-Tree t={degree}'):
            live_trees[name] = tree
        queries.extend(measure_queries({name: tree}, index, options, repetitions))
        if progress:
            progress(position, len(specs))
    primary_queries = measure_queries(live_trees, index, options, repetitions)
    queries = [r for r in queries if r['method'] not in live_trees] + primary_queries
    return dict(construction=construction, queries=queries, options=dict(options),
                degree=degree, repetitions=repetitions,
                construction_repetitions=construction_repetitions,
                inferences=dictionary_inferences(construction, queries, degree))
