"""Evaluate the public BDDL logical operators against simulator predicates."""

from collections import defaultdict

LOGIC = {"and", "or", "not", "imply", "exists", "forall", "forpairs", "forn"}
RELATIONS = {"inside", "ontop", "nextto", "touching", "under"}
STATES = {"open", "toggled_on"}


def objects(problem):
    result = {}
    pending = []
    source = iter(problem[":objects"])
    for key in source:
        if key == "-":
            category = next(source)
            result.update(dict.fromkeys(pending, category))
            pending = []
        else:
            pending.append(key)
    if pending:
        raise ValueError(pending)
    return result


def atoms(node):
    if not isinstance(node, list) or not node:
        return
    if node[0] in LOGIC:
        for child in node[1:]:
            yield from atoms(child)
    elif not node[0].startswith("?") and not node[0].isdigit():
        yield node


def evaluate(goal, scope, predicate):
    domains = defaultdict(list)
    for n, c in scope.items():
        domains[c].append(n)

    def domain(spec):
        v, _, category = spec
        if not domains[category]:
            raise ValueError(f"empty domain {category}")
        return v, domains[category]

    def visit(expr, b):
        op, *args = expr
        if op == "and":
            return all(visit(x, b) for x in args)
        if op == "or":
            return any(visit(x, b) for x in args)
        if op == "not":
            return not visit(args[0], b)
        if op == "imply":
            return not visit(args[0], b) or visit(args[1], b)
        if op in ("forall", "exists", "forn"):
            var, items = domain(args[-2])
            hits = (bool(visit(args[-1], {**b, var: n})) for n in items)
            if op == "forn":
                return sum(hits) == int(args[0][0])
            return (all if op == "forall" else any)(hits)
        if op == "forpairs":
            va, aa = domain(args[0])
            vb, bb = domain(args[1])
            pairs = {
                (a, c)
                for a in aa
                for c in bb
                if a != c and visit(args[2], {**b, va: a, vb: c})
            }
            # Match BDDL ForPairs.evaluate: count occupied rows and columns.
            return min(len({p[0] for p in pairs}), len({p[1] for p in pairs})) >= min(
                len(aa), len(bb)
            )
        names = [b.get(x, x.removeprefix("?")) for x in args]
        if any(n not in scope for n in names):
            raise KeyError((expr, names))
        return bool(predicate(op, *names))

    return visit(goal, {})


def referenced(name, scope):
    key = name.removeprefix("?")
    if key in scope:
        return [key]
    return [n for n, c in scope.items() if c == key]
