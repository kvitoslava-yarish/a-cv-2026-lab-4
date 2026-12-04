from pathlib import Path

ROOTS = [Path("/kaggle/input"), Path("data")]


def find(name, root=None):
    roots = [Path(root)] if root else ROOTS
    for r in roots:
        if r.exists():
            hits = sorted(r.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} not found under {[str(r) for r in roots]}")


def feature_path(encoder, root=None):
    return find(f"features_{encoder}.h5", root)
