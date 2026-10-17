"""qt_boot - make PySide6 importable: use an installed one, else look for one in the places named by STUDIO_QT_PATH or known neighbours (e.g. MuscleGen's environment)."""
import glob, os, sys


def ensure_qt():
    try:
        import PySide6  # noqa: F401
        return True
    except ImportError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [p for p in os.environ.get("STUDIO_QT_PATH", "").split(os.pathsep) if p]
    cands += glob.glob(os.path.join(here, "..", "..", "..", "AI Attempt at MuscleGen", "MuscleGen", ".venv", "Lib", "site-packages"))
    cands += glob.glob(os.path.join(here, "..", "..", "..", "*", "*", ".venv", "Lib", "site-packages"))
    for c in cands:
        if os.path.isdir(os.path.join(c, "PySide6")):
            sys.path.append(c)                       # appended: the packages already installed (numpy, Pillow ...) keep priority
            try:
                import PySide6  # noqa: F401
                return True
            except ImportError:
                sys.path.remove(c)
    return False
