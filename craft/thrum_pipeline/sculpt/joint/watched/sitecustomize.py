"""Writes down which files of the pipeline a program really opens. Python runs this by itself at its start when this folder is in PYTHONPATH; person.py puts it there, and THRUM_WATCH
names the file it is written to. One line for each: r read, w written, ? looked for and not there. Nothing about the program changes."""

import os
import sys

if os.environ.get("THRUM_WATCH"):
    import atexit

    from importlib.abc import MetaPathFinder

    TOP = os.path.realpath(os.environ["THRUM_WATCH_TOP"]) + os.sep
    OUT = os.open(os.environ["THRUM_WATCH"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    SEEN, FIRST = set(), ("workspace/", "web/", "thrum_pipeline/", "scripts/")

    def note(kind, path):
        try:
            path = os.fsdecode(path)
            path = path if path.startswith("/") else os.path.join(os.getcwd(), path)
            path = os.path.normpath(path)
            if not path.startswith(TOP):
                return
            path = path[len(TOP) :]
            if path.startswith(FIRST) and not path.endswith((".py", ".pyc")) and "__pycache__" not in path and (kind, path) not in SEEN:
                SEEN.add((kind, path))
                os.write(OUT, f"{kind} {path}\n".encode())
        except Exception:  # never in the way of the program
            pass

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1], args[2] if len(args) > 2 else 0
            note("w" if (isinstance(mode, str) and set(mode) & set("wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR)) else "r", args[0])
        elif event == "os.rename" and args:
            note("w", args[1])

    sys.addaudithook(hook)
    real = os.stat

    def stat(path, *a, **k):
        try:
            return real(path, *a, **k)
        except (FileNotFoundError, NotADirectoryError):
            if isinstance(path, (str, bytes, os.PathLike)):
                note("?", path)
            raise

    for group in (os.supports_fd, os.supports_follow_symlinks, os.supports_dir_fd):
        if real in group:
            group.add(stat)
    os.stat = stat

    def pictures(cv2):
        for name, kind in (("imread", "r"), ("imwrite", "w")):
            def told(path, *a, _do=getattr(cv2, name), _kind=kind, **k):
                note(_kind, path)
                return _do(path, *a, **k)
            setattr(cv2, name, told)

    def pages(api):
        """What the page loads for a tool that looks at it."""
        do = api.Browser.new_page

        def new_page(self, *a, **k):
            page = do(self, *a, **k)

            def asked(r):
                at = r.url.split("?")[0].split("#")[0]
                if "://127.0.0.1:" in at or "://localhost:" in at:
                    at = at.split("/", 3)[3]
                    note("r", TOP + ("web/public/" if os.path.isfile(TOP + "web/public/" + at) else "web/") + at)
            page.on("request", asked)
            return page

        api.Browser.new_page = new_page

    class After(MetaPathFinder):
        """Lets a module be found as always and changes it once it is there."""

        todo = {"cv2": pictures, "playwright.sync_api": pages}

        def find_spec(self, name, path=None, target=None):
            if name not in self.todo:
                return None
            change = self.todo.pop(name)
            for f in sys.meta_path:
                if f is not self and (spec := f.find_spec(name, path, target)):
                    run = spec.loader.exec_module

                    def exec_module(module):
                        run(module)
                        try:
                            change(module)
                        except Exception:
                            pass

                    spec.loader.exec_module = exec_module
                    return spec
            return None

    sys.meta_path.insert(0, After())
