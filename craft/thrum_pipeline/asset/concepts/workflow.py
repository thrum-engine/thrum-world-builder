"""One reversible path from a private design to a measured, staged SDK kit."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter

from ...receipts import atomic_write_json, sha256_file
from . import package, worker
from .cache import archive, digest, signature
from .recipe import STAGES, load
from .sources import read_source


def make(spec: Path, directory: Path, *, stage: str = "review", mount: Path | None = None,
         size: int = 384, samples: int = 10, root: Path | None = None) -> dict:
    start = perf_counter()
    if stage not in STAGES or not (128 <= size <= 1536 and 1 <= samples <= 128):
        raise ValueError("Choose a supported stage, 128–1536 px panels and 1–128 samples")
    if mount and stage in ("plan", "fit"):
        raise ValueError("Mount a built or verified kit")
    job = directory.resolve()
    spec = spec.resolve(strict=True)
    spec_sha = sha256_file(spec)
    request, plugin = load(spec)
    source = read_source(spec, request, plugin, root)
    family = request.family
    data = source.record
    info = data["images"][source.slot]
    result = dict(id=request.id, family=family, stage=stage, private=True, calls=0,
                  reference=dict(locked=data["locked"], sha256=data["source_sha256"], slot=source.slot,
                                 pixels=[info["width"], info["height"]], span_m=data["span_m"],
                                 size_m=data["size_m"], views=list(data["images"])),
                  warnings=info["audit"]["warnings"], cache={})
    if stage == "plan":
        return {**result, "use": plugin.DESCRIPTION, "options": request.options,
                "destination": str(job), "next": "fit"}
    task = source.task(request, job / "images")
    verify = stage == "verify"

    def run(op, inputs, fn):
        method = signature(family, op)
        params = dict(schema=1, family=family, method=method, **inputs)

        def create(folder):
            output = fn(folder, digest(params))
            if method != signature(family, op):
                raise ValueError("Builder changed during " + op + ". Run the command again.")
            return output

        saved = archive(job / op, params, None if verify else create)
        result["cache"][op] = dict(reused=saved.cached, key=saved.key[:24], seconds=round(saved.elapsed, 3))
        return saved

    # The source fit is independent of geometry targets. Only builders that
    # can act on a limit opt it into their build key. Enforcement is universal.
    # Only options explicitly declared independent of measurement can bypass a re-fit.
    later = getattr(plugin, "BUILD_OPTIONS", ())
    settings = {k: v for k, v in request.options.items() if k in later}
    fit_task = replace(task, options={k: v for k, v in request.options.items() if k not in later})
    fit = run("fit", dict(id=request.id, evidence=data, options=fit_task.options),
              lambda out, key: worker.run("fit", out, family=family, task=fit_task))
    measured = fit.value
    result.update(measurements=str(fit.path / "measurements.json"), review=measured["review"],
                  assumptions=measured["assumptions"])
    if stage == "fit":
        return {**result, "seconds": round(perf_counter() - start, 3)}

    goals = {k: v for k, v in request.budget.model_dump(exclude_none=True).items()
             if k in getattr(plugin, "BUILD_TARGETS", ())}
    build_plan = {**measured, "targets": goals} if goals else measured

    def assemble(out, key):
        generated = worker.run("build", out, family=family, task=replace(task, fit_dir=fit.path), fit=build_plan)
        return package.make(request, data, key, generated, out)

    inputs = dict(fit=fit.key, measurements=digest(build_plan))
    if settings:
        inputs["options"] = settings
    built = run("build", inputs, assemble)
    kit = built.path / "kit"
    item = built.value
    if verify:
        package.verify(kit, item)
    result["review"] = result["review"] + item["review"]
    over = package.costs(request, item)
    result.update(kind=item["kind"], kit=str(kit), sha256=item["sha256"],
                  entry=item["entry"], metrics=item["metrics"][item["entry"]], members=item["members"],
                  models=len(item["metrics"]), over_budget=over, passed=not over,
                  masters=[str(built.path / n) for n in item["masters"]])
    if stage == "review":
        from .review import inspect
        settings = dict(size=size, samples=samples)
        review = run("review", dict(kit=item["sha256"], build=built.key, settings=settings),
                     lambda out, key: inspect(task, fit.path, built.path, out, settings))
        result.update(preview=str(review.path / "preview.png"), comparison=str(review.path / "compare.png"),
                      comparison_metrics=review.value.get("comparison"))
    if spec_sha != sha256_file(spec) or read_source(spec, request, plugin, root).record != data:
        raise ValueError("A reference or recipe changed while building. Run the command again.")
    if mount and not over:
        result["mounted"] = package.mount(mount, kit, item)
    if not verify and not over:
        atomic_write_json(job / "candidate.json", dict(schema=1, id=request.id, fit=fit.key, build=built.key,
                          kit=item["sha256"], license="reference-only", family=family))
    result["seconds"] = round(perf_counter() - start, 3)
    return result
