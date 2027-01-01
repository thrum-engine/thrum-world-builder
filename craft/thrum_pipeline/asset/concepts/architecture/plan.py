"""Reconcile silhouette measurements with build-time choices and walking constraints."""
import numpy as np


def cutlist(task, o):
    w, h = o["image_px"]
    sx, sy = o["metres_per_px"]
    l, r = o["wall_px"]
    centre = (l+r)*.5
    width, height = o["width_m"], h*sy
    eave = (h-o["eave_px"])*sy
    mirror = task.options.get("mirror", False)
    roof = o["roof"]
    has_door = any(row["kind"] == "door" for row in o["openings"])
    coverage = task.options.get("coverage", "auto")
    if coverage == "auto":
        coverage = "passage" if o["portal"] else "enterable" if has_door else "street"
    wall = coverage == "wall"
    if coverage == "passage" and not o["portal"]:
        raise ValueError("A passage needs a visible ground-connected void.")
    if o["portal"] and coverage not in ("passage", "wall"):
        raise ValueError("Keep the portal open with passage coverage or derive a solid linking wall.")
    if coverage == "enterable" and not has_door:
        raise ValueError("No entry. Mark a ground-floor door or use street coverage.")
    if wall and roof != "battlement":
        raise ValueError("Derive curtain walls from a battlement elevation.")
    if "bays" in task.options and not wall:
        raise ValueError("Only linking walls use bays.")
    if task.span_m and task.size_m and abs(task.span_m-task.size_m[0]) > .001:
        raise ValueError("Width anchors disagree. Choose span_m or a consistent size_m.")
    if task.size_m and "depth_m" in task.options and task.options["depth_m"] != task.size_m[2]:
        raise ValueError("Depth anchors disagree.")
    depth = task.options.get("depth_m") or (task.size_m and task.size_m[2])
    if not depth:
        depth = 1.6 if wall else 3.2 if coverage == "passage" else round(np.clip(width*.88, 4.6, 12.), 4)
    if not (1 <= depth <= 32) or (coverage == "enterable" and depth < 3.6):
        raise ValueError("Use 1–32 m depth, with at least 3.6 m for an enterable room.")
    finish = task.options.get("finish", "auto")
    if finish == "auto":
        finish = "timber" if roof == "gable" else "stone"

    def x(pixel):
        return (pixel-centre)*sx * (-1 if mirror else 1)

    merlons = []
    if wall:
        block = o["merlons_px"]
        pitch = float(np.median(np.diff(np.mean(block, axis=1))))*sx
        breadth = float(np.median(np.diff(block, axis=1)))*sx
        count = task.options.get("bays", len(block))
        width = pitch*count
        if not 1 <= width <= 64 or not .1 < breadth < pitch:
            raise ValueError("Check curtain bay count and parapet scale.")
        merlons = [[(i+.5)*pitch-width/2, breadth] for i in range(count)]
    else:
        for a,b in o["merlons_px"]:
            u,v = max(a,l), min(b,r)
            if u >= v:
                raise ValueError("Merlon outside the bearing wall.")
            merlons.append([x((u+v)*.5), (v-u)*sx])
    portal = None
    if coverage == "passage":
        q = o["portal"]
        a,t,b,_ = q["px"]
        portal = dict(x=x((a+b)*.5), width=(b-a)*sx, top=(h-t)*sy, spring=(h-q["spring_px"])*sy)
        if portal["top"] > eave-.21 or portal["width"] < 1.25 or portal["spring"] < 1.9:
            raise ValueError("Insufficient gate clearance. Check portal and scale.")
    openings = []
    for q in ([] if wall else o["openings"]):
        a,t,b,u = q["px"]
        door = q["kind"] == "door"
        breadth = (b-a)*sx
        top = (h-t)*sy
        bottom = 0 if door else (h-u)*sy
        if door and coverage == "enterable":
            if not .76 <= breadth <= 2.45 or not 1.84 <= top <= 3.6:
                raise ValueError("Door size is implausible for one swinging leaf. Check span_m and openings.")
            breadth = max(breadth, 1.13)
            top = max(top, 2.16)
        cx = x((a+b)*.5)
        side = abs(cx)+breadth/2
        limit = eave
        if roof == "gable":
            limit += (height-eave)*(1-side/(w*sx*.5))
        if (min(breadth, top-bottom) < .07 or side > width/2-.085 or top > limit-.105
                or (not door and bottom < .095)):
            raise ValueError(f"Opening near roof, sill or side. Check {q['px']} and span_m.")
        if portal and abs(cx-portal["x"]) < (breadth+portal["width"])*.5+.1:
            raise ValueError("Move the opening clear of the arch.")
        for other in openings:
            if (abs(cx-other["x"]) < (breadth+other["width"])*.5+.07
                    and min(top, other["top"]) > max(bottom, other["bottom"])-.07):
                raise ValueError("Overlapping openings. Mark the individual recesses.")
        px = [w-b,t,w-a,u] if mirror else q["px"]
        openings.append(dict(kind=q["kind"], width=breadth, x=cx, bottom=bottom, top=top, px=px))
    if eave < 2.25:
        raise ValueError("Eaves too low. Check physical scale or eave.")
    return dict(width=width, depth=depth, height=height, eave=eave, sx=sx, roof=roof, finish=finish,
                projection=w*sx, centre=1-centre/w if mirror else centre/w,
                ridge_width=o["ridge_width_px"]*sx, openings=openings, portal=portal,
                merlons=sorted(merlons), mirror=mirror, coverage=coverage, seed=task.options.get("seed", 0))
