"""Editable architectural parts in metres. Blender X across, Y into the lot and Z up."""
from math import cos, sin, pi, ceil

from ....buildings.city.geometry import Lot, rectangle
from ....buildings.section import area


def extrude(s, material, boundary, holes, front, back):
    """Tessellate concave notches as well as closed reveals, keeping the tunnel lining."""
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon

    loops = [boundary, *(list(reversed(q)) for q in holes)]
    vertices = sum(loops, [])
    cap = tessellate_polygon([[Vector(point) for point in loop] for loop in loops])
    # Blender emits zero-area bridges when two lintels share a height.
    cap = [t for t in cap if abs(area([vertices[i] for i in t])) > 1e-10]
    n = len(vertices)
    measure = sum(abs(area([vertices[i] for i in t])) for t in cap)
    if abs(measure-sum(map(area, loops))) > .0001:
        raise ValueError("Check opening overlap and wall outline.")
    faces = [t if area([vertices[i] for i in t]) > 0 else t[::-1] for t in cap]
    faces += [tuple(i+n for i in reversed(t)) for t in faces]
    offset = 0
    for loop in loops:
        for i in range(len(loop)):
            a, b = offset+i, offset+(i+1)%len(loop)
            faces.append((a, a+n, b+n, b))
        offset += len(loop)
    s.mesh(material, [(x, y, z) for y in (front, back) for x,z in vertices], faces)


def arch_point(q, angle, expand=0):
    return (q["x"]+(q["width"]/2+expand)*cos(angle),
            q["spring"]+(q["top"]-q["spring"]+expand)*sin(angle))


def facade(s, p, lod, front, back):
    half = p["width"]/2
    gate = p["portal"]
    boundary = [(-half, 0)]
    windows = []
    cuts = sorted(p["openings"], key=lambda a: a["x"])
    if gate:
        x, r = gate["x"], gate["width"]*.5
        boundary.append((x-r, 0))
        count = (28, 16, 8)[lod] if gate["top"] > gate["spring"] else 1
        boundary.extend(arch_point(gate, pi*(1-i/count)) for i in range(count+1))
        boundary.append((x+r, 0))
    elif lod < 2:
        for row in cuts:
            x, r, high = row["x"], row["width"]*.5, row["top"]
            if row["kind"] == "door":
                boundary.extend([(x-r, 0), (x-r, high), (x+r, high), (x+r, 0)])
            else:
                windows.append(rectangle(x-r, x+r, row["bottom"], high))
    eave = p["eave"]
    if p["roof"] == "gable":
        eave = p["height"] - (p["height"]-eave)*p["width"]/p["projection"]
        crown = [(0, p["height"]-.07)]
    else:
        crown = []
    boundary.extend([(half, 0), (half, eave), *crown, (-half, eave)])
    s.select("Elevation")
    extrude(s, "Wall" if p["coverage"] == "wall" else "Front", boundary, windows, front, back)
    if lod == 2:
        return
    for j, a in enumerate(cuts):
        x, r, z, t = a["x"], a["width"]/2, a["bottom"], a["top"]
        door = a["kind"] == "door"
        s.select(f"Reveal{j}")
        trim = min(.117, r*.52)
        # Only the hero has a swinging leaf. Gate slits remain shallow to avoid
        # perforating the full thickness of an unrelated vaulted passage.
        if door:
            if lod or p["coverage"] != "enterable":
                s.block("Front", x-r, x+r, front+.097, front+.17, 0, t)
        else:
            if gate:
                s.block("Pane", x-r, x+r, front-.023, front+.04, z, t)
            else:
                s.block("Pane", x-r, x+r, front+.144, front+.184, z, t)
            if r > .23:
                s.box("Oak", x, front+.075, (z+t)/2, .049, .14, t-z)
            if lod == 0:
                s.block("Front", x-r-trim, x+r+trim, front-.114, front+.032, z-trim, z)
        if lod and not door:
            continue
        for sign in (-1, 1):
            s.box("Front", x+sign*(r+trim/2), front-.027, (t+z)/2, trim, .107, t-z)
        s.block("Front", x-r-trim*1.3, x+r+trim*1.3, front-.093, front+.025, t, t+trim)


def arch_trim(s, p, lod):
    gate = p["portal"]
    r, x, spring = gate["width"]/2, gate["x"], gate["spring"]
    d = p["depth"]/2
    band = min(.29*r, (p["eave"]-gate["top"])*.56, .42)
    for side in (-1, 1):
        a,b = (-d-.113, -d+.027) if side < 0 else (d-.027, d+.113)
        mat = "Front" if side < 0 else "Stone"
        s.select("OuterArch" if side < 0 else "InnerArch")
        count = 1 if lod else max(3, round(spring/.42))
        for sign in (-1, 1):
            u = x+sign*(r+band/2)
            for i in range(count):
                lo, hi = i*spring/count, (i+1)*spring/count
                s.box(mat, u, (a+b)*.5, (lo+hi)*.5, band, b-a, hi-lo-.008)
            s.box(mat, u, (a+b)*.5, spring, band*1.29, b-a+.142, band*.44)
        if gate["top"] == spring:
            s.block(mat, x-r-band, x+r+band, a,b,spring,spring+band)
            continue
        count = 19 if not lod else 9
        for i in range(count):
            lo,hi = i*pi/count+.002, (i+1)*pi/count-.002
            key = i == count//2
            span = band*(1.15 if key else 1)
            poly = [arch_point(gate, lo), arch_point(gate, lo, span),
                    arch_point(gate, hi, span), arch_point(gate, hi)]
            s.prism(mat, poly, a-(.036 if key else 0), b)
    if not lod:
        # Rhythmic secondary rings in the recess make the actual passage depth legible.
        s.select("Vault")
        if gate["top"] > spring:
            for j in range(1, ceil(2*d/1.7)):
                y = -d+2*d*j/ceil(2*d/1.7)
                for i in range(18):
                    a,b = pi*i/18,pi*(i+1)/18
                    s.prism("Stone", [arch_point(gate,a,-.055),arch_point(gate,a,.04),
                                      arch_point(gate,b,.04),arch_point(gate,b,-.055)], y-.08,y+.08)
                for side in (-1, 1):
                    s.box("Stone", x+side*r, y, spring/2, .136, .16, spring)


def parapet(s, p, lod):
    a,d = p["width"]/2, p["depth"]/2
    e,h = p["eave"],p["height"]
    merlons = p["merlons"]
    mat = "Wall" if p["coverage"] == "wall" else "Front"
    thick = min(.44, d*.72)
    s.select("Battlements")
    for x,w in merlons:
        for y in (-d+thick/2, d-thick/2):
            s.box(mat if y < 0 else "Wall", x,y,(h+e)/2,w,thick,h-e)
            if not lod:
                s.box("Stone", x,y,h-.051,w+.042,thick+.064,.103)
    if p["coverage"] != "wall":
        pitch = (merlons[-1][0]-merlons[0][0])/(len(merlons)-1)
        n = max(1, round((2*d-thick)/pitch))
        for i in range(1,n):
            y = -d+thick/2+i*(2*d-thick)/n
            for sign in (-1,1):
                s.box("Wall", sign*(a-thick/2), y, (h+e)/2, thick, pitch*.54, h-e)
    if lod == 2:
        return
    s.select("StringCourse")
    for sign in (-1, 1):
        s.box(mat if sign < 0 else "Stone", 0, sign*d, e-.53, 2*a, .158, .182)
        if p["coverage"] != "wall":
            s.box("Stone", sign*a, 0, e-.53, .158, 2*d, .182)
    if not lod and p["coverage"] != "wall":
        s.select("Quoins")
        n = max(3, round((e-.65)/.49))
        for i in range(n):
            rise = (e-.65)/n
            w = min(.54 if i%2 else .36, a*.21)
            for u in (-1,1):
                for v in (-1,1):
                    s.box("Front" if v < 0 else "Wall", u*(a-w/2+.033),v*(d-.18),
                          rise*(i+.5),w,.45,rise-.009)


def roof(s,p,lod):
    a,d = p["width"]/2, p["depth"]/2
    e,h = p["eave"],p["height"]
    reach = max(a, p["projection"]/2)
    end = d+.23
    s.select("Roof")
    if p["roof"] == "battlement":
        parapet(s,p,lod)
    elif p["roof"] == "flat":
        s.box("Wall",0,0,h-.049,2*a+.13,2*d+.13,.103)
    elif p["roof"] == "gable":
        for sign in (-1,1):
            x = reach*sign
            s.prism("Roof", [(0,h-.114),(x,e-.114),(x,e),(0,h)],-end,end)
            if lod < 2:
                for v in (-1,1):
                    s.bar("Front" if v < 0 else "Oak", (0,h-.11),(x,e-.11),v*end,.16,.135)
                s.box("Oak",x*.96,0,e-.074,.116,2*end,.154)
            if not lod:
                count = max(3,round((h-e)/.24))
                for i in range(count):
                    u = (i+.97)/count
                    xa,za = u*x,h-u*(h-e)
                    s.box("Roof",xa,0,za,.05,2*end,.071)
        if lod < 2:
            s.box("Oak",0,0,h-.013,.147,2*end+.121,.106)
    else:
        r = min(a*.91,p["ridge_width"]/2)
        vertices = [(x,y,e) for x,y in ((-reach,-end),(reach,-end),(reach,end),(-reach,end))]
        vertices += [(-r,0,h),(r,0,h)]
        s.mesh("Front", vertices, [(0,1,5,4)])
        s.mesh("Roof", vertices, [(1,2,5),(2,3,4,5),(3,0,4)])
        if lod < 2:
            s.box("Oak",0,0,h-.018,2*r+.12,.139,.129)
            s.box("Oak",0,0,e-.045,2*reach,2*end,.092)
        if not lod:
            s.select("RafterEnds")
            n = max(2, round(2*a/.74))
            for i in range(n):
                for sign in (-1,1):
                    s.box("Oak", -a+(i+.5)*2*a/n,sign*d,e-.155,.144,.49,.198)


def frame(s, p, lod):
    a,d = p["width"]/2,p["depth"]/2
    e,h = p["eave"],p["height"]
    s.select("Bracing")
    storeys = max(1, round(e/2.87))
    for sign in (-1,1):
        with s.along((sign*a,-sign*d), (sign*a,sign*d)) as length:
            n = max(2, round(length/1.9))
            for i in range(n+1):
                s.box("Oak", i*length/n,0,e/2,.132,.136,e)
            for i in range(storeys):
                top = (i+1)*e/storeys
                s.box("Oak",length/2,-.024,top-.084,length,.127,.17)
                for j in (0,n-1):
                    a0 = length*j/n
                    x0,x1 = (a0,a0+length/n) if j==0 else (a0+length/n,a0)
                    s.bar("Oak",(x0,top-e/storeys+.24),(x1,top-.18),-.004,.124,.103)
    if p["roof"] == "gable":
        for y,mat in ((d,"Oak"),(-d,"Front")):
            s.bar(mat,(0,h-.116),(0,e+.822),y,.138,.107)
            for sign in (-1,1):
                s.bar(mat,(0,e+.8),(sign*a*.41,e+1.31),y,.125,.11)
    if not lod:
        for x in (-a,0,a):
            s.box("Oak",x,d,e/2,.123,.155,e)
        s.box("Oak",0,d,e-.08,2*a,.15,.142)


def room(s, p):
    a,d = p["width"]/2,p["depth"]/2
    ceiling = min(3.21,p["eave"]-.055)
    ceiling = max(ceiling,max(row["top"] for row in p["openings"] if row["kind"]=="door")+.24)
    if ceiling > p["eave"]:
        raise ValueError("Leave headroom above the door.")
    s.select("Floor")
    s.box("Oak",0,0,-.076,2*a-.05,2*d-.05,.14)
    count = max(2,round(2*a/.235))
    for i in range(count):
        s.box("Oak", -a+(i+.5)*2*a/count,0,-.055,2*a/count-.002,2*d,.11)
    s.select("Joists")
    s.box("Oak",0,0,ceiling+.055,2*a-.37,2*d-.37,.11)
    n = max(2,round(2*d/1.07))
    for i in range(n):
        s.box("Oak",0,-d+(i+.5)*2*d/n,ceiling-.09,2*a-.37,.153,.18)
    s.select("Settle")
    # Keep a generous unobstructed return strip behind the door sweep.
    for sign in (-1,1):
        s.box("Oak",sign*.65,d-.51,.21,.128,.362,.42)
    s.box("Oak",0,d-.51,.46,1.58,.44,.08)
    s.box("Oak",0,d-.32,.66,1.58,.073,.51)
    s.select("Brackets")
    for sign in (-1,1):
        x = sign*(a-.44)
        y = d*.25
        s.box("Iron",x,y,1.48,.41,.066,.059)
        s.turned("Iron",x,y,[(1.49,.044),(1.6,.107),(1.66,.111)],8)
        s.turned("Oak",x,y,[(1.66,.044),(1.78,.043),(1.793,.023)],8)
        s.light(x,y,1.91,24,.055)


def leaf(task, aperture):
    s = Lot(task)
    s.select("Planks")
    w,h = aperture["width"]-.116,aperture["top"]-.038
    count = max(4, round(w/.167))
    # A continuous core backs the plank joints. Give the leaf a 14 mm threshold gap.
    s.box("Oak",0,0,h/2+.007,w,.046,h-.014)
    for i in range(count):
        s.box("Front", -w/2+(i+.5)*w/count,0,h/2+.007,w/count-.002,.072,h-.014)
    s.select("Hinges")
    for sign in (-1,1):
        for z in (.22*h,.80*h):
            s.box("Iron",-.095*w,sign*.044,z,.776*w,.019,.071)
            for i in range(4):
                s.box("Iron", (-.41+.22*i)*w,sign*.059,z,.025,.02,.025)
        s.box("Iron",.335*w,sign*.059,1.042,.045,.069,.17)
    return s


def construct(task,p,lod):
    s = Lot(task)
    a,d = p["width"]/2,p["depth"]/2
    e = p["eave"]
    gate = p["portal"]
    solid = gate or p["coverage"] == "wall"
    facade(s,p,lod,-d,d if solid else -d+.217)
    if gate:
        s.select("Threshold")
        s.box("Stone",gate["x"],0,-.055,gate["width"],2*d,.11)
        if lod < 2:
            arch_trim(s,p,lod)
    if not solid:
        s.select("Returns")
        if p["roof"] == "gable":
            e = p["height"] - (p["height"]-e)*p["width"]/p["projection"]-.045
        for sign in (-1,1):
            s.box("Wall",sign*(a-.108),0,e/2,.216,2*d-.434,e)
        s.box("Wall",0,d-.108,e/2,2*a,.216,e)
        if p["roof"] == "gable":
            s.prism("Wall",[(-a,e),(a,e),(0,p["height"]-.077)],d-.216,d)
        if p["roof"] == "battlement":
            s.box("Stone",0,0,e-.073,2*a-.44,2*d-.44,.146)
        if not lod and p["coverage"] == "enterable":
            room(s,p)
        if p["finish"] == "timber" and lod < 2:
            frame(s,p,lod)
    roof(s,p,lod)
    return s
