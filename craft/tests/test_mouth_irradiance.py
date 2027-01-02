"""Integrate visible area independently of the dental shading program."""
import json
from pathlib import Path
import subprocess
import unittest

import numpy as np
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = r"""({source,count,scenes,expression})=>{
  const c=document.createElement('canvas')
  c.width=c.height=1
  const gl=c.getContext('webgl2',{antialias:false})
  if(!gl)return null
  const p=gl.createProgram()
  function shader(stage,source){
    const s=gl.createShader(stage)
    gl.shaderSource(s,source);gl.compileShader(s)
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s))
    gl.attachShader(p,s)
  }
  shader(gl.VERTEX_SHADER,`#version 300 es
    void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}`)
  shader(gl.FRAGMENT_SHADER,`#version 300 es
    precision highp float;
    uniform vec3 rim[${count}],axis;
    out vec4 shown;
    vec2 mouthBehind(vec3 p){return vec2(0.);}
    vec3 mouthRim(int i,vec3 p,vec2 behind){return normalize(rim[i]);}
    ${source}
    void main(){
      ${expression||'float f=mouthView(vec3(0.),axis);'}
      shown=vec4(f,f,f,1.);
    }`)
  gl.linkProgram(p)
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p))
  gl.useProgram(p)
  const rgb=new Uint8Array(4)
  return scenes.map(({rim,axis})=>{
    gl.uniform3fv(gl.getUniformLocation(p,'rim'),rim.flat())
    gl.uniform3fv(gl.getUniformLocation(p,'axis'),axis)
    gl.drawArrays(gl.TRIANGLES,0,3)
    gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,rgb)
    return rgb[0]
  })
}"""


class ApertureTest(unittest.TestCase):
    def test_curved_arch_intersection_from_behind_the_incisors(self):
        # A wide ray to a corner crosses the side of the arch before
        # reaching the frontal plane. A correction at the latter depth
        # can put an entire row on the wrong side of the tongue.
        code = subprocess.check_output([
            "node", "--input-type=module", "-e", """
            import {Cave} from './web/lab/mouth/cave.js'
            const f=Cave.pars
            console.log(f.slice(f.indexOf('vec4 mouthRow('),f.indexOf('vec3 mouthNear(')))
            """
        ], cwd=ROOT, text=True)
        harness = SAMPLE.replace("vec2 mouthBehind(vec3 p){return vec2(0.);}","").replace(
            "vec3 mouthRim(int i,vec3 p,vec2 behind){return normalize(rim[i]);}", "")
        args = dict(count=2, scenes=[], source="""
            vec3 mouthHole[22],mouthBulge[22];
            vec4 mouthBite[17];
            const vec2 mouthSpan=vec2(-.032,250.);
            #define MOUTH_WALLS vec2(1.)
        """+code, expression="""
            for(int j=0;j<17;j++){
                float s=float(j-8)/8.,r=s*s;
                mouthBite[j]=vec4(.002+.0015*r,.020-.017*r,-.001-.001*r,.017-.016*r);
            }
            int i=axis.x>0.?0:21;
            mouthBulge[i]=mouthHole[i]=rim[1];
            float f=.5+.5*mouthRim(i,rim[0],mouthBehind(rim[0])).y;
        """)
        expected = []
        grid = np.linspace(-32.,32.,17)
        for upper in (True, False):
            q = (grid/32.)**2
            y,z = (2+1.5*q,20-17*q) if upper else (-1-q,17-16*q)
            for x0 in (-11.,0.,11.):
                for z0 in (-5.,7.,12.):
                    for xt in (-26.,-14.,x0,14.,26.):
                        p = np.array([x0, -3. if upper else 3., z0])
                        dest = np.array([xt, 11. if upper else -10., 29.-16.*(xt/26.)**2])
                        d = dest-p
                        # Independently bracket a crossing along the ray.
                        a,b = 0.,1.
                        if p[2]<np.interp(p[0],grid,z) and dest[2]>np.interp(xt,grid,z):
                            for _ in range(40):
                                t = .5*(a+b)
                                v = p+t*d
                                if v[2]<np.interp(v[0],grid,z):
                                    a=t
                                else:
                                    b=t
                            dy = (np.interp(v[0],grid,y)-p[1])/t
                            d[1] = min(dy,d[1]) if upper else max(dy,d[1])
                        expected.append(.5+.5*d[1]/np.linalg.norm(d))
                        args["scenes"].append(dict(rim=(np.stack([p,dest])/1000).tolist(),
                                                   axis=[1 if upper else -1,0.,0.]))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            try:
                results = browser.new_page().evaluate(harness,args)
            finally:
                browser.close()
        if results is None:
            self.skipTest("WebGL2 unavailable")
        np.testing.assert_allclose(np.array(results)/255, expected, rtol=0, atol=.003)

    def test_pulled_lip_cannot_erase_a_visible_ray(self):
        # The corners bend far back. An eye ray can meet the same apparent
        # horizontal position twice. Test points *behind* many real openings
        # on a synthetic curved rim, plus two definite misses.
        source = subprocess.check_output([
            "node", "--input-type=module", "-e",
            "import {covered} from './web/lab/mouth/under.js'; console.log(covered(33))"
        ], cwd=ROOT, text=True)
        args = dict(count=67, scenes=[], source="""
            vec3 mouthUpper[33],mouthLower[33];
            #define mouthEye axis
        """+source, expression="""
            for(int i=0;i<33;i++){mouthUpper[i]=rim[i];mouthLower[i]=rim[i+33];}
            float f=mouthCovered(rim[66])?1.:0.;
        """)
        t = np.linspace(-1, 1, 33)
        x, y, z = t*.034, .012*(1-t*t), .030*(1-t*t)
        hi, low = np.stack([x, y+.005*t*t, z], 1), np.stack([x, -y+.005*t*t, z], 1)
        def add(p, eye):
            args["scenes"].append(dict(rim=np.vstack([hi,low,p]).tolist(),axis=eye))
        for angle in (-53, -45, -32, 0, 32, 45, 53):
            theta = np.deg2rad(angle)
            eye = [float(.5*np.sin(theta)), .018, float(.5*np.cos(theta))]
            for i in range(32):
                u, l = (row[i]*.42+row[i+1]*.58 for row in (hi,low))
                for v in (.04,.96):
                    q = u+v*(l-u)
                    add(q+.09*(q-eye),eye)
        add([0.,.04,-.01],[0.,0.,.6])
        add([.06,0.,-.01],[0.,0.,.6])
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            try:
                results = browser.new_page().evaluate(SAMPLE,args)
            finally:
                browser.close()
        if results is None:
            self.skipTest("WebGL2 unavailable")
        self.assertEqual(results, [0]*(len(results)-2)+[255,255])

    def test_lower_enamel_orientation_tracks_the_jaw(self):
        # View-independent soft lighting must never turn a chewing surface
        # through the tooth and into the tongue as its normal crosses a flank.
        form = subprocess.check_output([
            "node", "--input-type=module", "-e",
            "import {enamel} from './web/lab/mouth/enamel.js'; console.log(enamel.form)"
        ], cwd=ROOT, text=True)
        args = dict(count=3, scenes=[], source="""
            #define LOWER_ARCH
        """, expression="""
            mat3 mouthTurn=mat3(rim[0],rim[1],rim[2]),mouthSide=mat3(1.);
            vec3 normal=axis,mouthArch=vec3(0.),vRest=vec3(0.,0.,1.);
            vec2 toothAxis=vec2(0.);
            vec4 vTone=vec4(1.);
            float mouthSoft=0.;
        """+form+"""
            float f=max(length(mouthArch-rim[2]),length(normal-axis));
        """)
        for angle in (0., .1, .2, .4):
            c, s = np.cos(angle), np.sin(angle)
            rows = np.array([[1.,0.,0.],[0.,c,s],[0.,-s,c]])
            for cosine in (-1.,-.8,-.4,-.23,-.15,-.1,1.):
                n = cosine*rows[2]+np.sqrt(1.-cosine*cosine)*rows[1]
                args["scenes"].append(dict(rim=rows.tolist(),axis=n.tolist()))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            try:
                results = browser.new_page().evaluate(SAMPLE,args)
            finally:
                browser.close()
        if results is None:
            self.skipTest("WebGL2 unavailable")
        self.assertEqual(results, [0]*len(args["scenes"]))

    def test_return_between_crowns_preserves_the_visible_opening(self):
        # A uniform diffuse neighbour that receives the same flux as
        # this point returns a geometric series. The wall, neighbour
        # and visible exterior share a single projected hemisphere.
        result = subprocess.check_output([
            "node", "--input-type=module", "-e", """
            import {Cave} from './web/lab/mouth/cave.js'
            const f=Cave.light
            function part(first,last){
              const a=f.indexOf(first),b=f.indexOf(last,a)
              if(a<0||b<=a)throw Error('Missing interreflection')
              return f.slice(a,b)
            }
            console.log(JSON.stringify([
              part('float round_=','float in_='),
              part('vec3 backlight=', '#endif')
            ]))
            """
        ], cwd=ROOT, text=True)
        a, b = json.loads(result)
        args = dict(count=1, scenes=[], source="""
            #define MOUTH_SOFT 1.
            struct Surface { vec3 diffuseColor; };
            struct Diffuse { vec3 indirectDiffuse; vec3 directDiffuse; };
        """, expression="""
            float view=axis.x,insideW=axis.y,scatter=axis.z;
            vec3 mf=vec3(0.,0.,1.),insideN=-mf;
            vec4 vAdjacent=vec4(0.,0.,rim[0].y,rim[0].x);
            vec3 mouthBounce=vec3(.16),mouthFlesh=vec3(0.);
            Surface material=Surface(vec3(rim[0].z));
        """ + a + """
            Diffuse reflectedLight=Diffuse(material.diffuseColor*(back_+view*.75),
                                         material.diffuseColor*view*.25);
        """ + b + """
            float f=reflectedLight.indirectDiffuse.g+reflectedLight.directDiffuse.g;
        """)
        expected = []
        for view in (0., .1, .6, 1.):
            for face, size in ((1., 0.), (0., .6), (1., .3), (1., 1.), (-1., .8)):
                for inside, scatter in ((0., 0.), (.15, 1.), (1., 1.)):
                    for albedo in (.44, .9):
                        args["scenes"].append(dict(rim=[[size, face, albedo]], axis=[view, inside, scatter]))
                        cosine = ((1-inside)*max(face, 0.) + inside*max(-face, 0.))
                        block = min(1-view, cosine * (1-(1-size)**2))*scatter
                        incident = view + .16*(1-view-block)
                        energy = 0.
                        for _ in range(150):
                            energy = albedo*(incident+block*energy)
                        self.assertTrue(0 <= energy <= 1.)
                        expected.append(energy)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            try:
                results = browser.new_page().evaluate(SAMPLE, args)
            finally:
                browser.close()
        if results is None:
            self.skipTest("WebGL2 unavailable")
        np.testing.assert_allclose(np.array(results)/255, expected, rtol=0, atol=.003)

    def test_diffuse_light_tracks_the_surface_in_camera_space(self):
        # The cosine integral of L(w) = .5 + .375 w.x is pi*(.5+.25 n.x).
        # Rotate the head by 90 degrees. A glossy room lookup, a flipped basis
        # or treating the irradiance as radiance all give different results.
        result = subprocess.check_output([
            "node", "--input-type=module", "-e", """
            import {Cave} from './web/lab/mouth/cave.js'
            const f=Cave.shade('')
            const first=f.indexOf('vec3 mouthSky('), last=f.indexOf('#endif',first)
            if(first<0||last<=first)throw Error('Missing diffuse room term')
            if(!Cave.light.includes('mouthSky(outWindow,outerView)'))throw Error('Opening missing')
            console.log(JSON.stringify(f.slice(first,last)))
            """
        ], cwd=ROOT, text=True)
        args = {
            "source": """
                const float RECIPROCAL_PI=1./3.14159265359;
                const mat3 mouthSide=mat3(0.,0.,1.,0.,1.,0.,-1.,0.,0.);
                const mat3 envMapRotation=mat3(1.);
                const mat4 viewMatrix=mat4(1.);
                const float envMapIntensity=1.,envMap=0.;
                vec3 inverseTransformDirection(vec3 v,mat4 m){return (vec4(v,0.)*m).xyz;}
                vec3 getIBLIrradiance(vec3 n){return vec3(3.14159265359*(.5+.25*n.x));}
                vec4 textureCubeUV(float unused,vec3 d,float r){return vec4(.5+.375*d.x);}
            """ + json.loads(result),
            "expression": "float f=mouthSky(axis,rim[0].z).r;",
            "count": 2,
            "scenes": [
                {"axis": [float(np.sin(a)),0.,float(np.cos(a))], "rim": [[0.,0.,1.]]*2}
                for a in np.linspace(0.,2*np.pi,17)
            ],
        }
        # A clipped aperture centred on a different ray must see the
        # radiance there. Its cosine factor can be below the area if
        # the surface is tilted. A closed opening contributes no light.
        expected = [.5+.25*q["axis"][2] for q in args["scenes"]]
        expected += [0., 0., .875*.25, .125*.25, .125*.1]
        args["scenes"].extend(
            {"axis": [0., 0., axis], "rim": [[0., 0., cosine]]*2}
            for axis, cosine in ((0., 0.), (.25, 0.), (.25, .25), (-.25, .25), (-.25, .1))
        )
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            try:
                results = browser.new_page().evaluate(SAMPLE,args)
            finally:
                browser.close()
        if results is None:
            self.skipTest("WebGL2 unavailable")
        np.testing.assert_allclose(np.array(results)/255, expected, rtol=0, atol=.003)

    def test_only_the_visible_arc_can_shade_the_upper_lip(self):
        # The lower rim can pass behind the tangent plane while speaking.
        # Integrate the visible cosine hemisphere by independent quadrature.
        shader = subprocess.check_output([
            "node", "--input-type=module", "-e", """
            import {Red} from './web/lab/mouth/red.js'
            const f=Red.pars
            console.log(f.slice(f.indexOf('float mouthBlocked('),f.indexOf('void mouthMeet(')))
            """
        ], cwd=ROOT, text=True)
        args = dict(count=1, scenes=[], source=shader,
                    expression="float f=mouthBlocked(axis.x,axis.y);")
        samples = np.linspace(-np.pi/2, np.pi/2, 8193)
        w = np.cos(samples)
        expected = []
        for angle in (0., .45, 1.15, 1.53, np.pi/2, 1.59, 2., 2.45, 2.9, np.pi):
            for width in (0., .07, .24, .65, 1.2, 1.57):
                args["scenes"].append(dict(axis=[angle, width, 0.], rim=[[0., 0., 0.]]))
                expected.append(w[np.abs(samples-angle) < width].sum() / w.sum())
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            try:
                results = browser.new_page().evaluate(SAMPLE, args)
            finally:
                browser.close()
        if results is None:
            self.skipTest("WebGL2 unavailable")
        np.testing.assert_allclose(np.asarray(results)/255, expected, rtol=0, atol=.003)

    def test_projected_solid_angle(self):
        # Use the actual interpolated shader, replacing only the shape of the
        # aperture with a rectangle on z=1, whose form factor can be integrated.
        result = subprocess.check_output([
            "node", "--input-type=module", "-e", """
            import {Cave} from './web/lab/mouth/cave.js'
            const f=Cave.pars
            const source=f.slice(f.indexOf('vec3 mouthArc('),f.indexOf('float mouthSheet('))
            console.log(JSON.stringify({source,count:+source.match(/i<=(\\d+);/)[1]}))
            """
        ], cwd=ROOT, text=True)
        args = json.loads(result)
        scenes, expected = [], []
        for half, dx, dy in [(1,0.,0.), (4,0.,.6), (2,1.3,-.6), (1,-2.,1.4)]:
            # Individual pixels are integrated in the plane of the opening.
            xx = (np.arange(272)+.5)/136. - 1
            X, Y = np.meshgrid(xx*half+dx,xx+dy)
            norm2 = 1+X*X+Y*Y
            x = np.linspace(-half,half,args["count"]//2)+dx
            corners = [[float(i),dy+1.,1.] for i in x] + [[float(i),dy-1.,1.] for i in x[::-1]]
            for theta in np.arange(0.,361.,15.):
                a = np.deg2rad(theta)
                axis = [float(.8*np.sin(a)), float(.6*np.sin(a)), float(np.cos(a))]
                scenes.append(dict(rim=corners,axis=axis))
                cosine = np.maximum(0.,axis[0]*X+axis[1]*Y+axis[2])
                expected.append(4*half/np.pi*np.mean(cosine/norm2**2))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            try:
                results = browser.new_page().evaluate(SAMPLE,dict(args,scenes=scenes))
            finally:
                browser.close()
        if results is None:
            self.skipTest("WebGL2 unavailable")
        np.testing.assert_allclose(np.array(results)/255, expected, rtol=0, atol=.003)
