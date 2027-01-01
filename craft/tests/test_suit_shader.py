"""Sample the actual clothing shader on a small WebGL2 canvas, without character assets."""
import json
from pathlib import Path
import subprocess
import unittest

import numpy as np
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = r"""source => {
  const size=16, canvas=document.createElement('canvas')
  canvas.width=canvas.height=size
  const gl=canvas.getContext('webgl2',{antialias:false})
  if(!gl) return null
  const program=gl.createProgram()
  function compile(kind, code){
    const sh=gl.createShader(kind)
    gl.shaderSource(sh,code)
    gl.compileShader(sh)
    if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh))
    gl.attachShader(program,sh)
  }
  compile(gl.VERTEX_SHADER,`#version 300 es
    precision highp float;
    uniform vec3 pixel;
    out float vSuit;
    out vec3 vStageRest;
    void main(){
      vec2 p=gl_VertexID==0?vec2(-1.,-1.):gl_VertexID==1?vec2(3.,-1.):vec2(-1.,3.);
      gl_Position=vec4(p,0.,1.);
      vStageRest=vec3(p.x,0.,p.y);
      vSuit=.008+dot(pixel.xy,p*8.-.5)+pixel.z;
    }`)
  compile(gl.FRAGMENT_SHADER,`#version 300 es
    precision highp float;
    #define varying in
    out vec4 shown;
    ${source.replaceAll(/#include <[^>]+>/g,'')}
  `)
  gl.linkProgram(program)
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  gl.disable(gl.DITHER)
  gl.uniform1f(gl.getUniformLocation(program,'suitKept'),1)
  gl.uniform1f(gl.getUniformLocation(program,'suitTop'),10)
  const readings=[], rgb=new Uint8Array(4)
  for(const [x,y] of [[.0003,0],[.0015,0],[0,.0045],[.003,.003],[.001,.0025],[.004,.0002]]){
    for(let i=-16;i<=16;i++){
      const offset=(x+y)*i/32
      gl.uniform3f(gl.getUniformLocation(program,'pixel'),x,y,offset)
      gl.drawArrays(gl.TRIANGLES,0,3)
      gl.readPixels(8,8,1,1,gl.RGBA,gl.UNSIGNED_BYTE,rgb)
      readings.push([x,y,offset,rgb[0]])
    }
  }
  if(gl.getError()!==gl.NO_ERROR)throw Error('WebGL read failed')
  return readings
}"""


class SuitTests(unittest.TestCase):
    def test_sewn_line_follows_pixel_coverage(self):
        # The sample is restricted to the stitched band on the permanent layer.
        shader = subprocess.check_output([
            "node", "--input-type=module", "-e", """
            import {suitEdit} from './web/lab/suit.js'
            const f={uniforms:{},fragmentShader:`#include <common>
              void main(){
                vec4 diffuseColor=vec4(0.);
                #include <color_fragment>
                shown=vec4(diffuseColor.rgb,1.);
              }`}
            suitEdit({})(f)
            console.log(JSON.stringify(f.fragmentShader))
            """], cwd=ROOT, text=True)
        with sync_playwright() as pw:
            chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
            if not chrome.exists() and not Path(pw.chromium.executable_path).exists():
                self.skipTest("Chromium is unavailable")
            browser = pw.chromium.launch(channel="chrome" if chrome.exists() else None, args=["--use-angle=metal"] if chrome.exists() else [])
            try:
                samples = browser.new_page().evaluate(SAMPLE, json.loads(shader))
            finally:
                browser.close()
        if samples is None:
            self.skipTest("WebGL2 is unavailable")
        self.assertEqual(len(samples), 198)
        # Independent numerical integration, including steep and diagonal edges.
        x = (np.arange(512) + 0.5) / 512 - 0.5
        for dx, dy, offset, red in samples:
            d = offset + x * dx + x[:, None] * dy
            band = (d < 0).mean()
            thread = (abs(d) < 0.0006).mean()
            expected = 0.235 * (1 + 0.0875 * band) * (1 - 0.45 * thread)
            self.assertLessEqual(abs(red - 255 * expected), 1.2, (dx, dy, offset))
