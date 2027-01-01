import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector2,Vector3} from 'three'
import {observation,readLips,readBorder,SAMPLE_WIDTH} from '../web/lab/mouth/capture.js'

const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-8,`${x} and ${y}`)
function mouth(){
  const line=Array.from({length:33},(_,i)=>new Vector3((i-16)*.0015,.001*Math.cos(i*.5),0))
  const copy=()=>[line.map(p=>p.clone()),line.map(p=>p.clone())]
  return {rest:copy(),now:copy(),pre:line.map(()=>new Float64Array(8))}
}
function exposure(){
  const row=new Float64Array(SAMPLE_WIDTH)
  row[0]=row[76]=row[81]=row[83]=row[104]=1
  row[2]=-1
  row[102]=-24
  row[103]=24
  return row
}
test('a rest frame follows its own curved seam, even after a different open shape',()=>{
  const rig=mouth(),d=exposure()
  for(let i=0;i<33;i++){
    rig.now[0][i].y+=.003
    rig.now[1][i].y-=.007
    rig.pre[i][7]=.010
  }
  readLips(rig,d,1,0,null)
  for(let i=0;i<33;i++){
    near(rig.pre[i][7],0)
    for(const k of [0,1])near(rig.now[k][i].distanceTo(rig.rest[k][i]),0)
  }
})
test('a turned camera sees motion in both axes and independent coverage of each rim',()=>{
  const rig=mouth(),d=exposure()
  d[76]=.98;d[77]=.12;d[1]=.13;d[2]=-.97
  d[105]=1.7
  d.fill(8,10,43)
  d.fill(3,109,142)
  const cover=new Float64Array(66)
  cover[16]=.0002;cover[49]=.0006
  readLips(rig,d,0,0,cover)
  for(const k of [0,1]){
    const p=rig.now[k][16].clone().sub(rig.rest[k][16])
    near(d[76]*p.x+d[77]*p.y,.0017)
    near(d[1]*p.x+d[2]*p.y,k?.0076:-.0012)
  }
  near(rig.pre[16][7],rig.now[0][16].y-rig.now[1][16].y)
})
test('asymmetric horizontal motion can stop at an unobserved corner',()=>{
  for(const weight of [0,.5,1]){
    const rig=mouth(),d=exposure()
    d[0]=.5;d[81]=weight;d[105]=1;d[107]=-3;d[108]=2
    readLips(rig,d,1,0,null)
    for(const [j,x] of [[0,1-3*weight],[16,1],[32,1+2*weight]]){
      near(rig.now[0][j].x-rig.rest[0][j].x,.0005*x)
    }
  }
})
test('a closed press still moves material at the two red borders independently',()=>{
  const rig=mouth(),d=exposure()
  rig.brim=rig.now[0].map(()=>new Vector2())
  rig.borderRing=rig.now.map((a,k)=>a.map((p,i)=>[[33*k+i,0]]))
  rig.shift=new Float64Array(4*66)
  const rest=new Float64Array(4*66)
  rig.motion={row:0}
  rig.face={psi:new Float32Array(2),rest}
  rig.lies=(v,psi,p)=>p.fromArray(rest,4*v)
  for(let i=0;i<66;i++){
    rest[4*i]=(i%33-16)*.0015
    rest[4*i+1]=i<33?.008:-.009
  }
  d.fill(.8,142,151)
  d.fill(-1.6,151,160)
  readBorder(rig,d,null,new Float32Array(66),.003)
  near(rig.brim[16].x,-.0008)
  near(rig.brim[16].y,.0016)
  near(rig.brim[0].length(),0)
  near(rig.brim[32].length(),0)
})
test('switching to an older camera track clears the displacement flag',()=>{
  const out=new Float32Array(SAMPLE_WIDTH)
  const a=exposure(),b=exposure()
  a[0]=0
  observation([a,b],.5,1,out)
  near(out[104],1)
  for(const n of [104,102,83,82]){
    out[104]=1
    observation([a.slice(0,n),b.slice(0,n)],.3,1,out)
    near(out[104],0)
  }
})
