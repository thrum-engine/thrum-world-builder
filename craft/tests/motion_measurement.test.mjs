import {speaking} from '../web/lab/presence/talk.js'
import {Filmed} from '../web/lab/speech/filmed.js'
import test from 'node:test'
import assert from 'node:assert/strict'
import {Matrix3,Vector3} from 'three'
import {readJaw,readLips,silhouette,observation,SAMPLE_WIDTH} from '../web/lab/mouth/capture.js'
import {shoulders,addShoulders} from '../web/lab/presence/shoulders.js'


test('a measured dental gap refines the bone inside the recorded chin',()=>{
  const edge=[0,0,0,0],lips={
    axis:[0,0],data:{edge_upper:edge,edge_lower:edge},
    cutting:[new Vector3(),new Vector3()]
  }
  const jaw={
    turn:new Matrix3(),move:new Vector3(),
    pose(a){this.move.y=-a*.001}
  }
  const asked={open:3,forward:0,side:0},d=new Float32Array(43)
  d[0]=1;d[2]=-1;d[5]=d[7]=d[9]=1;d[8]=7
  const recorded=readJaw(lips,jaw,asked,d)
  assert.ok(Math.abs(asked.open-7)<1e-6)
  assert.equal(asked.open-recorded,0)
  assert.equal(readJaw(lips,jaw,asked,null),recorded)
  d[7]=d[9]=0;d[26]=9;d[4]=4
  assert.equal(readJaw(lips,jaw,asked,d),recorded)
  d[26]=15;d[0]=.5
  assert.ok(Math.abs(readJaw(lips,jaw,asked,d)-9)<1e-6)
  jaw.pose=()=>{}
  assert.equal(readJaw(lips,jaw,asked,d),asked.open)
})

test('a recorded expression hands back to idle once, without an extra reaction',()=>{
  const take={text:'Hey.',seconds:1,words:[[0,3,.15,.65]],sounds:[['e',.25,.4,.5]],feel:{Joy:.85}}
  const cues=face=>speaking({...take,face},()=>.5)
  assert.ok(cues(null).some(c=>c.what==='glow'))
  assert.ok(cues({blinks:[]}).some(c=>c.what==='glow'))
  const recorded=cues({capture:{clock:'camera'},blinks:[.42]})
  assert.equal(recorded.filter(c=>c.what==='glow').length,0)
  assert.equal(recorded.filter(c=>c.what==='blink').length,1)
  assert.ok(recorded.some(c=>c.what==='breathe'))
  assert.ok(!recorded.some(c=>['lean','gesture','beat','sink','start'].includes(c.what)))
})

test('measured eyelids use the irregular camera samples and generate no extra blink',()=>{
  const take={text:'Hey.',seconds:1,words:[[0,3,.15,.65]],sounds:[['e',.25,.4,.5]],feel:{Joy:.85}}
  const face={numbers:1,samples:73,scale:.001,turn:.001,rate:24,from:12,capture:{clock:'camera'},
    blinks:[.4],blinkTrack:[[.31,0],[.4,1],[.43,.5],[.5,0]]}
  const f=new Filmed(face,new Int16Array(73*4),v=>v,take)
  assert.ok(!speaking({...take,face},()=>.5).some(c=>c.what==='blink'))
  assert.equal(f.blink(-1),0)
  assert.equal(f.blink(.4),1)
  assert.equal(f.blink(.43),.5)
  assert.ok(Math.abs(f.blink(.465)-.25)<1e-8)
  assert.equal(f.blink(1.5),0)
  delete face.blinkTrack
  assert.equal(f.blink(.4),0)
})

test('the rolled lower lip is measured at the jaw position used to draw it',()=>{
  const N=33,seam=()=>Array.from({length:N},(_,i)=>new Vector3((i-16)*.002,0,0))
  const inner=[0,1].map(()=>Array.from({length:N},()=>[]))
  inner[1][16].push(7)
  const lips={now:[seam(),seam()],rest:[seam(),seam()],inner,
    motion:{row:0},face:{psi:new Float32Array(2)},
    lies(v,psi,p,jaw){assert.equal(v,7);p.set(0,.004,0).applyMatrix3(jaw.turn).add(jaw.move)}}
  const d=new Float32Array(82)
  d[2]=-1;d[26]=10
  const pose={turn:new Matrix3(),move:new Vector3()}
  const measured=()=>silhouette(lips,d,pose)[N+16]
  assert.ok(Math.abs(measured()-.002)<1e-8)
  pose.move.y=-.004
  assert.ok(Math.abs(measured())<1e-8)
  d[26]=0;pose.move.y=.001
  assert.equal(measured(),0)
})

test('visible contour follows a tilted camera when a lining falls behind the control',()=>{
  const N=33, side=.6, up=.8
  const seam=()=>Array.from({length:N},(_,i)=>new Vector3((i-16)*.002,0,0))
  const inner=[0,1].map(()=>Array.from({length:N},()=>[]))
  for(let i=15;i<=17;i++)inner[1][i].push(i)
  // 3 mm to the right in head space would fall outside this interval.
  // Looking along the filmed ray, the sample sits over its own section.
  const lips={now:[seam(),seam()],rest:[seam(),seam()],inner,
    motion:{row:0},face:{psi:new Float32Array(2)},
    lies(v,psi,p){p.set((v-16)*.002+.003,-.001,-.004)}}
  const d=new Float32Array(83)
  d[76]=up;d[78]=side;d[2]=-1;d[25]=d[26]=d[27]=10
  assert.ok(Math.abs(silhouette(lips,d,{})[N+16]+.001)<1e-8)
  for(const a of inner[1])a.length=0
  assert.equal(silhouette(lips,d,{})[N+16],0)
})

test('the last recorded pose lasts to its own frame, independent of the mood label',()=>{
  const take={numbers:1,samples:73,scale:.001,turn:.001,rate:24,from:12,capture:{clock:'camera'}}
  const make=feel=>new Filmed(take,new Int16Array(73*4),v=>v,{seconds:2,feel})
  const calm=make({}),joy=make({Joy:.9})
  assert.equal(joy.level(2.5),1)
  assert.equal(joy.level(2.75),.5)
  assert.equal(joy.level(3),0)
  assert.equal(joy.alone(3.1),0)
  for(let i=0;i<100;i++)assert.equal(joy.level(i/24),calm.level(i/24))
  delete take.capture
  assert.ok(make({Joy:.9}).level(3)>0)
})

test('seeing the incisors cannot raise the two recorded corners',()=>{
  function seam(dental){
    const arc=y=>Array.from({length:33},(_,i)=>new Vector3((i-16)*.001,y,0))
    const now=[arc(.008),arc(-.008)],pre=now[0].map(()=>new Float64Array(8))
    const d=new Float64Array(82)
    d[0]=1;d[2]=-1;d[76]=1
    d[4]=dental;d[5]=1
    for(let i=0;i<33;i++){
      d[10+i]=Math.min(i,32-i)
      d[43+i]=(i-16)/8
    }
    const edge=[0,0,0,0]
    const lips={now,pre,rest:now,axis:[0,0],jaw:{turn:new Matrix3(),move:new Vector3()},data:{edge_upper:edge,edge_lower:edge}}
    readLips(lips,d,0,0,null,.001)
    return now.map(row=>row.map(p=>p.y*1000))
  }
  const registered=seam(8),shifted=seam(6)
  for(const [i,row] of shifted.entries()){
    const dy=row.map((y,j)=>y-registered[i][j])
    assert.ok(Math.abs(row[0]-2)<1e-8)
    assert.ok(Math.abs(row[32]+2)<1e-8)
    assert.ok(Math.abs(dy[16]+2)<1e-8)
    for(let j=1;j<=16;j++){
      assert.ok(Math.abs(dy[j]-dy[32-j])<1e-8)
      assert.ok(dy[j]<dy[j-1])
    }
  }
})

test('one exposure, separate upper and lower rays on steep openings',()=>{
  const arc=y=>Array.from({length:33},(_,i)=>new Vector3((i-16)*.001,y,0))
  const now=[arc(.008),arc(-.008)],pre=now[0].map(()=>new Float64Array(8))
  const d=new Float64Array(82)
  d[0]=1;d[2]=-1;d[76]=1
  for(let i=0;i<33;i++)d[10+i]=Math.min(i,32-i)
  now[0][4].x=-.013
  now[1][4].x=-.011
  const edge=[0,0,0,0]
  const lips={now,pre,rest:now,axis:[0,0],jaw:{turn:new Matrix3(),move:new Vector3()},data:{edge_upper:edge,edge_lower:edge}}
  readLips(lips,d,0,0,null,.001)
  assert.ok(Math.abs(now[0][4].y-.0015)<1e-7)
  assert.ok(Math.abs(now[1][4].y+.0025)<1e-7)
  assert.ok(Math.abs(pre[4][7]+.012)<1e-7)
  assert.equal(now[0][16].y,.008)
  assert.equal(now[1][16].y,-.008)
})

test('filmed shoulders scale to new anatomy and keep exposure times',()=>{
  const rows=[[-.5,0,0,0,0,0],[.5,.04,.05,-.02,.01,-.01]]
  const said={shoulder:new Float64Array(6)}
  addShoulders(rows,0,.65,said.shoulder)
  const a=shoulders(said,.5),b=shoulders(said,.25)
  assert.equal(a.mix,.65)
  assert.equal(a.x,.01)
  assert.equal(a.y,2*b.y)
  assert.equal(a.yaw,b.yaw)
  assert.equal(a.roll,-.005)
  addShoulders(rows,1,.35,said.shoulder)
  const mix=shoulders(said,.5)
  assert.equal(mix.mix,1)
  assert.ok(Math.abs(mix.z+.00675)<1e-8)
  said.shoulder.fill(0)
  assert.equal(shoulders(said,.5),null)
  assert.equal(shoulders(null,.5),null)
})

test('hidden lower incisors bound the opening only on the matching exposure',()=>{
  const edge=[0,0,0,0]
  const limits=new Float32Array([10,1,0,0])
  const lips={axis:[0,0],data:{edge_upper:edge,edge_lower:edge},
    cutting:[new Vector3(),new Vector3()],
    recordings:{takes:new Map([['test',{frames:2,limit:limits}]])}}
  const jaw={turn:new Matrix3(),move:new Vector3(),pose(a){this.move.y=-a*.001}}
  const rows=[0,1].map(t=>{
    const row=new Float32Array(SAMPLE_WIDTH)
    row[0]=t;row[2]=-1;row[104]=1
    return row
  })
  rows[0][8]=21 // no observed edge, arbitrary interpolation
  rows[1][5]=rows[1][7]=rows[1][9]=1
  rows[1][8]=4
  const buffer=new Float32Array(SAMPLE_WIDTH)
  function check(t,start,expect,weight=1,key='test'){
    const d=observation(rows,t,weight,buffer,key)
    const actual=readJaw(lips,jaw,{open:start,forward:0,side:0},d)
    assert.ok(Math.abs(actual-expect)<1e-6,actual+' != '+expect)
  }
  check(0,6,10)
  check(0,12,12)
  check(0,6,7,.25)
  check(.25,6,8.5)
  check(.5,6,7)
  check(1,6,4)
  check(0,6,6,1,'other')
  // An upper incisor and tissue behind the lip describe one constraint.
  rows[0][5]=1;rows[0][4]=2;rows[0][26]=10
  check(0,6,10)
  rows[0][26]=14
  check(0,6,12)
  limits[1]=.5
  rows[0][5]=0
  check(0,6,8)
  lips.recordings.takes.get('test').frames=3
  assert.throws(()=>check(0,6,8),/recorded lip/)
})
