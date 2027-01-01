// What the parts of the eyes cost on the graphics card. Other programs use the card at the same time, so every choice is drawn in turn, many
// times over, and the fastest runs are what counts. Works on the eyes' own page and on the playground.

// page: {gl, frame()} draws one whole frame. choices: name -> function that changes something and returns how to undo it.
export async function meter(page,choices,{rounds=14,frames=3,warm=1}={}){
  const {gl}=page,timer=gl.getExtension('EXT_disjoint_timer_query_webgl2'),px=new Uint8Array(4),wait=()=>gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px)
  const names=Object.keys(choices),got=Object.fromEntries(names.map(n=>[n,{card:[],whole:[],script:[]}])),pause=()=>new Promise(r=>setTimeout(r))
  for(let r=0;r<rounds;r++){
    const order=names.map((n,i)=>names[(i*(r%2?1:names.length-1)+r)%names.length])
    for(const n of new Set([...order,...names])){
      const undo=choices[n]()
      for(let i=0;i<warm;i++)page.frame()
      wait()
      const q=timer?gl.createQuery():null,start=performance.now()
      if(q)gl.beginQuery(timer.TIME_ELAPSED_EXT,q)
      for(let i=0;i<frames;i++)page.frame()
      const script=performance.now()-start
      if(q)gl.endQuery(timer.TIME_ELAPSED_EXT)
      wait()
      got[n].whole.push((performance.now()-start)/frames);got[n].script.push(script/frames)
      undo?.()
      if(q){
        for(let i=0;i<60&&!gl.getQueryParameter(q,gl.QUERY_RESULT_AVAILABLE);i++)await pause()
        if(gl.getQueryParameter(q,gl.QUERY_RESULT_AVAILABLE)&&!gl.getParameter(timer.GPU_DISJOINT_EXT))got[n].card.push(gl.getQueryParameter(q,gl.QUERY_RESULT)/1e6/frames)
        gl.deleteQuery(q)
      }else await pause()
    }
  }
  const at=(l,p)=>l.length?+l.sort((a,b)=>a-b)[Math.floor(p*(l.length-1))].toFixed(2):null
  return Object.fromEntries(names.map(n=>[n,{card:[at(got[n].card,0),at(got[n].card,.2),at(got[n].card,.5)],whole:[at(got[n].whole,0),at(got[n].whole,.2)],script:at(got[n].script,.2)}]))
}

// The playground, with its own clock and timer held still.
export function playground(play){
  const {cost,stage}=play
  play.hold(true);cost.hold=true
  const was={open:cost.open,close:cost.close};cost.open=()=>{};cost.close=()=>{}
  return {gl:stage.renderer.getContext(),frame:()=>play.advance(1/60),done(){Object.assign(cost,was);cost.hold=false;play.hold(false)}}
}

// How often each of my meshes is drawn in one frame, and with how many triangles.
export function draws(page,meshes){
  const out={},undo=[]
  for(const m of meshes){
    out[m.name]={picture:0,shadow:0,triangles:0}
    for(const [k,slot] of [['onBeforeRender','picture'],['onBeforeShadow','shadow']]){
      const had=Object.hasOwn(m,k),was=m[k]
      m[k]=function(...a){was.apply(this,a);const g=m.geometry,n=Math.min(g.index?.count??g.attributes.position.count,g.drawRange.count);out[m.name][slot]++;out[m.name].triangles+=n/3}
      undo.push(()=>{if(had)m[k]=was;else delete m[k]})
    }
  }
  page.frame()
  undo.forEach(f=>f())
  return out
}

// The eyes as they were drawn at first: the finest version for every drawing, and a discard in the skin's shader, which takes the early depth test
// away from the whole body. Returns how to undo it.
export function asBefore(stage,eyes){
  const late=s=>{s.fragmentShader=s.fragmentShader.replace('void main() {','void main() {\nif(gl_FragCoord.x<-5.)discard;')}
  const undo=[stage.patch(stage.body.material,'lids',late),stage.patch(stage.body.customDepthMaterial,'lids',late)]
  eyes.levels.fixed=0
  return ()=>{undo.forEach(f=>f());eyes.levels.fixed=null}
}

// Compares states that need new shaders, in blocks: a, b, c, a, b, c …
export async function blocks(page,states,{turns=3,rounds=6,frames=3}={}){
  const all=Object.fromEntries(Object.keys(states).map(k=>[k,[]]))
  for(let t=0;t<turns;t++)for(const k in states){
    const undo=await states[k]()
    for(let i=0;i<4;i++){page.frame();await new Promise(r=>setTimeout(r,30))}
    all[k].push((await meter(page,{[k]:()=>null},{rounds,frames}))[k])
    await undo?.()
  }
  return Object.fromEntries(Object.entries(all).map(([k,l])=>[k,{card:[0,1,2].map(i=>Math.min(...l.map(m=>m.card[i]))),whole:[0,1].map(i=>Math.min(...l.map(m=>m.whole[i]))),script:Math.min(...l.map(m=>m.script)),turns:l.map(m=>m.card[1])}]))
}
