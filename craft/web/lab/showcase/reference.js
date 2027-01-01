import {exactFrames} from './exposures.js'

// The face follows the recording. The original film has its own clock,
// including the nonuniform alignment of closures made by speech.perform.
export function filmTime(clock,time){
  let lo=0,hi=clock.length-1
  if(time<=clock[lo][0])return clock[lo][1]
  if(time>=clock[hi][0])return clock[hi][1]
  while(hi-lo>1){
    const mid=(hi+lo)>>1
    if(clock[mid][0]<=time)lo=mid
    else hi=mid
  }
  const [a,x]=clock[lo],[b,y]=clock[hi]
  return x+(time-a)*(y-x)/(b-a)
}

// Camera times belong to this particular performance, including any
// transferred voice. A paused frame is the nearest actual exposure.
export function position(clock,time){
  const t=filmTime(clock,time),i=clock.findIndex(p=>p[1]>=t)
  if(i<=0)return 0
  const a=clock[i-1][1],b=clock[i][1]
  return t-a<b-t?i-1:i
}

export function exposure(clock,time){
  return clock[position(clock,time)][1]
}

export function closest(views,radians){
  return views.reduce((best,v)=>Math.cos(radians-v.yaw*Math.PI/180)>Math.cos(radians-best.yaw*Math.PI/180)?v:best)
}

export function validViews(row){
  if(row.views==null)return row.size==null
  const {size,views}=row
  return Array.isArray(size)&&size.length===2&&size.every(v=>Number.isInteger(v)&&v>0)&&
    Array.isArray(views)&&views.length>0&&views[0]?.yaw===0&&views.every((v,i)=>{
      if(!Number.isFinite(v?.yaw)||Math.abs(v.yaw)>180||!Array.isArray(v.panel)||v.panel.length!==4||
        !v.panel.every(Number.isInteger))return false
      const [x,y,w,h]=v.panel
      if(x<0||y<0||w<1||h<1||x+w>size[0]||y+h>size[1])return false
      return !views.slice(0,i).some(other=>{
        const [u,t,a,b]=other.panel
        return other.yaw===v.yaw||x<u+a&&u<x+w&&y<t+b&&t<y+h
      })
    })
}

// Inset and full-size comparisons share one decoded stream. Crop its
// aperture without stretching it or exposing the neighbouring camera.
export function framing(panel,width,height,high,focus,level){
  const [x,y,w,h]=panel
  const scale=high?high/h:Math.min(width/w,height/h)
  const fit=(room,length,pos)=>Math.min(Math.max(0,room-length),Math.max(Math.min(0,room-length),pos))
  const left=fit(width,w*scale,width/2-(focus?.[0]??.5)*w*scale)
  // Keep the eye line level even if the recording ends above the live
  // subject's shoulders. A face shot can leave space above the film.
  const dy=(level??height/2)-(focus?.[1]??.5)*h*scale
  const top=level!=null&&high?dy:fit(height,h*scale,dy)
  return {left,top,width:w*scale,height:h*scale,x:-x*scale,y:-y*scale,scale}
}

export function playback(clock,time){
  const first=clock[0][0],last=clock.at(-1)[0]
  if(time<first||time>=last)return {target:filmTime(clock,time),rate:0}
  const a=Math.max(first,time-.04),b=Math.min(last,time+.04)
  const rate=(filmTime(clock,b)-filmTime(clock,a))/(b-a)
  return {target:filmTime(clock,time),rate}
}

// Seeking repeatedly restarts the decoder at its last keyframe. At a
// low render rate this can hold the movie behind the face indefinitely.
// Hard seeks are for a jump or recovery. Drift during an ordinary reading
// is corrected on the media clock without flushing already decoded frames.
export function syncRate(rate,delta){
  return Math.max(.35,Math.min(3,rate+delta*3))
}

export function validTrack(row){
  return !!row&&validViews(row)&&typeof row.voice==='string'&&row.voice.length>0&&typeof row.file==='string'&&/^[\w-]+\.mp4$/.test(row.file)&&
    Array.isArray(row.clock)&&row.clock.length>1&&row.clock.every((p,i)=>
      Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)&&p[1]>=0&&
      (!i||p.every((x,j)=>x>row.clock[i-1][j])))
}

// A recording transferred from another voice has its own clock, even
// when they share one movie. A separately filmed reading keeps its own.
export function performances(rows){
  const index=new Map()
  for(const [id,row] of Object.entries(rows)){
    if(!validTrack(row))continue
    const voices=new Map([[row.voice,row]])
    if(Array.isArray(row.alternates))for(const alt of row.alternates){
      const other=alt?.file?alt:{...row,voice:alt?.voice,clock:alt?.clock}
      if(validTrack(other)&&!voices.has(other.voice))voices.set(other.voice,other)
    }
    index.set(id,voices)
  }
  return index
}

export function reference(root,folder,page){
  const film=document.createElement('video'),label=document.createElement('figcaption')
  const box=document.createElement('figure'),action=document.createElement('button'),seek=document.createElement('input')
  box.id='performance';box.hidden=true
  film.muted=true;film.playsInline=true;film.disablePictureInPicture=true
  action.type='button'
  seek.type='range';seek.min='0';seek.step='any';seek.setAttribute('aria-label','Inspect a moment in the line')
  const small=matchMedia('(max-width:820px)')
  const size=document.createElement('button'),live=document.createElement('span')
  live.className='live';live.textContent='Live 3D · Drag to turn'
  size.type='button';size.textContent=small.matches?'Close':'Side by side';size.setAttribute('aria-expanded','false')
  // Frame the silent reference by the measured eyes of this person. Holding the
  // scale over the line leaves the original changes in head position intact.
  const slot=document.createElement('div'),crop=document.createElement('div')
  const display=document.createElement('canvas')
  display.hidden=true
  display.setAttribute('aria-hidden','true')
  crop.append(display)
  let frames
  const angles=document.createElement('div'),title=document.createElement('span')
  slot.className='film-slot';crop.className='film-crop';crop.append(film);slot.append(crop)
  angles.className='film-angles';angles.setAttribute('role','group');angles.setAttribute('aria-label','Matched view')
  title.textContent='Reference film'
  let measured='',lastSeek=-Infinity,previous=null
  function chooseView(degrees){
    const view=page.view,theta=degrees*Math.PI/180
    if(!view?.shot||view.shot.through)return
    view.fit({...view.shot,from:[Math.sin(theta),0,Math.cos(theta)]},{seconds:.35})
  }
  function buttons(){
    angles.replaceChildren()
    for(const v of current.views??[]){
      const button=document.createElement('button')
      button.type='button';button.textContent=v.yaw===0?'Front':v.yaw+'°'
      button.onclick=()=>chooseView(v.yaw)
      angles.append(button)
    }
    angles.hidden=!angles.childElementCount
  }
  function matchScale(){
    if(!current||!page.view||box.hidden||!film.videoWidth)return
    const {view,stage}=page,full=document.body.classList.contains('comparing')
    const camera=current.views&&closest(current.views,view.now.yaw)
    const key=[current.file,camera?.yaw,full,page.shot,Math.round(view.now.high*1000),innerWidth,innerHeight].join(' ')
    if(key===measured)return
    const width=slot.clientWidth,height=slot.clientHeight
    if(!(width&&height))return
    measured=key
    if(camera)current.views.forEach((v,i)=>angles.children[i].setAttribute('aria-pressed',String(v===camera)))
    const eyes=page.part('eyes')?.forms
    const span=eyes?.length===2?Math.abs(eyes[0].centre[0]-eyes[1].centre[0]):0
    const field=span&&current.eyes?.span?span/current.eyes.span:current.height
    const high=full&&field?view.h*field/view.now.high:null
    const mouth=page.shot==='mouth'&&camera?.mouth
    const focus=full?(mouth||camera?.eyes||[.5,current.eyes?.y??.5]):null
    const level=full?view.spot(mouth?view.now.at:stage.eyesAt())[1]-slot.getBoundingClientRect().top:null
    const panel=camera?.panel??[0,0,film.videoWidth,film.videoHeight]
    const frame=framing(panel,width,height,high,focus,level)
    function place(el,x,y,w,h){
      Object.assign(el.style,{left:x+'px',top:y+'px',width:w+'px',height:h+'px'})
    }
    place(crop,frame.left,frame.top,frame.width,frame.height)
    for(const surface of [film,display])place(surface,frame.x,frame.y,film.videoWidth*frame.scale,film.videoHeight*frame.scale)
  }
  new ResizeObserver(()=>{measured='';matchScale()}).observe(slot)
  function expand(on){
    document.body.classList.toggle('comparing',on)
    if(on&&current?.views)chooseView(closest(current.views,page.view.now.yaw).yaw)
    measured=''
    matchScale()
    size.textContent=on||small.matches?'Close':'Side by side'
    size.setAttribute('aria-expanded',String(on))
  }
  size.onclick=()=>{
    if(!small.matches)return expand(!document.body.classList.contains('comparing'))
    enabled=false;stop()
    page.stage?.redraw?.()
    root.querySelector('#options button[aria-pressed=true]')?.focus({preventScroll:true})
  }
  addEventListener('keydown',e=>{if(e.key==='Escape')expand(false)})
  small.addEventListener('change',()=>expand(false))
  label.append(title,angles,action,size);box.append(slot,label,seek,live)
  root.querySelector('#about').before(box)
  let index=new Map(),current=null,take=null,enabled=false,held=false
  const speech=()=>page.part('speech')
  function release(){
    if(held)speech()?.show(null)
    held=false
  }
  function stop(){
    expand(false);release()
    frames?.stop();frames=null
    film.pause();box.hidden=true;current=take=previous=null
  }
  function hold(at){
    if(!take||!current)return
    if(!held){held=true;speech().stop();film.pause()}
    previous=at
    speech().show(take,at)
    seek.value=at
    if(!frames?.show(position(current.clock,at),true))film.currentTime=current.views?exposure(current.clock,at):filmTime(current.clock,at)
    action.textContent='Replay line'
  }
  action.onclick=()=>{if(held||!speech()?.playing)page.speak(take.id);else hold(+seek.value)}
  seek.oninput=()=>hold(+seek.value)
  film.addEventListener('error',()=>{
    if(!current)return
    index.delete(take.id)
    stop()
    enabled=false
  })
  return {
    get available(){return index.size>0},
    get enabled(){return enabled},
    get held(){return held?take:null},
    release,
    async load(){
      try{
        const r=await fetch(folder+'index.json',{cache:'no-cache'})
        if(r.ok&&r.headers.get('content-type')?.includes('json')){
          index=performances(await r.json())
        }
      }catch{index=new Map()}
    },
    set(on){enabled=on&&this.available;if(!enabled)stop()},
    follow(now){
      if(!enabled)return
      matchScale()
      if(held)return
      const row=now?.take&&index.get(now.line)?.get(now.take.voice)
      if(!row||row.face&&row.face!==now.take.face?.file){
        if(page.talking||now?.line)stop()
        else if(current&&action.textContent!=='Replay line'){film.pause();action.textContent='Replay line'}
        return
      }
      const replay=row===current&&previous!=null&&now.time<previous-.04
      previous=now.time
      if(row!==current){
        const same=current&&current.file===row.file&&film.readyState>=1
        current=row;take=now.take;buttons();measured='';lastSeek=performance.now()
        const reveal=()=>{
          if(current!==row)return
          if(row.size&&(film.videoWidth!==row.size[0]||film.videoHeight!==row.size[1])){stop();return}
          box.hidden=false;measured='';matchScale()
        }
        if(same){
          if(!frames?.show(position(row.clock,now.time)))film.currentTime=filmTime(row.clock,now.time)
          reveal()
        }else{
          frames?.stop()
          film.pause();film.onloadeddata=reveal;film.src=folder+row.file
          frames=exactFrames(row,film.src,display,film,on=>{
            slot.setAttribute('aria-busy',String(on))
          })
        }
        seek.max=Math.min(take.seconds,row.clock.at(-1)[0])
      }
      if(action.textContent!=='Pause')action.textContent='Pause'
      seek.value=now.time
      if(frames?.show(position(row.clock,now.time)))return
      if(replay&&film.readyState>=1){
        // A replay can start immediately after a scrub or a previous seek.
        // Set the new time during the spoken line's short preparation.
        film.pause()
        film.currentTime=filmTime(row.clock,now.time)
        lastSeek=performance.now()
      }
      if(film.readyState<1||film.seeking)return
      const {target,rate}=playback(row.clock,now.time),delta=target-film.currentTime
      if(!rate){
        film.pause()
        if(Math.abs(delta)>.005)film.currentTime=target
        return
      }
      const wall=performance.now()
      const jump=Math.abs(delta)>.65&&wall-lastSeek>1500
      if(jump){film.currentTime=target;lastSeek=wall}
      const next=syncRate(rate,jump?0:delta)
      if(Math.abs(next-film.playbackRate)>.02)film.playbackRate=next
      if(film.paused&&!document.hidden)film.play().catch(()=>{})
    }
  }
}
