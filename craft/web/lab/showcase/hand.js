// The page's own finger. Where words would have to explain, it shows how it is done: it goes to a place on her, presses, pulls, pours or blows, by the same way as a
// visitor's finger (play.js), and leaves at the first touch of a real one.

const wait=s=>new Promise(r=>setTimeout(r,1000*s)),ID='page'

export class Hand{
  constructor(el,play){Object.assign(this,{el,play,turn:0})}
  // at(): a point of the world, or null when it cannot be seen. steps: [[right, down, seconds], …], in pixels from there. true once it was done to the end.
  async show(at,steps,tool){
    const mine=++this.turn,on=()=>mine===this.turn,{el,play}=this,p=at()
    if(!p||!play.stage)return false
    let base=play.rig.spot(p),dx=0,dy=0,x,y,f
    const place=()=>{
      // Follow the initial contact. Casting another ray into a dent changes
      // triangles and can even hit the torso behind a moving forearm.
      const h=f?.role==='touch'?play.stage.hands[f.hand]:null
      const q=h?.on&&h.topic==='body'?play.stage.touch.base(h,p):at()
      if(q)base=play.rig.spot(q)
      if(h){f.x0=base[0];f.y0=base[1]}
      x=base[0]+dx;y=base[1]+dy
      el.style.translate=`${x}px ${y}px`
    }
    place();el.classList.remove('down');el.classList.add('here')
    await wait(.35)
    if(!on())return false
    place();el.classList.add('down')
    const own=play.tool;if(tool)play.tool=()=>tool
    f=play.down({id:ID,x,y});play.tool=own
    for(const [tx,ty,seconds] of steps){
      const fx=dx,fy=dy,start=performance.now()
      for(;;){
        const k=Math.min(1,(performance.now()-start)/1000/seconds),s=k*k*(3-2*k)
        dx=fx+(tx-fx)*s;dy=fy+(ty-fy)*s;place();play.slide(ID,x,y)
        if(k>=1)break
        await new Promise(r=>requestAnimationFrame(r))
        if(!on())return false
      }
    }
    this.leave()
    return true
  }
  leave(){this.play.up(ID);this.el.classList.remove('down','here')}
  stop(){if(!this.el.classList.contains('here'))return;this.turn++;this.leave()}
}
