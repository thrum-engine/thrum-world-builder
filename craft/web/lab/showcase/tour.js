// A minute that shows the best of her by itself. It only does what a visitor could do with the same buttons, so whoever takes over stands where it stopped.

const STEPS=[ // seconds, what happens, words under the picture
  [6.6,p=>p.open('photo',p.portraits[0].id),'Her portrait on the left. The live model on the right.'],
  [5.2,p=>p.open('close','eyes'),'The eyes respond to the light and follow the camera.'],
  [4.8,p=>{if(p.offers?.('wear','dress'))p.wear('dress');return p.open('close','skin')},'Pores and freckles, as in her photographs.'],
  [6.0,p=>p.open('feel','Joy'),'A feeling moves the whole face.'],
  [5.6,p=>p.open('voice',p.part('speech')?.lines?.[0]?.id??'back'),''],
  [5.0,p=>p.open('touch','cheek'),'Skin that responds to pressure.'],
  [6.6,p=>{p.open('light','Evening');p.stage.wind.level=.45},'Another light, and some wind.'],
  [5.6,p=>p.open('inside','clay'),'Left of the line the sculpt in plain clay, right of it the finished picture.'],
  [4.8,p=>p.open('inside','guides'),'A few hundred hairs lead all the others.'],
  [6.6,p=>{p.stage.wind.level=p.air;p.light('photo');return p.open('move','Walk')},'Watch the shift in weight from one foot to the other.'],
  [6.2,p=>p.open('move','Run'),''],
  [4.4,p=>p.open('close','whole'),'Now it is your turn.']
]

const needs=[['photo'],['close','eyes'],['close','skin'],['feel','Joy'],['voice'],['touch','cheek'],['light','Evening'],['inside','clay'],['inside','guides'],['move','Walk'],['move','Run'],['close','whole']]
export const stepsFor=p=>STEPS.filter((_,i)=>!p.offers||p.offers(...needs[i]))

export class Tour{
  constructor(p,changed){Object.assign(this,{p,changed,turn:0,on:false,step:-1})}
  get seconds(){return stepsFor(this.p).reduce((s,[t])=>s+t,0)}
  async play(){
    const mine=++this.turn,{p}=this
    this.on=true;this.changed()
    for(const [i,[seconds,go,words]] of stepsFor(p).entries()){
      this.step=i
      const start=p.clock()
      try{await Promise.race([go(p),this.until(start+seconds)])}catch(e){console.error('tour',i,e)}
      if(mine!==this.turn)return
      p.caption(words,seconds-.5)
      await this.until(start+seconds)
      if(mine!==this.turn)return
    }
    this.stop()
  }
  // On the page's own clock, so that a film made step by step shows the same.
  async until(t){while(this.p.clock()<t&&this.on)await new Promise(r=>setTimeout(r,30))}
  stop(){if(!this.on)return;this.turn++;this.on=false;this.step=-1;this.p.caption('');this.changed()}
}
export {STEPS}
