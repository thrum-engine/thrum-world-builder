// How finely the page for visitors draws. A photograph is made of many more points than it is shown with; drawn one point for one, hair turns into steps.
// So this page draws two for each point of the screen, each way, wherever the graphics card keeps up (cost.js looks at the clock). It goes down when
// frames really come late, never below one, and it keeps two levels: one for when she moves about, one for when she stands still and people look closely.
// Late is less than 42 pictures a second while she moves, and less than 32 while she stands: there a sharp eye is worth more than an even glide.

import {Cost} from '../cost.js'

export class Fineness extends Cost{
  // busy(): whether a lot is moving just now
  constructor(renderer,features,busy){
    renderer.setPixelRatio(2) // `most` is taken from it, and half of that is the least
    super(Object.assign(document.createElement('div'),{hidden:true}),renderer,features)
    Object.assign(this,{busy,quiet:0,kept:{still:null,busy:null},mode:'still'})
  }
  begin(gap){
    this.quiet=this.busy()?0:this.quiet+Math.min(gap,100)
    const mode=this.quiet===0?'busy':this.quiet>450?'still':this.mode
    if(mode!==this.mode&&!this.hold){
      this.kept[this.mode]=this.scale;this.mode=mode
      this.poor=this.good=0;this.rose=1e9
      // A mode change is not evidence that the GPU has spare time.
      // Keep the smaller proven size. Let the usual steady recovery
      // increase it when there is headroom, also at the end of a line.
      const next=Math.min(this.kept[mode]??this.scale,this.scale)
      if(next!==this.scale){this.scale=next;this.gap=16.7;this.apply()}
    }
    super.begin(gap)
    // Recover the previous still size only after a sustained run at
    // display rate. If the driver supplies timers, check its cost at
    // the larger area too. A failed trial backs off in Cost.steady.
    const still=this.kept.still
    if(!this.hold&&this.mode==='still'&&still>this.scale&&this.patience<=5000&&
       this.quiet>900&&this.good>=450&&this.gap<18.8&&
       (this.gpu===null||this.gpu*(still/this.scale)**2<18.8)){
      this.kept.still=null;this.scale=still;this.good=this.rose=0
      this.apply()
    }
  }
  apply(){
    // Resetting the drawing buffer stalls the next presentation. On a
    // sustained miss, budget the pixel area in one step. Cost still owns
    // the decision to change size, the minimum and the recovery schedule.
    if(this.downFrom&&this.scale<this.downFrom){
      const target=this.downFrom*Math.sqrt(18.8/this.gap)
      this.scale=Math.max(.5,Math.min(this.scale,target))
    }
    super.apply()
  }
  steady(gap){
    const {gap:real,gpu}=this
    this.gap=real*(this.mode==='still'?.6:.8) // cost.js holds everybody to sixty
    if(gpu!==null&&gpu<.55*real)this.gpu=Math.min(gpu,1) // the card is not what is late: with fewer points she would be no faster, only coarser
    this.downFrom=this.scale
    try{super.steady(gap)}
    finally{this.downFrom=null;this.gap=real;this.gpu=gpu}
  }
}
