// Deposition on a shallow tidal flat. Curved pressure ripples break in
// lower, shinier pools. Fragments accumulate along the exposed banks.
import {TAU,blend,clamp,mix,random,ramp,scale} from '../math.mjs'
import {coat,field,pixel,side} from './field.mjs'

const read=(pixels,i)=>[pixels[i*3],pixels[i*3+1],pixels[i*3+2]]

function bed(sheet,{seed,damp},{duff,tread}){
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=x/side,v=y/side,i=pixel(x,y)
    const swell=field(u,v,4,7,seed)
    const curl=field(u,v,9,13,seed+1)-.5
    const wrinkle=field(u,v,43,59,seed+2)-.5
    const grit=field(u,v,240,240,seed+3)-.5
    const tide=field(u,v,5,21,seed+4)
    const accumulation=swell+.37*curl+.15*wrinkle
    const pool=1-ramp(.22,.51,accumulation+(1-damp)*.36+.07*grit)
    const ripple=Math.sin(TAU*(u*5+v*20+1.25*swell+.6*curl+.10*wrinkle))
    const crest=Math.pow(.5+.5*ripple,2)*tide
    const mud=blend(read(duff,i),read(tread,i),.26+.41*tide)
    const pore=clamp((mud[1]-65)/39,-1.6,2.4)
    const bare=scale([mud[0]*.91+5,mud[1]+6,mud[2]+6],.97+.1*crest+.19*curl-.08*damp)
    const colour=blend(bare,scale([62,55,47],.96+.12*curl+.1*grit),pool*.72)
    const rise=8+accumulation*11+3.4*crest+1.15*pore+grit+1.3*wrinkle
    const smooth=mix(rise,9.4+.22*ripple+.28*grit,pool)
    coat(sheet,i,colour,smooth,.86-damp*(.31+.36*pool)+.048*grit+.035*pore)
  }
}

// Paint each local shape once. The sample address wraps, including relief
// and roughness, for whole fragments that lie across an edge or corner.
function place(sheet,plan,category,layers,shape){
  const dice=random('deposit',category,plan.seed),pitch=1000*plan.repeat_m/side
  const count=Math.round(layers*plan.repeat_m**2)
  for(let n=0;n<count;n++){
    let x,y
    for(let k=0;k<6;k++){
      x=Math.floor(dice(0,side))
      y=Math.floor(dice(0,side))
      const bank=field(x/side,y/side,4,7,plan.seed)
      if(dice()<.12+.78*ramp(.28,.65,bank))break
    }
    const a=dice(0,TAU),c=Math.cos(a),s=Math.sin(a)
    const {size,paint}=shape(dice)
    const bound=Math.ceil(size/pitch),fade=dice(.48,1)
    for(let j=-bound;j<=bound;j++)for(let k=-bound;k<=bound;k++){
      const i=pixel(x+k,y+j)
      const u=(k*c+j*s)*pitch/size,v=(j*c-k*s)*pitch/size
      const grit=sheet.rgb[3*i+1]/90
      const mark=paint(u,v,grit,pitch/size)
      if(!mark)continue
      const {colour,mask,height,rough}=mark
      coat(sheet,i,colour,sheet.mm[i]+height,rough,clamp(mask*fade))
    }
  }
  return count
}

function leaf(dice){
  const hue=dice(),width=dice(.25,.45),bow=dice(-.16,.16)
  const damage=dice()<.42?-1:dice(-.87,-.08)
  const type=hue<.4?[113,78,38]:hue<.68?[90,87,42]:[139,86,38]
  const pigment=scale(type,dice(.79,1.24))
  return {size:dice(31,83),paint(x,y,grit,aa){
    if(x>1||x<Math.max(-1,damage+.05*(grit-.8)))return
    const mid=y-bow*(1-x*x)
    const band=Math.sqrt(1-x*x)*(1-.32*x)*width
    const notch=(damage>-.9?.048:.017)*Math.sin(16*x)+.09*(grit-.8)
    const edge=band-Math.abs(mid)+notch
    if(edge<0)return
    const spine=1-ramp(.008,.037,Math.abs(mid))
    const veins=Math.abs(Math.sin(29*(x-.8*Math.abs(mid))))
    const fold=clamp(1-Math.abs(mid)/width)
    const texture=.77+.24*grit+.27*spine+.18*fold-.14*veins
    return {colour:scale(pigment,texture),height:1.6+1.4*fold+.45*spine,
      mask:clamp(edge/aa),rough:.58}
  }}
}

function shell(dice){
  const tint=dice()<.54?[201,186,159]:[181,174,157]
  const intact=dice()<.38,open=intact?1.32:dice(.62,1.19)
  const breakage=intact?-.74:dice(-.62,.21),ribs=Math.floor(dice(9,17))
  const pigment=scale(tint,dice(.73,1.09))
  return {size:dice(10,31),paint(x,y,grit,aa){
    const hinge=x+.64,r=Math.hypot(hinge,y*.88)
    if(r>1.47||x<breakage-.2*grit||hinge<0)return
    const theta=Math.atan2(y,hinge)
    const rib=Math.sin(ribs*theta),lip=Math.hypot(x-.02,y*.86)
    const rim=Math.min(open-Math.abs(theta),.75-lip+.029*rib+.10*(grit-.8))
    if(rim<0)return
    const mask=clamp(rim/aa),growth=.085*Math.sin(25*r)
    const colour=scale(pigment,.75+.13*rib+growth+.10*grit+.18*lip)
    return {colour,mask,height:2.6+1.9*Math.sin(r*2)+.5*rib,rough:.36}
  }}
}

function reed(dice){
  const thickness=dice(.024,.068),bow=dice(-.24,.24)
  const pigment=scale([129,97,54],dice(.58,1.25))
  return {size:dice(24,72),paint(x,y,grit,aa){
    const d=Math.abs(y-bow*(1-x*x))
    if(d>thickness||Math.abs(x)>.94)return
    return {colour:scale(pigment,.78+.28*grit),mask:clamp(1.8*(thickness-d)/aa),height:1.7,rough:.71}
  }}
}

function paint(sheet,plan,input){
  bed(sheet,plan,input)
  return {
    reeds:place(sheet,plan,'reeds',plan.reeds_m2,reed),
    leaves:place(sheet,plan,'leaves',plan.leaves_m2,leaf),
    shells:place(sheet,plan,'shells',plan.shells_m2,shell)
  }
}

export const silt={
  inputs:['duff','tread'],
  controls:{reeds_m2:[0,65],leaves_m2:[0,48],shells_m2:[0,88]},
  paint
}
