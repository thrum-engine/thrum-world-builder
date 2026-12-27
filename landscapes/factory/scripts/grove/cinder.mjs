import {Model} from './mesh.mjs'
import {shell} from './shell.mjs'
import {graft,nursery,shed} from './graft.mjs'
import {point,arr,polar,random,mix,UP,plus,scale,blend,clamp,TAU,ramp} from './math.mjs'

// A whole fruiting body grows from a foot, through the fluted throat and
// lamellae, round a rolled margin and back to the crown. Each lateral is a
// smaller fruiting body grafted into the host with a continuous saddle.
export function parasol(profile,variant,level){
  const tree=new Model('parasol-'+variant+'-'+level)
  const {height:H,radius:R,reach:W,rings,lean,role}=profile.forms[variant]
  const rnd=(...args)=>random('hollows',profile.seed,variant,...args)
  const yaw=rnd('axis')(0,TAU),phase=rnd('flow')()
  const {sin,cos,PI}=Math
  const height=H-W*.355,embed=1.94*R
  // Sink a rounded foot through the substrate. Keep the lower axis
  // upright, so a tall leaning collector still grows from its collider.
  const main=t=>{
    const f=t*(.22+.78*ramp(.002,.273,t))
    return polar(yaw,lean*H*(.78*f*f+.115*sin(f*7.7)),height*t)
      .add(polar(yaw+1.57,R*(1.17*sin(f*5)*f+.34*sin(f*8.46))))
  }
  const flow=(p,s,u,angle)=>[
    clamp(p.y/H)**1.39,s*s*.19+.36*u*u,.16*u*u,phase+angle]
  const collar=[.71,.56,.45],bone=[.99,.86,.65]
  const skin=variant%3===0?[.092,.77,.867]:variant%3===2?[.762,.256,.32]:[.91,.54,.31]
  // Swell the host tissue along each branch axis before the lateral
  // breaks the surface. Reserve the foot for the anchoring system.
  const sockets=arr(rings-1,j=>({
    turn:(j+1)*2.39996,at:.244+.423*(j+1)/rings,
    strength:rnd('socket',j)(.201,.321)
  }))
  let socket,joined=0
  const inspect=[],forks=[]
  for(let i=0;i<rings;i++){
    const r=rnd('disk',i)
    const side=i>0
    const t=side?.244+.423*i/rings:1,angle=yaw+i*2.39996
    const radius=W*(side?r(.29,.612):1)
    // Wide, heavy collectors need clearance under the parent's mantle.
    const excursion=Math.max(W*r(.526,.96),side?radius+1.62*R:0)
    const base=side?main(t):point(0,-embed,0)
    const rise=side?Math.min(height*r(.196,.349),Math.max(.115*height,height*(1-t)-.636*radius-.162*W)):0
    const crown=side?plus(base,polar(angle,excursion,rise)):main(1)
    const bow=polar(angle+PI/2,r(-.23,.29)*excursion)
    // A lateral first climbs out of its socket, sags under its mantle
    // and bends upright into the gills. Use a separate deterministic
    // stream so changing the sweep never randomises the cap.
    const load=rnd('load',i)
    const sag=load(.063,.131),recovery=load(.29,.64),throwOut=load(-.16,.33)
    const torsion=load(-.074,.095)
    const axis=u=>{
      if(!side)return u<0?base.clone():main(u)
      const flex=sin(PI*u)**2
      const reach=u+u*u-u**3+throwOut*u*(1-u)**2
      const gain=mix(u,u**3,recovery)+sag*flex*sin(TAU*u)
      return base.clone().lerp(crown,reach).addScaledVector(bow,flex*.71)
        .add(polar(angle+PI/2,torsion*excursion*flex*sin(TAU*u))).setY(base.y+rise*gain)
    }
    const cycle=r(0,TAU),tint=r(.81,1.08)
    const axisRadius=side?R*r(.29,.45):R
    const throat=axisRadius*(side?.82:.664)
    const stemN=(side?[12,8,5]:[28,16,11])[level]
    const capN=(side?[64,32,14]:[144,56,24])[level]
    const section=[],shift=r(0,1),veins=side?13:29
    const wave=a=>.10*sin(3*a+phase)+.051*cos(6*a+2)+.052*sin(5*a+cycle)
    const anisotropy=side?r(.71,.95):r(.812,.99)
    const tilt=side?r(-.19,.224):r(-.166,.152)
    const lip=side?r(-.096,.125):r(-.111,.16)+(variant===5?-.134:0)
    const ud=Math.max(1,Math.round(TAU*axisRadius/1.26))
    const transition=.75
    const repeat=Math.sqrt(radius)*.95
    const mainLength=side?base.distanceTo(crown):height
    const crownAngle=angle+.41
    const basis=polar(crownAngle),cross=polar(crownAngle+TAU/4)
    function sample(p,u,s,tone,offset,tip=0){
      const f=clamp(s)
      const wind=flow(p,side?f:0,tip,side?Math.min(1-phase,.083*i):0)
      const uv=(mat,j)=>{
        if(mat==='stipe')return [ud*j+shift,offset]
        if(mat==='lamella')return [j*ud+shift+.009*sin(u*5),.617-u*.588+(1-s)*1.212]
        return [(p.x-crown.x)/repeat+shift,(p.z-crown.z)/repeat+.18]
      }
      return {p,color:tone,uv,wind}
    }
    let emerge=.01
    if(side)while(emerge<.49){
      const q=axis(emerge)
      if(q.distanceTo(main(q.y/height))>.855*R)break
      emerge+=.005
    }
    const rim=side&&socket(axis(emerge))
    const steps=(side?[18,10,5]:[24,12,6])[level]
    const along=arr(steps+1,j=>j/steps)
    if(!along.includes(transition))along.push(transition)
    along.sort((a,b)=>a-b)
    if(side){
      if(rim){
        const cut=Math.min(.59,emerge+1.31*R/mainLength)
        while(along[0]<cut+.022)along.shift()
        along.push(cut)
      }
      along.sort((a,b)=>a-b)
    }else{
      if(sockets.length){
        const n=Math.max(5,Math.round((transition-.23)*height/(R*[.413,.691,1.15][level])))
        for(let i=along.length-1;i>=0;i--)if(along[i]>.201&&along[i]<transition)along.splice(i,1)
        for(let j=0;j<n;j++)along.push(.23+j*(transition-.23)/n)
      }
      // Resolve the shoulder at close range. The extra rows are in
      // stem radii, independent of the height of the crown.
      for(const q of [[.28,.6,1.04,1.57,2.1,2.68],[.57,1.31,2.28],[.98]][level]){
        const u=q*R/height
        if(u<.25&&along.every(s=>Math.abs(s-u)>.09*R/height))along.push(u)
      }
      along.sort((a,b)=>a-b)
      along.unshift(-1)
    }
    for(const s of along){
      const p=axis(s)
      const f=clamp(s)
      const tangent=axis(Math.min(1,f+.01)).sub(axis(Math.max(0,f-.01))).normalize()
      tangent.lerp(UP,Math.max(side?0:1-ramp(.01,.15,f),ramp(.72,.99,f))).normalize()
      // Shortest rotation from the upright frame avoids a roll when
      // the outward tangent almost aligns with a fluting direction.
      const a=side?plus(basis,plus(UP,tangent),-basis.dot(tangent)/(1+tangent.y)).normalize():
        plus(basis,tangent,-basis.dot(tangent)).normalize()
      const b=point().crossVectors(a,tangent)
      const flareDistance=f*excursion/R
      const spread=side?(.845-.311*f+.286*f**6+.55*Math.exp(-((flareDistance-.78)**2)/.88)+.11*sin(PI*f)**4):
        (.835-.351*f+.18*f**7+.222*Math.exp(-f*height/(R*1.52)))
      const weight=s<0?.923:spread
      const around=!side&&s<transition?(level===0&&f<.23?48:level===1&&f<.18?24:stemN):stemN
      section.push({steps:around,material:s>transition?'lamella':'stipe',at:j=>{
        const theta=TAU*j
        const flare=wave(theta+f*.81)+.082*cos(7*theta-2.8*f+cycle)
        const ridge=(side?.054:.026)*cos(12*theta+f*3)+
          (side?.094:.059)*Math.exp(-f*9)*sin(5*theta+f*3.1)
        const relief=side?1:.435+.565*ramp(0,transition,f)
        let shoulder=0
        if(!side&&s>0&&s<transition)for(const {turn,at,strength} of sockets){
          const h=(f-at)*height/R
          const az=theta+.41-turn+.146*h
          shoulder+=strength*Math.exp(-.84*(h-.25)**2-3.72*(1-cos(az)))
        }
        const w=axisRadius*weight*(1+relief*(flare+ridge)+shoulder)
        const q=plus(p,a,w*cos(theta)).addScaledVector(b,w*sin(theta))
        const sap=blend([.139,.152,.135],collar,.13+.87*ramp(-.02,.92,f))
        const tone=scale(sap,(.85+1.1*(flare+ridge)+.16*f)*tint)
        return sample(q,0,f,tone,.56+(transition-f)*mainLength/(side?.86:1.55)+(s<0?embed/1.55:0))
      }})
    }

    // Shared asymmetry across tiers. Large lobes, finer pleating, notches,
    // a fleshy roll and radially streaked gills have different scales.
    const notches=arr(Math.floor(r(3,8)),()=>[r(0,TAU),r(.014,.081),r(.045,.162)])
    const cap=(u,top,roll=0)=>j=>{
      const a=TAU*j,t=a+cycle
      const outer=ramp(.23,1,u)
      let wear=0
      for(const [x,w,depth] of notches)wear+=depth*Math.exp(-2*(1-cos(a-x))/(w*w))
      const ribs=cos(veins*t+.85*sin(5*a+.6)+.61*u)
      const fine=.014*sin(19*a+cycle)+.009*cos(31*a-2*u)
      const reach=(.92+.094*sin(2*t)+.101*cos(3*t-.6)+.052*sin(6*t+1)+.022*cos(t*11))*(1-wear+fine)
      const flare=throat*(1+wave(a+.81)+.08*cos(7*a-2.8+cycle)+.045*cos(12*a+3))
      const q=top?u:1-(1-u)**1.43
      const dist=top?reach*radius*q:mix(flare,reach*radius,q*(.42+.58*ramp(-.015,.212,q)))
      const horizontal=dist*cos(a)
      const depth=dist*sin(a)*mix(1,anisotropy,q)
      const p=plus(crown,basis,horizontal).addScaledVector(cross,depth)
      const waveHeight=(.063*cos(3*t)+.049*sin(t*4+.41)+.018*cos(t*11)+fine*.9)
      const tiltHeight=tilt*horizontal
      const crest=.304*(1-(1-q)**3.65)-.081*q**3+lip*q**4
      const marks=(-.018+.016*ribs)*(1-.77*outer)*ramp(0,.25,u)
      const wart=.013*cos(6*t+5*q)*sin(PI*q)
      const mid=top?.307+.108*(1-q*q)+.044*sin(PI*q)-.084*q**3+lip*q**4:crest
      const fullness=top?wart:marks
      p.y+=radius*(mid+waveHeight*q**1.58+fullness+roll)+tiltHeight*(top?1:ramp(0,.65,u))
      const striae=.93+.079*ribs+.08*cos(4*a+cycle+3.1*q)
      const blusher=variant%3===0?[.54,.841,.86]:[.99,.614,.4]
      const gill=blend(blend(collar,blusher,ramp(0,.28,u)),bone,ramp(.42,.996,u))
      const pattern=.84+.121*cos(4*a+cycle+3*q)+.054*sin(t*13-.3*q)
      const topcoat=blend(scale(skin,pattern*tint),bone,ramp(.837,1.02,q+fine))
      const tone=top?topcoat:scale(gill,striae*tint)
      return sample(p,q,1,tone,0,q)
    }
    const bands=level===0?[.021,.046,.078,.115,.168,.237,.34,.45,.57,.7,.814,.9,.96,1]:
      level===1?[.061,.157,.32,.52,.76,.93,1]:[.13,.43,.815,1]
    for(const u of bands){
      const n=u<.068?Math.max(stemN,capN>>2):u<.21?capN>>1:capN
      // Roll under over the last few rings. A last-ring step could
      // reverse the short final strip in a narrow notch.
      section.push({steps:n,material:'lamella',at:cap(u,false,-.012*ramp(.895,1,u))})
    }
    if(level===0)section.push({steps:capN,material:'pileus',at:cap(1.012,true,.003)})
    if(level<2)section.push({steps:capN,material:'pileus',at:cap(.997,true,.013)})
    const turns=level===0?[.985,.957,.916,.835,.71,.56,.4,.24,.1]:
      level===1?[.95,.824,.61,.388,.166]:[.895,.58,.21]
    for(const u of turns){
      const n=u<.22?Math.max(6,capN>>2):u<.55?capN>>1:capN
      section.push({steps:n,material:'pileus',at:cap(u,true)})
    }
    const pole=sample(plus(crown,UP,.415*radius),0,1,skin,0)
    shell(tree,section,rim?null:{p:base,color:[.18,.15,.11],wind:flow(base,0,0,0),uv:()=>[.5,.5]},pole)
    const wood=tree.part('stipe')
    if(!side)socket=nursery(wood,section.slice(0,along.indexOf(transition)+1),level,R)
    else if(rim){
      const t=along[0],dir=axis(t+.01).sub(axis(t-.01)).normalize()
      const seam=graft(wood,rim,section[0],dir,R,level)
      forks.push({index:i,...seam})
      joined++
    }
    const vec=(v)=>v.toArray().map(n=>+n.toFixed(5))
    const aim=(name,p,dir,width,requires)=>inspect.push({name,point:vec(p),eye:vec(plus(p,dir)),width,requires})
    const target=section[along.indexOf(transition)].grid[0].p
    const throatPoint=section[along.length-1].grid[0].p
    const see=['stipe','lamella']
    if(!side){
      const view=(x,y,z)=>basis.clone().multiplyScalar(x*R).addScaledVector(cross,z*R).addScaledVector(UP,y*R)
      aim('throat',throatPoint,view(3.76,-.07,.27),3.29*R,['lamella'])
      aim('looking-up',throatPoint,view(2.71,-4.95,.38),5.24*R,['lamella'])
      aim('fibres',target,view(3.2,-.44,.14),2.72*R,see)
      aim('foot',main(.073),view(5.5,.51,1.93),4.32*R)
      const edge=cap(1,false)(0).p
      aim('margin',edge,view(4.32,.37,-1.3),3.9*R)
      const gill=cap(.39,false)(.28).p
      aim('gills',gill,view(-.5,-4.31,1.52),4.42*R,['lamella'])
      const coat=cap(.54,true)(.73).p
      aim('skin',coat,view(1.05,4.36,-.57),4.98*R,['pileus'])
    }else{
      // Find the actual emergence for this tilt and length. A single
      // fraction of the branch can lie inside the host on a leaning form.
      const root=axis(emerge)
      aim('fork-'+i,root,polar(angle+1.18,4.12*R,.34*R),3.97*R,['stipe'])
      aim('saddle-'+i,root,polar(angle-.93,2.13*R,3.19*R),3.14*R,['stipe'])
      aim('heel-'+i,root,polar(angle+1.15,2.38*R,-2.83*R),3.24*R,['stipe'])
      aim('side-throat-'+i,throatPoint,plus(basis,UP,-.74).multiplyScalar(axisRadius*4.4),4.23*axisRadius,['lamella'])
    }
  }
  if(joined)shed(tree.part('stipe'))
  tree.tags={growth:role,variant,level,radius:R,height:H,shells:rings-joined,joined,forks,inspect}
  return tree
}


