// Lapstrake launch. The sheer and the keel have separate curves. Every
// plank, interior frame and seat bears on this shared set of sections.
import {Euler} from 'three'
import {arr,mix,TAU} from '../math.mjs'
import {assembly,both} from './assembly.mjs'

const length=4.2
const bow=s=>(1-s)**3
const sheer=s=>.492+.136*bow(s)+.05*s**4-.017*Math.sin(Math.PI*s)
const rocker=s=>-.174+.2*bow(s)+.056*s**5
const beam=s=>.027+.761*(1-(1-s)**2.85)*(1-.256*s**5)+.064*Math.sin(Math.PI*s)
const station=z=>(z+length/2)/length

// Fractional depth and half-beam. Rocker lifts the stem clear of the
// water, the broad after-sections carry the weight of the outboard.
const table=[[0,.015],[.04,.245],[.104,.49],[.19,.67],[.29,.784],
  [.426,.862],[.57,.914],[.718,.954],[.866,.98],[1,1]]
function rail(s,j,side,extra=0,dy=0){
  const [v,u]=table[j]
  return [side*(beam(s)*u+extra),mix(rocker(s),sheer(s),v)+dy,
    (s-.5)*length+(.215*bow(s)-.12*s**4)*(1-v)]
}
function hull(m,lod){
  const {box,rod,strake}=m
  const n=[30,18,10][lod]
  const stations=fn=>arr(n+1,i=>fn(i/n))
  for(const side of both){
    for(let i=0;i<table.length-1;i++){
      const color=i<5?'teal':i===5?'ivory':i===6?'oak':i===7?'cedar':'oak'
      strake(color,stations(s=>[
        rail(s,i,side,.016,-.009),rail(s,i+1,side,.003,.003),
        rail(s,i+1,side,-.013,.003),rail(s,i,side,-.006,-.007)
      ]),i*.173)
    }
    // Narrow inwale and outwale cap the ends of the steam-bent ribs.
    for(const [name,y,w,d] of [['umber',.003,.045,.086],['ash',-.04,.012,.044],['teal',-.091,.048,.038]]){
      strake(name,stations(s=>[
        rail(s,9,side,.021,y),rail(s,9,side,.021,y+w),
        rail(s,9,side,.021-d,y+w),rail(s,9,side,.021-d,y)
      ]),w*4)
    }
    if(lod<2){
      const count=lod?10:17
      for(let i=0;i<count;i++){
        const s=(i+1)/(count+1)
        const along=.018/length
        strake(i%3?'ash':'oak',arr(8,j=>[
          rail(s-along,j+2,side,-.007),rail(s+along,j+2,side,-.007),
          rail(s+along,j+2,side,-.035),rail(s-along,j+2,side,-.035)
        ]))
        if(!lod)for(const j of [6,7,8,9]){
          rod('brass',rail(s,j,side,-.002,-.006),rail(s,j,side,.021,-.006),.008,6)
        }
      }
    }
  }
  // An oak stem over a narrow keel, then a raked transom closed by
  // separate boards. The outboard clamps through the centre backing.
  strake('umber',stations(s=>{
    const [,y,z]=rail(s,0,1)
    return [[-.033,y-.026,z],[.033,y-.026,z],[.033,y+.02,z],[-.033,y+.02,z]]
  }))
  strake('ash',table.map((_,j)=>{
    const [,y,z]=rail(0,j,1)
    return [[-.033,y,z-.015],[.033,y,z-.015],[.033,y,z+.024],[-.033,y,z+.024]]
  }))
  const transom=table.map(([,u],j)=>{
    const [,y,z]=rail(1,j,1)
    const w=Math.max(.052,beam(1)*u)
    return [[-w,y,z+.001],[w,y,z+.001],[w,y,z-.04],[-w,y,z-.04]]
  })
  strake('cedar',transom)
  box('umber',[0,sheer(1)+.012,2.074],[beam(1)*2+.03,.053,.061],.007)
  box('teal',[0,.397,2.091],[.44,.274,.056],.009,[-.17,0,0])
  // Sealed duckboards above the nominal waterline retain a clean sole
  // when the game draws an uninterrupted sheet of water.
  function soleWidth(z){
    const s=station(z),v=(.006-rocker(s))/(sheer(s)-rocker(s))
    if(v<=0)return 0
    const j=table.findIndex(([y])=>y>=v)
    const [a,u]=table[j-1],[b,w]=table[j]
    return beam(s)*mix(u,w,(v-a)/(b-a))
  }
  for(let i=-5;i<=5;i++){
    const x=i*.089
    let a=-1.66,b=1.892
    while(a<0&&soleWidth(a)<Math.abs(x)+.083)a+=.02
    while(b>0&&soleWidth(b)<Math.abs(x)+.075)b-=.02
    box(i%2?'oak':'cedar',[x,.033,(a+b)/2],[.086,.041,b-a],lod?0:.004)
  }
  for(const z of [-.42,.66,1.31]){
    const width=soleWidth(z)
    box('umber',[0,.002,z],[width*1.94,.035,.075])
  }
  for(const z of [-.58,.9]){
    const w=2*beam(station(z))-.068
    for(const side of both){
      box('umber',[side*(w/2-.053),.382,z],[.084,.065,.431],.003)
      rod('umber',[side*(w/2-.083),.39,z],[side*(w/2-.182),.062,z],.037,8)
    }
    for(const i of [-1,0,1]){
      box(i?'oak':'ash',[0,.431,z+.11*i],[w,.038,.108],lod?0:.005)
      if(!lod)for(const side of both){
        const x=side*(w/2-.057)
        rod('brass',[x,.443,z+.11*i],[x,.452,z+.11*i],.009,8)
      }
    }
  }
  // A fan of planks makes a dry foredeck for the painter and cleat.
  const bowSeat=s=>mix(.59,.487,s/.19)
  for(let i=0;i<6;i++){
    const z=-2.039+i*.126,w=beam(station(z))-.045
    box(i%2?'cedar':'oak',[0,bowSeat(station(z))-.022,z],[Math.max(.06,2*w),.038,.123],.004,[.126,0,0])
  }
  box('brass',[0,.583,-1.92],[.13,.027,.063],.005)
  rod('brass',[0,.58,-1.92],[0,.64,-1.92],.022)
  rod('brass',[-.097,.636,-1.92],[.097,.636,-1.92],.014)
}

function outboard({box,rod,ring,bulb,rope},lod){
  for(const side of both){
    const x=.119*side
    box('iron',[x,.562,2.103],[.051,.077,.215],.012)
    box('iron',[x,.478,2.017],[.047,.17,.044],.009)
    rod('steel',[x,.425,1.948],[x,.425,2.091],.016)
    rod('brass',[x-.038,.425,1.958],[x+.038,.425,1.958],.008)
  }
  box('iron',[0,.469,2.212],[.326,.203,.152],.04)
  rod('steel',[0,.31,2.265],[0,.674,2.265],.076,16)
  box('iron',[0,.059,2.298],[.114,.593,.197],.041,[.06,0,0])
  box('iron',[0,-.16,2.328],[.276,.021,.291],.005)
  bulb('iron',[0,-.245,2.353],[.136,.119,.342])
  box('iron',[0,-.279,2.36],[.036,.11,.162],.01,[.28,0,0])
  rod('brass',[0,-.248,2.451],[0,-.248,2.569],.043,14,.014)
  for(let j=0;j<3;j++){
    const phi=j*TAU/3
    bulb('steel',[.056*Math.sin(phi),-.248+.056*Math.cos(phi),2.511],
      [.046,.092,.019],new Euler(0,0,0).set(.14,.46,-phi,'ZYX').toArray(),8)
  }
  box('iron',[0,.632,2.295],[.368,.095,.43],.04)
  box('red',[0,.758,2.305],[.39,.24,.461],.078)
  box('ivory',[0,.715,2.306],[.396,.061,.469],.027)
  box('iron',[0,.872,2.346],[.229,.042,.192],.02)
  if(!lod){
    for(const side of both){
      for(let j=0;j<4;j++)box('iron',[.194*side,.794,2.308+.027*j],[.008,.056,.013],.003,[.22,0,0])
      rod('brass',[side*.194,.717,2.204],[side*.203,.717,2.204],.022)
    }
    for(let j=0;j<4;j++)box('iron',[0,.77+j*.016,2.535],[.14,.009,.012],.002)
  }
  // Long tiller reaches the aft thwart. Fuel line follows the rail.
  rod('iron',[-.132,.633,2.254],[-.35,.588,1.126],.026,12,.019)
  rod('boot',[-.342,.59,1.195],[-.371,.583,1.025],.032,12)
  rod('brass',[-.336,.59,1.22],[-.34,.59,1.196],.034)
  box('red',[.261,.167,1.565],[.34,.225,.392],.039)
  rod('boot',[.317,.255,1.578],[.317,.306,1.578],.046)
  rope('boot',[[.19,.281,1.718],[.258,.276,1.96],[.24,.586,2.087],[.151,.648,2.185]],.012,lod===2?7:16)
}

function fittings({rod,ring,bulb,rope,box},lod){
  const turns=lod?3:5
  const coil=arr(turns*14+1,i=>{
    const t=i/(turns*14),radius=.141-t*.102
    return [Math.sin(t*turns*TAU)*radius,.546+.017*Math.cos(t*turns*TAU),-1.566-Math.cos(t*turns*TAU)*radius]
  })
  rope('tow',[[.07,.64,-1.92],[.026,.61,-1.95],[-.031,.605,-1.916],[.026,.593,-1.86],...coil],.011,
    lod?54:116,6)
  // Stowed oar rests on the thwarts. Its leather and bronze collars
  // explain the change of section at the rowlock.
  const oar=-.468
  rod('ash',[oar,.467,-.891],[oar,.467,1.625],.027,10,.019)
  rod('teal',[oar,.478,.318],[oar,.478,.619],.035,10)
  rod('brass',[oar,.478,.28],[oar,.478,.318],.04,12)
  if(lod<2)bulb('teal',[oar,.483,1.509],[.168,.045,.593],[0,0,.2])
  for(const side of both){
    const x=side*(beam(.5)-.021),y=sheer(.5)
    rod('brass',[x,y,0],[x,y+.109,0],.019)
    ring('brass',[x,y+.139,0],.051,.01,[0,0,0],lod?10:16)
  }
  if(lod<2)for(const z of [-.92,1.25]){
    const x=beam(station(z)),y=sheer(station(z))
    rope('tow',[[x-.032,y-.041,z],[x-.027,y+.061,z],[x+.068,y+.037,z],[x+.073,.366,z]],.009,9,5)
    bulb('ivory',[x+.078,.27,z],[.139,.249,.139])
    rod('red',[x+.078,.283,z],[x+.078,.317,z],.071)
  }
  if(!lod)for(const j of [-1,1]){
    const x=j*.288
    box('umber',[x,.352,1.988],[.163,.041,.134],.006)
    rod('brass',[x,.356,1.987],[x,.378,1.987],.012,8)
  }
}

export function skiff(root,options){
  const sockets={'seat-helm':[0,.45,.90],'seat-passenger':[0,.45,-.58],helm:[-.371,.583,1.025],
    cleat:[0,.59,-1.92],propeller:[0,-.248,2.511],transom:[0,.562,2.103],boarding:[.778,.483,.14]}
  const m=assembly(root,options)
  hull(m,options.lod)
  outboard(m,options.lod)
  fittings(m,options.lod)
  const id='skiff'
  m.save(id,sockets)
  return {id,label:'Tideway launch',kind:'vehicle',
    semantics:{type:'boat',body:id+'.glb',forward:'-Z',sockets,parts:[],seats:['seat-helm','seat-passenger'],
      footprint:[[-.06,-2.1],[-.61,-1.05],[-.805,.42],[-.61,2.1],[.61,2.1],[.805,.42],[.61,-1.05],[.06,-2.1]],
      physics:{hullLength:length,beam:1.6,draft:.20,waterline:0,clearDepth:.38,
        massKg:295,capacityKg:220,centerOfMass:[0,.14,.29],propulsion:'outboard'}},
    views:[
      [[-5.7,3.12,-4.5],[0,.19,.01],5.02],[[5.7,1.14,.6],[0,.23,.21],5.35],[[4.47,4.9,5.75],[0,.2,.53],4.99],
      [[-.77,1.31,-2.15],[0,.51,-1.59],1.14],[[1.04,1.11,2.96],[0,.567,2.19],1.04],
      [[1.05,1.46,-.13],[-.09,.366,-.44],1.52]]}
}
