// A stream-edge thicket renews from low suckers. Short flowering
// laterals arise on the older canes, with drooping fruit in summer.
import {compoundShoot} from '../shrub-spray.mjs'
import {growCanes} from '../canes.mjs'
import {familyForm} from '../branch-family.mjs'
import {join} from 'node:path'
import {composePhotographicLeafSheet} from '../organ-mesh.mjs'

export const atlasGroups={
  'salmonberry-leaves':{
    file:'salmonberry.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['salal','flush','patina','notch'],
    compile:dir=>composePhotographicLeafSheet(join(dir,'salmonberry.cutout.png'),{
      cellSize:256,finish:compoundShoot,toothFreq:17,toothDepth:.188,aspectX:1.05,taperTip:.19,pleatDepth:.098,
      grades:[[.86,1.17,1.28],[1,1.24,.82],[.96,1.11,1.18],[.89,1.21,1.18]]
    })
  }
}

const stock=[
  {role:'flush',height:1.04,reach:.69,canes:5,suckers:4,arch:.42,blossom:.87,berry:0},
  {role:'bank',height:1.53,reach:.96,canes:7,suckers:3,arch:.58,blossom:.18,berry:.84},
  {role:'thicket',height:2.09,reach:1.17,canes:8,suckers:3,arch:.65,blossom:0,berry:.75}
]
export const spec={
  id:'salmonberry',label:'Salmonberry',scientific:'Rubus spectabilis',biome:'temperate',
  archetype:'shrub',layer:'shrub',variants:[0,1,2],
  atlas:['salmonberry-leaves','pnw-forbs','pnw-bark'],foliageMat:'salmonberry',accentMat:'pnwforbs',woodMat:'pnwbark',
  barkStrip:3,leafSlot:1,accentSlot:5,compound:'trifoliate',
  ranges:[3.8,11,42],pitch:1.56,crownRadius:.87,stemRadius:.04,soilDepth:.22,
  niche:{dy:[.14,4.2],slope:[0,.86],moisture:[.52,1],sun:[.18,.95],shade:[0,.78],trail:.72,affinity:'wet-bank'},
  wind:{stem:.39,branch:.11,flutter:.82,gust:.76,touchRadius:.52},
  transmission:[.34,.66,.86,.28],roughness:{foliage:.79,wood:.85},
  forms:stock.map(v=>({...v})),family:{},generators:['shrub-spray','pinnate-atlas','branch-family','thin-sprays','canes','fine-shoot','organ-mesh'],
  estMeshKiB:1740,libraryMeshKiB:2760
}

export function grow(sp,variant,lod,env,helpers){
  const form=familyForm(sp,variant,stock,{retention:1,blade:.14,gauge:.0095},{
    height:[.6,3.8],reach:[.42,1.69],canes:[3,11,true],suckers:[0,6,true],arch:[.11,.86],
    blossom:[0,1],berry:[0,1],retention:[.55,1],blade:[.074,.146],gauge:[.005,.014]
  })
  const woodTint=form.role==='thicket'?[.69,.45,.26]:[.76,.52,.33]
  return growCanes(sp,variant,lod,env,helpers,{...form,woodTint,stool:form.reach*.18,forks:4,internodes:4,rows:3,prickles:true,sideSpray:sp.atlas[0]==='salmonberry-leaves',width:1.14,leafStart:3,
    leafTint:[.88,1.09,1],flush:[.46,.68,.26],ruby:form.role==='thicket'})
}
