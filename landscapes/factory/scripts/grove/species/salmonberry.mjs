// Salmonberry (Rubus spectabilis) — AAA reference woody understory shrub module.
// Photographic 4-stage 2x2 leaf atlas, trifoliate 3-leaflet compound leaves,
// collared gnarled canes, 3D cupped 5-petal rose-magenta blossoms with connected
// stamen filaments, and 3D 14-drupelet golden/ruby aggregate berries.
import {join} from 'node:path'
import {composePhotographicLeafSheet} from '../organ-mesh.mjs'

export const atlasGroups={
  'salmonberry-leaves':{
    file:'salmonberry.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['salal','flush','patina','notch'],
    compile:dir=>composePhotographicLeafSheet(join(dir,'salmonberry.cutout.png'),{
      cellSize:256,toothFreq:15,toothDepth:.062,aspectX:.90,taperTip:.28,pleatDepth:.14
    })
  }
}

export const spec={
  id:'salmonberry',label:'Salmonberry',scientific:'Rubus spectabilis',biome:'temperate',
  archetype:'shrub',layer:'shrub',variants:[0,1,2],
  atlas:['salmonberry-leaves','pnw-forbs','pnw-bark'],foliageMat:'salmonberry',accentMat:'pnwforbs',woodMat:'pnwbark',
  barkStrip:3,leafSlot:1,accentSlot:5,compound:'trifoliate',
  ranges:[3.8,11,42],pitch:1.28,crownRadius:.48,stemRadius:.04,soilDepth:.22,
  niche:{dy:[.14,4.2],slope:[0,.86],moisture:[.52,1],sun:[.18,.95],shade:[0,.78],trail:.72,affinity:'wet-bank'},
  wind:{stem:.48,branch:.72,flutter:.82,gust:.76,touchRadius:.52},
  transmission:[.34,.66,.86,.28],roughness:{foliage:.79,wood:.85},
  forms:[
    {height:.92,reach:.78,canes:7,arch:.46,blossom:.65,berry:.45,woodTint:[.76,.56,.34]},
    {height:1.38,reach:1.08,canes:9,arch:.58,blossom:.50,berry:.70,woodTint:[.72,.52,.31]},
    {height:1.82,reach:1.28,canes:10,arch:.66,blossom:.35,berry:.80,woodTint:[.66,.46,.28]}
  ],
  estMeshKiB:680
}
