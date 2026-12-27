// A game-side crossing of the layout study's side channel. The kept fir
// at River Bend needs its whole wind envelope, including its distant tier.
export function addCrossing(world,cinder,boards=[0,1,2,3,4,0,3,2,1,4,3],boardGap=0){
  const z=cinder?-22:-19.4
  const path={id:'braid-path',width:1.76,points:[[-24.5,z],[-22.55,z-.25],[-16.55,z+.45],[-14,z]]}
  world.paths.push(path)
  world.features.push({kind:'pad',id:'west-landing',center:[-25.25,z],size:[3,3],elevation:.62,feather:1.7},
    // At River Bend only x = -14 through -13 support the whole landing
    // between the two channels. Keep its full width across the boards.
    {kind:'pad',id:'east-landing',center:[-13.5,z],size:[cinder?2.5:1,2.5],elevation:.32,feather:1.8},
    {kind:'walkway',id:'crossing',path:path.id,width:path.width,tread:.32,levels:[.72,1.31,1.31,.45],
      asset:boards.map(i=>'../props/board-'+i+'.glb'),...(boardGap?{boardGap}:{}),
      support:{asset:'../props/pile.glb',spacing:2.08,inset:.24,braces:true},
      guard:{side:'both',inset:.19,radius:.115,asset:'../props/post.glb',scale:.82,
        rail:{asset:'../props/rail.glb',scale:.78,heights:[.43,.963]}}})
  const shot=(name,x,d,height,yaw,pitch)=>({name,x,z:z+d,height,yaw,pitch})
  return {
    views:[shot('Braid',-26.45,0,1.65,89,-11),shot('Both banks',-25.85,-3.5,2.02,120,-13),
      shot('Low bank',-16.2,-4,1.29,-145,4),shot('Landing',-14.14,.26,1.3,-97,-9),
      shot('Stringer',-20.4,1.7,1.4,42,18),shot('Joint',-21.63,-.37,1.3,124,-23),
      shot('Backwater',-18.65,6.7,1.7,341,-6),shot('Across',-12.15,-.2,1.58,-89,-7)],
    opening:{name:'Braid',pitch:-8,yaw:90,fov:66},
    visit:[[-21,z,.58],[-17,z+.5,.57],[-12.6,z,.44]],
    looks:[{at:4.7,towards:[-19.8,1.8,z-1.42],strength:.48,radius:4.1},
      {at:9.25,towards:[-12.5,.57,z+.42],strength:.53,radius:4.7}]
  }
}
