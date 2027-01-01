// Verify the proposed delivery against the same buffers as the SDK cooker.
// Run these checks before any managed files or the receipt change.
import {join} from 'node:path'
import {json,sha} from '../files.mjs'
import {gamePlan} from '../game.mjs'
import {local} from '../project.mjs'
import {planRoutes,vehicles} from '../machines/routes.mjs'
import {sdkSite} from '../machines/site.mjs'
import {defaultAssetsRoot} from '../thrum-assets.mjs'
import {previous} from '../sdk/managed.mjs'
import {checkDryWalk} from '../drywalk.mjs'
import {failure,issue} from '../problems.mjs'

export async function verifySite(root,report,outputs) {
  const request=json(local(root,'world/walks.json'))
  const preview=outputs?{report,outputs,files:Object.fromEntries([...outputs].map(([path,data])=>[path,sha(data)]))}:null
  const trips=json(local(root,'world/routes.json'))
  const proof=[]
  for(const plan of gamePlan(root,'all')){
    const w=report.worlds.find(w=>w.id===plan.id)
    const walks=[]
    for(const route of request.worlds[plan.id]??[]) {
      const row=await checkDryWalk(join(root,'build/grove'),plan,route,preview)
      if(!row.ok)throw failure('Failed access to '+row.id,issue('DESIGN_ACCESS',plan.id+'/'+row.id,row.issues.slice(0,4),
        route.freeboard,'Review '+row.map+' and change the route or the site.'))
      walks.push({id:row.id,stage:row.stage,metres:row.metres,wet:row.wetMetres,margin:row.minimum.value,map:row.map})
    }
    const voyages=[]
    if(trips.worlds[plan.id]?.length){
      const production=json(local(root,'world/production.json')).worlds[plan.id]
      const land=sdkSite(root,plan.id,preview??previous(root),production,outputs)
      const rows=trips.worlds[plan.id],fleet=vehicles(defaultAssetsRoot(),rows)
      for(const tide of ['low','mean','high','surge']) {
        for(const row of planRoutes({...land,tide},fleet,rows).routes){
          if(!row.ok)throw failure('Failed passage at '+tide,issue('DESIGN_VOYAGE',plan.id+'/'+row.name,
            row.issues.slice(0,3),0,'Check the channel, depth and dock against the requested boat.'))
          voyages.push({id:row.name,tide,metres:+row.metres.toFixed(2),keel:+row.clearance.underKeel.toFixed(3)})
        }
      }
    }
    const {foundations,moorings,sounds=[]}=w.staging
    const patches=w.patches?.map(({id,placed,sampled,rejected})=>({id,placed,sampled,rejected}))
    proof.push({id:plan.id,walks,voyages,patches,buildings:foundations.map(({id,floor,margin,piles})=>({id,floor,margin,piles})).slice(0,6),
      watercraft:moorings.map(({id,keel})=>({id,keel})),sound:sounds.length})
  }
  return proof
}
