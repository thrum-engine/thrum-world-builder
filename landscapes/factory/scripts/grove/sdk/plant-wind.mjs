// A one-byte companion to each placement. Keep the existing transform
// and selection pages, model, wind paint and drawing groups intact.
import assert from 'node:assert/strict'
import {surveyQuery} from '../survey-query.mjs'
import {windAbove} from '../wind-history.mjs'

export function plantWind(physical,ground){
  let probe
  return (rows,height,surveyAll)=>{
    if(!surveyAll&&!rows.some(p=>p.windExposure!==undefined))return
    const along=physical?.spec?.weatherHistory?.gust
    assert(along?.length===2&&along.every(Number.isFinite)&&Math.hypot(...along)>1e-6,
      'Wind shelter requires a surveyed weatherHistory.gust')
    assert(height>0&&Number.isFinite(height),'Missing plant height for wind shelter')
    if(surveyAll)probe??=surveyQuery(physical).probe(new Set(['wind_exposure']))
    const bytes=Buffer.alloc(rows.length,255)
    let low=255,high=0,protectedCount=0
    for(const [i,p] of rows.entries()){
      if(surveyAll||p.windExposure!==undefined){
        const exposure=surveyAll?probe(p.x,p.z).wind_exposure:p.windExposure
        assert(Number.isFinite(exposure)&&exposure>=0&&exposure<=1,'Missing or invalid wind_exposure for '+p.id)
        // Approximate the effective lever at 65% of the standing height.
        const above=p.y-ground(p.x,p.z)+height*p.scale[1]*.65
        assert(Number.isFinite(above),'Invalid wind sample at '+p.id)
        bytes[i]=Math.round(255*windAbove(exposure,above))
      }
      if(bytes[i]<255)protectedCount++
      low=Math.min(low,bytes[i])
      high=Math.max(high,bytes[i])
    }
    return {bytes,report:{along,protectedCount,range:[low,high],bytes:protectedCount?bytes.length:0}}
  }
}
