// The edge of a shadow is as wide as the lamp, seen past whatever throws it: sharp where a hand lies on cloth, soft under a sleeve, wide under a chin. three.js draws
// every edge equally wide, and wider the further away the camera is. Here what stands in the way is sorted by how far off it is, and each sort is blurred by its own amount,
// as the skin does it in its light map (skin/shader.js). It takes some seventy looks at the shadow's picture instead of five: right for cloth, too dear for hair. shadow.radius says how wide the lamp is, as places in
// light.js count it: 1 the sun, 5 a window, 9 a stretch of open sky; half the angle it fills is .35 radius² degrees. Address: ?shadow=old draws it three.js's way.
import * as T from 'three'

const OFF=[.0012,.004,.012,.035,.1],MANY=[3,4,7,10,12] // how far off, in metres, each sort begins, and into how many places of the lamp it is looked up for
const soft=`uniform mat4 directionalShadowMatrix[ NUM_DIR_LIGHT_SHADOWS ];
	float getShadow( sampler2DShadow shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord ) {
		vec3 at=shadowCoord.xyz/shadowCoord.w,a=dFdx(at),b=dFdy(at);
		if(any(lessThan(at,vec3(0.)))||any(greaterThan(at,vec3(1.))))return 1.;
		mat4 M=directionalShadowMatrix[0];
		float across=1./length(vec3(M[0].x,M[1].x,M[2].x)),through=1./length(vec3(M[0].z,M[1].z,M[2].z)); // metres
		float wide=clamp(sin(.35*shadowRadius*shadowRadius*PI/180.),.004,.35),det=a.x*b.y-a.y*b.x,steep=4.*across/through;
		vec2 lean=abs(det)>1e-12?vec2(a.z*b.y-b.z*a.y,b.z*a.x-a.z*b.x)/det:vec2(0.);lean*=min(1.,steep/max(length(lean),1e-6)); // its own slope, so that it does not shade itself
		vec2 odd=mod(floor(gl_FragCoord.xy),2.);float phi=(.25*odd.x+.5*odd.y)*PI2; // each of four neighbours looks from a quarter turn further on
		float hidden=0.;
${OFF.map((d,k)=>`		{float r=max(${(k<4?Math.sqrt(d*OFF[k+1]):.17).toFixed(5)}*wide,.6*across/shadowMapSize.x)/across;for(int i=0;i<${MANY[k]};i++){vec2 o=vogelDiskSample(i,${MANY[k]},phi+${(1.3*k).toFixed(1)})*r;float z=at.z+shadowBias+dot(lean,o);hidden+=${(1/MANY[k]).toFixed(6)}*(${k<4?`texture(shadowMap,vec3(at.xy+o,z-${OFF[k+1].toFixed(4)}/through))`:'1.'}-texture(shadowMap,vec3(at.xy+o,z-${d.toFixed(4)}/through)));}}`).join('\n')}
		hidden+=(.5-odd.x)*dFdx(hidden);hidden+=(.5-odd.y)*dFdy(hidden); // and all four take their mean, so that no pattern is left
		return mix(1.,clamp(1.-hidden,0.,1.),shadowIntensity);
	}
`
const was=T.ShaderChunk.shadowmap_pars_fragment,from=was.indexOf('float getShadow( sampler2DShadow'),to=was.indexOf('#elif defined( SHADOWMAP_TYPE_VSM )',from)
const ours=from>0&&to>from&&new URLSearchParams(globalThis.location?.search??'').get('shadow')!=='old'?was.slice(0,from)+soft+'\n	'+was.slice(to):null
/// The fragment shader of a material of three.js, before its parts are put in, with shadows of this kind.
export const softShadow=fragmentShader=>ours?fragmentShader.replace('#include <shadowmap_pars_fragment>',ours):fragmentShader
/// The same only where `where` holds, a condition in GLSL that must be alike for four neighbours, and three.js's own elsewhere: a material that is cloth in places and skin in others.
const name=(text,as)=>text.replace('float getShadow( sampler2DShadow',`float ${as}( sampler2DShadow`),args='shadowMap,shadowMapSize,shadowIntensity,shadowBias,shadowRadius,shadowCoord'
export const softShadowWhere=(fragmentShader,where)=>ours?fragmentShader.replace('#include <shadowmap_pars_fragment>',`${was.slice(0,from)}${name(soft,'shadowSoft')}
	${name(was.slice(from,to),'shadowHard')}
	float getShadow( sampler2DShadow shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord ) {return ${where}?shadowSoft(${args}):shadowHard(${args});}
	${was.slice(to)}`):fragmentShader
