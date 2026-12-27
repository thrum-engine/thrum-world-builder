shader_type fog;
uniform sampler2D survey : filter_linear, repeat_disable;
uniform vec2 survey_start;
uniform float fall;
uniform float alien;
uniform float strength=1.;
uniform float phase_time;
float hash(vec2 p){
    vec3 a=fract(vec3(p.xyx)*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
float noise2(vec2 p){
    vec2 k=floor(p),f=fract(p);
    vec2 u=f*f*(3.-2.*f);
    return mix(mix(hash(k),hash(k+vec2(1.,0.)),u.x),mix(hash(k+vec2(0.,1.)),hash(k+vec2(1.)),u.x),u.y);
}
void fog(){
    vec3 p=WORLD_POSITION;
    float h=p.y+fall*p.z;
    vec2 uv=(p.xz-survey_start+.5)/vec2(textureSize(survey,0));
    float bed=textureLod(survey,uv,0.).x+fall*p.z;
    vec2 uv0=p.xz*vec2(.079,.045)+vec2(.018,-.015)*phase_time+h*vec2(.039,.08);
    float swirls=noise2(uv0)*.64+.26*noise2(uv0*2.7)+.1*noise2(uv0*6.2);
    if(alien>.5){
        float cloud=exp(-abs(h-(2.17+swirls*4.6))*.53);
        float soil=exp(-abs(h-max(0.,bed)-1.4)*.43);
        float veil=(cloud*.024+.004*soil)*(1.-smoothstep(.18,5.,bed));
        DENSITY=smoothstep(-1.,1.,h)*((.2+1.6*smoothstep(.35,.68,swirls))*veil+ .0007*exp(-abs(h-2.)*.19));
        ALBEDO=vec3(.296,.645,.702);
        EMISSION=vec3(.024,.064,.101);
    }else{
        // Pool in cold troughs and pull out in ribbons along the water.
        // Broad banks drift with the breeze. Low streamers trail the current.
        float valley=1.-smoothstep(.42,6.6,bed);
        vec2 high=p.xz*vec2(.033,.021)+phase_time*vec2(-.008,-.002);
        float shelf=noise2(high+.27*swirls+h*.019);
        float broken=smoothstep(.22,.79,.64*swirls+.36*shelf);
        float height=1.46+3.68*shelf+1.24*swirls;
        float t=(h-height)/(.86+3.1*swirls);
        float cloud=exp(-t*t*.51);
        float bank=exp(-max(0.,h-max(0.,bed)-.42)*.62);
        float flash=noise2(vec2(p.x*.174,p.z*.072-phase_time*.026)+swirls*.71+h*.37);
        float core=smoothstep(.19,.84,.64*flash+.36*shelf);
        float vapour=bank*core*core*(1.-smoothstep(-.31,1.8,bed));
        float low=exp(-abs(h-1.6)*.24);
        DENSITY=smoothstep(-.72,.55,h)*(.014*cloud*(.13+1.61*broken)*valley+.065*vapour+.00121*low);
        ALBEDO=vec3(.94,.878,.82);
        EMISSION=vec3(.028,.039,.056);
    }
    DENSITY*=strength;
}
