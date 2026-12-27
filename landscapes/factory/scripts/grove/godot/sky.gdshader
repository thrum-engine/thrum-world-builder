shader_type sky;
uniform float phase_time;
uniform float alien;
uniform vec3 sun_axis=vec3(-.44,.14,-.88);
uniform vec3 upper=vec3(.17,.28,.46);
uniform vec3 horizon=vec3(1.,.51,.27);
float hash(vec2 p){
    vec3 a=fract(vec3(p.xyx)*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
float noise2(vec2 p){
    vec2 f=fract(p),k=floor(p);
    vec2 h=f*f*(3.-2.*f);
    return mix(mix(hash(k),hash(k+vec2(1.,0.)),h.x),mix(hash(k+vec2(0.,1.)),hash(k+vec2(1.)),h.x),h.y);
}
float billow(vec2 uv) {
    mat2 rot=mat2(vec2(.78,.626),vec2(-.626,.78));
    float n=0.,scale=.54;
    for (int i=0;i<5;i++) {
        n+=scale*noise2(uv);
        uv=rot*uv*2.19+vec2(2.23,1.56);
        scale*=.49;
    }
    return n;
}
void sky(){
    vec3 d=EYEDIR;
    float sun=max(0.,dot(normalize(sun_axis),d)),e=max(.0,d.y);
    float west=pow(sun,2.4);
    vec3 base=mix(mix(upper*.55,mix(vec3(.49,.55,.71),vec3(.68,.69,.86),alien),.31),horizon*mix(vec3(1.56,.84,.72),vec3(1.34,.86,.75),alien),west);
    vec3 sky=mix(base,upper*.49,1.-exp(-e*2.63));
    vec2 q=vec2(d.x+d.z*.24,d.z*.96)/(e+.11)+vec2(.71,.39);
    // Distinct shear at the two cloud heights. The review camera can set
    // the same clock for an exact comparison from another bank.
    vec2 front=vec2(-.0038,.00164)*(phase_time-5.);
    float cirrus=billow(q*vec2(.58,2.14)+front*vec2(.47,.67));
    float n=billow(q*1.52+front+vec2(.98,.56)+cirrus*.82);
    float high=smoothstep(.02,.31,e);
    float sheet=smoothstep(.396,.656,cirrus*.67+n*.49)*high;
    vec3 rim=mix(vec3(.93,.65,.52),vec3(1.47,.66,.29),west);
    vec3 smoke=mix(mix(vec3(.213,.233,.319),vec3(.36,.29,.327),west),rim,(1.-smoothstep(.28,.51,n))*west);
    smoke*=mix(.48,1.,(1.-smoothstep(.33,.79,n)));
    // A broken, low lit edge and a higher cool sheet.
    float fold=billow(q*vec2(4.3,6.6)+front+vec2(.73*n,.62*cirrus));
    float bank=smoothstep(.323,.586,n+.22*(fold-.4))*high;
    vec3 lip=mix(vec3(.39,.335,.396),vec3(1.37,.611,.375),west);
    vec3 line=mix(smoke,lip,.49*(1.-smoothstep(.41,.70,n+.34*fold)));
    sky=mix(sky,mix(line,smoke,.75*bank),sheet*.76);
    sky+=high*west*(1.-bank)*sheet*vec3(.28,.11,.08);
    vec3 glow=horizon*mix(vec3(1.26,.78,.62),vec3(1.),alien);
    sky+=glow*(pow(sun,49.)*mix(.464,.89,alien)+pow(sun,1050.)*1.37+smoothstep(.99995,.999992,sun)*5.)*(1.-.33*sheet);
    COLOR=mix(vec3(.09,.09,.13),sky,smoothstep(-.28,.001,d.y));
}
