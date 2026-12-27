shader_type spatial;
render_mode cull_disabled, world_vertex_coords, diffuse_burley;
// Architectural dimensions and lamp spectra are authoring data. Surface
// weather and time belong to the receiving game.
uniform float rough;
uniform float metal;
uniform int mode;
uniform vec3 lamp=vec3(0.);
uniform float phase_time;
uniform float wetness;
uniform float snow;
uniform sampler2D rock : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D grain : hint_normal, filter_linear_mipmap_anisotropic;
varying vec3 p;
varying vec3 wn;

float rng(vec2 p0) {
    vec3 q=fract(vec3(p0.xyx)*vec3(.1031,.1021,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float value(vec2 uv) {
    vec2 cell=floor(uv);
    vec2 t=smoothstep(vec2(0.),vec2(1.),fract(uv));
    return mix(mix(rng(cell),rng(cell+vec2(1.,0.)),t.x),
        mix(rng(cell+vec2(0.,1.)),rng(cell+1.),t.x),t.y);
}
void vertex(){
    p=VERTEX;
    wn=NORMAL;
    if(mode==8){
        // Horizontal displacement keeps shared vertices together. Surface
        // motion follows the material clock in the reflection pass as well.
        float t=phase_time;
        float age=sqrt(1.+max(0.,UV.y)*1.69)-3.4*t;
        float x=UV.x+.22*sin(UV.x*2.15+.28*t);
        float jet=value(vec2(x*1.83,age*.86))-.5;
        float spray=value(vec2(5.43*x,2.1*age))-.5;
        float ripple=(.017+.28*smoothstep(.05,16.,UV.y))*jet+.073*spray;
        VERTEX.xz+=ripple*vec2(.81,.52);
        VERTEX.y+=.39*ripple;
    }
}
float grid(vec2 uv,vec2 stroke){
    vec2 fw=max(fwidth(uv),vec2(.00003));
    vec2 line=abs(fract(uv+.5)-.5);
    vec2 d=(vec2(1.)-smoothstep(stroke,stroke+fw,line))*(vec2(1.)-smoothstep(vec2(.12),vec2(.55),fw));
    return max(d.x,d.y);
}
void fragment(){
    vec3 pigment=COLOR.rgb;
    vec3 accent=vec3(0.);
    float finish=rough;
    float alloy=metal;
    vec3 nw=normalize(wn);
    if(!FRONT_FACING){
        NORMAL=-NORMAL;
        nw=-nw;
    }
    vec2 weather_uv=vec2(p.x+p.z*.76,p.z*.38-p.y);
    float weather=value(weather_uv*.36);
    float dust=value(UV*vec2(5.,1.78));
    if(mode==0){
        float break_line=grid(UV/vec2(2.98,5.6),vec2(.003,.0024));
        float falls=1.-smoothstep(.64,1.4,abs(abs(UV.x)-2.87));
        float rib=grid(UV*vec2(1.47,12.1),vec2(.004,.012));
        pigment*=.88+.21*weather+.086*dust-.41*break_line-.16*rib-.19*falls;
        finish=.69-.11*falls+.13*weather;
        accent+=pigment*.144;
    }else if(mode==3){
        vec2 st=UV/vec2(2.32,3.54);
        float office=rng(floor(st)+floor(nw.xz*9.));
        float plate=grid(st,vec2(.017,.017));
        float bar=grid(vec2(st.x,.65+st.y),vec2(.009,.058));
        float pane=mix(office,.52,smoothstep(.15,.55,length(fwidth(st))));
        pigment*=.66+.44*pane;
        float reflection=1.-clamp(dot(NORMAL,VIEW),0.,1.);
        vec3 sky=mix(vec3(.047,.085,.12),vec3(.39,.55,.72),pow(reflection,2.1));
        pigment+=.19*sky;
        accent=sky*(.36+.11*weather);
        float luminous=smoothstep(.85,.96,office)*(.26+.72*value(st))*smoothstep(.1,.24,fract(st.y));
        luminous=mix(luminous,.05,smoothstep(.1,.72,length(fwidth(st))));
        accent+=mix(vec3(1.,.51,.19),vec3(.45,.87,.94),step(.94,office))*luminous;
        float frame=max(plate,.69*bar);
        accent*=(1.-frame);
        pigment=mix(pigment,vec3(.13,.15,.152),frame);
        finish=mix(.22,.46,frame);
    }else if(mode==4){
        vec3 w=pow(abs(nw),vec3(4.));
        w/=max(.001,w.x+w.y+w.z);
        vec3 sample_pos=p*.27;
        vec3 g=texture(rock,sample_pos.yz).rgb*w.x+texture(rock,sample_pos.xz).rgb*w.y+texture(rock,sample_pos.xy).rgb*w.z;
        vec3 grain_rgb=texture(grain,sample_pos.yz).rgb*w.x+texture(grain,sample_pos.xz).rgb*w.y+texture(grain,sample_pos.xy).rgb*w.z;
        pigment*=.42+4.34*g;
        pigment*=.46+.85*weather;
        float soil=(.46*value(weather_uv*.91)+.54*weather)*smoothstep(.42,.93,nw.y);
        pigment*=mix(vec3(1.),vec3(.53,.73,.145),smoothstep(.23,.69,soil));
        float strata=value(vec2(p.x*.095+p.z*.059,p.y*1.18+weather*.68));
        pigment*=.69+.67*strata;
        NORMAL=normalize(NORMAL+.31*(grain_rgb.xyx-.5));
        accent+=vec3(.059,.071,.089)*(.78+weather)*pigment;
        finish=.49+.46*weather;
    }else if(mode==6||mode==7){
        pigment=lamp*.4;
        accent=lamp*2.17;
    }else if(mode>=8){
        vec2 uv=UV;
        vec2 flow;
        if(mode==9){
            float eddy=value(p.xz*.78+phase_time*vec2(.26,.41));
            float ripple=.37*value(p.xz*1.85+1.2*eddy+phase_time*.37);
            float area=pow(abs(uv.x),5.)+pow(abs(uv.y),1.85);
            float fade=(1.-smoothstep(.0,.79,area))*(.65+.65*eddy);
            if(fade<.08+(.1+.52*eddy)*value(p.xz*5.+ripple+phase_time*.56)+ripple*.72) discard;
            flow=vec2(uv.x*18.,uv.y*8.-phase_time*1.5);
        }else{
            float age=(sqrt(1.+max(0.,uv.y)*1.69)-1.)*.95+min(uv.y,0.);
            float drop=age-3.23*phase_time;
            float twist=value(vec2(uv.x*.83,drop*.76)+.37*weather);
            float weft=value(vec2(uv.x*4.76+.74*twist,drop*2.08));
            float warp=uv.x+.64*twist+.145*weft;
            flow=vec2(warp*2.71,drop*1.48+twist+.27*weft);
        }
        float f=value(flow);
        float q=value(flow*vec2(3.1,2.36)+2.*f+vec2(.14,-1.7)*phase_time);
        float veil=clamp(.65*f+.63*q,0.,1.);
        float gather=smoothstep(.08,.89,.55*value(vec2(uv.x*.76,phase_time*.07))+.45*COLOR.r);
        float foam=mode==9?.35+.63*q:smoothstep(.26,1.26,.66*veil+.74*gather+.4*smoothstep(12.,28.,uv.y));
        float droplets=value(flow*vec2(8.76,8.35)+vec2(.21,1.3)*phase_time+q);
        float thin=value(vec2(uv.x*23.4,flow.y*1.4)+f*.89+q*.58);
        foam=clamp(foam+.38*(droplets-.5)+.37*(thin-.5),0.,1.);
        pigment=mix(vec3(.032,.122,.136)+.23*pigment,vec3(.56,.675,.69),foam);
        accent=pigment*(.093+.11*veil);
        NORMAL=normalize(NORMAL+vec3(f-.5+.39*(thin-.5),q-.5+.24*(droplets-.5),.11)*.46);
        finish=.22+.52*foam;
    }else{
        float panel=grid(UV/vec2(2.1,3.3),vec2(.005,.007));
        float patina=(.86+.13*dust+.18*weather)*(1.-.33*panel);
        pigment*=patina;
        finish=rough*.75+.26*weather;
        accent+=pigment*.057;
    }
    if(mode<6){
        float damp=clamp(wetness+.21*(1.-smoothstep(.14,1.8,p.y)),0.,1.)*(.44+.56*weather);
        pigment*=1.-damp*.38;
        finish=mix(finish,.17,damp);
        pigment=mix(pigment,vec3(.74,.82,.86),snow*smoothstep(.48,.97,nw.y)*(.66+.34*weather));
    }
    ALBEDO=pigment;
    METALLIC=alloy;
    ROUGHNESS=finish;
    EMISSION=accent;
}
