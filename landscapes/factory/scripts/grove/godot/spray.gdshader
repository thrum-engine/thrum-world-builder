shader_type fog;
// Film of spindrift leaves the crest. More humid air rises from the
// impact line and dissipates as it moves downwind.
uniform vec3 impact;
uniform vec2 axis;
uniform float span;
uniform float drop;
uniform float phase_time;
float grain(vec2 p) {
    vec3 q=fract(vec3(p.xyx)*.1031);
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float plume(vec2 p) {
    vec2 k=floor(p);
    vec2 t=smoothstep(vec2(0.),vec2(1.),fract(p));
    return mix(mix(grain(k),grain(k+vec2(1.,0.)),t.x),
        mix(grain(k+vec2(0.,1.)),grain(k+1.),t.x),t.y);
}
void fog(){
    vec3 p=WORLD_POSITION-impact;
    float x=dot(p.xz,vec2(-axis.y,axis.x));
    float z=dot(p.xz,axis);
    float h=max(0.,p.y);
    float t=phase_time;
    vec2 q=vec2(x-.52*t+.26*z+.28*h,z-.38*t+.58*h)*.123;
    float n=plume(q);
    float tendril=plume(2.89*q+n+vec2(.11,-.26)*t);
    float eddy=.65*n+.35*tendril;
    float rise=exp(-h/(2.4+7.82*eddy));
    float jet=z-1.9-.198*h;
    float cloud=exp(-jet*jet/(23.+39.*eddy))*rise;
    float lip=(h-drop+1.24)/3.48;
    float sheet=z+4.;
    float spray=exp(-lip*lip-.13*sheet*sheet);
    float area=smoothstep(-1.,1.,p.y)*(1.-smoothstep(.41,.69,abs(x)/span))*
        (1.-smoothstep(drop+1.,drop+5.,p.y));
    DENSITY=area*(.158*cloud+.053*spray)*(.08+1.23*smoothstep(.15,.83,eddy));
    ALBEDO=vec3(.69,.85,.96);
    EMISSION=vec3(.17,.232,.321);
}
