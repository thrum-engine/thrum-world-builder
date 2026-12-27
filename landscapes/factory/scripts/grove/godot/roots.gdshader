shader_type spatial;
render_mode cull_back, world_vertex_coords, diffuse_burley;
uniform sampler2DArray patch : filter_nearest, repeat_disable;
uniform vec2 origin;
uniform vec2 extent;
uniform float span;
uniform float quality;
uniform int ring;
uniform sampler2D pigment : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D details : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D packed_map : filter_linear_mipmap_anisotropic;
uniform float wetness;
uniform float snow;
uniform vec2 walk_profile;
uniform bool loose=false;

void vertex(){
    // Ring slots are addressed by map coordinates, independent of load order.
    vec2 g=clamp(VERTEX.xz-origin,vec2(0.),extent-vec2(.0002));
    ivec2 tile=ivec2(floor(g/span));
    int slice=tile.x%ring+ring*(tile.y%ring);
    vec2 p=(g-span*vec2(tile))*quality;
    ivec2 ij=ivec2(floor(p))+ivec2(1);
    vec2 f=fract(p);
    ivec2 d=ivec2(1,0);
    float h00=texelFetch(patch,ivec3(ij,slice),0).r;
    float h01=texelFetch(patch,ivec3(ij+d.yx,slice),0).r;
    float h10=texelFetch(patch,ivec3(ij+d.xy,slice),0).r;
    float h11=texelFetch(patch,ivec3(ij+ivec2(1),slice),0).r;
    float h=h00*(1.-max(f.x,f.y))+h11*min(f.x,f.y)+(f.x>f.y?h10:h01)*abs(f.x-f.y);
    vec2 slope=(f.x>f.y?vec2(h10-h00,h11-h10):vec2(h11-h01,h01-h00))*quality;
    // Match the exposed shoulder in buttress.mjs on an arbitrary instance.
    // Transform the shading frame by the differential of the same map.
    vec3 local=VERTEX-MODEL_MATRIX[3].xyz;
    float stem=INSTANCE_CUSTOM.y;
    float shoulder=.41*walk_profile.y;
    float vertical=1.;
    if(walk_profile.y>0. && stem>0. && local.y>shoulder){
        float width=.381*walk_profile.y;
        float rate=exp((shoulder-local.y)/width);
        float cap=shoulder+width*(1. - rate);
        float reach=.895*(stem+walk_profile.x) - .79*stem;
        float r=length(local.xz);
        float t=clamp((r-.79*stem)/reach,0.,1.);
        float weight=t*t*(3. - 2.*t);
        slope+=(cap-local.y)*6.*t*(1. - t)/reach*local.xz/max(r,.000001);
        vertical=mix(1.,rate,weight);
        local.y=mix(local.y,cap,weight);
    }
    VERTEX.y=h+local.y;
    NORMAL.xz=vertical*NORMAL.xz-slope*NORMAL.y;
    NORMAL=normalize(NORMAL);
    TANGENT.y=dot(slope,TANGENT.xz)+vertical*TANGENT.y;
    BINORMAL.y=dot(slope,BINORMAL.xz)+vertical*BINORMAL.y;
    TANGENT=normalize(TANGENT);
    BINORMAL=normalize(BINORMAL);
    // Keep fine bark scale in world units on larger specimens.
    if(!loose){UV*=length(MODEL_MATRIX[0].xyz);}
    COLOR.rgb*=INSTANCE_CUSTOM.x;
}

void fragment(){
    vec3 n=mat3(INV_VIEW_MATRIX)*NORMAL;
    float ice=snow*smoothstep(.22,.80,n.y);
    vec3 orm=loose?vec3(1.,.87,0.):texture(packed_map,UV).rgb;
    ALBEDO=mix(texture(pigment,UV).rgb*COLOR.rgb*(1.-.24*wetness),vec3(.82,.88,.94),ice);
    ROUGHNESS=clamp(orm.g-.36*wetness+.12*ice,.29,.98);
    AO=orm.r;
    SPECULAR=.21;
    NORMAL_MAP=texture(details,UV).rgb;
    NORMAL_MAP_DEPTH=loose?0.:.8;
}
