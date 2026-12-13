// Shared by FXC primary shading and DXC reflection and bounce rays.
#ifdef __cplusplus
#define ALPINE_LIGHTING(code) static constexpr char kAlpineLighting[] = #code;
#else
#define ALPINE_LIGHTING(code) code
#endif
ALPINE_LIGHTING(
float AlpineSnowCover(float3 p)
{
    // Snow-free valley behind the lodge, widening into the upper basin.
    float inland=max(0.0,p.z-21.0);
    float across=abs(p.x+11.0+inland*.18);
    float basin=smoothstep(16.0,28.0,p.z)*(1.0-smoothstep(8.0+inland*.12,21.0+inland*.15,across));
    return (1.0-basin)*smoothstep(20.0,27.0,p.y);
}
float LampNits(float mode)
{
    return mode>1.5 ? 420.0 : (mode<.5 ? 165.0 : 0.0);
}
)
#undef ALPINE_LIGHTING
