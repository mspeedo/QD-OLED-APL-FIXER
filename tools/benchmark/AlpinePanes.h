// Shared by the CPU window mesh and DXR primary-ray pane intersections.
// Positions relative to the chalet. Each pane has a horizontal unit normal.
static const float lodgeX=-11.0f, lodgeZ=21.0f, apron=2.15f;
struct AlpinePane { float x,y,z,nx,nz,width,height,trim; };
static const AlpinePane glazing[8]={
    {-2.44f,2,-2.98f,0,-1,1.21f,1.21f,.115f},
    { 2.44f,2,-2.98f,0,-1,1.21f,1.21f,.115f},
    {0,4.35f,-2.98f,0,-1,.83f,.83f,.115f},
    {0,2.18f,-3.095f,0,-1,.61f,.54f,.055f},
    {-4.08f,2,-1.42f,-1,0,1.04f,1.27f,.09f},
    {-4.08f,2, 1.42f,-1,0,1.04f,1.27f,.09f},
    { 4.08f,2,-1.42f, 1,0,1.04f,1.27f,.09f},
    { 4.08f,2, 1.42f, 1,0,1.04f,1.27f,.09f}
};
