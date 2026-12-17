#pragma once
#include <cmath>
namespace fwpath {
enum Mode { off, mouse, spin, snap, reverse, walk, probe, reference };
constexpr double rad = 3.14159265358979323846 / 180.;
struct Pose { double yaw, pitch, x, z; };
inline Pose pose(int m, double t) {
    Pose p{};
    switch(m) {
    case spin: p.yaw = std::fmod(60*t,360.); break;
    case snap: {
        // Hold, sweep 90 degrees in 250 ms, hold, then return.
        double u=std::fmod(t,3.);
        if(u>1.5) u=3-u;
        p.yaw=u<=.5 ? 0 : u>=.75 ? 90 : (u-.5)*360;
        break;
    }
    case reverse: p.yaw=30-120*std::abs(std::fmod(t+.25,1.)-.5);break;
    case walk: p.x=2*std::sin(t*1.6);p.z=2*(1-std::cos(t*1.6));break;
    case reference: p.yaw=1;break;
    }
    return p;
}
}
