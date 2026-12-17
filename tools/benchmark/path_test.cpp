#include "FrameWarpPath.h"
#include <cassert>
int main() {
 using namespace fwpath;
 assert(pose(snap,.5).yaw==0 && pose(snap,.625).yaw==45 && pose(snap,1).yaw==90 && pose(snap,2.5).yaw==0);
 assert(pose(reverse,.25).yaw==30 && pose(reverse,.75).yaw==-30);
 assert(pose(spin,1).yaw==60 && pose(walk,1).x!=0 && pose(walk,1).z!=0);
 assert(pose(reference,10).yaw-pose(probe,10).yaw==1);
}
