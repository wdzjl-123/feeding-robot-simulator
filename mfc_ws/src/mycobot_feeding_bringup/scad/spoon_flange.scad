// 尺寸参数（mm）
flange_r = 20;  flange_t = 4;
hole_r = 2.2;   hole_pitch = 16;  // 与末端法兰孔距匹配
rod_r = 4;      rod_l = 160;
// 法兰盘
module flange(){
    difference(){
        cylinder(h=flange_t, r=flange_r, $fn=64);
        for (ang=[0,90,180,270]) rotate([0,0,ang]) translate([hole_pitch/2,0,0]) cylinder(h=flange_t+1, r=hole_r, $fn=32);
    }
}
// 勺杆（简化为圆柱）
module spoon(){
    translate([0,0,flange_t]) cylinder(h=rod_l, r=rod_r/2, $fn=48);
    translate([20,0,flange_t+rod_l]) sphere(r=20/2, $fn=64);
}
union(){ flange(); spoon(); }
