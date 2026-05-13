// Demo parametric model for preview mode
// Parameters defined with special comments for automatic detection

// width: 50-200 step 10
width = 100;
// depth: 50-200 step 10
depth = 80;
// height: 30-150 step 5
height = 60;
// wall_thickness: 2-15 step 1
wall_thickness = 5;
// hole_radius: 5-30 step 2
hole_radius = 12;
// corner_radius: 2-20 step 1
corner_radius = 8;
// $fn_value: 8-64 step 8
$fn_value = 32;

module rounded_box(w, d, h, r) {
    hull() {
        translate([-(w/2-r), -(d/2-r), -(h/2-r)]) sphere(r=r);
        translate([(w/2-r), -(d/2-r), -(h/2-r)]) sphere(r=r);
        translate([-(w/2-r), (d/2-r), -(h/2-r)]) sphere(r=r);
        translate([(w/2-r), (d/2-r), -(h/2-r)]) sphere(r=r);
        translate([-(w/2-r), -(d/2-r), (h/2-r)]) sphere(r=r);
        translate([(w/2-r), -(d/2-r), (h/2-r)]) sphere(r=r);
        translate([-(w/2-r), (d/2-r), (h/2-r)]) sphere(r=r);
        translate([(w/2-r), (d/2-r), (h/2-r)]) sphere(r=r);
    }
}

difference() {
    // Outer body
    rounded_box(width, depth, height, corner_radius);
    
    // Hollow inside
    translate([0, 0, wall_thickness/2])
        rounded_box(width - wall_thickness*2, depth - wall_thickness*2, height - wall_thickness, corner_radius);
    
    // Top holes
    translate([width/4, 0, height/2])
        cylinder(h=height+2, r=hole_radius, center=true, $fn=$fn_value);
    
    translate([-width/4, 0, height/2])
        cylinder(h=height+2, r=hole_radius, center=true, $fn=$fn_value);
    
    // Side hole
    translate([0, depth/2, 0])
        rotate([90, 0, 0])
            cylinder(h=depth+2, r=hole_radius*0.6, center=true, $fn=$fn_value);
}
