# Issues with Pose Model as is

- sometimes switches dancer assignment and skeletons EVEN THOUGH the bounding box is correct. Is this an interpolation issue? 
- sometimes when a dancer is blocked, will label background person as a dancer
- sometimes skeleton will shrink to be like half the size of what the person normally looks like, which shouldn't really happen since we don't curl up in a ball in salsa
- 