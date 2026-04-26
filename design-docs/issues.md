# Issues with Pose Model as is
- sometimes switches dancer assignment and skeletons EVEN THOUGH the bounding box is correct. Happens when they turn around... I think this can be an issue with my person embedding. Maybe I need to have a mean embedding. But can a mean embedding capture many angle views of a person? 
- Things get very weird when people overlap. Even though the pose model detects the second dancer behind the first, I think the embedding reward goes way way down. 
- How are we doing things in this pipeline right now? Can we go with just pose model? But then how do we do re-identification? 


- sometimes when a dancer is blocked, will label background person as a dancer
- I think at base what I need to do is clean up code so understand pipeline becomes easier. 